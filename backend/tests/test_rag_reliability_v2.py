"""Regression tests for RAG reliability v2: Markdown table verification, mixed table+prose,
parent_context verification, unit equivalences, comparative follow-ups, slot absence,
captioned table splitting, rerank calibration, and <think> stripping."""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from app.llm import EmbeddingClient, _strip_inline_think_blocks
from app.rag import fusion
from app.rag.chunking import _split_markdown_table_chunks
from app.rag.evidence import select_evidence
from app.rag.graph import rewrite_followup_query
from app.rag.query_plan import build_query_plan
from app.rag.verify_answer import verify_answer_against_evidence
from app.schemas import LiteratureCitation


def _cit(
    title: str,
    snippet: str,
    *,
    doc_id: uuid.UUID | None = None,
    page: int = 2,
    chunk_kind: str = "text",
    figure_label: str | None = None,
    parent_context: str | None = None,
    score: float = 1.0,
) -> LiteratureCitation:
    return LiteratureCitation(
        chunk_id=uuid.uuid4(),
        document_id=doc_id or uuid.uuid4(),
        document_title=title,
        page_number=page,
        chunk_kind=chunk_kind,
        figure_label=figure_label,
        snippet=snippet,
        parent_context=parent_context,
        score=score,
    )


def test_verify_llm_generated_markdown_comparison_and_data_tables():
    c1 = _cit("规范甲", "非城市密集区安全距离不应小于500米。监控存储周期不应低于30天。")
    c2 = _cit("规范乙", "非城市密集区安全距离不应小于300米。监控存储周期不应少于90日。")

    # Valid column-local comparison table must verify cleanly
    good_cmp = (
        "| 指标 | 《规范甲》 | 《规范乙》 |\n"
        "| --- | --- | --- |\n"
        "| 非城市密集区安全距离 | ≥500米 [1] | ≥300米 [2] |\n"
        "| 监控存储周期 | ≥30天 [1] | ≥90日 [2] |"
    )
    res_good = verify_answer_against_evidence(good_cmp, [c1, c2])
    assert res_good.verified is True
    assert res_good.issues == []
    assert res_good.answer_status == "answer"

    # Cross-swapped citations [1]/[2] in comparison table MUST be caught (no cross-column leakage)
    swapped_cmp = (
        "| 指标 | 《规范甲》 | 《规范乙》 |\n"
        "| --- | --- | --- |\n"
        "| 非城市密集区安全距离 | ≥300米 [1] | ≥500米 [2] |"
    )
    res_swap = verify_answer_against_evidence(swapped_cmp, [c1, c2])
    assert res_swap.verified is False
    assert res_swap.answer_status == "partial"
    assert any(i.startswith("unsupported_number") for i in res_swap.issues)

    # Data table backed by source Markdown table: valid passes, hallucinated & swapped columns fail
    tbl_cit = _cit(
        "海棠调查",
        "表2 公园覆盖率\n\n| 区域 | 覆盖率 | 样本人数 |\n| --- | --- | --- |\n| 北区 | 62% | 50 |\n| 南区 | 70% | 70 |",
        chunk_kind="table",
        figure_label="表2",
    )
    ok_tbl = "| 区域 | 覆盖率 | 样本人数 | 引用 |\n| --- | --- | --- | --- |\n| 北区 | 62% | 50 | [1] |"
    assert verify_answer_against_evidence(ok_tbl, [tbl_cit]).verified is True

    bad_val_tbl = "| 区域 | 覆盖率 | 样本人数 | 引用 |\n| --- | --- | --- | --- |\n| 北区 | 88% | 50 | [1] |"
    res_bad_val = verify_answer_against_evidence(bad_val_tbl, [tbl_cit])
    assert res_bad_val.verified is False
    assert "unsupported_number:88%" in res_bad_val.issues

    swapped_col_tbl = "| 区域 | 覆盖率 | 样本人数 | 引用 |\n| --- | --- | --- | --- |\n| 北区 | 50 | 62% | [1] |"
    assert verify_answer_against_evidence(swapped_col_tbl, [tbl_cit]).verified is False


def test_verify_structured_source_cell_table_without_bundle_ignores_row_serial_but_catches_drift():
    tbl_cit = _cit(
        "无人机垂直起降场选址与建设技术标准",
        "表4.1-1 起降设施配置\n\n"
        "| 设施分区与指标 | 起降点 | 起降基地 |\n"
        "| --- | --- | --- |\n"
        "| 3.起降场地区 / 垂直起降场地数量 | 1 个 | ≥4 个 |",
        page=7,
        chunk_kind="table",
        figure_label="表4.1-1",
    )
    good_md = (
        "| 文献 | PDF 页码 | 表号 | 原表行名 | 原表列名 | 单元格原文 | 引用 |\n"
        "| --- | --- | --- | --- | --- | --- | --- |\n"
        "| 《无人机垂直起降场选址与建设技术标准》 | 第 7 页 | 表4.1-1 | 3.起降场地区 / 垂直起降场地数量 | 起降基地 | ≥4 个 | [1] |"
    )
    res_good = verify_answer_against_evidence(good_md, [tbl_cit])
    assert res_good.verified is True
    assert res_good.issues == []

    bad_md = good_md.replace("≥4 个", ">4 个")
    res_bad = verify_answer_against_evidence(bad_md, [tbl_cit])
    assert res_bad.verified is False
    assert any(i.startswith("unsupported_number") for i in res_bad.issues)


def test_verify_mixed_table_and_companion_prose_query():
    doc_id = uuid.uuid4()
    tbl_cit = _cit(
        "海棠调查",
        "表2 覆盖率\n\n| 区域 | 覆盖率 |\n| --- | --- |\n| 南区 | 70% |",
        doc_id=doc_id,
        chunk_kind="table",
        figure_label="表2",
    )
    prose_cit = _cit(
        "海棠调查",
        "本次步行调查有效样本人数为120人。",
        doc_id=doc_id,
        chunk_kind="text",
    )
    plan = build_query_plan("表2中南区覆盖率是多少，本次步行调查样本人数是多少？")
    bundle = select_evidence(plan, [tbl_cit, prose_cit])

    # Citing table [1] for table value AND companion prose [2] for prose value must verify!
    ans_ok = "表2中南区覆盖率为70%[1]。本次步行调查有效样本人数为120人[2]。"
    res_ok = verify_answer_against_evidence(ans_ok, bundle.citations, bundle=bundle)
    assert res_ok.verified is True
    assert res_ok.issues == []

    # Falsely attributing prose chunk [2] as 表2 must still be rejected!
    ans_fake_tbl = "表2中有效样本人数为120人[2]。"
    res_fake = verify_answer_against_evidence(ans_fake_tbl, bundle.citations, bundle=bundle)
    assert res_fake.verified is False


def test_verify_parent_context_allowed_for_prose_only_never_for_tables():
    prose_cit = _cit(
        "排水规划",
        "本章节规定了雨水调蓄设施的布局原则。",
        chunk_kind="text",
        parent_context="本章节规定了雨水调蓄设施的布局原则。调蓄池服务半径不应超过150米。",
    )
    assert verify_answer_against_evidence("调蓄池服务半径不应超过150米[1]。", [prose_cit]).verified is True

    # Table citations MUST NOT pull numbers from parent_context (prevents cross-table leakage)
    tbl_cit = _cit(
        "排水规划",
        "表1 参数\n\n| 区域 | 半径 |\n| --- | --- |\n| 北区 | 50米 |",
        chunk_kind="table",
        figure_label="表1",
        parent_context="表2 另一区域半径为999米。",
    )
    assert verify_answer_against_evidence("北区半径为999米[1]。", [tbl_cit]).verified is False


def test_verify_unit_equivalences_dimension_list_propagation_neg_prefix_and_recap():
    c = _cit(
        "技术规范",
        "用地面积为2.5 hm²，最大设计时速为40 km/h，场界噪声限值为65 dB(A)。"
        "停机坪尺寸为20m×20m，分级响应时间为30分钟、60分钟、90分钟。"
        "非城市密集区安全距离不应小于500米。视频存储周期不应低于30天。",
    )
    good = (
        "用地面积为2.5公顷，最大设计时速为40千米/小时，场界噪声限值为65 dB[1]。"
        "停机坪尺寸为20×20m，分级响应时间为30、60、90分钟[1]。"
        "视频存储周期不应低于30天[1]。因此，监控视频存储周期不应低于30天。"
    )
    res_good = verify_answer_against_evidence(good, [c])
    assert res_good.verified is True, f"Unexpected issues: {res_good.issues}"

    # Dropping leading '非' ('非城市密集区' -> '城市密集区') MUST be caught!
    bad_prefix = "城市密集区安全距离不应小于500米[1]。"
    res_bad = verify_answer_against_evidence(bad_prefix, [c])
    assert res_bad.verified is False


@pytest.mark.asyncio
async def test_comparative_anaphoric_followup_preserves_prior_doc_and_topic():
    hist = [
        {
            "role": "user",
            "content": "《青岚市低空垂直起降设施建设指引（模拟戊，2025）》表4.1中起降基地的垂直起降位数量是多少？",
        },
        {"role": "assistant", "content": "表4.1规定起降基地为 ≥4 [1]。"},
    ]
    rew = await rewrite_followup_query(
        "它和《云川无人机垂直起降场技术规范（模拟己，2026）》有什么区别？", hist
    )
    plan = build_query_plan(rew)
    assert plan.intent == "compare"
    assert len(plan.target_docs) == 2
    assert any("青岚市" in d for d in plan.target_docs)
    assert any("云川" in d for d in plan.target_docs)
    assert "起降基地" in rew and "垂直起降位数量" in rew
    # Must NOT leak Doc E's table number into cross-doc comparison filter
    assert ("表", "4.1") not in plan.exact_refs

    # Fresh standalone question targeting a new doc without anaphora stays untouched
    fresh = "《云川无人机垂直起降场技术规范（模拟己，2026）》表B.1中5G-A通感一体化基站在A级的配置是什么？"
    assert await rewrite_followup_query(fresh, hist) == fresh


def test_evidence_generalized_slot_absence_detection():
    cit = _cit("规划调研", "工作日公园覆盖率为75%，本研究暂未统计夜间覆盖率。")

    # Solely asking about explicitly absent slot -> insufficient
    b_only = select_evidence(build_query_plan("夜间公园覆盖率是多少？"), [cit])
    assert b_only.coverage_status == "insufficient"
    assert any("夜间" in m for m in b_only.missing_slots)

    # Asking both present + absent slots -> partial, only absent slot flagged
    b_mix = select_evidence(build_query_plan("工作日和夜间的公园覆盖率分别是多少？"), [cit])
    assert b_mix.coverage_status == "partial"
    assert any("夜间" in m for m in b_mix.missing_slots)
    assert not any("工作日" in m for m in b_mix.missing_slots)


def test_split_markdown_table_chunks_preserves_caption_on_every_piece():
    rows = "\n".join(f"| 第{i}行指标名称较长测试内容 | {i * 10} ㎡ | ≥{i} 个 |" for i in range(1, 25))
    table = f"表4.1-1 无人机垂直起降场分级规模建议值\n| 指标项 | 面积 | 数量 |\n| --- | --- | --- |\n{rows}"
    pieces = _split_markdown_table_chunks(table, max_chars=260)
    assert len(pieces) >= 2
    for piece in pieces:
        assert piece.startswith("表4.1-1 无人机垂直起降场分级规模建议值\n| 指标项 | 面积 | 数量 |\n| --- | --- | --- |")


@pytest.mark.asyncio
async def test_rerank_logit_calibration_and_bilingual_subquery_boost(monkeypatch):
    # 1. External reranker returning raw logits outside [0, 1] is calibrated via sigmoid
    class _FakeResp:
        def raise_for_status(self):
            return None

        def json(self):
            return {"results": [{"index": 0, "relevance_score": -4.0}, {"index": 1, "relevance_score": 3.5}]}

    class _FakeClient:
        async def post(self, *args, **kwargs):
            return _FakeResp()

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _fake_shared():
        yield _FakeClient()

    monkeypatch.setattr(fusion, "_shared_http_client", _fake_shared)
    monkeypatch.setattr(
        fusion,
        "settings",
        SimpleNamespace(
            rerank_configured=True,
            rerank_base_url="http://mock",
            rerank_model="bge-reranker",
            rerank_api_key="test",
            rerank_timeout_seconds=10,
        ),
    )
    scores = await fusion._call_external_rerank("query", ["doc0", "doc1"])
    assert scores is not None and len(scores) == 2
    assert 0.0 < scores[0] < 0.1 and 0.9 < scores[1] < 1.0

    # 2. Bilingual sub_queries boost Chinese chunk for English query without external reranker
    cid_zh = uuid.uuid4()
    cid_other = uuid.uuid4()
    doc_zh = SimpleNamespace(id=uuid.uuid4(), title="海棠片区步行调查")
    doc_other = SimpleNamespace(id=uuid.uuid4(), title="无关报告")
    by_chunk = {
        cid_zh: (SimpleNamespace(id=cid_zh, content="海棠片区步行调查有效样本人数为120人。", section_title="调查", figure_label=None, chunk_kind="text"), doc_zh),
        cid_other: (SimpleNamespace(id=cid_other, content="城市绿地景观分析概述。", section_title="概述", figure_label=None, chunk_kind="text"), doc_other),
    }
    ranked = fusion._academic_rerank_candidates(
        "How many people participated in the Haitang walking survey?",
        [cid_other, cid_zh],
        {cid_other: 1.0, cid_zh: 1.0},
        by_chunk,
        sub_queries=["How many people participated in the Haitang walking survey?", "海棠 步行 调查 样本"],
        top_k=2,
    )
    assert ranked[0][0] == cid_zh


@pytest.mark.asyncio
async def test_llm_think_stripping_and_embedding_transient_retry(monkeypatch):
    visible, reasoning = _strip_inline_think_blocks("<think>草稿数值 999米</think>\n安全距离不应小于500米[1]。")
    assert visible == "安全距离不应小于500米[1]。"
    assert "999米" in reasoning

    calls = 0

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload
            self.text = str(payload)

        def json(self):
            return self._payload

    class _FakeHttp:
        async def post(self, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                return _FakeResp(429, {"error": "rate limit"})
            return _FakeResp(200, {"data": [{"index": 0, "embedding": [0.1, 0.2]}]})

    from app import llm as llm_mod

    monkeypatch.setattr(llm_mod, "_get_shared_http_client", lambda: _FakeHttp())
    emb = EmbeddingClient(base_url="http://mock", api_key="k", model="m")
    vecs = await emb.embed_texts(["hello"])
    assert calls == 2
    assert vecs == [[0.1, 0.2]]


def test_public_benchmark_regressions_diacritics_alnum_multihop_and_tatqa_years():
    from app.rag.fusion import interleave_subquery_top_hits
    from app.rag.lexical import extract_deterministic_subqueries, tokenize_bilingual

    # 1. Latin diacritic folding + letter+digit splitting + CJK stop-edge pruning
    toks_diac = tokenize_bilingual("Świątek defeated opponent at EMNLP2022 and GB50016")
    assert "swiatek" in toks_diac
    assert "emnlp" in toks_diac and "2022" in toks_diac
    assert "gb" in toks_diac and "50016" in toks_diac

    toks_zh_q = tokenize_bilingual("EMNLP2022的举办地", for_query=True)
    assert "的举办" not in toks_zh_q and "的举" not in toks_zh_q
    assert "举办地" in toks_zh_q

    # 2. Multi-hop paired-entity & multi-question subquery decomposition
    subs_pair = extract_deterministic_subqueries("2021年宝马和奔驰的全球销量分别是多少？")
    assert any("宝马" in q and "全球销量" in q for q in subs_pair)
    assert any("奔驰" in q and "全球销量" in q for q in subs_pair)

    subs_mq = extract_deterministic_subqueries("《李茂扮太子》是什么类型的电影？它的导演是谁？")
    assert any("《李茂扮太子》" in q and "导演" in q for q in subs_mq)

    # 3. Balanced multi-subquery interleaving guarantees Hop-2 #1 lands in Top-3
    reranked = [("b1", 1.0), ("b2", 0.9), ("b3", 0.8), ("b4", 0.7), ("a1", 0.6)]
    sub_rankings = [[("b1", 1.0), ("b2", 0.9)], [("a1", 1.0)], [("b1", 1.0)]]
    merged = interleave_subquery_top_hits(reranked, sub_rankings, per_subquery_slots=1, top_k=4)
    assert "a1" in [cid for cid, _ in merged[:3]]

    # 4. TAT-QA real table: year-header alias + cross-column superlative pinning + year verification
    tbl = _cit(
        "Annual Report",
        "Table 1\n\n| Metric | 30 June 2019 | 30 June 2018 |\n| --- | --- | --- |\n| EBITDA | 79,046 | 63,954 |",
        chunk_kind="table",
        figure_label="Table 1",
    )
    b_cmp = select_evidence(build_query_plan("Which FY has a higher EBITDA?"), [tbl])
    assert {e.quote for e in b_cmp.evidence} == {"79,046", "63,954"}

    b_yr = select_evidence(build_query_plan("What was EBITDA in 2019?"), [tbl])
    assert len(b_yr.evidence) == 1 and b_yr.evidence[0].quote == "79,046"
    v_ok = verify_answer_against_evidence("In Table 1, EBITDA for 2019 is 79,046 [1].", b_yr.citations, bundle=b_yr)
    assert v_ok.verified is True and v_ok.issues == []

    # 5. Soft newline line-wrap inside English sentence preserves trailing citation binding
    prose_wrap = _cit(
        "Filing",
        "In December 2019, we granted 375,000 PSUs with targets achieved between December 2019 and December 2023.",
    )
    ans_wrap = "In December 2019, we granted 375,000 PSUs with targets achieved\nbetween December 2019 and December 2023 [1]."
    v_wrap = verify_answer_against_evidence(ans_wrap, [prose_wrap])
    assert v_wrap.verified is True and v_wrap.issues == []


def test_comprehensive_public_benchmark_fixes_chunking_chart_kg_and_zh_dates():
    from app.rag.chunking import _extract_centered_parent_window
    from app.services.knowledge_graph import score_kg_entities_lexically

    # 1. Parent window extraction never slices a wide Markdown table row mid-line
    wide_row = "| " + " | ".join(f"Col{i}: very long financial column value {i * 100}" for i in range(12)) + " |"
    parent_doc = "# Financial Table\n\n" + "\n".join([wide_row] * 12)
    win = _extract_centered_parent_window(parent_doc, "nonexistent anchor", max_chars=900)
    for ln in win.splitlines():
        if "|" in ln:
            assert ln.strip().startswith("|") and ln.strip().endswith("|")

    # 2. Chinese chart table: unit-stripped column stem + column-matched row superlative grounding
    zh_chart = _cit(
        "图1 低空经济统计",
        "[图1]\n| 年份 | 垂直起降场规划数(个) | 市场规模(亿元) |\n| --- | --- | --- |\n| 2023年 | 128 | 5059 |\n| 2024年 | 246 | 6702 |",
        chunk_kind="table",
        figure_label="图1",
    )
    b_sup = select_evidence(build_query_plan("哪一年垂直起降场规划数最多？"), [zh_chart])
    assert {e.quote for e in b_sup.evidence} == {"128", "246"}

    # 3. 2-column ChartQA table: row match unambiguously selects the single value column
    en_chart = _cit(
        "Survey Chart",
        "[Chart 1]\n| Entity | Value |\n| --- | --- |\n| Agree | 72 |\n| Refused | 2 |",
        chunk_kind="table",
        figure_label="Chart 1",
    )
    b_2col = select_evidence(build_query_plan("What is the percentage of adults who refused?"), [en_chart])
    assert len(b_2col.evidence) == 1 and b_2col.evidence[0].quote == "2"

    # 4. Verifier accepts Chinese calendar dates (2008年11月12日) and historical years (1621年)
    date_cit = _cit("史料", "苏镜宇于2008年11月12日中超联赛首次登场；额亦都卒于天命六年(1621年)。")
    v_date = verify_answer_against_evidence("根据原文，答案是2008年11月12日中超联赛首次登场[1]。", [date_cit])
    assert v_date.verified is True and v_date.issues == []
    v_hist = verify_answer_against_evidence("根据原文，答案是天命六年(1621年)[1]。", [date_cit])
    assert v_hist.verified is True and v_hist.issues == []

    # 5. Knowledge Graph bilingual lexical retrieval handles unspaced Chinese context queries
    kg_ents = [
        SimpleNamespace(id="e1", name="杉杉股份", description="锂电材料与资本市场控股企业，涉及高位减持与新能源布局", mention_count=12),
        SimpleNamespace(id="e2", name="宁德时代", description="动力电池制造龙头企业", mention_count=15),
    ]
    hits = score_kg_entities_lexically("请问涉及锂电材料与资本市场高位减持的是哪家企业？", kg_ents, top_k=2)
    assert hits and hits[0][0].name == "杉杉股份"


def test_user_proxy_audit_round1_regressions_verifier_table_kg_and_multifacet():
    from app.rag.table_answer import table_lookup_answer
    from app.services.bibliometrics import find_bilingual_bridge_pairs
    from app.services.knowledge_graph import normalize_kg_relation_type, sanitize_kg_entity

    # 1. Verifier ignores Markdown heading indices, LaTeX \tag{}, and math interval [0,1]
    #    while still flagging genuine out-of-range [0] citations outside math!
    cit = _cit("UAM Paper", "The decision variable p_ij lies in [0, 1] and FATO width is 1.5D.")
    ans_ok = (
        "#### 1. 最终进近和起飞区（FATO）\n"
        "#### 5.1 总则\n"
        "决策变量满足 $p_{ij} \\in [0,1]$，且约束见 Eq. (3) 与 $$x_i \\le 1 \\tag{3}$$，FATO 宽度为 1.5D [1]。"
    )
    v_ok = verify_answer_against_evidence(ans_ok, [cit])
    assert v_ok.verified is True and v_ok.issues == []

    v_bad = verify_answer_against_evidence("参考来源[0]声称 FATO 宽度为 1.5D [1]。", [cit])
    assert "out_of_range_citation:[0]" in v_bad.issues

    # 2. Direct table lookup works on clean Chinese planning tables & FinQA singular/plural columns with 0 verifier issues
    zh_tbl = _cit(
        "城市低空垂直起降场规划设计导则（2025）",
        "### 表 4.2.1 分级技术指标\n"
        "| 起降场等级 | FATO最小尺寸(m) | 充电桩功率(kW) | 噪声限值(dB) |\n"
        "| --- | --- | --- | --- |\n"
        "| 一级枢纽场 | 30×30 | 480 | <=65 |\n"
        "| 二级区域场 | 24×24 | 360 | <=60 |\n"
        "| 三级末端点 | 18×18 | 120 | <=55 |",
        chunk_kind="table",
        figure_label="表4.2.1",
    )
    q_lookup = "二级区域场的FATO最小尺寸和充电桩功率分别是多少？"
    b_lookup = select_evidence(build_query_plan(q_lookup), [zh_tbl])
    ans_lookup = table_lookup_answer(q_lookup, b_lookup)
    assert ans_lookup is not None and "24×24" in ans_lookup and "360" in ans_lookup
    assert verify_answer_against_evidence(ans_lookup, b_lookup.citations, bundle=b_lookup).issues == []

    q_min = "哪一类起降场的噪声限值最严格（最低）？具体是多少？"
    b_min = select_evidence(build_query_plan(q_min), [zh_tbl])
    ans_min = table_lookup_answer(q_min, b_min)
    assert ans_min is not None and "三级末端点" in ans_min and "<=55" in ans_min
    assert verify_answer_against_evidence(ans_min, b_min.citations, bundle=b_min).issues == []

    fin_tbl = _cit(
        "V/2008/page_17.pdf",
        "| company | payments volume ( billions ) | total transactions ( billions ) |\n"
        "| --- | --- | --- |\n"
        "| american express | 637 | 5.0 |",
        chunk_kind="table",
    )
    q_fin = "what is the average payment volume per transaction for american express?"
    b_fin = select_evidence(build_query_plan(q_fin), [fin_tbl])
    ans_fin = table_lookup_answer(q_fin, b_fin)
    assert ans_fin is not None and "127.40" in ans_fin
    assert verify_answer_against_evidence(ans_fin, b_fin.citations, bundle=b_fin).issues == []

    # 3. Multi-facet compound Chinese query splits into per-facet subqueries
    plan_mf = build_query_plan("eVTOL垂直起降场的消防救援设施、电池充电安全与噪声控制有哪些强制性或推荐性要求？")
    assert plan_mf.intent == "multi_part"
    assert any("噪声控制" in sq for sq in plan_mf.subqueries)
    assert any("电池充电安全" in sq for sq in plan_mf.subqueries)

    # 4. Strict cross-lingual bridge check forbids Chinese-to-Chinese pseudo-bridges
    bridges = find_bilingual_bridge_pairs(
        ["n1", "n2", "n3"],
        {"n1": "eVTOL 起降场", "n2": "eVTOL起降场", "n3": "Vertiport"},
    )
    bridge_pairs = {(u, v) for u, v, _ in bridges}
    assert ("n1", "n2") not in bridge_pairs
    assert any("n3" in pair for pair in bridge_pairs)

    # 5. KG sanitizer corrects hallucinated FATO/TLOF definitions & blatant ontology misclassifications
    cname, ctype, cdesc = sanitize_kg_entity("FATO", "空间数据源", "Flight Area Take-Off")
    assert cname == "最终进近和起飞区（FATO）" and ctype == "基础设施/设施装备" and "Final Approach and Take-Off" in cdesc
    _, t_act, _ = sanitize_kg_entity("城市通勤", "灾害/风险因子", "城市交通")
    assert t_act == "应用场景/运行活动"
    _, t_infra, _ = sanitize_kg_entity("安全网", "研究方法/空间模型", "防护设施")
    assert t_infra == "基础设施/设施装备"
    assert normalize_kg_relation_type("包括") == "包含"




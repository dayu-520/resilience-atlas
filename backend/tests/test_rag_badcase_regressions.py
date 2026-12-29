"""Targeted P0/P1 regression tests for Verifier probes, table lookup, evidence grounding, follow-ups, and fusion."""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from app.rag.evaluation import load_verifier_probe_cases, run_verifier_probe
from app.rag.evidence import select_evidence
from app.rag.fusion import _academic_rerank_candidates
from app.rag.graph import (
    _build_qa_prompt_messages,
    grade_node,
    rewrite_followup_query,
)
from app.rag.lexical_index import TableIndex, axis_text
from app.rag.query_plan import build_query_plan
from app.rag.table_answer import table_lookup_answer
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
        score=score,
    )


def test_all_28_verifier_adversarial_probes_perfect_precision_and_recall():
    probes = load_verifier_probe_cases()
    assert len(probes) == 28
    report = run_verifier_probe(probes)
    assert report["failed_probes"] == [], f"Failed probes: {report['failed_probes']}"
    assert report["tp"] == 14
    assert report["tn"] == 14
    assert report["fp"] == 0
    assert report["fn"] == 0
    assert report["precision"] == 1.0
    assert report["recall"] == 1.0
    assert report["f1"] == 1.0
    assert report["clean_pass_rate"] == 1.0
    assert report["defect_catch_rate"] == 1.0
    assert report["status_accuracy"] == 1.0


def test_table_answer_allows_jianyi_zhi_but_blocks_genuine_reasoning():
    snippet = (
        "表4.1-1 无人机垂直起降场分级规模建议值\n\n"
        "| 设施分区与指标 | 起降点 / Ⅰ型（适用于D≤10m） | 起降点 / Ⅱ型（适用于D>10m） | 起降场站 | 起降基地 |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| 4.表面垂直起降场地面积 | 160-400 ㎡ | 400-1600 ㎡ | 4000 ㎡-10000 ㎡ | ≥10000 ㎡ |\n"
        "| 5.高架垂直起降场地面积 | 40-100 ㎡ | 100-400 ㎡ | 1000-4000 ㎡ | — |"
    )
    cit = _cit("云川无人机垂直起降场技术规范（模拟己，2026）", snippet, chunk_kind="table", figure_label="表4.1-1")

    # Compound noun "建议值" MUST NOT block direct table lookup (CX-L2-03)
    q_nominal = "《云川无人机垂直起降场技术规范（模拟己，2026）》表4.1-1中，起降点 / Ⅰ型（适用于D≤10m）的表面垂直起降场地面积建议值是多少？"
    bundle = select_evidence(build_query_plan(q_nominal), [cit])
    ans = table_lookup_answer(q_nominal, bundle)
    assert ans is not None and "160-400 ㎡" in ans
    assert verify_answer_against_evidence(ans, bundle.citations, bundle=bundle).verified

    # Genuine reasoning questions MUST still defer to LLM
    for q_reason in (
        "请根据《云川无人机垂直起降场技术规范（模拟己，2026）》表4.1-1给出选址建议。",
        "《云川无人机垂直起降场技术规范（模拟己，2026）》表4.1-1中的面积建议值是否合理？",
        "表4.1-1的面积建议值能否直接比较，如何优化？",
    ):
        assert table_lookup_answer(q_reason, select_evidence(build_query_plan(q_reason), [cit])) is None


def test_evidence_row_enumeration_bilingual_compare_and_partial_multidoc():
    tbl_f = (
        "表4.1-1 无人机垂直起降场分级规模建议值\n\n"
        "| 设施分区与指标 | 起降点 / Ⅰ型（适用于D≤10m） | 起降点 / Ⅱ型（适用于D>10m） | 起降场站 | 起降基地 |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| 3.起降场地区 / 垂直起降场地数量 | 1 个 | 1~2 个 | 2~4 个 | ≥4 个 |\n"
        "| 5.高架垂直起降场地面积 | 40-100 ㎡ | 100-400 ㎡ | 1000-4000 ㎡ | — |"
    )
    tbl_e = (
        "表4.1 青岚市垂直起降设施基本规模指标\n\n"
        "| 指标项 | 起降点 | 起降场 | 起降基地 |\n"
        "| --- | --- | --- | --- |\n"
        "| 1.垂直起降场地(起降位数目) | 1 | 1~3 | ≥4 |"
    )
    cit_f = _cit("云川无人机垂直起降场技术规范（模拟己，2026）", tbl_f, chunk_kind="table", figure_label="表4.1-1")
    cit_e = _cit("青岚市低空垂直起降设施建设指引（模拟戊，2025）", tbl_e, chunk_kind="table", figure_label="表4.1")
    prose_e = _cit("青岚市低空垂直起降设施建设指引（模拟戊，2025）", "本指引适用于起降基地规划布局。", score=2.0)

    # 1. Row-enumeration (LA48 / CX-L3-02)
    q_enum = "《云川无人机垂直起降场技术规范（模拟己，2026）》表4.1-1中高架垂直起降场地的面积建议值分别是多少？"
    b_enum = select_evidence(build_query_plan(q_enum), [cit_f])
    assert b_enum.coverage_status == "sufficient"
    assert {e.quote for e in b_enum.evidence} == {"40-100 ㎡", "100-400 ㎡", "1000-4000 ㎡", "—"}

    # Missing row must NOT trigger enumeration (LIVE-TBL-07)
    q_missing = "《青岚市低空垂直起降设施建设指引（模拟戊，2025）》表4.1中起降基地的年度运维费用分别是多少？"
    b_missing = select_evidence(build_query_plan(q_missing), [cit_e])
    assert b_missing.coverage_status == "partial"
    assert not any(e.row for e in b_missing.evidence)

    # 2. Bilingual table cell selection (CX-L3-08)
    q_en = "What is the minimum vertical takeoff and landing pad count for a vertiport base in Table 4.1?"
    b_en = select_evidence(build_query_plan(q_en), [cit_e])
    assert b_en.coverage_status == "sufficient"
    assert len(b_en.evidence) == 1
    assert b_en.evidence[0].column == "起降基地" and b_en.evidence[0].quote == "≥4"
    ans_en = table_lookup_answer(q_en, b_en)
    assert ans_en is not None and "≥4" in ans_en

    # 3. Compare table priority (LA51)
    q_cmp = "对比《青岚市低空垂直起降设施建设指引（模拟戊，2025）》和《云川无人机垂直起降场技术规范（模拟己，2026）》中起降基地垂直起降位数量的规定"
    b_cmp = select_evidence(build_query_plan(q_cmp), [prose_e, cit_e, cit_f])
    assert b_cmp.citations[0].chunk_kind == "table" and b_cmp.citations[1].chunk_kind == "table"

    # 4. Partial multi-doc coverage when one target doc is missing and required_slots is empty
    b_partial = select_evidence(build_query_plan(q_cmp), [cit_e])
    assert b_partial.coverage_status == "partial"
    assert any("目标文献缺失" in s for s in b_partial.missing_slots)


@pytest.mark.asyncio
async def test_graph_sibling_followup_mixed_grade_and_missing_slots_prompt():
    # 1. Sibling entity follow-up substitution (LIVE-TBL-04 / CX-L3-01)
    hist1 = [{"role": "user", "content": "《青岚市低空垂直起降设施建设指引（模拟戊，2025）》表4.1中起降基地的垂直起降位数量是多少？"}]
    rew1 = await rewrite_followup_query("那起降场呢？", hist1)
    assert "起降场" in rew1 and "起降基地" not in rew1 and "表4.1" in rew1

    # Row-swap follow-up preserves doc/table/column context
    hist2 = [{"role": "user", "content": "《云川无人机垂直起降场技术规范（模拟己，2026）》表4.1-1中起降场站的表面垂直起降场地面积是多少？"}]
    rew2 = await rewrite_followup_query("那高架垂直起降场地呢？", hist2)
    assert "高架垂直起降场地" in rew2 and "表面垂直起降场地" not in rew2 and "起降场站" in rew2 and "表4.1-1" in rew2

    # 2. grade_node mixed figure+prose retention (CX-L1-04) without leaking other tables
    doc_a = uuid.uuid4()
    fig3 = _cit("海棠片区步行调查（模拟甲，2024）", "图3：每个点代表一名受访者。", doc_id=doc_a, chunk_kind="figure", figure_label="图3")
    prose_sample = _cit("海棠片区步行调查（模拟甲，2024）", "本次步行调查有效样本人数为 120 人。", doc_id=doc_a)
    other_table = _cit("海棠片区步行调查（模拟甲，2024）", "表20 概况\n| 区域 | 样本 |\n| --- | --- |\n| 北区 | 75 |", doc_id=doc_a, chunk_kind="table", figure_label="表20")

    q_fig = "图3中每个点代表什么，这项步行调查的样本是多少人？"
    graded_fig = grade_node({
        "question": q_fig,
        "rewritten_query": q_fig,
        "queries": [q_fig],
        "candidates": [fig3, prose_sample, other_table],
        "query_plan": build_query_plan(q_fig),
        "top_k": 8,
    })
    kept_ids = {c.chunk_id for c in graded_fig["citations"]}
    assert fig3.chunk_id in kept_ids
    assert prose_sample.chunk_id in kept_ids
    assert other_table.chunk_id not in kept_ids

    # 3. grade_node absence-note retention (CX-L4-01)
    doc_e = uuid.uuid4()
    tbl41 = _cit(
        "青岚市低空垂直起降设施建设指引（模拟戊，2025）",
        "表4.1 基本规模指标\n| 指标项 | 起降基地 |\n| --- | --- |\n| 1.垂直起降场地(起降位数目) | ≥4 |",
        doc_id=doc_e, chunk_kind="table", figure_label="表4.1",
    )
    absence_note = _cit(
        "青岚市低空垂直起降设施建设指引（模拟戊，2025）",
        "本指引暂未规定年度运维费用标准，由各运营主体另行核算。",
        doc_id=doc_e,
    )
    q_fee = "《青岚市低空垂直起降设施建设指引（模拟戊，2025）》表4.1中起降基地的年度运维费用是多少？"
    graded_fee = grade_node({
        "question": q_fee,
        "rewritten_query": q_fee,
        "queries": [q_fee],
        "candidates": [tbl41, absence_note],
        "query_plan": build_query_plan(q_fee),
        "top_k": 8,
    })
    assert absence_note.chunk_id in {c.chunk_id for c in graded_fee["citations"]}

    # 4. QA prompt hardening: [缺失项提示] and recap citation rule
    msgs = await _build_qa_prompt_messages(
        None,
        uuid.uuid4(),
        q_fee,
        graded_fee["citations"],
        {},
        bundle=graded_fee["evidence_bundle"],
    )
    assert "不得裸写数字" in msgs[0]["content"]
    assert "[缺失项提示]" in msgs[1]["content"]


def test_fusion_single_doc_cap_relaxation_and_table_index_approx_match():
    # 1. Single-doc explicit query disables max_per_doc diversity damping (LA05)
    doc_target = SimpleNamespace(id=uuid.uuid4(), title="青岚市低空垂直起降设施建设指引（模拟戊，2025）")
    doc_other = SimpleNamespace(id=uuid.uuid4(), title="其他无关规范")
    by_chunk: dict[uuid.UUID, tuple[object, object]] = {}
    base_scores: dict[uuid.UUID, float] = {}
    cand_ids: list[uuid.UUID] = []
    for i in range(6):
        cid = uuid.uuid4()
        ch = SimpleNamespace(id=cid, content=f"安全距离规定条款 {i}", section_title="4.1", figure_label=None, chunk_kind="clause")
        by_chunk[cid] = (ch, doc_target)
        base_scores[cid] = 10.0 - i * 0.5
        cand_ids.append(cid)
    other_cid = uuid.uuid4()
    by_chunk[other_cid] = (
        SimpleNamespace(id=other_cid, content="其他内容", section_title="1", figure_label=None, chunk_kind="text"),
        doc_other,
    )
    base_scores[other_cid] = 1.0
    cand_ids.append(other_cid)

    ranked = _academic_rerank_candidates(
        "《青岚市低空垂直起降设施建设指引（模拟戊，2025）》的安全距离规定条款有哪些？",
        cand_ids,
        base_scores,
        by_chunk,
        top_k=6,
    )
    assert all(by_chunk[cid][1].id == doc_target.id for cid, _ in ranked)

    # 2. TableIndex shared-prefix + measure match (LA51: 垂直起降位数量 <-> 垂直起降场地数量)
    idx = TableIndex()
    idx.add(
        0,
        "表4.1-1 分级规模建议值\n"
        "| 设施分区与指标 | 起降点 | 起降基地 |\n"
        "| --- | --- | --- |\n"
        "| 3.起降场地区 / 垂直起降场地数量 | 1 个 | ≥4 个 |",
    )
    hits = idx.matches(axis_text("起降基地垂直起降位数量"), set())
    assert 0 in hits and hits[0] > 80

    # Contradictory qualifier MUST NOT match
    idx2 = TableIndex()
    idx2.add(0, "表1 规模\n| 指标 | 标准值 |\n| --- | --- |\n| 小型无人机起降数量 | 2 |")
    assert idx2.matches(axis_text("大型无人机起降数量标准值"), set()) == {}

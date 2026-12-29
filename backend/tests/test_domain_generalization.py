"""Domain-agnostic generalization tests on fresh unseen domains (biomedical, materials science, robotics, clinical tables).

These tests deliberately use domains with ZERO entries in any static dictionary to prove that
chunking, multi-hop decomposition, table parsing/lookup/verification, KG folding/grounding/bridging,
bibliometric term extraction, and LDA topic modeling generalize automatically to ANY newly uploaded corpus.
"""
from __future__ import annotations

import itertools
import math
import uuid
from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np

from app.rag.chunking import chunk_document_segments
from app.rag.evidence import markdown_table_cells, select_evidence
from app.rag.lexical import extract_deterministic_subqueries
from app.rag.parsing import ParsedSegment
from app.rag.query_plan import build_query_plan
from app.rag.table_answer import table_lookup_answer
from app.rag.verify_answer import verify_answer_against_evidence
from app.schemas import LiteratureCitation
from app.services.bibliometrics import (
    _extract_candidate_terms_from_corpus,
    compute_network_analytics,
    find_bilingual_bridge_pairs,
    matches_english_initialism,
)
from app.services.knowledge_graph import _fold_canonical_entities, verify_acronym_expansion_grounded
from app.services.topic_chord import _run_collapsed_gibbs_lda


def _table_cit(title: str, md: str) -> LiteratureCitation:
    return LiteratureCitation(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_title=title,
        page_number=1,
        section_title="Table",
        snippet=md,
        score=1.0,
        chunk_kind="table",
    )


def test_decimal_safe_chunking_and_parallel_chinese_conjunction_splitting() -> None:
    text = (
        "2024年1月，某新材料实验室（代码 688001.SH）公布测试报告：样品A抗拉强度达到186.35MPa，同比增长208.64%。"
        "对比组抗拉强度为92.40MPa，密度为1.78g/cm3。\n"
        "另外，扫描电镜显示孔隙率降至0.45%以下，各项指标均符合预期。"
    )
    chunks = chunk_document_segments([ParsedSegment(text=text, page_number=1, section_title="结果")], max_chars=90, overlap_chars=15)
    joined = " ".join(ch.content for ch in chunks)
    assert "186.35MPa" in joined
    assert "208.64%" in joined
    assert "688001.SH" in joined
    assert "186.\n35" not in joined

    subs = extract_deterministic_subqueries("该临床试验的第一组和最后一组受试者中位生存期分别是多少？")
    assert any("第一组" in q and "受试者" in q for q in subs)
    assert any("最后一组" in q and "受试者" in q for q in subs)
    assert not any("最后一 组" in q for q in subs)


def test_unseen_multi_row_merged_header_table_and_fail_safe_bypass() -> None:
    # Unseen biomedical multi-row clinical table with spaced year + merged parent headers
    md = (
        "|  | Treatment Arm |  | Control Arm |  |\n"
        "| --- | --- | --- | --- | --- |\n"
        "|  | 2024 | 2 0 2 3 | 2024 | 2 0 2 3 |\n"
        "|  | (in mg/dL) |  | (in mg/dL) |  |\n"
        "| Lipid Panel: |  |  |  |  |\n"
        "| LDL Cholesterol | 84.0 | 112.0 | 118.0 | 120.0 |\n"
        "| HDL Cholesterol | 62.0 | 55.0 | 52.0 | 51.0 |"
    )
    cit = _table_cit("Phase3_Trial_2024", md)
    cells = markdown_table_cells(cit)
    cols = {c.column for c in cells}
    assert any("Treatment Arm" in c and "2024" in c for c in cols)
    assert any("Treatment Arm" in c and "2023" in c for c in cols)
    assert any("Control Arm" in c and "2024" in c for c in cols)
    assert all(c.row != "Lipid Panel:" for c in cells)

    q_diff = "What is the difference between the Treatment Arm and Control Arm LDL Cholesterol in 2024?"
    b_diff = select_evidence(build_query_plan(q_diff), [cit])
    ans_diff = table_lookup_answer(q_diff, b_diff)
    assert ans_diff is not None and "**34**" in ans_diff
    assert verify_answer_against_evidence(ans_diff, b_diff.citations, bundle=b_diff, question=q_diff).issues == []

    # Visual-only plural bars question MUST defer (return None), never guess from numeric columns
    q_visual = "What is the ratio of the lowest value of green bars and blue bars?"
    b_vis = select_evidence(build_query_plan(q_visual), [cit])
    assert table_lookup_answer(q_visual, b_vis) is None

    # Percentage change must compute (new - old) / abs(old) * 100%, NEVER raw subtraction
    md_pct = (
        "|  | 2024 | 2023 |\n"
        "| --- | --- | --- |\n"
        "| Catalyst Degradation | 40.0 | 100.0 |"
    )
    cit_pct = _table_cit("Catalyst_2024", md_pct)
    q_pct = "What was the percentage change in Catalyst Degradation between 2023 and 2024?"
    b_pct = select_evidence(build_query_plan(q_pct), [cit_pct])
    ans_pct = table_lookup_answer(q_pct, b_pct)
    assert ans_pct is not None and "-60%" in ans_pct
    assert verify_answer_against_evidence(ans_pct, b_pct.citations, bundle=b_pct, question=q_pct).issues == []

    # Verifier intent-output mismatch catches a raw table dump lacking '%' for a percentage change question
    raw_dump_only = (
        "| 文献 | PDF 页码 | 表号 | 原表行名 | 原表列名 | 单元格原文 | 引用 |\n"
        "| --- | --- | --- | --- | --- | --- | --- |\n"
        "| 《Catalyst_2024》 | 第 1 页 |  | Catalyst Degradation | 2024 | 40.0 | [1] |\n"
        "| 《Catalyst_2024》 | 第 1 页 |  | Catalyst Degradation | 2023 | 100.0 | [1] |"
    )
    vr_mismatch = verify_answer_against_evidence(raw_dump_only, b_pct.citations, bundle=b_pct, question=q_pct)
    assert "intent_mismatch:expected_percentage" in vr_mismatch.issues


def test_unseen_biomedical_materials_kg_folding_grounding_and_bridging() -> None:
    # Completely fresh unseen domains: MRI (radiology), MOF (materials), CRISPR (genomics) — ZERO static aliases!
    assert matches_english_initialism("MRI", "Magnetic Resonance Imaging")
    assert matches_english_initialism("MOF", "Metal-Organic Framework")
    assert matches_english_initialism("CRISPR", "Clustered Regularly Interspaced Short Palindromic Repeats")

    raw_specs = [
        ("MRI", "空间数据源", "Magnetic Resonance Imaging（核磁共振成像）", ["m1"]),
        ("核磁共振成像", "研究方法/空间模型", "用于临床脑部软组织成像的医学成像技术", ["m1", "m2"]),
        ("核磁共振成像（MRI）", "研究概念/理论", "无创医学影像诊断成像技术", ["m2"]),
        ("Magnetic Resonance Imaging", "研究概念/理论", "Non-invasive clinical imaging technique", ["m3"]),
        ("MOF", "灾害/风险因子", "Metal-Organic Framework（金属有机框架）", ["mat1"]),
        ("金属有机框架（MOF）", "研究概念/理论", "由金属离子与有机配体配位形成的多孔晶体材料", ["mat1", "mat2"]),
        ("Metal-Organic Framework", "研究概念/理论", "Porous crystalline coordination polymer", ["mat3"]),
        ("CRISPR", "空间数据源", "Clustered Regularly Interspaced Short Palindromic Repeats基因编辑技术", ["bio1"]),
        # Fabricated acronym expansion probe: source text mentions XRD without defining 'X-Ray Data'
        ("XRD", "研究概念/理论", "X-Ray Data（X射线数据矩阵）", ["mat4"]),
    ]
    source_text_by_doc = {
        "m1": "核磁共振成像（MRI）与 Magnetic Resonance Imaging 在神经影像学中广泛应用。",
        "m2": "核磁共振成像（MRI）具有高软组织分辨率。",
        "m3": "Magnetic Resonance Imaging improves clinical lesion detection.",
        "mat1": "金属有机框架（MOF）即 Metal-Organic Framework，可用于气体吸附。",
        "mat2": "金属有机框架（MOF）具备超高比表面积。",
        "mat3": "Metal-Organic Framework materials achieve high CO2 capture capacity.",
        "bio1": "CRISPR (Clustered Regularly Interspaced Short Palindromic Repeats) enables precise gene editing.",
        "mat4": "本研究使用 XRD 衍射图谱分析样品晶体结构。",
    }
    raw_entities = [
        SimpleNamespace(
            id=uuid.uuid4(),
            name=name,
            entity_type=etype,
            description=desc,
            mention_count=len(docs),
            source_doc_ids=list(docs),
            source_chunk_ids=[f"c_{d}" for d in docs],
            embedding=None,
        )
        for name, etype, desc, docs in raw_specs
    ]
    folded, _remap = _fold_canonical_entities(raw_entities, source_text_by_doc=source_text_by_doc)
    by_name = {e.name: e for e in folded}

    # MRI/核磁共振成像/核磁共振成像（MRI） merged into 1 Chinese node; MOF/金属有机框架（MOF） merged into 1 Chinese node
    assert "核磁共振成像（MRI）" in by_name
    assert "MRI" not in by_name and "核磁共振成像" not in by_name
    assert "金属有机框架（MOF）" in by_name
    assert "MOF" not in by_name
    # Non-hazard MOF must NOT remain '灾害/风险因子'
    assert by_name["金属有机框架（MOF）"].entity_type != "灾害/风险因子"
    assert by_name["核磁共振成像（MRI）"].entity_type == "研究方法/空间模型"
    assert by_name["CRISPR"].entity_type == "研究方法/空间模型"
    # Fabricated XRD expansion must be stripped
    assert "X-Ray Data" not in by_name["XRD"].description
    assert verify_acronym_expansion_grounded("MRI", "Magnetic Radiation Index", "MRI scan in clinic") == "原文未提供英文全称定义"

    # Offline zero-embedding bridges must connect ZH canonical nodes to EN full-name nodes
    bridges = find_bilingual_bridge_pairs(
        [str(e.id) for e in folded],
        {str(e.id): e.name for e in folded},
        None,
        0.76,
        {str(e.id): e.description for e in folded},
    )
    id_map = {str(e.id): e.name for e in folded}
    bridge_pairs = {tuple(sorted((id_map[u], id_map[v]))) for u, v, _ in bridges}
    assert ("Magnetic Resonance Imaging", "核磁共振成像（MRI）") in bridge_pairs
    assert ("Metal-Organic Framework", "金属有机框架（MOF）") in bridge_pairs


def test_unseen_cross_domain_bibliometrics_and_doc_normalized_lda() -> None:
    # 3 completely unseen domains with intentional 5x document-length imbalance:
    #   Domain A (long): 6 verbose materials papers (MOF, COF, gas adsorption)
    #   Domain B (medium): 6 robotics English papers (SLAM, LiDAR, visual odometry)
    #   Domain C (short): 4 concise biomedical docs (MRI, fMRI, tumor segmentation)
    long_mat_chunk = (
        "金属有机框架（MOF）与共价有机框架（COF）多孔材料具备超高比表面积和优异的二氧化碳吸附性能。"
        "金属有机框架（MOF）在气体分离与催化转化中表现出高稳定性，共价有机框架（COF）孔径可精确调控。"
        "昨日一位业内人士报道称，伴随着新型多孔材料的出现，金属有机框架（MOF）与气体吸附容量持续突破。"
    )
    robotics_chunk = (
        "Simultaneous Localization and Mapping (SLAM) combines visual odometry and point cloud registration. "
        "The former improves loop closure while the latter reduces pose drift using combining and textured cues."
    )
    short_med_chunk = "核磁共振成像（MRI）与功能磁共振成像（fMRI）用于脑肿瘤分割与神经影像诊断。"

    chunk_records = [
        *[("mat_" + str(i), f"d_mat_{i}", long_mat_chunk) for i in range(6)],
        *[("rob_" + str(i), f"d_rob_{i}", robotics_chunk) for i in range(6)],
        *[("med_" + str(i), f"d_med_{i}", short_med_chunk) for i in range(4)],
    ]

    selected, term_chunks_map = _extract_candidate_terms_from_corpus(chunk_records, [], top_n=30, min_freq=2)
    terms = [it["term"] for it in selected]

    # Corpus-mined acronyms automatically unified without any static dictionary!
    assert any("MOF" in t and "金属有机框架" in t for t in terms)
    assert any("MRI" in t and "核磁共振成像" in t for t in terms)
    # Universal noise / clause fragments / isolated participles / anaphora strictly blocked
    for banned in ("former", "latter", "combining", "textured", "昨日", "一位", "人士"):
        assert banned not in [t.lower() for t in terms]
    assert not any("伴随着" in t for t in terms)

    # Community-balanced Core & clean non-chopped community labels
    node_ids = [it["key"] for it in selected]
    node_labels = {it["key"]: it["term"] for it in selected}
    node_types = {it["key"]: it["source"] for it in selected}
    node_weights = {it["key"]: float(it.get("salience", it["frequency"])) for it in selected}
    chunk_to_terms: dict[str, list[str]] = defaultdict(list)
    for k, cids in term_chunks_map.items():
        for cid in cids:
            chunk_to_terms[cid].append(k)
    pair_co: Counter[tuple[str, str]] = Counter()
    for keys in chunk_to_terms.values():
        for u, v in itertools.combinations(sorted(set(keys)), 2):
            pair_co[(u, v)] += 1
    edges = [
        (u, v, cnt / math.sqrt(len(term_chunks_map[u]) * len(term_chunks_map[v])))
        for (u, v), cnt in pair_co.items()
    ]
    analytics = compute_network_analytics(node_ids, node_labels, node_types, node_weights, edges, target_max_communities=5)
    core_terms = [node_labels[nid] for nid, m in analytics.node_metrics.items() if m["tier"] == "core"]
    assert any("MOF" in t or "COF" in t or "吸附" in t for t in core_terms)
    assert any("MRI" in t or "肿瘤" in t or "磁共振" in t for t in core_terms)
    assert any("odometry" in t.lower() or "slam" in t.lower() or "point cloud" in t.lower() or "loop closure" in t.lower() for t in core_terms)

    # Document-length-normalized K=3 LDA recovers ALL 3 domains (short biomedical docs NOT drowned out!)
    vocab_keys = [it["key"] for it in selected]
    key_to_idx = {k: i for i, k in enumerate(vocab_keys)}
    doc_tokens: list[list[int]] = []
    doc_domains: list[str] = []
    for cid, _did, text in chunk_records:
        present = chunk_to_terms.get(cid)
        if not present:
            continue
        low = text.lower()
        toks = []
        for k in present:
            toks.extend([key_to_idx[k]] * min(4, max(1, low.count(k))))
        doc_tokens.append(toks)
        doc_domains.append(cid.split("_")[0])

    lda = _run_collapsed_gibbs_lda(doc_tokens, len(vocab_keys), num_topics=3, n_iter=95, seed=42)
    dom_topic_by_domain = {
        dom: Counter(int(np.argmax(lda.theta[i])) for i, d in enumerate(doc_domains) if d == dom).most_common(1)[0][0]
        for dom in ("mat", "rob", "med")
    }
    assert len(set(dom_topic_by_domain.values())) == 3, f"Expected 3 distinct LDA topics across 3 domains, got {dom_topic_by_domain}"


def test_wave3_universal_tables_multihop_kg_and_lcs_acronyms() -> None:
    from app.rag.fusion import expand_multihop_bridge_hits
    from app.services.knowledge_graph import sanitize_kg_entity

    # 1. Accounting parenthesized negative `(42.7)` vs `20.9` -> exact change `-63.6`
    md_neg = (
        "|  | 2019 | 2018 |\n"
        "| --- | --- | --- |\n"
        "| Operating profit/(loss) | (42.7) | 20.9 |"
    )
    cit_neg = _table_cit("Annual_2019", md_neg)
    q_neg = "What was the change in Operating profit/(loss) from 2018 to 2019?"
    b_neg = select_evidence(build_query_plan(q_neg), [cit_neg])
    ans_neg = table_lookup_answer(q_neg, b_neg)
    assert ans_neg is not None and "**-63.6**" in ans_neg
    assert verify_answer_against_evidence(ans_neg, b_neg.citations, bundle=b_neg, question=q_neg).issues == []

    # 2. Headerless 2-column table (`| fiscal 2016 | $ 377.0 |`) + growth rate
    md_hdrless = (
        "| fiscal 2016 | $ 377.0 |\n"
        "| --- | --- |\n"
        "| fiscal 2017 | $ 365.6 |"
    )
    cit_hl = _table_cit("Amort_2017", md_hdrless)
    q_gr = "what is the expected growth rate in amortization expense from 2016 to 2017?"
    b_hl = select_evidence(build_query_plan(q_gr), [cit_hl])
    ans_gr = table_lookup_answer(q_gr, b_hl)
    assert ans_gr is not None and "**-3%**" in ans_gr
    assert verify_answer_against_evidence(ans_gr, b_hl.citations, bundle=b_hl, question=q_gr).issues == []

    # 3. Duplicate sub-rows under different section dividers inherit section prefix cleanly
    md_sec = (
        "|  | 2019 | 2018 |\n"
        "| --- | --- | --- |\n"
        "| RSUs |  |  |\n"
        "| Granted | $674 | $583 |\n"
        "| PSUs |  |  |\n"
        "| Granted | $164 | $118 |"
    )
    cit_sec = _table_cit("Equity_2019", md_sec)
    q_sec = "What is the increase / (decrease) in the RSUs Granted from 2018 to 2019?"
    b_sec = select_evidence(build_query_plan(q_sec), [cit_sec])
    ans_sec = table_lookup_answer(q_sec, b_sec)
    assert ans_sec is not None and "**91**" in ans_sec

    # 4. Leading decimal `.3` parsed as 0.3, NOT 3; comparative percent-higher defers safely (None)
    md_dec = (
        "| metric | 2008 annual average | 2008 minimum |\n"
        "| --- | --- | --- |\n"
        "| foreign exchange products | $ 1.8 | $ .3 |\n"
        "| interest-rate products | 1.1 | .6 |"
    )
    cit_dec = _table_cit("VaR_2008", md_dec)
    q_cmp = "what percent higher is the average var for foreign exchange products than that of interest rate products?"
    assert table_lookup_answer(q_cmp, select_evidence(build_query_plan(q_cmp), [cit_dec])) is None

    # 5. English comparison decomposition + 2-hop bridge novelty expansion + no spurious Chinese expansion on 'people'
    plan_cmp = build_query_plan("Were Scott Derrickson and Ed Wood of the same nationality?")
    assert "Scott Derrickson" in plan_cmp.subqueries and "Ed Wood" in plan_cmp.subqueries
    plan_ppl = build_query_plan("The arena where the team played can seat how many people?")
    assert not any("样本" in sq for sq in plan_ppl.subqueries)

    corpus = {
        0: ("Apple Remote", "The Apple Remote was originally designed to interact with the Front Row media center program."),
        1: ("Universal remote", "A universal remote can control multiple consumer electronics devices."),
        2: ("Front Row (software)", "Front Row can be controlled by an Apple Remote or a standard keyboard."),
    }
    bridged = expand_multihop_bridge_hits(
        "Aside from the Apple Remote, what other device can control the program Apple Remote was designed to interact with?",
        [(0, 10.0), (1, 8.0), (2, 1.0)],
        corpus,
        top_k=3,
    )
    assert 2 in [cid for cid, _ in bridged]

    # 6. Spatial Data Source Invariant fixes non-data methodology entities (e.g. PCR)
    _name, etype, _desc = sanitize_kg_entity("PCR", "空间数据源", "Molecular biology amplification technique")
    assert etype == "研究方法/空间模型"

    # 7. Multi-occurrence Chinese acronym LCS convergence strips leading verb/context noise
    lcs_chunks = [
        ("c1", "d1", "该方案有效降低平准化度电成本（LCOE）并提升收益。"),
        ("c2", "d2", "多能互补显著降低系统平准化度电成本（LCOE）。"),
        ("c3", "d3", "光伏储能平准化度电成本（LCOE）持续下降。"),
    ]
    sel, _ = _extract_candidate_terms_from_corpus(lcs_chunks, [], top_n=10, min_freq=2)
    assert any(it["term"] == "平准化度电成本 (LCOE)" for it in sel)


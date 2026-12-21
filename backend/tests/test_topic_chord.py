from __future__ import annotations

import numpy as np

from app.services.topic_chord import (
    _ChunkRecord,
    _build_intra_topic_chord,
    _deterministic_topic_title,
    _run_collapsed_gibbs_lda,
)


def test_collapsed_gibbs_lda_reproducible_and_separates_synthetic_topics():
    # Synthetic 3-topic corpus:
    # Topic A uses words 0..4, Topic B uses words 5..9, Topic C uses words 10..14
    doc_tokens: list[list[int]] = []
    for _ in range(12):
        doc_tokens.append([0, 1, 2, 3, 4, 0, 1, 2])
    for _ in range(12):
        doc_tokens.append([5, 6, 7, 8, 9, 5, 6, 7])
    for _ in range(12):
        doc_tokens.append([10, 11, 12, 13, 14, 10, 11, 12])

    res1 = _run_collapsed_gibbs_lda(doc_tokens, vocab_size=15, num_topics=3, n_iter=45, seed=42)
    res2 = _run_collapsed_gibbs_lda(doc_tokens, vocab_size=15, num_topics=3, n_iter=45, seed=42)

    assert np.allclose(res1.phi, res2.phi)
    assert np.allclose(res1.theta, res2.theta)
    assert res1.perplexity > 0
    assert len(res1.topic_coherence) == 3

    # Dominant topic of doc 0, doc 12, doc 24 should be 3 distinct topics
    dom_topics = {
        int(np.argmax(res1.theta[0])),
        int(np.argmax(res1.theta[12])),
        int(np.argmax(res1.theta[24])),
    }
    assert len(dom_topics) == 3


def test_build_intra_topic_chord_computes_links_and_evidence():
    chunks = [
        _ChunkRecord("c1", "d1", "低空起降场建设标准", 5, "选址要求", "垂直起降场选址需满足空域安全与起降坪净空要求。"),
        _ChunkRecord("c2", "d1", "低空起降场建设标准", 8, "消防设计", "起降坪周边应配置消防设施并与垂直起降场联动。"),
        _ChunkRecord("c3", "d2", "苏州低空规划", 12, "网络布局", "垂直起降场与消防设施应协同规划。"),
    ]
    selected_items = [
        {"key": "垂直起降场", "term": "垂直起降场", "frequency": 3, "doc_frequency": 2, "doc_ids": ["d1", "d2"], "topic_prob": 0.4, "relevance": -0.5},
        {"key": "起降坪", "term": "起降坪", "frequency": 2, "doc_frequency": 1, "doc_ids": ["d1"], "topic_prob": 0.3, "relevance": -0.8},
        {"key": "消防设施", "term": "消防设施", "frequency": 2, "doc_frequency": 2, "doc_ids": ["d1", "d2"], "topic_prob": 0.3, "relevance": -0.9},
    ]
    term_chunks_map = {
        "垂直起降场": {"c1", "c2", "c3"},
        "起降坪": {"c1", "c2"},
        "消防设施": {"c2", "c3"},
    }
    topic = _build_intra_topic_chord(
        topic_id=0,
        code="(a)",
        label=_deterministic_topic_title(["垂直起降场", "起降坪", "消防设施"], 0),
        selected_term_items=selected_items,
        topic_chunks=chunks,
        term_chunks_map=term_chunks_map,
        min_cooccurrence=1,
        total_active_chunks=3,
        coherence_umass=-0.42,
    )
    assert topic.code == "(a)"
    assert topic.doc_count == 2
    assert len(topic.terms) == 3
    assert len(topic.links) == 3
    # Every link has verbatim evidence attached
    assert all(len(link.sample_evidence) >= 1 for link in topic.links)
    assert topic.coherence_umass == -0.42


def test_citespace_dunning_llr_and_silhouette():
    from app.services.citespace_metrics import (
        compute_dunning_llr,
        compute_weighted_silhouette,
        infer_document_year,
        rank_cluster_llr_terms,
    )

    # Term enriched in cluster (18/20 in cluster vs 2/80 outside) -> very high G^2 and tiny p-value
    g2_high, p_high = compute_dunning_llr(18, 2, 2, 78)
    assert g2_high > 50.0
    assert p_high < 0.0001

    # Term under-represented in cluster (1/20 vs 40/80) -> suppressed to 0.0 per CiteSpace convention
    g2_under, p_under = compute_dunning_llr(1, 40, 19, 40)
    assert g2_under == 0.0
    assert p_under == 1.0

    # Two cleanly separated clusters in chunk space -> Silhouette S close to 1.0
    c0_units = {f"a{i}" for i in range(10)}
    c1_units = {f"b{i}" for i in range(10)}
    all_units = c0_units | c1_units
    term_units = {
        "fato": {f"a{i}" for i in range(9)},
        "tlof": {f"a{i}" for i in range(8)},
        "起降坪": {f"a{i}" for i in range(1, 10)},
        "防火墙": {f"b{i}" for i in range(9)},
        "疏散出口": {f"b{i}" for i in range(8)},
        "耐火极限": {f"b{i}" for i in range(1, 10)},
    }
    labels = {k: k for k in term_units}
    ranked_c0 = rank_cluster_llr_terms(c0_units, all_units, term_units, labels, top_k=5)
    assert ranked_c0 and ranked_c0[0].key in {"fato", "起降坪"}
    assert all(item.key in {"fato", "tlof", "起降坪"} for item in ranked_c0)

    w_sil, per_sil = compute_weighted_silhouette(
        {0: ["fato", "tlof", "起降坪"], 1: ["防火墙", "疏散出口", "耐火极限"]},
        term_units,
    )
    assert w_sil > 0.75
    assert per_sil[0] > 0.75
    assert per_sil[1] > 0.75

    # Document year inference from title / filename
    assert infer_document_year(2025, "任意标题") == 2025
    assert infer_document_year(None, "DB 43/T 2511—2022 起降场标准") == 2022
    assert infer_document_year(None, "苏州低空规划", "苏州低空规划2024版.pdf") == 2024


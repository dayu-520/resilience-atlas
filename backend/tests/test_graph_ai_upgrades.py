from __future__ import annotations

import asyncio
import json

from app.llm import ChatCompletionResult
from app.services.graph_ai import (
    _is_paper_title_or_noise_entity,
    cluster_chunks_semantically_with_embeddings,
    generate_graph_ai_insight,
    refine_cooccurrence_terms_with_ai,
)


class _StubLLM:
    def __init__(self, payload: dict) -> None:
        self.payload = payload

    @property
    def is_configured(self) -> bool:
        return True

    async def complete(self, *args, **kwargs):  # noqa: ANN002, ANN003, ANN201
        return ChatCompletionResult(content=json.dumps(self.payload, ensure_ascii=False))


def test_kg_noise_and_paper_title_filter() -> None:
    doc_titles = {"复杂空间约束下城市低空物流两级起降设施选址研究"}
    assert _is_paper_title_or_noise_entity("新技术", doc_titles) is True
    assert _is_paper_title_or_noise_entity("需求点集合", doc_titles) is True
    assert _is_paper_title_or_noise_entity("复杂空间约束下城市低空物流两级起降设施选址研究", doc_titles) is True
    assert _is_paper_title_or_noise_entity("垂直起降场", doc_titles) is False
    assert _is_paper_title_or_noise_entity("PCM-DSL优化模型", doc_titles) is False


def test_cooccurrence_ai_term_refinement_merges_synonyms_and_drops_noise() -> None:
    terms = [
        {"key": "垂直起降场", "term": "垂直起降场", "frequency": 50, "doc_frequency": 20, "tfidf": 0.9, "doc_ids": ["d1", "d2"]},
        {"key": "起降场", "term": "起降场", "frequency": 40, "doc_frequency": 18, "tfidf": 0.8, "doc_ids": ["d2", "d3"]},
        {"key": "vertiport", "term": "Vertiport", "frequency": 35, "doc_frequency": 15, "tfidf": 0.85, "doc_ids": ["d4"]},
        {"key": "envi", "term": "ENVI", "frequency": 12, "doc_frequency": 4, "tfidf": 0.4, "doc_ids": ["d1"]},
        {"key": "低空空域", "term": "低空空域", "frequency": 45, "doc_frequency": 19, "tfidf": 0.88, "doc_ids": ["d1", "d3"]},
        {"key": "应急救援", "term": "应急救援", "frequency": 30, "doc_frequency": 12, "tfidf": 0.75, "doc_ids": ["d5"]},
    ]
    chunk_map = {
        "垂直起降场": {"c1", "c2"},
        "起降场": {"c2", "c3"},
        "vertiport": {"c4"},
        "envi": {"c5"},
        "低空空域": {"c1", "c3"},
        "应急救援": {"c6"},
    }
    stub = _StubLLM(
        {
            "merges": [{"canonical": "垂直起降场", "aliases": ["起降场", "Vertiport"]}],
            "drop": ["ENVI"],
        }
    )
    refined, refined_chunks, used = asyncio.run(
        refine_cooccurrence_terms_with_ai(terms, chunk_map, top_n=10, llm_client=stub)  # type: ignore[arg-type]
    )
    assert used is True
    keys = [t["key"] for t in refined]
    assert "envi" not in keys
    assert "起降场" not in keys
    assert "vertiport" not in keys
    assert "垂直起降场" in keys
    vp = next(t for t in refined if t["key"] == "垂直起降场")
    assert vp["frequency"] == 125
    assert set(vp["doc_ids"]) == {"d1", "d2", "d3", "d4"}
    assert refined_chunks["垂直起降场"] == {"c1", "c2", "c3", "c4"}


def test_semantic_embedding_clustering_separates_orthogonal_topics() -> None:
    # Two orthogonal semantic clusters (simulating bilingual papers sharing topic directions)
    emb = {}
    for i in range(6):
        vec = [0.0] * 64
        vec[0] = 1.0
        vec[1] = 0.05 * i
        emb[f"a{i}"] = vec
    for i in range(6):
        vec = [0.0] * 64
        vec[10] = 1.0
        vec[11] = 0.05 * i
        emb[f"b{i}"] = vec
    cids = [f"a{i}" for i in range(6)] + [f"b{i}" for i in range(6)]
    labels = cluster_chunks_semantically_with_embeddings(cids, emb, num_topics=2, seed=42)
    assert labels is not None
    assert len(set(labels[:6])) == 1
    assert len(set(labels[6:])) == 1
    assert labels[0] != labels[6]


def test_graph_ai_insight_generates_structured_profiles_bridges_and_gaps() -> None:
    stub = _StubLLM(
        {
            "overview": "当前文献库聚焦低空起降选址与防灾应急两大核心支柱。",
            "community_profiles": [
                {"community_id": 0, "label": "低空起降选址", "core_focus": "基于 GIS 与优化模型求解起降场布局。"},
                {"community_id": 1, "label": "城市立体防灾", "core_focus": "围绕多灾种风险与避难场所展开立体规划。"},
            ],
            "bridge_concepts": [
                {"name": "应急救援", "role_explanation": "串联起降坪选址算法与城市防灾避难体系的核心枢纽。"}
            ],
            "research_gaps": [
                {
                    "community_a": "低空起降选址",
                    "community_b": "城市立体防灾",
                    "gap_description": "两社区间仅 1 条跨连边，选址模型尚未充分纳入多灾种耦合约束。",
                    "opportunity": "构建多灾种韧性约束下的平急两用垂直起降场双层选址框架。",
                }
            ],
        }
    )
    out = asyncio.run(
        generate_graph_ai_insight(
            view_type="kg",
            communities=[
                {"id": 0, "label": "选址", "keywords": ["垂直起降场", "GIS"], "doc_count": 30, "node_count": 40},
                {"id": 1, "label": "防灾", "keywords": ["多灾种", "避难场所"], "doc_count": 20, "node_count": 30},
            ],
            bridges=[{"name": "应急救援", "betweenness": 0.24, "connected_communities": ["选址", "防灾"]}],
            gaps=[
                {
                    "community_a": "选址",
                    "community_b": "防灾",
                    "cross_edges": 1,
                    "keywords_a": ["垂直起降场", "GIS"],
                    "keywords_b": ["多灾种", "避难场所"],
                }
            ],
            total_docs=77,
            node_count=120,
            edge_count=300,
            llm_client=stub,  # type: ignore[arg-type]
        )
    )
    assert out.used_llm is True
    assert "低空起降选址" in out.overview
    assert len(out.community_profiles) == 2
    assert out.bridge_concepts[0].name == "应急救援"
    assert "平急两用" in out.research_gaps[0].opportunity


def test_fast_term_extraction_preserves_overlapping_kg_seeds_and_bilingual_terms() -> None:
    from app.services.bibliometrics import _extract_candidate_terms_from_corpus

    chunks = [
        ("c1", "d1", "城市低空垂直起降场规划与应急救援选址优化研究，涵盖 vertiport site selection 与应急救援网络。"),
        ("c2", "d2", "垂直起降场及起降场布局需要结合多灾种防灾避难与 vertiport site selection 模型。"),
        ("c3", "d3", "面向城市低空应急救援的垂直起降场选址与起降场可达性评估。"),
    ]
    terms, chunk_map = _extract_candidate_terms_from_corpus(
        chunks,
        seed_entities=["垂直起降场", "起降场", "应急救援"],
        top_n=20,
        min_freq=2,
    )
    by_key = {it["key"]: it for it in terms}
    assert "垂直起降场" in by_key
    assert "应急救援" in by_key
    assert by_key["垂直起降场"]["doc_frequency"] == 3
    assert chunk_map["垂直起降场"] == {"c1", "c2", "c3"}


def test_fast_gibbs_lda_converges_deterministically() -> None:
    from app.services.topic_chord import _run_collapsed_gibbs_lda

    # Two clearly separated synthetic topics (vocab 0..4 vs vocab 5..9)
    doc_tokens = [[0, 1, 2, 3, 4, 0, 1, 2] for _ in range(8)] + [[5, 6, 7, 8, 9, 5, 6, 7] for _ in range(8)]
    res = _run_collapsed_gibbs_lda(doc_tokens, vocab_size=10, num_topics=2, n_iter=35, seed=42)
    assert res.phi.shape == (2, 10)
    assert res.theta.shape == (16, 2)
    assert res.perplexity > 0
    # Topic assignment should separate the first 8 docs from the last 8 docs
    dom_first = int(res.theta[0].argmax())
    dom_second = int(res.theta[8].argmax())
    assert dom_first != dom_second
    assert all(int(res.theta[i].argmax()) == dom_first for i in range(8))
    assert all(int(res.theta[i].argmax()) == dom_second for i in range(8, 16))


def test_induce_corpus_entity_schema_adapts_to_arbitrary_domain() -> None:
    from app.services.knowledge_graph import induce_corpus_entity_schema

    stub = _StubLLM(
        {
            "categories": [
                {"name": "疾病与适应症", "description": "临床研究涉及的疾病、分期与人群"},
                {"name": "药物与疗法", "description": "治疗药物、联合方案与干预措施"},
                {"name": "生物标志物", "description": "用于分层或监测的分子与影像标志物"},
                {"name": "疗效终点", "description": "生存期、缓解率等临床结局指标"},
                {"name": "作用机制", "description": "信号通路与靶点作用机理"},
            ]
        }
    )
    samples = [
        {
            "title": "PD-1抑制剂联合化疗治疗非小细胞肺癌三期临床试验",
            "section": "摘要",
            "excerpt": "本研究评估PD-1抑制剂联合化疗在PD-L1高表达非小细胞肺癌患者中的无进展生存期与总生存期。",
        }
    ]
    cats = asyncio.run(induce_corpus_entity_schema(stub, samples))  # type: ignore[arg-type]
    names = [c["name"] for c in cats]
    assert names == ["疾病与适应症", "药物与疗法", "生物标志物", "疗效终点", "作用机制"]
    assert "基础设施/设施装备" not in names


def test_extract_and_fold_preserve_dynamic_corpus_categories() -> None:
    import uuid
    from types import SimpleNamespace
    from app.services.knowledge_graph import _extract_chunk_kg, _fold_canonical_entities

    stub = _StubLLM(
        {
            "entities": [
                {"name": "非小细胞肺癌", "type": "疾病与适应症", "description": "常见肺癌亚型"},
                {"name": "PD-1抑制剂", "type": "药物与疗法", "description": "免疫检查点抑制剂"},
                {"name": "无进展生存期（PFS）", "type": "疗效终点", "description": "从随机入组至疾病进展的时间"},
            ],
            "relations": [
                {"source": "PD-1抑制剂", "target": "非小细胞肺癌", "relation": "治疗", "description": "一线免疫治疗"},
                {"source": "PD-1抑制剂", "target": "无进展生存期（PFS）", "relation": "改善", "description": "显著延长PFS"},
            ],
        }
    )
    schema = [
        {"name": "疾病与适应症", "description": "临床疾病"},
        {"name": "药物与疗法", "description": "治疗方案"},
        {"name": "疗效终点", "description": "临床评价结局"},
    ]
    ents, rels = asyncio.run(
        _extract_chunk_kg(
            stub,  # type: ignore[arg-type]
            "肺癌三期临床试验",
            "结果",
            "PD-1抑制剂显著延长非小细胞肺癌患者的无进展生存期（PFS）。",
            schema_categories=schema,
        )
    )
    by_name = {e["name"]: e["entity_type"] for e in ents}
    assert by_name["非小细胞肺癌"] == "疾病与适应症"
    assert by_name["PD-1抑制剂"] == "药物与疗法"
    assert by_name["无进展生存期（PFS）"] == "疗效终点"
    assert len(rels) == 2

    # Folding equivalent mentions must keep their dynamic category instead of coercing to legacy 9 types
    e1 = SimpleNamespace(
        id=uuid.uuid4(),
        name="无进展生存期（PFS）",
        entity_type="疗效终点",
        description="从入组至进展的时间",
        mention_count=4,
        source_doc_ids=["d1"],
        source_chunk_ids=["c1"],
    )
    e2 = SimpleNamespace(
        id=uuid.uuid4(),
        name="PFS",
        entity_type="疗效终点",
        description="无进展生存期",
        mention_count=2,
        source_doc_ids=["d2"],
        source_chunk_ids=["c2"],
    )
    merged, _remap = _fold_canonical_entities([e1, e2])  # type: ignore[list-item]
    assert len(merged) == 1
    assert merged[0].entity_type == "疗效终点"


def test_consolidate_entity_types_with_llm_merges_fragmented_categories() -> None:
    from app.services.graph_ai import consolidate_entity_types_with_llm

    stub = _StubLLM(
        {
            "mapping": {
                "深度学习模型": "算法与模型",
                "机器学习模型": "算法与模型",
                "财务指标": "经营与财务指标",
                "营收指标": "经营与财务指标",
                "监管政策": "政策与法规",
                "行业标准": "政策与法规",
                "风险因子": "风险与挑战",
                "市场风险": "风险与挑战",
                "核心产品": "产品与服务",
            }
        }
    )
    profiles = [
        {"type": t, "count": 5, "samples": [f"{t}样例"]}
        for t in [
            "深度学习模型",
            "机器学习模型",
            "财务指标",
            "营收指标",
            "监管政策",
            "行业标准",
            "风险因子",
            "市场风险",
            "核心产品",
        ]
    ]
    mapping = asyncio.run(consolidate_entity_types_with_llm(stub, profiles, max_types=8))  # type: ignore[arg-type]
    assert mapping["深度学习模型"] == "算法与模型"
    assert mapping["机器学习模型"] == "算法与模型"
    assert len(set(mapping.values())) <= 8


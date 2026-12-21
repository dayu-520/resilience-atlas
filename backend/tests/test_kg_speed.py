from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from app.llm import ChatCompletionResult, LLMClient
from app.services.bibliometrics import (
    _extract_candidate_terms_from_corpus,
    compute_network_analytics,
    find_bilingual_bridge_pairs,
    is_noise_academic_term,
)
from app.services.knowledge_graph import (
    _KG_MAX_WINDOWS_PER_DOC,
    _call_llm_with_backoff,
    _pack_chunks_for_kg,
    _parse_kg_json,
)


def _fake_chunk(idx: int, section: str, text: str) -> SimpleNamespace:
    return SimpleNamespace(
        id=uuid.uuid4(),
        chunk_index=idx,
        section_title=section,
        content=text,
    )


def test_pack_chunks_reduces_llm_calls_and_samples_uniformly():
    # 16 chunks of ~1200 chars each (~19,200 chars total) should pack into <= 4 macro-windows
    chunks = [
        _fake_chunk(i, f"第{i + 1}节", f"城市韧性空间分析内容片段{i}。" * 60)
        for i in range(16)
    ]
    windows = _pack_chunks_for_kg(chunks, target_chars=3800, max_windows=_KG_MAX_WINDOWS_PER_DOC)
    assert 1 <= len(windows) <= _KG_MAX_WINDOWS_PER_DOC
    # First and last sections should be preserved by uniform sampling
    assert "第1节" in windows[0]["section_title"]
    assert "第16节" in windows[-1]["section_title"]
    assert all(len(w["chunk_ids"]) >= 1 for w in windows)


def test_parse_kg_json_strips_think_tags_and_recovers_truncated_json():
    think_wrapped = (
        "<think>先思考实体与关系...</think>\n"
        "```json\n"
        '{"entities":[{"name":"海绵城市","type":"研究概念/理论","description":"提升城市雨洪韧性"},'
        '{"name":"SWMM模型","type":"研究方法/空间模型","description":"雨洪模拟模型"}],'
        '"relations":[{"source":"SWMM模型","target":"海绵城市","relation":"用于评估","description":"模拟排涝成效"}]}\n'
        "```"
    )
    ents, rels = _parse_kg_json(think_wrapped)
    assert len(ents) == 2
    assert len(rels) == 1
    assert ents[0]["name"] == "海绵城市"
    assert rels[0]["relation_type"] == "用于评估"

    # Truncated JSON should still recover valid entity/relation objects
    truncated = (
        '{"entities":[{"name":"空间句法","type":"研究方法/空间模型","description":"路网整合度分析"},'
        '{"name":"整合度","type":"评价指标","description":"街道可达性指标"}],'
        '"relations":[{"source":"空间句法","target":"整合度","relation":"计算","description":"量化路网结构"}'
    )
    t_ents, t_rels = _parse_kg_json(truncated)
    assert len(t_ents) == 2
    assert len(t_rels) == 1


def test_llm_build_payload_supports_max_tokens_and_extra_body():
    client = LLMClient(base_url="https://api.siliconflow.cn/v1", api_key="sk-test", model="Qwen/Qwen3-8B")
    payload = client._build_payload(
        [{"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=1200,
        response_format={"type": "json_object"},
        extra_body={"enable_thinking": False},
    )
    assert payload["max_tokens"] == 1200
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["enable_thinking"] is False


@pytest.mark.asyncio
async def test_call_llm_with_backoff_disables_thinking_for_qwen3():
    captured: dict[str, object] = {}

    class _RecordingQwen3Client:
        model = "Qwen/Qwen3-8B"
        is_configured = True

        async def complete(
            self,
            messages,
            tools=None,
            temperature=0.2,
            max_tokens=None,
            response_format=None,
            extra_body=None,
        ):
            captured["max_tokens"] = max_tokens
            captured["response_format"] = response_format
            captured["extra_body"] = extra_body
            return ChatCompletionResult(content='{"entities":[],"relations":[]}')

    raw = await _call_llm_with_backoff(
        _RecordingQwen3Client(),  # type: ignore[arg-type]
        [{"role": "user", "content": "extract"}],
    )
    assert raw == '{"entities":[],"relations":[]}'
    assert captured["max_tokens"] == 1200
    assert captured["extra_body"] == {"enable_thinking": False}
    assert captured["response_format"] == {"type": "json_object"}


def test_compute_network_analytics_louvain_and_core_periphery():
    # Two clear dense clusters connected by a single bridge -> positive modularity Q + 4 tiers
    nodes = [f"n{i}" for i in range(16)]
    labels = {nid: f"主题{i}" for i, nid in enumerate(nodes)}
    types = {nid: "研究概念/理论" for nid in nodes}
    weights = {nid: float(20 - i) for i, nid in enumerate(nodes)}
    edges: list[tuple[str, str, float]] = []
    # Cluster A: n0..n7 dense
    for i in range(8):
        for j in range(i + 1, 8):
            if i < 3 or j < 3:
                edges.append((f"n{i}", f"n{j}", 4.0))
    # Cluster B: n8..n15 dense
    for i in range(8, 16):
        for j in range(i + 1, 16):
            if i < 11 or j < 11:
                edges.append((f"n{i}", f"n{j}", 3.0))
    # Single bridge
    edges.append(("n0", "n8", 1.0))

    res = compute_network_analytics(nodes, labels, types, weights, edges)
    assert res.community_count >= 2
    assert res.modularity_q > 0.25
    assert res.density > 0.0
    assert res.tier_counts["core"] >= 3
    assert res.tier_counts["semicore"] >= 2
    assert res.tier_counts["semiperiphery"] >= 2
    assert res.tier_counts["periphery"] >= 1
    assert res.node_metrics["n0"]["tier"] == "core"
    assert res.node_metrics["n0"]["pagerank"] > res.node_metrics["n15"]["pagerank"]


def test_bibliometric_cvalue_term_extraction_filters_stopwords_and_extracts_phrases():
    corpus = [
        ("c1", "d1", "城市内涝韧性评估需要结合SWMM水动力模型与空间句法路网可达性，提升应急避难场所服务覆盖率。"),
        ("c2", "d1", "通过SWMM水动力模型模拟暴雨径流，评估城市内涝韧性与低影响开发设施的滞蓄效果。"),
        ("c3", "d2", "空间句法路网整合度与应急避难场所可达性呈显著正相关，海绵城市低影响开发可缓解城市内涝。"),
        ("c4", "d2", "本文基于地理信息系统与SWMM模型，对比不同暴雨情景下城市内涝韧性与应急避难场所可达性。"),
    ]
    terms, term_chunks = _extract_candidate_terms_from_corpus(
        corpus,
        seed_entities=["城市内涝", "SWMM", "空间句法", "应急避难场所"],
        top_n=25,
        min_freq=2,
    )
    extracted_names = {t["term"] for t in terms}
    assert "城市内涝" in extracted_names
    assert "SWMM" in extracted_names
    assert "空间句法" in extracted_names
    assert "本文" not in extracted_names
    assert "通过" not in extracted_names
    assert len(term_chunks["城市内涝"]) >= 3


def test_noise_filter_blocks_standards_places_and_agencies():
    for noisy in [
        "GB 50016",
        "GB/T 50001",
        "MH 5001",
        "《无人驾驶航空器飞行管理暂行条例》",
        "山东省",
        "山东省人民政府",
        "湖南省",
        "Shenzhen",
        "深圳",
        "公安机关",
        "交通运输部门",
        "Aerospace 2025",
    ]:
        assert is_noise_academic_term(noisy), f"Expected noise term to be filtered: {noisy}"

    for valid in ["垂直起降场", "eVTOL", "空间句法", "防火分区", "Service Radius", "Machine Learning", "安全出口"]:
        assert not is_noise_academic_term(valid), f"Valid academic term was wrongly filtered: {valid}"


def test_bilingual_bridge_links_zh_and_en_as_separate_nodes():
    ids = ["n_zh1", "n_en1", "n_zh2", "n_en2", "n_other"]
    labels = {
        "n_zh1": "垂直起降场",
        "n_en1": "Vertiport",
        "n_zh2": "服务半径",
        "n_en2": "Service Radius",
        "n_other": "防火分区",
    }
    bridges = find_bilingual_bridge_pairs(ids, labels)
    pairs = {tuple(sorted((u, v))) for u, v, _ in bridges}
    assert ("n_en1", "n_zh1") in pairs
    assert ("n_en2", "n_zh2") in pairs


def test_macro_community_consolidation_prevents_singleton_explosion():
    # 60 nodes: 3 dense clusters of 10 + 30 scattered 2-node pairs -> must consolidate to <= 7 macro communities!
    nodes = [f"n{i}" for i in range(60)]
    labels = {nid: f"概念{i}" for i, nid in enumerate(nodes)}
    types = {nid: "研究概念/理论" for nid in nodes}
    weights = {nid: float(65 - i) for i, nid in enumerate(nodes)}
    edges: list[tuple[str, str, float]] = []
    for base in (0, 10, 20):
        for i in range(base, base + 10):
            for j in range(i + 1, base + 10):
                if (i - base) < 3 or (j - base) < 3:
                    edges.append((f"n{i}", f"n{j}", 3.0))
    for i in range(30, 60, 2):
        edges.append((f"n{i}", f"n{i + 1}", 1.0))

    res = compute_network_analytics(nodes, labels, types, weights, edges, target_max_communities=7)
    assert 2 <= res.community_count <= 7
    assert all(c.size >= 2 for c in res.communities)



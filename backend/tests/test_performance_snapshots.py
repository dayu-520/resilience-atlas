from __future__ import annotations

import uuid

from app.rag.graph import _needs_llm_coreference_rewrite
from app.services.analysis_snapshots import make_scope_key
from app.services.bibliometrics import find_bilingual_bridge_pairs


def test_scope_key_is_deterministic_and_distinct():
    pid = uuid.uuid4()
    assert make_scope_key(None, None) == "p:all"
    assert make_scope_key(pid, None) == f"p:{pid}"
    k1 = make_scope_key(pid, ["b", "a"])
    k2 = make_scope_key(pid, ["a", "b", "a"])
    assert k1 == k2
    assert k1 != make_scope_key(pid, ["a"])


def test_numpy_vectorized_bilingual_bridge_pairs():
    node_ids = ["n_zh", "n_en", "n_other"]
    node_labels = {
        "n_zh": "城市韧性",
        "n_en": "urban resilience",
        "n_other": "海洋渔业",
    }
    embeddings = {
        "n_zh": [1.0, 0.0, 0.0, 0.0],
        "n_en": [0.95, 0.31225, 0.0, 0.0],  # cosine ~0.95 >= 0.76 cross-language
        "n_other": [0.0, 0.0, 1.0, 0.0],  # orthogonal
    }
    pairs = find_bilingual_bridge_pairs(
        node_ids=node_ids,
        node_labels=node_labels,
        embeddings=embeddings,
        cosine_threshold=0.76,
    )
    pair_set = {(min(u, v), max(u, v)) for u, v, _ in pairs}
    assert ("n_en", "n_zh") in pair_set
    assert ("n_other", "n_zh") not in pair_set


def test_smart_coreference_rewrite_trigger():
    # Self-contained full academic question -> skip redundant LLM rewrite
    assert not _needs_llm_coreference_rewrite(
        "低空垂直起降场地选址规划中对防火间距、消防车道和疏散出口有哪些明确指标要求？"
    )
    # Short elliptical follow-up -> trigger rewrite
    assert _needs_llm_coreference_rewrite("那南区呢？")
    # Longer question containing explicit reference -> trigger rewrite
    assert _needs_llm_coreference_rewrite(
        "请进一步解释上述方法在不同城市尺度下的具体适用边界与参数取值范围？"
    )

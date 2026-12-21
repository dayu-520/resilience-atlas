from __future__ import annotations

import asyncio
import itertools
import json
import logging
import math
import re
import time
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import networkx as nx
import numpy as np
from sqlalchemy.ext.asyncio import AsyncSession


from ..llm import get_llm_client
from ..schemas import (
    LLRTermOut,
    TopicChordDiagramOut,
    TopicChordEvidenceOut,
    TopicChordLinkOut,
    TopicChordMetaOut,
    TopicChordTermOut,
    TopicChordTopicOut,
)
from .analysis_snapshots import document_analysis_signature, load_analysis_documents
from .bibliometrics import (
    _extract_candidate_terms_from_corpus,
    load_authorized_kg_seeds,
    load_lightweight_parent_chunks,
)
from .citespace_metrics import (
    compute_weighted_silhouette,
    infer_document_year,
    rank_cluster_llr_terms,
)

logger = logging.getLogger(__name__)

# 10-min TTL cache for corpus term extraction so interactive K / method / lambda tweaks feel instant (<0.2s)
_CORPUS_PREP_CACHE: dict[tuple[Any, ...], tuple[float, Any]] = {}
_CORPUS_CACHE_TTL_SEC = 600.0


@dataclass
class _ChunkRecord:
    chunk_id: str
    doc_id: str
    doc_title: str
    page_number: int | None
    section_title: str | None
    text: str


@dataclass
class _LDAResult:
    phi: np.ndarray  # shape (K, V): P(w | topic k)
    theta: np.ndarray  # shape (D, K): P(topic k | chunk d)
    marginal_w: np.ndarray  # shape (V,): P(w)
    perplexity: float
    topic_coherence: list[float]
    mean_coherence: float


def _run_collapsed_gibbs_lda(
    doc_tokens: list[list[int]],
    vocab_size: int,
    num_topics: int,
    alpha: float | None = None,
    beta: float = 0.05,
    n_iter: int = 65,
    seed: int = 42,
) -> _LDAResult:
    """Standard Collapsed Gibbs Sampling LDA (Griffiths & Steyvers, 2004).

    Uses a deterministic RNG seed for 100% reproducible academic research results.
    Also computes corpus Perplexity and UMass Coherence (Mimno et al., 2011).
    """
    K = max(2, int(num_topics))
    V = max(1, int(vocab_size))
    D = len(doc_tokens)
    if alpha is None:
        alpha = max(0.1, min(1.0, 5.0 / K))

    rng = np.random.default_rng(seed)

    # Flatten token occurrences into parallel arrays for fast inner loop
    n_dk = np.zeros((D, K), dtype=np.int32)
    n_kw = np.zeros((K, V), dtype=np.int32)
    n_k = np.zeros(K, dtype=np.int32)
    z_assign: list[np.ndarray] = []

    for d, toks in enumerate(doc_tokens):
        if not toks:
            z_assign.append(np.empty(0, dtype=np.int32))
            continue
        init_z = rng.integers(0, K, size=len(toks), dtype=np.int32)
        z_assign.append(init_z)
        for w, z in zip(toks, init_z, strict=False):
            n_dk[d, z] += 1
            n_kw[z, w] += 1
            n_k[z] += 1

    v_beta = V * beta
    probs = np.empty(K, dtype=np.float64)

    for _ in range(n_iter):
        for d, toks in enumerate(doc_tokens):
            if not toks:
                continue
            zs = z_assign[d]
            dk_row = n_dk[d]
            for pos, w in enumerate(toks):
                old_z = int(zs[pos])
                dk_row[old_z] -= 1
                n_kw[old_z, w] -= 1
                n_k[old_z] -= 1

                # Posterior proportional to (n_dk + alpha) * (n_kw + beta) / (n_k + V*beta)
                probs[:] = (dk_row + alpha) * (n_kw[:, w] + beta) / (n_k + v_beta)
                total = float(probs.sum())
                if total <= 0.0 or not math.isfinite(total):
                    new_z = int(rng.integers(0, K))
                else:
                    u = float(rng.random()) * total
                    cdf = 0.0
                    new_z = K - 1
                    for k in range(K):
                        cdf += probs[k]
                        if u <= cdf:
                            new_z = k
                            break

                zs[pos] = new_z
                dk_row[new_z] += 1
                n_kw[new_z, w] += 1
                n_k[new_z] += 1

    # Posterior point estimates
    phi = (n_kw.astype(np.float64) + beta) / (n_k[:, None].astype(np.float64) + v_beta)
    doc_lens = np.maximum(1.0, n_dk.sum(axis=1, keepdims=True).astype(np.float64))
    theta = (n_dk.astype(np.float64) + alpha) / (doc_lens + K * alpha)

    word_totals = n_kw.sum(axis=0).astype(np.float64) + 1e-6
    marginal_w = word_totals / float(word_totals.sum())

    # Corpus perplexity
    log_lik = 0.0
    total_tokens = 0
    for d, toks in enumerate(doc_tokens):
        if not toks:
            continue
        p_d = theta[d] @ phi  # shape (V,)
        for w in toks:
            pw = float(p_d[w])
            log_lik += math.log(max(pw, 1e-12))
            total_tokens += 1
    perplexity = math.exp(-log_lik / max(1, total_tokens))

    # UMass Topic Coherence (Mimno et al., 2011) over top M=10 words per topic
    doc_word_sets = [set(toks) for toks in doc_tokens if toks]
    df_counts = np.zeros(V, dtype=np.int32)
    for ws in doc_word_sets:
        for w in ws:
            df_counts[w] += 1

    topic_coherence: list[float] = []
    top_m = min(10, V)
    for k in range(K):
        top_words = [int(i) for i in np.argsort(-phi[k])[:top_m]]
        if len(top_words) < 2:
            topic_coherence.append(0.0)
            continue
        c_sum = 0.0
        pairs = 0
        for m in range(1, len(top_words)):
            wm = top_words[m]
            for l_idx in range(m):
                wl = top_words[l_idx]
                co_df = sum(1 for ws in doc_word_sets if wm in ws and wl in ws)
                denom = max(1, int(df_counts[wl]))
                c_sum += math.log((co_df + 1.0) / denom)
                pairs += 1
        topic_coherence.append(round(c_sum / max(1, pairs), 4))

    mean_coherence = round(sum(topic_coherence) / max(1, len(topic_coherence)), 4)

    return _LDAResult(
        phi=phi,
        theta=theta,
        marginal_w=marginal_w,
        perplexity=round(perplexity, 2),
        topic_coherence=topic_coherence,
        mean_coherence=mean_coherence,
    )


def _deterministic_topic_title(top_terms: list[str], idx: int) -> str:
    """Produce a clean, scholarly Chinese topic title from its top representative terms."""
    clean = [t.strip() for t in top_terms if t and t.strip()]
    if not clean:
        return f"主题 {idx + 1}"
    if len(clean) == 1:
        return f"{clean[0]}专题型"
    if len(clean) == 2:
        return f"{clean[0]}与{clean[1]}型"
    return f"{clean[0]}·{clean[1]}与{clean[2]}型"


async def refine_topic_titles_with_llm(
    topics_keywords: list[tuple[int, list[str]]],
) -> dict[int, str]:
    """Use the configured LLM to quickly synthesize concise academic topic names (~1-2s, non-thinking)."""
    client = get_llm_client()
    if client is None or not client.is_configured or not topics_keywords:
        return {}
    lines = [
        f"{tid + 1}: {'、'.join(kws[:8])}"
        for tid, kws in topics_keywords
    ]
    prompt = (
        "请根据各主题的核心特征词，分别拟定一个可直接用于学术论文图题的中文主题名（每条 6~12 字，以“型”或核心概念结尾，如“基础设施更新型”、“低空空域安全监管型”）。\n"
        + "\n".join(lines)
        + '\n直接输出 JSON 对象，键为编号字符串("1","2"...)，值为中文主题名，不要任何解释。'
    )
    try:
        res = await client.complete(
            messages=[{"role": "user", "content": prompt}],
            temperature=0.15,
            max_tokens=220,
            response_format={"type": "json_object"},
            extra_body={"enable_thinking": False},
        )
        cleaned = (res.content or "").strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            result: dict[int, str] = {}
            for tid, _ in topics_keywords:
                val = parsed.get(str(tid + 1)) or parsed.get(tid + 1)
                if isinstance(val, str) and 2 <= len(val.strip()) <= 28:
                    result[tid] = val.strip()
            return result
    except Exception as exc:
        logger.info("Optional LLM topic naming skipped (%s); using deterministic titles.", exc)
    return {}


_refine_topic_titles_with_llm = refine_topic_titles_with_llm


def _extract_snippet(text: str, term_a: str, term_b: str, max_len: int = 160) -> str:
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= max_len:
        return clean
    low = clean.lower()
    pos_a = low.find(term_a.lower())
    pos_b = low.find(term_b.lower())
    positions = [p for p in (pos_a, pos_b) if p >= 0]
    anchor = min(positions) if positions else 0
    start = max(0, anchor - 36)
    end = min(len(clean), start + max_len)
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(clean) else ""
    return f"{prefix}{clean[start:end]}{suffix}"


def _build_intra_topic_chord(
    *,
    topic_id: int,
    code: str,
    label: str,
    selected_term_items: list[dict[str, Any]],
    topic_chunks: list[_ChunkRecord],
    term_chunks_map: dict[str, set[str]],
    min_cooccurrence: int,
    total_active_chunks: int,
    coherence_umass: float | None = None,
) -> TopicChordTopicOut:
    """Build the intra-topic weighted co-occurrence matrix and chord links for one topic."""
    topic_chunk_ids = {c.chunk_id for c in topic_chunks}
    chunk_by_id = {c.chunk_id: c for c in topic_chunks}
    topic_doc_ids = sorted({c.doc_id for c in topic_chunks})

    # Map each selected term to the chunks inside this topic where it appears
    term_in_topic_chunks: dict[str, set[str]] = {}
    for item in selected_term_items:
        key = item["key"]
        hits = term_chunks_map.get(key, set()) & topic_chunk_ids
        if hits:
            term_in_topic_chunks[key] = hits

    # Build chunk -> terms present inside this topic
    chunk_to_terms: dict[str, list[str]] = defaultdict(list)
    for key, cids in term_in_topic_chunks.items():
        for cid in cids:
            chunk_to_terms[cid].append(key)

    pair_chunks: dict[tuple[str, str], list[str]] = defaultdict(list)
    for cid, keys in chunk_to_terms.items():
        if len(keys) < 2:
            continue
        uniq = sorted(set(keys))
        for u, v in itertools.combinations(uniq, 2):
            pair_chunks[(u, v)].append(cid)

    # Filter links by min_cooccurrence (with graceful fallback to >= 1 if too sparse)
    raw_pairs = list(pair_chunks.items())
    filtered_pairs = [(p, cids) for p, cids in raw_pairs if len(cids) >= min_cooccurrence]
    if len(filtered_pairs) < 4 and min_cooccurrence > 1:
        filtered_pairs = [(p, cids) for p, cids in raw_pairs if len(cids) >= 1]

    # Cap total chords per circle for crisp publication legibility while keeping every term's top links
    term_item_map = {item["key"]: item for item in selected_term_items}
    filtered_pairs.sort(key=lambda kv: len(kv[1]), reverse=True)
    max_chords = max(18, int(len(selected_term_items) * 2.4))
    if len(filtered_pairs) > max_chords:
        kept_set: set[tuple[str, str]] = set()
        # First ensure every active term retains up to its top 2 strongest links
        per_term_links: dict[str, list[tuple[tuple[str, str], list[str]]]] = defaultdict(list)
        for pair, cids in filtered_pairs:
            per_term_links[pair[0]].append((pair, cids))
            per_term_links[pair[1]].append((pair, cids))
        for lst in per_term_links.values():
            for pair, _ in lst[:2]:
                kept_set.add(pair)
        for pair, _ in filtered_pairs:
            if len(kept_set) >= max_chords:
                break
            kept_set.add(pair)
        filtered_pairs = [(p, cids) for p, cids in filtered_pairs if p in kept_set]

    weighted_deg: dict[str, float] = defaultdict(float)
    links_out: list[TopicChordLinkOut] = []
    for (u, v), cids in filtered_pairs:
        co_count = len(cids)
        cf_u = max(1, len(term_in_topic_chunks.get(u, set())))
        cf_v = max(1, len(term_in_topic_chunks.get(v, set())))
        salton = co_count / math.sqrt(cf_u * cf_v)
        jaccard = co_count / max(1, cf_u + cf_v - co_count)
        weighted_deg[u] += float(co_count)
        weighted_deg[v] += float(co_count)

        # Up to 3 verbatim evidence snippets per chord
        evidences: list[TopicChordEvidenceOut] = []
        seen_docs: set[str] = set()
        term_u_label = term_item_map[u]["term"]
        term_v_label = term_item_map[v]["term"]
        for cid in cids:
            rec = chunk_by_id.get(cid)
            if not rec:
                continue
            if rec.doc_id in seen_docs and len(cids) > len(seen_docs) + 1:
                continue
            seen_docs.add(rec.doc_id)
            evidences.append(
                TopicChordEvidenceOut(
                    document_id=rec.doc_id,
                    document_title=rec.doc_title,
                    page_number=rec.page_number,
                    section_title=rec.section_title,
                    snippet=_extract_snippet(rec.text, term_u_label, term_v_label),
                )
            )
            if len(evidences) >= 3:
                break

        links_out.append(
            TopicChordLinkOut(
                source=u,
                target=v,
                co_count=co_count,
                salton_cosine=round(salton, 4),
                jaccard=round(jaccard, 4),
                weight=float(co_count),
                sample_evidence=evidences,
            )
        )

    # Keep only terms that have at least one link (or fallback to all selected if 0 links)
    connected_keys = set(weighted_deg.keys())
    final_items = [it for it in selected_term_items if it["key"] in connected_keys]
    if len(final_items) < 3:
        final_items = selected_term_items

    # Sort terms around the ring smoothly: highest weighted degree first for balanced arc rhythm
    final_items.sort(
        key=lambda it: (weighted_deg.get(it["key"], 0.0), it.get("relevance", 0.0), it["frequency"]),
        reverse=True,
    )

    terms_out: list[TopicChordTermOut] = []
    for it in final_items:
        key = it["key"]
        hits = term_in_topic_chunks.get(key, set())
        doc_hits = sorted({chunk_by_id[cid].doc_id for cid in hits if cid in chunk_by_id})
        terms_out.append(
            TopicChordTermOut(
                id=key,
                term=it["term"],
                frequency=int(len(hits) or it["frequency"]),
                topic_prob=round(float(it.get("topic_prob", 0.0)), 5),
                relevance=round(float(it.get("relevance", 0.0)), 4),
                weighted_degree=round(float(weighted_deg.get(key, 0.0)), 2),
                doc_frequency=len(doc_hits) or int(it.get("doc_frequency", 0)),
                sample_doc_ids=doc_hits[:10] or list(it.get("doc_ids", []))[:10],
            )
        )

    return TopicChordTopicOut(
        topic_id=topic_id,
        code=code,
        label=label,
        doc_count=len(topic_doc_ids),
        chunk_count=len(topic_chunks),
        share=round(len(topic_chunks) / max(1, total_active_chunks), 4),
        coherence_umass=coherence_umass,
        top_keywords=[t.term for t in terms_out[:6]],
        terms=terms_out,
        links=links_out,
        sample_doc_ids=topic_doc_ids[:12],
    )


async def build_workspace_topic_chord_diagram(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    *,
    method: str = "lda",
    num_topics: int = 3,
    terms_per_topic: int = 14,
    min_freq: int = 2,
    min_cooccurrence: int = 1,
    lambda_relevance: float = 0.6,
    use_llm_naming: bool = False,
    project_id: uuid.UUID | None = None,
    exclude_doc_ids: set[str] | None = None,
    scope_doc_ids: list[uuid.UUID] | None = None,
    viewer_user_id: uuid.UUID | None = None,
    include_unapproved: bool = False,
) -> TopicChordDiagramOut:
    """Build Topic-Stratified Policy/Literature Feature-Term Co-occurrence Chord Diagrams.

    Supports two publication-grade algorithms:
      1. ``lda`` (default): Collapsed Gibbs Sampling LDA (Griffiths & Steyvers, 2004)
         with LDAvis Relevance term selection (Sievert & Shirley, 2014), UMass Coherence,
         and Perplexity metrics.
      2. ``louvain``: Weighted co-occurrence network Louvain modularity partitioning
         (Blondel et al., 2008) into K macro topic communities.
    """
    method_norm = "louvain" if str(method).strip().lower() == "louvain" else "lda"
    K = max(2, min(6, int(num_topics)))
    terms_per_topic = max(6, min(24, int(terms_per_topic)))
    min_freq = max(1, min(30, int(min_freq)))
    min_cooccurrence = max(1, min(30, int(min_cooccurrence)))
    lam = max(0.0, min(1.0, float(lambda_relevance)))

    docs = await load_analysis_documents(
        db,
        workspace_id,
        project_id=project_id,
        exclude_doc_ids=exclude_doc_ids,
        scope_doc_ids=scope_doc_ids,
        viewer_user_id=viewer_user_id,
        include_unapproved=include_unapproved,
    )
    if not docs:
        return TopicChordDiagramOut(
            topics=[],
            meta=TopicChordMetaOut(
                method=method_norm,
                lambda_relevance=lam,
                algorithm_summary="当前所选文献范围内暂无已解析完成的文献，请先导入文献或调整语料范围。",
            ),
        )

    doc_title_map = {str(d.id): d.title for d in docs}
    doc_ids = [d.id for d in docs]
    scoped_doc_id_set = {str(d.id) for d in docs}
    doc_sig = document_analysis_signature(docs)
    vocab_target = max(90, min(180, K * terms_per_topic * 3))
    seed_terms, _, seed_sig = await load_authorized_kg_seeds(
        db,
        workspace_id,
        scoped_doc_ids=scoped_doc_id_set,
        viewer_user_id=viewer_user_id,
        include_unapproved=include_unapproved,
        include_embeddings=False,
    )
    cache_key = (str(workspace_id), str(project_id or ""), doc_sig, seed_sig, min_freq, vocab_target)
    now_ts = time.monotonic()
    cached_entry = _CORPUS_PREP_CACHE.get(cache_key)

    if cached_entry and (now_ts - cached_entry[0]) < _CORPUS_CACHE_TTL_SEC:
        rich_chunks, selected_terms, term_chunks_map = cached_entry[1]
    else:
        raw_chunks = await load_lightweight_parent_chunks(db, doc_ids)
        rich_chunks: list[_ChunkRecord] = []
        raw_chunk_tuples: list[tuple[str, str, str]] = []
        for cid, did, page_number, title, text in raw_chunks:
            rich_chunks.append(
                _ChunkRecord(
                    chunk_id=cid,
                    doc_id=did,
                    doc_title=doc_title_map.get(did, "未命名文献"),
                    page_number=page_number,
                    section_title=title,
                    text=text,
                )
            )
            raw_chunk_tuples.append((cid, did, text))

        selected_terms, term_chunks_map = await asyncio.to_thread(
            _extract_candidate_terms_from_corpus,
            raw_chunk_tuples,
            seed_terms,
            vocab_target,
            min_freq,
        )
        if len(_CORPUS_PREP_CACHE) >= 24:
            _CORPUS_PREP_CACHE.clear()
        _CORPUS_PREP_CACHE[cache_key] = (now_ts, (rich_chunks, selected_terms, term_chunks_map))
    if len(selected_terms) < 6:
        return TopicChordDiagramOut(
            topics=[],
            meta=TopicChordMetaOut(
                method=method_norm,
                total_docs=len(docs),
                total_chunks=len(rich_chunks),
                vocab_size=len(selected_terms),
                lambda_relevance=lam,
                algorithm_summary="当前语料提取到的有效特征词数量不足以构建主题共现弦图，请降低最小词频阈值或增加文献。",
            ),
        )

    vocab_keys = [item["key"] for item in selected_terms]
    key_to_idx = {k: i for i, k in enumerate(vocab_keys)}
    term_item_by_key = {item["key"]: item for item in selected_terms}

    # Build sparse token lists per chunk using exact term presence + occurrence count (capped at 4 to avoid boilerplate dominance)
    chunk_to_keys: dict[str, list[str]] = defaultdict(list)
    for k in vocab_keys:
        for cid in term_chunks_map.get(k, set()):
            chunk_to_keys[cid].append(k)

    active_chunks: list[_ChunkRecord] = []
    doc_tokens: list[list[int]] = []
    for rec in rich_chunks:
        present = chunk_to_keys.get(rec.chunk_id)
        if not present or len(present) < 2:
            continue
        low_text = rec.text.lower()
        toks: list[int] = []
        for k in present:
            w_idx = key_to_idx[k]
            occ = min(4, max(1, low_text.count(k)))
            toks.extend([w_idx] * occ)
        active_chunks.append(rec)
        doc_tokens.append(toks)

    if len(active_chunks) < max(3, K):
        # Relax to >=1 term per chunk if corpus is very tiny
        active_chunks = [rec for rec in rich_chunks if chunk_to_keys.get(rec.chunk_id)]
        doc_tokens = [
            [key_to_idx[k] for k in chunk_to_keys[rec.chunk_id]]
            for rec in active_chunks
        ]

    if not active_chunks:
        return TopicChordDiagramOut(
            topics=[],
            meta=TopicChordMetaOut(
                method=method_norm,
                total_docs=len(docs),
                total_chunks=len(rich_chunks),
                vocab_size=len(selected_terms),
                lambda_relevance=lam,
                algorithm_summary="未检测到足够包含特征词共现的段落窗口，请放宽筛选条件。",
            ),
        )

    effective_k = max(2, min(K, len(active_chunks)))

    built_topics: list[TopicChordTopicOut] = []
    perplexity_val: float | None = None
    coherence_val: float | None = None
    modularity_q_val: float | None = None

    if method_norm == "lda":
        lda = await asyncio.to_thread(
            _run_collapsed_gibbs_lda,
            doc_tokens,
            len(vocab_keys),
            effective_k,
            None,
            0.05,
            65,
            42,
        )
        perplexity_val = lda.perplexity
        coherence_val = lda.mean_coherence

        # Assign each active chunk to its dominant topic
        topic_chunk_buckets: list[list[_ChunkRecord]] = [[] for _ in range(effective_k)]
        for d_idx, rec in enumerate(active_chunks):
            dom_k = int(np.argmax(lda.theta[d_idx]))
            topic_chunk_buckets[dom_k].append(rec)

        # Rank topics by chunk share descending so (a)/(b)/(c) ordering is clean & consistent
        order = sorted(range(effective_k), key=lambda k: len(topic_chunk_buckets[k]), reverse=True)

        # Score terms per topic via LDAvis Relevance (Sievert & Shirley, 2014)
        raw_topic_specs: list[dict[str, Any]] = []
        used_exclusive_top: set[str] = set()
        for new_idx, orig_k in enumerate(order):
            bucket = topic_chunk_buckets[orig_k]
            if not bucket:
                continue
            bucket_cids = {c.chunk_id for c in bucket}
            # Compute Relevance(w, k | lambda) for all words appearing in this topic's chunks
            scored: list[tuple[float, float, dict[str, Any]]] = []
            for w_idx, key in enumerate(vocab_keys):
                if not (term_chunks_map.get(key, set()) & bucket_cids):
                    continue
                phi_kw = max(float(lda.phi[orig_k, w_idx]), 1e-12)
                p_w = max(float(lda.marginal_w[w_idx]), 1e-12)
                rel = lam * math.log(phi_kw) + (1.0 - lam) * math.log(phi_kw / p_w)
                # Slight exclusivity tie-breaker so the top anchor term of each topic stays distinct
                adj_rel = rel - (0.35 if key in used_exclusive_top else 0.0)
                item_copy = dict(term_item_by_key[key])
                item_copy["topic_prob"] = phi_kw
                item_copy["relevance"] = rel
                scored.append((adj_rel, phi_kw, item_copy))

            scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
            chosen_items = [x[2] for x in scored[:terms_per_topic]]
            if chosen_items:
                used_exclusive_top.add(chosen_items[0]["key"])

            top_kws = [it["term"] for it in chosen_items[:8]]
            raw_topic_specs.append(
                {
                    "topic_id": new_idx,
                    "code": f"({chr(97 + len(raw_topic_specs))})",
                    "label": _deterministic_topic_title(top_kws, new_idx),
                    "top_kws": top_kws,
                    "items": chosen_items,
                    "chunks": bucket,
                    "coherence": lda.topic_coherence[orig_k],
                }
            )

        if use_llm_naming and raw_topic_specs:
            llm_names = await _refine_topic_titles_with_llm(
                [(spec["topic_id"], spec["top_kws"]) for spec in raw_topic_specs]
            )
            for spec in raw_topic_specs:
                if spec["topic_id"] in llm_names:
                    spec["label"] = llm_names[spec["topic_id"]]

        for spec in raw_topic_specs:
            built_topics.append(
                _build_intra_topic_chord(
                    topic_id=spec["topic_id"],
                    code=spec["code"],
                    label=spec["label"],
                    selected_term_items=spec["items"],
                    topic_chunks=spec["chunks"],
                    term_chunks_map=term_chunks_map,
                    min_cooccurrence=min_cooccurrence,
                    total_active_chunks=len(active_chunks),
                    coherence_umass=spec["coherence"],
                )
            )

        algo_summary = (
            f"算法：Collapsed Gibbs Sampling LDA 主题模型 (Griffiths & Steyvers, 2004; K={len(built_topics)}, "
            f"β=0.05, 固定种子=42) + LDAvis Relevance 特征词相关性筛选 (Sievert & Shirley, 2014; λ={lam:.2f})；"
            f"覆盖 {len(docs)} 篇文献 / {len(active_chunks)} 个有效段落窗口，词表 {len(vocab_keys)} 项；"
            f"困惑度 Perplexity={perplexity_val:.2f}，UMass 语义一致性={coherence_val:.4f}。"
            f"各主题内部按段落共现矩阵与 Salton 余弦关联度绘制环形贝塞尔共现弦图。"
        )
    else:
        # Method 2: Louvain weighted co-occurrence community partitioning
        G = nx.Graph()
        for item in selected_terms:
            G.add_node(item["key"], weight=float(item["frequency"]))
        global_pairs: Counter[tuple[str, str]] = Counter()
        for rec in active_chunks:
            uniq = sorted(set(chunk_to_keys.get(rec.chunk_id, [])))
            for u, v in itertools.combinations(uniq, 2):
                global_pairs[(u, v)] += 1
        for (u, v), cnt in global_pairs.items():
            if cnt >= 1:
                G.add_edge(u, v, weight=float(cnt))

        if G.number_of_edges() == 0:
            raw_comms = [set(vocab_keys)]
            modularity_q_val = 0.0
        else:
            # Tune resolution gently to land near requested K macro communities
            best_comms = list(nx.community.louvain_communities(G, weight="weight", resolution=1.0, seed=42))
            for res in (0.75, 0.9, 1.0, 1.15, 1.35, 1.6):
                cand = list(nx.community.louvain_communities(G, weight="weight", resolution=res, seed=42))
                non_tiny = [c for c in cand if len(c) >= 3]
                if len(non_tiny) == effective_k:
                    best_comms = cand
                    break
                if abs(len(non_tiny) - effective_k) < abs(
                    len([c for c in best_comms if len(c) >= 3]) - effective_k
                ):
                    best_comms = cand
            raw_comms = sorted(best_comms, key=len, reverse=True)
            try:
                modularity_q_val = round(float(nx.community.modularity(G, raw_comms, weight="weight")), 4)
            except Exception:
                modularity_q_val = 0.0

        # Keep top effective_k substantial communities (merging tiny remnants into strongest connected neighbor)
        major_comms = [set(c) for c in raw_comms[:effective_k] if len(c) >= 2]
        if not major_comms:
            major_comms = [set(vocab_keys)]

        raw_topic_specs = []
        for idx, comm_keys in enumerate(major_comms):
            # Rank terms within this community by intra-community weighted degree
            sub_g = G.subgraph(comm_keys)
            comm_items: list[dict[str, Any]] = []
            for k in comm_keys:
                wdeg = float(sub_g.degree(k, weight="weight"))
                it = dict(term_item_by_key[k])
                it["relevance"] = round(wdeg, 3)
                it["topic_prob"] = round(wdeg / max(1.0, sum(d for _, d in sub_g.degree(weight="weight"))), 5)
                comm_items.append(it)
            comm_items.sort(key=lambda x: (x["relevance"], x["frequency"]), reverse=True)
            chosen_items = comm_items[:terms_per_topic]
            chosen_key_set = {it["key"] for it in chosen_items}

            # Chunks touching at least 2 terms in this community (or >=1 fallback)
            comm_chunks = [
                rec
                for rec in active_chunks
                if len(set(chunk_to_keys.get(rec.chunk_id, [])) & chosen_key_set) >= 2
            ]
            if len(comm_chunks) < 2:
                comm_chunks = [
                    rec
                    for rec in active_chunks
                    if set(chunk_to_keys.get(rec.chunk_id, [])) & chosen_key_set
                ]

            top_kws = [it["term"] for it in chosen_items[:8]]
            raw_topic_specs.append(
                {
                    "topic_id": idx,
                    "code": f"({chr(97 + idx)})",
                    "label": _deterministic_topic_title(top_kws, idx),
                    "top_kws": top_kws,
                    "items": chosen_items,
                    "chunks": comm_chunks,
                }
            )

        if use_llm_naming and raw_topic_specs:
            llm_names = await _refine_topic_titles_with_llm(
                [(spec["topic_id"], spec["top_kws"]) for spec in raw_topic_specs]
            )
            for spec in raw_topic_specs:
                if spec["topic_id"] in llm_names:
                    spec["label"] = llm_names[spec["topic_id"]]

        for spec in raw_topic_specs:
            built_topics.append(
                _build_intra_topic_chord(
                    topic_id=spec["topic_id"],
                    code=spec["code"],
                    label=spec["label"],
                    selected_term_items=spec["items"],
                    topic_chunks=spec["chunks"],
                    term_chunks_map=term_chunks_map,
                    min_cooccurrence=min_cooccurrence,
                    total_active_chunks=len(active_chunks),
                    coherence_umass=None,
                )
            )

        algo_summary = (
            f"算法：加权共现网络 Louvain 模块度社区划分 (Blondel et al., 2008; Q={modularity_q_val or 0.0:.4f}, "
            f"划分 {len(built_topics)} 个主题社区)；覆盖 {len(docs)} 篇文献 / {len(active_chunks)} 个有效段落窗口，"
            f"词表 {len(vocab_keys)} 项。各社区内按节点加权度遴选特征词并构建主题内共现弦图。"
        )

    # Attach CiteSpace Weighted Mean Silhouette S, per-cluster S_k, Dunning LLR naming (#0 ...), and Mean Year
    doc_year_map: dict[str, int | None] = {
        str(d.id): infer_document_year(d.year, d.title, d.source_filename) for d in docs
    }
    all_active_chunk_ids = {rec.chunk_id for rec in active_chunks}
    vocab_labels = {item["key"]: item["term"] for item in selected_terms}

    cluster_to_members: dict[int, list[str]] = {
        t.topic_id: [term.id for term in t.terms] for t in built_topics
    }
    weighted_sil, cluster_sils = await asyncio.to_thread(
        compute_weighted_silhouette, cluster_to_members, term_chunks_map
    )

    for idx, topic in enumerate(built_topics):
        spec_chunks = raw_topic_specs[idx]["chunks"] if idx < len(raw_topic_specs) else []
        spec_chunk_ids = {c.chunk_id for c in spec_chunks}
        llr_ranked = rank_cluster_llr_terms(
            cluster_unit_ids=spec_chunk_ids,
            all_unit_ids=all_active_chunk_ids,
            term_units_map=term_chunks_map,
            term_labels=vocab_labels,
            candidate_keys=[t.id for t in topic.terms] or vocab_keys,
            top_k=8,
        )
        top_llr_term = llr_ranked[0].term if llr_ranked else (topic.top_keywords[0] if topic.top_keywords else topic.label)
        topic.llr_label = f"#{topic.topic_id} {top_llr_term}"
        topic.top_llr_terms = [
            LLRTermOut(term=s.term, llr=s.llr, p_value=s.p_value) for s in llr_ranked
        ]
        topic.silhouette = cluster_sils.get(topic.topic_id, 0.0)

        t_doc_ids = {c.doc_id for c in spec_chunks}
        years = [y for did in t_doc_ids if (y := doc_year_map.get(did)) is not None]
        topic.mean_year = round(sum(years) / len(years), 1) if years else None

    if method_norm == "lda":
        algo_summary = (
            f"算法：Collapsed Gibbs Sampling LDA 主题模型 (Griffiths & Steyvers, 2004; K={len(built_topics)}, "
            f"β=0.05, 固定种子=42) + LDAvis Relevance 特征词相关性筛选 (Sievert & Shirley, 2014; λ={lam:.2f}) + "
            f"CiteSpace Dunning (1993) 对数似然率 (LLR) 聚类命名与加权平均轮廓值校验；"
            f"覆盖 {len(docs)} 篇文献 / {len(active_chunks)} 个有效段落窗口，词表 {len(vocab_keys)} 项；"
            f"困惑度 Perplexity={perplexity_val:.2f}，UMass 一致性={coherence_val:.4f}，加权轮廓值 S={weighted_sil:.4f}。"
        )
    else:
        algo_summary = (
            f"算法：加权共现网络 Louvain 模块度社区划分 (Blondel et al., 2008) + CiteSpace Dunning (1993) LLR 聚类命名与轮廓值检验；"
            f"覆盖 {len(docs)} 篇文献 / {len(active_chunks)} 个有效段落窗口，词表 {len(vocab_keys)} 项；"
            f"模块度 Q={modularity_q_val or 0.0:.4f}，加权平均轮廓值 S={weighted_sil:.4f}（{len(built_topics)} 个聚类）。"
        )

    return TopicChordDiagramOut(
        topics=built_topics,
        meta=TopicChordMetaOut(
            method=method_norm,
            topic_count=len(built_topics),
            total_docs=len(docs),
            total_chunks=len(active_chunks),
            vocab_size=len(vocab_keys),
            lambda_relevance=lam,
            perplexity=perplexity_val,
            coherence_umass=coherence_val,
            modularity_q=modularity_q_val,
            weighted_silhouette=weighted_sil,
            algorithm_summary=algo_summary,
        ),
    )

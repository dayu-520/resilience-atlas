from __future__ import annotations

import asyncio
import logging
import math
import re
import uuid
from collections import Counter
from collections.abc import Sequence
from typing import Any

import httpx
from sqlalchemy import and_, cast, func, or_, select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

try:
    from pgvector.sqlalchemy import Vector as _PgVector
except ImportError:  # pragma: no cover
    _PgVector = None

from ..config import settings
from ..llm import EmbeddingClient, _shared_http_client, get_embedding_client
from ..models import Document, DocumentChunk
from ..schemas import LiteratureCitation
from ..telemetry import record_call, record_count
from .chunking import _extract_centered_parent_window, format_chunk_context_header
from .evidence import _doc_ref_matches
from .lexical import _extract_query_phrases, _fold_latin_diacritics, tokenize_bilingual
from .lexical_index import TABLE_SEPARATOR, LexicalQuery, LexicalShard, ShardCache, axis_text
from .query_plan import (
    build_query_plan,
    extract_exact_refs,
    retrieval_topic,
    wants_measurement,
    wants_multiple_documents,
    wants_tables,
)
from .scope import build_document_visibility_conditions, compute_document_version_tag

logger = logging.getLogger(__name__)

_FIGURE_INTENT_RE = re.compile(
    r"(?:哪[张幅个]?图|插图|流程图|架构图|示意图|框架图|模型图|路线图|图\s*\d+|如图|见图|\bfig(?:ure)?s?\.?\s*\d*|\bdiagram\b|\bflowchart\b)",
    re.IGNORECASE,
)
_EXACT_CLAUSE_OR_CODE_RE = re.compile(
    r"(?:第[一二三四五六七八九十百千0-9]+条|\b(?:gb/?t|db\d+|t/|mh/t|auc|rmse|mae|f1)\b|\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two numeric vectors safely."""
    if len(vec_a) == 0 or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        fa = float(a)
        fb = float(b)
        dot += fa * fb
        norm_a += fa * fa
        norm_b += fb * fb
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def reciprocal_rank_fusion[T](
    rankings: Sequence[Sequence[tuple[T, float]]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> list[tuple[T, float]]:
    """
    Combine multiple ranked lists [(item_key, score), ...] using Reciprocal Rank Fusion (RRF).
    """
    if not rankings:
        return []
    effective_weights = list(weights) if weights is not None else [1.0] * len(rankings)
    fused_scores: dict[T, float] = {}

    for ranking, weight in zip(rankings, effective_weights):
        for rank, (item_key, _raw_score) in enumerate(ranking, start=1):
            fused_scores[item_key] = fused_scores.get(item_key, 0.0) + (weight / (k + rank))

    return sorted(fused_scores.items(), key=lambda pair: pair[1], reverse=True)


def interleave_subquery_top_hits[T](
    reranked: list[tuple[T, float]],
    subquery_rankings: Sequence[Sequence[tuple[T, float]]],
    *,
    per_subquery_slots: int = 1,
    top_k: int = 10,
) -> list[tuple[T, float]]:
    """Ensure multi-hop / multi-entity subqueries each retain their top hit(s) within top_k.

    Without round-robin protection, one dominant entity can fill ranks 1..5 in global RRF/rerank
    and push the second hop's #1 hit past top_k.
    """
    if len(subquery_rankings) <= 1 or not reranked:
        return reranked[:top_k]
    score_by_id = dict(reranked)
    guaranteed: list[T] = []
    seen_g: set[T] = set()
    # Focus on decomposed subqueries (indices 1..N); if only 2 rankings exist, include index 0 too.
    hop_rankings = subquery_rankings[1:] if len(subquery_rankings) >= 3 else subquery_rankings
    for depth in range(per_subquery_slots):
        for ranking in hop_rankings:
            if depth < len(ranking):
                cid = ranking[depth][0]
                if cid in score_by_id and cid not in seen_g:
                    seen_g.add(cid)
                    guaranteed.append(cid)
    if not guaranteed:
        return reranked[:top_k]
    # Place top global hit first, then interleave guaranteed hop hits, then remaining reranked items.
    merged: list[tuple[T, float]] = []
    seen: set[T] = set()

    def _push(cid: T) -> None:
        if cid not in seen and cid in score_by_id:
            seen.add(cid)
            merged.append((cid, score_by_id[cid]))

    _push(reranked[0][0])
    for cid in guaranteed:
        _push(cid)
    for cid, _ in reranked:
        _push(cid)
        if len(merged) >= top_k:
            break
    return merged[:top_k]


_BRIDGE_CLAUSE_RE = re.compile(
    r"(?:\b(?:who|which|that|where|whose|aside\s+from|besides|portrayed|recruited|written\s+by|directed\s+by|"
    r"designed\s+to|administration\s+of|home\s+games|founded\s+in)\b|其中|该文|上述|所指|其所在)",
    re.IGNORECASE,
)


_EN_COMPARISON_GUARD_RE = re.compile(
    r"^\s*(?:were|are|do|did)\s+.+\b(?:and|or)\b.+\b(?:both|same)\b",
    re.IGNORECASE,
)


def expand_multihop_bridge_hits[T](
    query: str,
    ranked: list[tuple[T, float]],
    corpus_items: dict[T, tuple[str, str]],
    *,
    top_k: int = 5,
    max_bridge_docs: int = 2,
) -> list[tuple[T, float]]:
    """Domain-agnostic zero-LLM 2-hop bridge entity/title expansion.

    When a non-comparison query retrieves Hop-1 documents whose text explicitly mentions
    the title of another corpus document (e.g., Wikipedia entity links, cited paper titles,
    or cross-referenced policy standards), elevate the best novel bridge document(s)
    into Top-K while preserving the Top-2 Hop-1 hits.
    """
    if not ranked or len(corpus_items) < 3 or _EN_COMPARISON_GUARD_RE.search(query or ""):
        return ranked[:top_k]

    top_hop1_ids = [cid for cid, _ in ranked[:3] if cid in corpus_items]
    if not top_hop1_ids:
        return ranked[:top_k]

    hop1_texts = [_fold_latin_diacritics(corpus_items[cid][1]).casefold() for cid in top_hop1_ids]
    hop1_low = "\n".join(hop1_texts)
    q_low = _fold_latin_diacritics(query or "").casefold()
    q_tokens = set(tokenize_bilingual(query, for_query=True))

    already_top2 = set(top_hop1_ids[:2])
    linked: list[tuple[float, T]] = []
    for cid, (title, content) in corpus_items.items():
        if cid in already_top2:
            continue
        raw_t = (title or "").strip()
        base_t = re.sub(r"\s*\([^)]{1,32}\)\s*$", "", raw_t).strip()
        if len(base_t) < 4:
            continue
        norm_t = _fold_latin_diacritics(base_t).casefold()
        if norm_t.isascii():
            hit = bool(re.search(r"(?<![a-z0-9])" + re.escape(norm_t) + r"(?![a-z0-9])", hop1_low))
        else:
            hit = norm_t in hop1_low
        if not hit:
            continue
        # Novelty signal: true 2-hop bridge entities (e.g. 'Shirley Temple', 'Richard Nixon',
        # 'Front Row', 'Adriana Trigiani') are mentioned in Hop-1 while NOT already named in the question!
        title_tokens = set(tokenize_bilingual(base_t, for_query=True))
        title_already_in_q = bool(title_tokens) and len(title_tokens & q_tokens) / len(title_tokens) >= 0.75
        novelty_bonus = 0.0 if (norm_t in q_low or title_already_in_q) else 3.5
        in_rank1 = 2.0 if norm_t in hop1_texts[0] else (1.0 if len(hop1_texts) > 1 and norm_t in hop1_texts[1] else 0.3)
        doc_tokens = set(tokenize_bilingual(content, for_query=False))
        ctx_overlap = min(4, len(q_tokens & doc_tokens)) * 0.6
        linked.append((novelty_bonus + in_rank1 + ctx_overlap + len(base_t) * 0.01, cid))

    if not linked:
        return ranked[:top_k]

    linked.sort(key=lambda pair: pair[0], reverse=True)
    score_map = dict(ranked)
    floor_score = ranked[min(len(ranked) - 1, top_k - 1)][1]
    merged: list[tuple[T, float]] = []
    seen: set[T] = set()

    def _add(cid: T, sc: float) -> None:
        if cid not in seen:
            seen.add(cid)
            merged.append((cid, sc))

    # Preserve Hop-1 Top-2 first, then inject up to `max_bridge_docs` linked Hop-2 documents, then fill remainder
    for cid, sc in ranked[:2]:
        _add(cid, sc)
    for _prio, cid in linked[:max_bridge_docs]:
        _add(cid, score_map.get(cid, floor_score))
    for cid, sc in ranked:
        _add(cid, sc)
        if len(merged) >= top_k:
            break
    return merged[:top_k]


def _build_snippet(content: str, max_chars: int = 1000, *, is_table: bool = False) -> str:
    stripped = content.strip()
    # Ingestion already bounds table fragments at row boundaries. Never remove the
    # last row or its footnote when creating a citation from one such fragment.
    if is_table or TABLE_SEPARATOR.search(stripped) or (stripped.startswith("|") and "\n|" in stripped):
        return stripped
    if stripped.startswith("### [插图索引]"):
        rich_cap = max(max_chars, 2200)
        if len(stripped) <= rich_cap:
            return stripped
        return stripped[:rich_cap].rstrip() + "\n…"
    compact = re.sub(r"\s+", " ", stripped)
    if len(compact) <= max_chars:
        return compact
    return compact[:max_chars].rstrip() + "…"


async def _call_external_rerank(query: str, passages: list[str]) -> list[float] | None:
    """Call standard `/rerank` endpoint (SiliconFlow / BGE-Reranker / Jina / Cohere) when `RERANK_API_KEY` is configured."""
    if not settings.rerank_configured or not passages:
        return None
    base = settings.rerank_base_url.strip().rstrip("/")
    endpoint = base if base.endswith("/rerank") else f"{base}/rerank"
    payload = {
        "model": settings.rerank_model,
        "query": query,
        "documents": passages,
        "top_n": len(passages),
    }
    headers = {
        "Authorization": f"Bearer {settings.rerank_api_key.strip()}",
        "Content-Type": "application/json",
    }
    try:
        async with _shared_http_client() as client:
            record_call("rerank")
            resp = await client.post(
                endpoint,
                json=payload,
                headers=headers,
                timeout=max(5, int(settings.rerank_timeout_seconds)),
            )
            resp.raise_for_status()
            data = resp.json()
        results = data.get("results") or data.get("data") or []
        scores = [math.nan] * len(passages)
        for item in results:
            idx = item.get("index")
            sc = item.get("relevance_score", item.get("score"))
            if isinstance(idx, int) and 0 <= idx < len(passages) and sc is not None:
                scores[idx] = float(sc)
        if not all(map(math.isfinite, scores)):
            return None
        # Calibrate raw-logit rerankers (e.g. TEI / vLLM returning values outside [0, 1]) via sigmoid
        # so score blending and grade thresholds remain well-calibrated across providers.
        if any(sc < 0.0 or sc > 1.0 for sc in scores):
            scores = [1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, sc)))) for sc in scores]
        return scores
    except (httpx.HTTPError, OSError, RuntimeError, ValueError, TypeError, AttributeError) as exc:
        logger.warning("外部 Rerank API 调用失败，回退内置学术精排器: %s", type(exc).__name__)
        return None


def _academic_rerank_candidates(
    query: str,
    candidate_ids: list[uuid.UUID],
    base_scores: dict[uuid.UUID, float],
    by_chunk_id: dict[uuid.UUID, tuple[DocumentChunk, Document]],
    *,
    external_scores: list[float] | None = None,
    top_k: int = 6,
    preferred: Sequence[uuid.UUID] = (),
    sub_queries: Sequence[str] | None = None,
) -> list[tuple[uuid.UUID, float]]:
    """
    Built-in multi-signal academic reranker (plus optional Cross-Encoder score blending):
      - Intent alignment (`figure` / `table` / exact clause/number boost)
      - Title & section-heading match boost
      - Exact query phrase proximity boost
      - Mild same-document diversity damping so one long paper doesn't crowd out other sources
    """
    if not candidate_ids:
        return []

    wants_fig = bool(_FIGURE_INTENT_RE.search(query))
    wants_formula = bool(
        re.search(
            r"(?:公式|目标函数|约束条件|计算式|表达式|式\s*[（(]?\d|equation|formula|objective\s+function|constraint)",
            query,
            re.IGNORECASE,
        )
    )
    wants_tbl = wants_tables(query)
    wants_exact = bool(_EXACT_CLAUSE_OR_CODE_RE.search(query))
    q_phrases = _extract_query_phrases(query)
    q_terms = [t for t in tokenize_bilingual(query, for_query=True) if len(t) >= 2]
    if sub_queries:
        seen_terms = set(q_terms)
        seen_phrases = set(q_phrases)
        for sq in sub_queries[:4]:
            if sq == query:
                continue
            for t in tokenize_bilingual(sq, for_query=True):
                if len(t) >= 2 and t not in seen_terms:
                    seen_terms.add(t)
                    q_terms.append(t)
            for p in _extract_query_phrases(sq):
                if len(p) >= 2 and p not in seen_phrases:
                    seen_phrases.add(p)
                    q_phrases.append(p)

    max_base = max((base_scores.get(cid, 0.0) for cid in candidate_ids), default=1.0) or 1.0
    rescored: list[tuple[uuid.UUID, float]] = []

    for idx, cid in enumerate(candidate_ids):
        chunk, doc = by_chunk_id[cid]
        norm_base = base_scores.get(cid, 0.0) / max_base

        title_sec = _fold_latin_diacritics(f"{doc.title or ''} {chunk.section_title or ''} {chunk.figure_label or ''}").lower()
        body_lower = _fold_latin_diacritics(chunk.content or "").lower()
        full_lower = f"{title_sec}\n{body_lower}"

        bonus = 0.0
        # 1. Intent alignment boost
        if wants_fig and chunk.chunk_kind == "figure":
            bonus += 0.38
        elif wants_formula and chunk.chunk_kind == "formula":
            bonus += 0.36
        elif wants_tbl and chunk.chunk_kind == "table":
            bonus += 0.28

        # 2. Document title / section heading alignment & distinct query-term coverage
        if q_terms:
            title_hits = sum(1 for t in q_terms[:10] if t in title_sec)
            if title_hits > 0:
                bonus += min(0.28, title_hits * 0.07)
            distinct_q = list(dict.fromkeys(q_terms[:14]))
            body_coverage = sum(1 for t in distinct_q if t in full_lower) / len(distinct_q)
            bonus += 0.24 * body_coverage

        # 3. Exact phrase / numeric alignment
        if q_phrases:
            if q_phrases[0] in full_lower:
                bonus += 0.24
            else:
                sub_hits = sum(1 for p in q_phrases[1:] if p in full_lower)
                bonus += min(0.22, sub_hits * 0.08)

        if wants_exact and any(ch.isdigit() for ch in query):
            q_nums = set(re.findall(r"\d+(?:\.\d+)?", query))
            if q_nums and any(n in body_lower for n in q_nums):
                bonus += 0.16

        # 4. Strongly demote non-technical front-matter / cover pages / boilerplate sections
        #    (文档导读/前言/范围/术语和定义/资料要求/一般要求) and unsolicited figure cards unless asked.
        sec_clean = (chunk.section_title or "").strip()
        if not wants_fig and (chunk.chunk_kind == "figure" or (chunk.content or "").lstrip().startswith("### [插图索引]")):
            bonus -= 0.30
        if not re.search(r"范围|前言|目录|资料要求|规范性引用|术语|定义|发布日期|实施日期", query):
            if sec_clean and re.search(
                r"(?:文档导读|封面|前言|目次|目录|规范性引用文件|资料要求|术语和定义|术语与定义|"
                r"(?:^|\s|>)(?:\d+\s*)?(?:范围|总则|一般要求|一般规定)$)",
                sec_clean,
            ):
                bonus -= 0.40
            raw_head = (chunk.content or "")[:360]
            if re.search(r"(?:ICS\s+\d|团\s*体\s*标\s*准|地\s*方\s*标\s*准|\d{4}-\d{2}-\d{2}\s*发布|\d{4}-\d{2}-\d{2}\s*实施)", raw_head):
                bonus -= 0.45

        if external_scores is not None and idx < len(external_scores):
            final_score = 0.72 * float(external_scores[idx]) + 0.28 * (norm_base + bonus)
        else:
            final_score = norm_base + bonus

        rescored.append((cid, final_score))

    priority = {cid: i for i, cid in enumerate(preferred)}
    rescored.sort(key=lambda pair: (priority.get(pair[0], len(priority)), -pair[1]))

    # Mild diversity pass + near-duplicate chunk deduplication:
    # Avoid returning 5+ chunks from one doc AND deduplicate near-identical chunks from duplicate/draft uploads.
    selected: list[tuple[uuid.UUID, float]] = []
    deferred: list[tuple[uuid.UUID, float]] = []
    doc_counts: Counter[uuid.UUID] = Counter()
    seen_fingerprints: list[tuple[str, set[str]]] = []
    plan = build_query_plan(query)
    unique_doc_count = len({by_chunk_id[c][1].id for c, _ in rescored})
    if len(plan.target_docs) == 1 or unique_doc_count < 2:
        max_per_doc = top_k
    elif sub_queries and len(sub_queries) >= 3 and not plan.target_docs:
        max_per_doc = max(2, min(3, (top_k + 1) // 2))
    else:
        max_per_doc = max(3, (top_k + 1) // 2)

    def _is_near_duplicate(text: str) -> bool:
        norm = re.sub(r"[\s\W_]+", "", (text or "").lower())
        if len(norm) < 40:
            return False
        head = norm[:240]
        grams = {head[i : i + 4] for i in range(0, max(1, len(head) - 3))}
        for prev_head, prev_grams in seen_fingerprints:
            if head == prev_head:
                return True
            if grams and prev_grams:
                overlap = len(grams & prev_grams) / max(1, min(len(grams), len(prev_grams)))
                if overlap >= 0.86:
                    return True
        seen_fingerprints.append((head, grams))
        return False

    for cid, sc in rescored:
        chunk_obj, doc_obj = by_chunk_id[cid]
        if cid not in priority and _is_near_duplicate(chunk_obj.content or ""):
            continue
        doc_id = doc_obj.id
        if doc_counts[doc_id] < max_per_doc:
            selected.append((cid, sc))
            doc_counts[doc_id] += 1
        else:
            deferred.append((cid, sc * 0.85))
        if len(selected) >= top_k:
            break

    if len(selected) < top_k and deferred:
        selected.extend(deferred[: top_k - len(selected)])

    return selected


_INDEX = ShardCache()
_BUILD_LOCK = asyncio.Lock()


def _index_key(engine: Any, workspace_id: uuid.UUID, doc: Any) -> tuple:
    return (
        engine, workspace_id, doc.id, doc.index_revision, doc.content_sha256,
        doc.updated_at, doc.chunk_count, doc.title, doc.year,
    )


def _chunk_text(doc: Any, chunk: Any) -> str:
    header = format_chunk_context_header(doc.title or "", doc.year, chunk.section_title, chunk.page_number)
    return f"{header}\n{chunk.content or ''}"


def _source_hits(
    shard: LexicalShard,
    terms: set[str],
    table_refs: set[tuple[str, str]],
    prefer_tables: bool,
) -> list[uuid.UUID]:
    """Find a source table and supporting prose before global top-k truncation.

    Use only the topic's postings in this visible shard. A repeated document title,
    generated figure card, or chapter heading alone cannot fill a source slot.
    """
    hits: set[int] = set()
    for term in terms:
        posting = shard.postings.get(term)
        if posting:
            hits.update(posting[::2])
    best: dict[bool, tuple[float, int]] = {}
    for i in sorted(hits):
        body = shard.texts[i].partition("\n")[2]
        if body.startswith("### [插图索引]"):
            continue
        table = bool(TABLE_SEPARATOR.search(body))
        if table_refs and not table_refs.intersection(extract_exact_refs(body)):
            continue
        # Match distinct topic terms across hard line wraps, without counting
        # repetitions or the synthetic schema description as extra evidence.
        if body.startswith("[数据表"):
            body = body.partition("\n")[2]
        body = re.sub(r"(?<=[一-龥])\s+(?=[一-龥])", "", body)
        coverage = sum(len(term) for term in terms if term in body)
        if not coverage:
            continue
        score = coverage * shard.quant[i]
        if not table:
            # An explicit quantity following the subject is stronger than a
            # qualifying predicate ("in cases with N ...") elsewhere in the text.
            for match in re.finditer(r"(?:至少|不[少低小]于|[≥≤])\s*\d|\d+\s*(?:个|架|处|座)?(?:及)?以[上下]", body):
                before = re.split(r"[,，。；;：:\n]", body[max(0, match.start() - 12):match.start()])[-1]
                if any(len(term) >= 3 and term in before for term in terms):
                    after = re.split(r"[,，。；;：:\n]", body[match.end():match.end() + 12])[0]
                    score += sum(len(term) for term in terms if term in before or term in after)
                    break
        if table not in best or score > best[table][0]:
            best[table] = (score, i)
    if not best:
        return []
    top = max(item[0] for item in best.values())
    # Do not promote an unrelated table just because the document has one.
    if prefer_tables and True in best and best[True][0] >= top * 0.4:
        return [shard.ids[best[kind][1]] for kind in (True, False) if kind in best]
    return [shard.ids[max(best.values())[1]]]


async def _indexed_rankings(
    db: AsyncSession,
    manifest: dict[uuid.UUID, Any],
    keys: dict[uuid.UUID, tuple],
    conditions: list[Any],
    queries: list[str],
    limit: int,
    query: str,
    scoped: bool,
) -> tuple[list[list[tuple[uuid.UUID, float]]], list[uuid.UUID]]:
    requests = [LexicalQuery(q) for q in queries]
    order = {doc_id: i for i, doc_id in enumerate(manifest)}
    plan = build_query_plan(query)
    prefer_tables = wants_tables(query)
    targets = list(dict.fromkeys(
        doc.id for name in plan.target_docs for doc in manifest.values()
        if _doc_ref_matches(name, doc.title)
    ))
    if not plan.target_docs and scoped and len(manifest) <= 8 and (
        prefer_tables or wants_multiple_documents(query)
    ):
        targets = list(manifest)
    target_ids = set(targets[:8]) if prefer_tables or len(targets) > 1 else set()
    topic = retrieval_topic(query)
    terms = {t for t in tokenize_bilingual(topic, for_query=True) if len(t) >= 2}
    table_refs = {ref for ref in plan.exact_refs if ref[0] == "表"}
    terms.update(num for _, num in table_refs)
    per_source: dict[uuid.UUID, list[uuid.UUID]] = {}
    # A number or comparison can be answered by a cell even without the word
    # "table". Require a populated intersection before preferring it over prose.
    direct = prefer_tables or (
        not plan.exact_refs and not _FIGURE_INTENT_RE.search(query) and wants_measurement(query)
    )
    axis_query = axis_text(topic)
    table_ids = {num for _, num in table_refs}
    eligible = set(targets) if plan.target_docs else None
    row_hits: list[tuple[int, uuid.UUID, uuid.UUID]] = []

    def consume(doc_id, shard):
        for request in requests:
            request.consume(order[doc_id], shard)
        if doc_id in target_ids and terms:
            per_source[doc_id] = _source_hits(shard, terms, table_refs, prefer_tables)
        if direct and shard.tables and (eligible is None or doc_id in eligible):
            scores = shard.tables.matches(axis_query, table_ids)
            for idx in sorted(scores, key=lambda i: (-scores[i], i))[:4]:
                row_hits.append((scores[idx], doc_id, shard.ids[idx]))

    def read_cached(doc_ids):
        missing = []
        for doc_id in doc_ids:
            shard = _INDEX.get(keys[doc_id])
            if shard is None:
                missing.append(doc_id)
            else:
                consume(doc_id, shard)
        return missing

    async def build(doc_ids):
        # Stream only missing children. Publish a shard only after its last row.
        stmt = (
            select(DocumentChunk.id, DocumentChunk.document_id, DocumentChunk.section_title,
                   DocumentChunk.page_number, DocumentChunk.content, Document.index_revision)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(*conditions, DocumentChunk.document_id.in_(doc_ids))
            .order_by(DocumentChunk.document_id, DocumentChunk.chunk_index, DocumentChunk.id)
            .execution_options(yield_per=256)
        )
        current = None
        shard = None

        def publish():
            if current is not None and shard is not None:
                _INDEX.put(keys[current], shard)
                consume(current, shard)

        def add_rows(rows):
            nonlocal current, shard
            for row in rows:
                doc = manifest[row.document_id]
                if doc.index_revision != row.index_revision:
                    continue
                if current != row.document_id:
                    publish()
                    current, shard = row.document_id, LexicalShard()
                shard.add(row.id, _chunk_text(doc, row))

        result = await db.stream(stmt)
        try:
            async for rows in result.partitions(256):
                record_count("lexical_index_rows", len(rows))
                await asyncio.to_thread(add_rows, rows)
            await asyncio.to_thread(publish)
        finally:
            await result.close()

    missing = await asyncio.to_thread(read_cached, manifest)
    if missing:
        # Coalesce concurrent misses. Hot scopes never wait for another scope to build.
        async with _BUILD_LOCK:
            missing = await asyncio.to_thread(read_cached, missing)
            for start in range(0, len(missing), 500):
                await build(missing[start:start + 500])
    record_count("lexical_index_hits", len(manifest) - len(missing))
    record_count("lexical_index_misses", len(missing))
    rankings = await asyncio.to_thread(lambda: [request.rank(limit) for request in requests])
    protected = [
        per_source[doc_id][depth]
        for depth in range(2) for doc_id in targets
        if len(per_source.get(doc_id, [])) > depth
    ]
    if row_hits:
        ranks = {cid: i for i, (cid, _) in enumerate(rankings[0])}
        row_hits.sort(key=lambda hit: (-hit[0], ranks.get(hit[2], limit), order[hit[1]]))
        # Cover distinct sources before spending extra slots on another piece
        # of the same long table. Caption-only matches must not replace rows.
        first: dict[uuid.UUID, uuid.UUID] = {}
        more = []
        for score, doc_id, cid in row_hits:
            if score == 1 and (row_hits[0][0] > 1 or protected):
                continue
            if doc_id in first:
                more.append(cid)
            else:
                first[doc_id] = cid
        preferred_rows = [*first.values(), *more][:8]
        protected = list(dict.fromkeys([*preferred_rows, *protected]))[:16]
    return rankings, protected


async def _vector_rankings(
    db: AsyncSession, conditions: list[Any], model: str, vectors: list[list[float]], limit: int,
) -> list[list[tuple[uuid.UUID, float]]]:
    filters = [*conditions, Document.embedding_model == model, DocumentChunk.embedding.is_not(None)]
    bind = db.get_bind()
    if bind is None or bind.dialect.name != "postgresql" or _PgVector is None:
        # Portable test/development path. Don't select body text to compute cosine.
        stmt = (
            select(DocumentChunk.id, DocumentChunk.embedding)
            .join(Document, DocumentChunk.document_id == Document.id).where(*filters)
        )
        rows = (await db.execute(stmt)).all()
        rankings = []
        for vector in vectors:
            sims = [(cid, cosine_similarity(vector, emb)) for cid, emb in rows]
            rankings.append(sorted((p for p in sims if p[1] > 0), key=lambda p: -p[1])[:limit])
        return rankings

    rankings = []
    # A pgvector error must not abort subsequent lexical reads in the outer transaction.
    async with db.begin_nested():
        for vector in vectors:
            embedding = DocumentChunk.embedding
            if len(vector) == 1024:
                embedding = cast(embedding, _PgVector(1024))
            distance = embedding.cosine_distance(vector).label("dist")
            stmt = (
                select(DocumentChunk.id, distance)
                .join(Document, DocumentChunk.document_id == Document.id)
                .where(*filters, func.vector_dims(DocumentChunk.embedding) == len(vector))
                .order_by(distance.asc()).limit(limit)
            )
            rows = (await db.execute(stmt)).all()
            rankings.append([(cid, 1.0 - float(dist)) for cid, dist in rows
                             if dist is not None and float(dist) < 1.0])
    return rankings


async def _search_literature_chunks_internal(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    query: str,
    project_id: uuid.UUID | None = None,
    scope_doc_ids: list[uuid.UUID] | None = None,
    top_k: int = 10,
    embedding_client: EmbeddingClient | None = None,
    viewer_user_id: uuid.UUID | None = None,
    include_unapproved: bool = False,
    precomputed_query_vector: list[float] | None = None,
    sub_queries: list[str] | None = None,
) -> tuple[list[LiteratureCitation], str, list[float] | None]:
    """Retrieve authorized IDs, merge subqueries, hydrate and rerank one bounded pool."""
    cleaned_query = query.strip()
    if not cleaned_query or top_k <= 0:
        return [], "lexical", None
    queries = sub_queries or [cleaned_query]
    visibility = build_document_visibility_conditions(
        workspace_id, project_id=project_id, scope_doc_ids=scope_doc_ids,
        viewer_user_id=viewer_user_id, include_unapproved=include_unapproved, ready_only=True,
    )
    base_conditions = [
        DocumentChunk.workspace_id == workspace_id,
        or_(DocumentChunk.chunk_level == "child", DocumentChunk.chunk_level.is_(None)),
        *visibility,
    ]
    stmt = (
        select(Document.id, Document.title, Document.year, Document.updated_at,
               Document.index_revision, Document.content_sha256, Document.chunk_count,
               Document.embedding_model)
        .where(*visibility).order_by(Document.id)
    )
    manifest = {doc.id: doc for doc in (await db.execute(stmt)).all()}
    if not manifest:
        return [], "lexical", None
    bind = db.get_bind()
    engine = getattr(bind, "engine", bind)
    keys = {doc.id: _index_key(engine, workspace_id, doc) for doc in manifest.values()}
    recall_k = max(30, top_k * 3)
    client = embedding_client or get_embedding_client()
    model = getattr(client, "model", None)

    async def embed():
        if not model or not any(doc.embedding_model == model for doc in manifest.values()):
            return None
        if precomputed_query_vector and len(queries) == 1:
            return [precomputed_query_vector]
        if client.is_configured:
            try:
                vectors = await client.embed_texts(queries)
                if vectors and len(vectors) == len(queries) and all(vectors):
                    return vectors
            except (httpx.HTTPError, OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError) as exc:
                logger.warning("查询向量化失败，回退词法检索: %s", type(exc).__name__)
        return None

    (lexical, preferred), vectors = await asyncio.gather(
        _indexed_rankings(db, manifest, keys, base_conditions, queries, recall_k,
                          cleaned_query, scope_doc_ids is not None), embed()
    )
    q_vec = vectors[0] if vectors else None
    retrieval_mode = "lexical"
    if vectors:
        try:
            semantic = await _vector_rankings(db, base_conditions, model, vectors, recall_k)
        except (SQLAlchemyError, OSError, RuntimeError, ValueError, TypeError) as exc:
            logger.warning("向量检索失败，回退词法检索: %s", type(exc).__name__)
        else:
            for i, vec_hits in enumerate(semantic):
                if vec_hits:
                    exact = wants_tables(queries[i]) or any(pattern.search(queries[i]) for pattern in (
                        _EXACT_CLAUSE_OR_CODE_RE, _FIGURE_INTENT_RE,
                    ))
                    lexical[i] = reciprocal_rank_fusion(
                        [vec_hits, lexical[i]], weights=[0.45, 0.55] if exact else [0.65, 0.35]
                    )[:recall_k]
                    retrieval_mode = "hybrid"

    fused = lexical[0] if len(queries) == 1 else reciprocal_rank_fusion(lexical)
    already_ranked = {cid for cid, _ in fused}
    floor = fused[-1][1] if fused else 1.0
    fused.extend((cid, floor) for cid in preferred if cid not in already_ranked)
    if not fused:
        return [], retrieval_mode, q_vec
    # Reserve two slots per subquery before filling the rest by global RRF.
    protected = dict.fromkeys(cid for ranking in lexical for cid, _ in ranking[:2])
    chosen = dict.fromkeys([*preferred, *protected, *(cid for cid, _ in fused)])
    pool = set(list(chosen)[:recall_k])
    stmt = (
        select(DocumentChunk, Document)
        .join(Document, DocumentChunk.document_id == Document.id)
        .where(*base_conditions, DocumentChunk.id.in_(pool))
        .options(defer(DocumentChunk.embedding))
        .execution_options(populate_existing=True)
    )
    rows = (await db.execute(stmt)).all()
    record_count("retrieval_candidate_rows", len(rows))
    by_chunk_id = {
        chunk.id: (chunk, doc) for chunk, doc in rows
        if keys.get(doc.id) == _index_key(engine, workspace_id, doc)
    }
    candidates = {cid: score for cid, score in fused if cid in by_chunk_id}
    if not candidates:
        return [], retrieval_mode, q_vec
    ext_scores = None
    if settings.rerank_configured:
        passages = [
            _chunk_text(doc, chunk)[:1800]
            for chunk, doc in (by_chunk_id[cid] for cid in candidates)
        ]
        ext_scores = await _call_external_rerank(cleaned_query, passages)

    keep = top_k if len(queries) == 1 else max(top_k * 2, 20)
    final_ranked = _academic_rerank_candidates(
        cleaned_query, list(candidates), candidates, by_chunk_id,
        external_scores=ext_scores, top_k=keep, preferred=preferred, sub_queries=queries,
    )
    if len(queries) > 1:
        reranked_score_map = {cid: sc for cid, sc in final_ranked}
        # Re-order each subquery's hits by the post-rerank academic score so front-matter / cover pages /
        # terminology glossaries demoted by `_academic_rerank_candidates` are NEVER dragged back into Top-K!
        scored_sub_rankings: list[list[tuple[uuid.UUID, float]]] = []
        for ranking in lexical:
            in_pool = [
                (cid, reranked_score_map.get(cid, candidates.get(cid, 0.0) - 0.5))
                for cid, _ in ranking
                if cid in by_chunk_id
            ]
            in_pool.sort(key=lambda pair: pair[1], reverse=True)
            scored_sub_rankings.append(in_pool)
        kept = {cid for cid, _ in final_ranked}
        for sub_r in scored_sub_rankings:
            for cid, sc in sub_r[:2]:
                if cid not in kept:
                    final_ranked.append((cid, sc))
                    kept.add(cid)
        if not preferred:
            hop_slots = 2 if (len(queries) >= 3 and top_k >= 5) else 1
            final_ranked = interleave_subquery_top_hits(
                final_ranked, scored_sub_rankings, per_subquery_slots=hop_slots, top_k=len(final_ranked)
            )

    # Final cross-document near-duplicate deduplication + multi-facet per-doc cap
    deduped_ranked: list[tuple[uuid.UUID, float]] = []
    final_fps: list[tuple[str, set[str]]] = []
    final_doc_counts: Counter[uuid.UUID] = Counter()
    pref_set = set(preferred)
    plan_final = build_query_plan(cleaned_query)
    enforce_doc_cap = (len(queries) >= 3 and not plan_final.target_docs and len({by_chunk_id[c][1].id for c, _ in final_ranked}) >= 3)
    per_doc_cap = 3 if enforce_doc_cap else top_k * 2
    for cid, sc in final_ranked:
        if cid not in pref_set:
            txt = by_chunk_id[cid][0].content or ""
            norm = re.sub(r"[\s\W_]+", "", txt.lower())
            if len(norm) >= 40:
                head = norm[:260]
                grams = {head[i : i + 4] for i in range(0, max(1, len(head) - 3))}
                dup = False
                for p_head, p_grams in final_fps:
                    if head == p_head or (grams and p_grams and len(grams & p_grams) / max(1, min(len(grams), len(p_grams))) >= 0.84):
                        dup = True
                        break
                if dup:
                    continue
                final_fps.append((head, grams))
            doc_id_cur = by_chunk_id[cid][1].id
            if final_doc_counts[doc_id_cur] >= per_doc_cap:
                continue
            final_doc_counts[doc_id_cur] += 1
        deduped_ranked.append((cid, sc))
    final_ranked = deduped_ranked

    top_pairs = [by_chunk_id[cid] for cid, _score in final_ranked]
    parent_keys = {
        (chunk.document_id, chunk.parent_chunk_index)
        for chunk, _doc in top_pairs
        if chunk.parent_chunk_index is not None
    }
    parent_map: dict[tuple[uuid.UUID, int], DocumentChunk] = {}
    if parent_keys:
        parent_filters = [
            and_(DocumentChunk.document_id == doc_id, DocumentChunk.chunk_index == p_idx,
                 Document.index_revision == manifest[doc_id].index_revision)
            for doc_id, p_idx in parent_keys
        ]
        parent_rows = (
            await db.scalars(
                select(DocumentChunk)
                .join(Document, DocumentChunk.document_id == Document.id)
                .options(defer(DocumentChunk.embedding))
                .where(
                    DocumentChunk.workspace_id == workspace_id,
                    DocumentChunk.chunk_level == "parent",
                    *visibility,
                    or_(*parent_filters),
                )
            )
        ).all()
        parent_map = {(p.document_id, p.chunk_index): p for p in parent_rows}

    citations: list[LiteratureCitation] = []
    for chunk_id, score in final_ranked:
        chunk, doc = by_chunk_id[chunk_id]
        parent_ch = (
            parent_map.get((chunk.document_id, chunk.parent_chunk_index))
            if chunk.parent_chunk_index is not None
            else None
        )
        parent_ctx: str | None = None
        if (
            chunk.chunk_kind != "table"
            and parent_ch is not None
            and len(chunk.content or "") < 650
            and len(parent_ch.content or "") > len(chunk.content or "") + 60
        ):
            parent_ctx = _extract_centered_parent_window(parent_ch.content, chunk.content, max_chars=900)
        citations.append(
            LiteratureCitation(
                chunk_id=chunk.id,
                document_id=doc.id,
                document_version=compute_document_version_tag(doc),
                document_title=doc.title,
                authors=doc.authors,
                year=doc.year,
                page_number=chunk.page_number,
                section_title=chunk.section_title,
                snippet=_build_snippet(chunk.content, max_chars=1000, is_table=chunk.chunk_kind == "table"),
                score=round(float(score), 4),
                chunk_kind=chunk.chunk_kind,
                figure_label=chunk.figure_label,
                has_figure_image=bool(chunk.image_key),
                parent_context=parent_ctx,
                parent_page_start=parent_ch.page_number if parent_ch is not None else chunk.page_number,
                parent_page_end=(parent_ch.page_end or parent_ch.page_number) if parent_ch is not None else chunk.page_end,
            )
        )

    return citations, retrieval_mode, q_vec


async def search_literature_chunks(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    query: str,
    project_id: uuid.UUID | None = None,
    scope_doc_ids: list[uuid.UUID] | None = None,
    top_k: int = 10,
    embedding_client: EmbeddingClient | None = None,
    viewer_user_id: uuid.UUID | None = None,
    include_unapproved: bool = False,
) -> tuple[list[LiteratureCitation], str]:
    citations, mode, _vec = await _search_literature_chunks_internal(
        db=db,
        workspace_id=workspace_id,
        query=query,
        project_id=project_id,
        scope_doc_ids=scope_doc_ids,
        top_k=top_k,
        embedding_client=embedding_client,
        viewer_user_id=viewer_user_id,
        include_unapproved=include_unapproved,
    )
    return citations, mode

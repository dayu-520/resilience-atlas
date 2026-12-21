from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable, Sequence
from typing import Any

_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_LATIN_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_\-]*")

_EN_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "how",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "what",
        "which",
        "with",
    }
)
_ZH_STOP_CHARS = frozenset(
    {
        "的",
        "了",
        "在",
        "是",
        "和",
        "与",
        "及",
        "或",
        "也",
        "都",
        "就",
        "而",
        "对",
        "为",
        "中",
        "上",
        "下",
        "等",
        "这",
        "那",
        "个",
        "以",
        "于",
        "由",
        "被",
        "将",
        "把",
        "从",
        "到",
    }
)
_ZH_QUESTION_FILLER_RE = re.compile(
    r"(?:请问|帮我|请|能否|可以|介绍一下|总结一下|解释一下|分析一下|如何|怎么|怎样|什么是|有哪些|什么|吗|呢|？|\?)"
)
_EN_QUESTION_FILLER_RE = re.compile(
    r"\b(?:please|can\s+you|could\s+you|what\s+is|what\s+are|how\s+do|how\s+to|explain|summarize|describe|tell\s+me\s+about)\b",
    re.IGNORECASE,
)

_ZH_QUERY_STOP_NGRAMS = frozenset(
    {
        "多少",
        "什么",
        "哪些",
        "如何",
        "怎么",
        "怎样",
        "是否",
        "分别",
        "关于",
        "其中",
        "以及",
        "可以",
        "应该",
        "需要",
        "一下",
        "请问",
        "有什么",
        "是多少",
        "有哪些",
        "指的是",
        "分别是",
        "怎么样",
    }
)
_ALNUM_DETAIL_RE = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+|-[a-z0-9]+)*%?")

_QUANTITATIVE_QUERY_RE = re.compile(
    r"(?:多少|几[个天年项条次倍]|数值|参数|权重|罚款|尺寸|面积|半径|距离|比例|占比|比率|标准|最高|最低|最大|最小|平均|缩短|提高|得分|总分|评分|"
    r"\b(?:score|auc|value|rate|ratio|metric|percent|percentage|number|count|how\s+many|how\s+much|best|highest|lowest|table)\b)",
    re.IGNORECASE,
)
_QUANTITATIVE_EVIDENCE_RE = re.compile(
    r"\d+(?:\.\d+)?(?:\s*%|\s*(?:km|m|kg|t|d|h|s|kv|元|分|个|万|亿))|(?:\b0\.\d{2,}\b)",
    re.IGNORECASE,
)


def tokenize_bilingual(text: str, *, for_query: bool = False) -> list[str]:
    """
    Pure-Python bilingual tokenizer for Chinese + English academic retrieval.
    - English/numeric: preserves decimals (`0.6505`), percentages (`2.44%`), model codes (`eh216-s`, `110kv`),
      and splits compound alphanumeric identifiers for recall.
    - Chinese (CJK): 3-grams + 2-grams + filtered unigrams for strong phrase precision and recall.
    """
    lowered = text.lower()
    tokens: list[str] = []

    for match in _ALNUM_DETAIL_RE.finditer(lowered):
        word = match.group(0)
        if not word:
            continue
        if (len(word) >= 2 and word not in _EN_STOPWORDS) or word.isdigit():
            tokens.append(word)
        # Also emit sub-parts for hyphenated or letter+digit codes (e.g. `eh216-s` -> `eh216`, `110kv` -> `110`, `kv`)
        if "-" in word:
            for part in word.split("-"):
                if len(part) >= 2 and part not in _EN_STOPWORDS and part != word:
                    tokens.append(part)
        if word.endswith("%") and len(word) > 1:
            tokens.append(word[:-1])
        m_mix = re.match(r"^(\d+(?:\.\d+)?)([a-z]{1,6})$", word)
        if m_mix:
            tokens.append(m_mix.group(1))
            if len(m_mix.group(2)) >= 2:
                tokens.append(m_mix.group(2))

    for match in _CJK_RUN_RE.finditer(lowered):
        run = match.group(0)
        if len(run) == 1:
            if run not in _ZH_STOP_CHARS:
                tokens.append(run)
            continue
        # 3-grams for strong Chinese domain phrase discrimination (e.g. 飞行服务站, 通用机场, 场址比选)
        for i in range(len(run) - 2):
            tri = run[i : i + 3]
            if for_query and tri in _ZH_QUERY_STOP_NGRAMS:
                continue
            tokens.append(tri)
        # 2-grams
        for i in range(len(run) - 1):
            bi = run[i : i + 2]
            if for_query and bi in _ZH_QUERY_STOP_NGRAMS:
                continue
            tokens.append(bi)
        # Filtered unigrams
        for ch in run:
            if ch not in _ZH_STOP_CHARS:
                tokens.append(ch)

    if not tokens:
        for match in _LATIN_WORD_RE.finditer(lowered):
            tokens.append(match.group(0))
        for match in _CJK_RUN_RE.finditer(lowered):
            tokens.extend(list(match.group(0)))

    return tokens


def _default_item_text(item: Any) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        parts = [
            str(item.get("document_title") or ""),
            str(item.get("section_title") or ""),
            str(item.get("content") or ""),
        ]
        return "\n".join(p for p in parts if p)
    parts = [
        str(getattr(item, "document_title", "") or ""),
        str(getattr(item, "section_title", "") or ""),
        str(getattr(item, "content", "") or ""),
    ]
    return "\n".join(p for p in parts if p)


def _extract_query_phrases(query: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", query.strip().lower())
    if not normalized:
        return []
    phrases: list[str] = []
    if len(normalized) >= 2:
        phrases.append(normalized)
    for part in re.split(r"[\s,，;；、。！？!?\-_/]+", normalized):
        if len(part) >= 2 and part not in phrases:
            phrases.append(part)
    return phrases


def _term_weight(term: str, q_weight: int, n_docs: int, df: int) -> float:
    idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
    if any(ch.isdigit() for ch in term):
        boost = 2.2
    elif term.isascii() and len(term) >= 3:
        boost = 1.9
    elif len(term) >= 3:
        boost = 1.85
    elif len(term) == 2:
        boost = 1.25
    else:
        boost = 0.35
    return idf * boost * min(q_weight, 3)


def _phrase_boost(text_lower: str, phrases: list[str]) -> float:
    if not phrases:
        return 0.0
    boost = 2.5 if phrases[0] in text_lower else 0.0
    for phrase in phrases[1:]:
        if phrase in text_lower:
            boost += 0.9
    return boost


def _quant_factor(text_lower: str) -> float:
    num_hits = len(_QUANTITATIVE_EVIDENCE_RE.findall(text_lower))
    has_tbl = ("| ---" in text_lower) or bool(re.search(r"\btable\s+\d|表\s*[a-z0-9]", text_lower))
    if num_hits >= 3 or (has_tbl and num_hits >= 1):
        return 1.18
    return 1.06 if num_hits else 1.0


def score_lexical_chunks[T](
    query: str,
    items: Sequence[T],
    text_getter: Callable[[T], str] | None = None,
    *,
    k1: float = 1.4,
    b: float = 0.35,
) -> list[tuple[T, float]]:
    """
    Score candidate chunks against a query using tuned BM25 over bilingual tokens
    (with 3-gram & domain/numeric weighting, anti-cover-page short-chunk damping,
    quantitative-evidence alignment, and exact phrase match boost).
    Returns items with score > 0 sorted descending by score.
    """
    query_tokens = tokenize_bilingual(query, for_query=True)
    query_phrases = _extract_query_phrases(query)
    wants_quantitative = bool(_QUANTITATIVE_QUERY_RE.search(query))
    if not query_tokens or not items:
        return []

    getter = text_getter or _default_item_text
    doc_texts: list[str] = []
    doc_term_freqs: list[Counter[str]] = []
    doc_lengths: list[int] = []
    doc_freq: Counter[str] = Counter()

    for item in items:
        raw_text = getter(item)
        doc_texts.append(raw_text.lower())
        tokens = tokenize_bilingual(raw_text, for_query=False)
        tf = Counter(tokens)
        doc_term_freqs.append(tf)
        doc_lengths.append(len(tokens))
        for term in tf:
            doc_freq[term] += 1

    n_docs = len(items)
    avgdl = (sum(doc_lengths) / n_docs) if n_docs else 1.0
    if avgdl <= 0:
        avgdl = 1.0

    query_tf = Counter(query_tokens)
    scored: list[tuple[T, float]] = []

    for idx, item in enumerate(items):
        tf = doc_term_freqs[idx]
        dl = doc_lengths[idx]
        bm25 = 0.0
        for term, q_weight in query_tf.items():
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            weight = _term_weight(term, q_weight, n_docs, doc_freq[term])
            denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
            bm25 += weight * (freq * (k1 + 1.0)) / denom

        if bm25 <= 0.0:
            continue

        text_lower = doc_texts[idx]
        phrase_boost = _phrase_boost(text_lower, query_phrases)

        # Mildly damp very short chunks (e.g. cover pages / title-only headers) in large corpora
        # so they don't outrank rich body paragraphs or intact Markdown tables
        length_factor = 0.72 if (n_docs >= 10 and len(text_lower) < 220) else 1.0
        # When the query seeks quantitative metrics/parameters, prefer chunks carrying actual numeric/table evidence
        quant_factor = _quant_factor(text_lower) if wants_quantitative and n_docs >= 10 else 1.0
        total_score = (bm25 + phrase_boost) * length_factor * quant_factor
        scored.append((item, total_score))

    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored


def extract_deterministic_subqueries(question: str) -> list[str]:
    """
    Deterministic bilingual academic query expansion fallback (no LLM required).
    Strips conversational wrappers to form focused keyword queries alongside the original question.
    """
    original = re.sub(r"\s+", " ", question.strip())
    if not original:
        return []

    queries: list[str] = [original]
    stripped = _ZH_QUESTION_FILLER_RE.sub(" ", original)
    stripped = _EN_QUESTION_FILLER_RE.sub(" ", stripped)
    stripped = re.sub(r"[，,。！？!?;；：:（）\(\)\[\]《》\"'“”]+", " ", stripped)
    stripped = re.sub(r"\s+", " ", stripped).strip()

    if stripped and len(stripped) >= 2 and stripped.casefold() != original.casefold():
        queries.append(stripped)

    # Extract distinct multi-char academic phrases if the question connects multiple topics
    clause_parts = [
        part.strip()
        for part in re.split(r"(?:以及|并且|以及如何|和|与|、|\band\b|\bvs\.?\b)", stripped, flags=re.IGNORECASE)
        if len(part.strip()) >= 3
    ]
    if len(clause_parts) >= 2:
        combined = " ".join(clause_parts[:3])
        if combined.casefold() not in {q.casefold() for q in queries}:
            queries.append(combined)

    return queries[:3]

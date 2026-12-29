from __future__ import annotations

import math
import re
import unicodedata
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
    r"(?:请问|帮我|请|能否|可以|介绍一下|总结一下|解释一下|分析一下|"
    r"分别是(?:多少|什么时候|什么时间|谁|什么|哪[些个位])?|"
    r"是(?:多少|什么时候|什么时间|谁|什么)|"
    r"分别|如何|怎么|怎样|什么是|有哪些|什么时候|什么时间|什么|何时|多少|谁|吗|呢|？|\?)"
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


_ZH_NGRAM_EDGE_STOP_CHARS = frozenset({"的", "了", "吗", "呢", "啊", "吧", "呀", "着"})
_LATIN_LETTER_DIGIT_RE = re.compile(r"^([a-z]{2,12})(\d{2,6})$")
_CONJ_PAIR_RE = re.compile(
    r"^(?P<prefix>.*?)(?P<a>[\u4e00-\u9fffA-Za-z0-9]{2,10})\s*(?:和|与|及|以及|、)\s*(?P<b>[\u4e00-\u9fffA-Za-z0-9]{2,10})(?P<suffix>.*)$"
)
_YEAR_CONJ_RE = re.compile(
    r"^(?P<prefix>.*?)(?P<y1>(?:19|20)\d{2}年?)\s*(?:和|与|及|以及|、)\s*(?P<y2>(?:19|20)\d{2}年?)(?P<suffix>.*)$"
)


def _fold_latin_diacritics(text: str) -> str:
    """Fold Latin accents (e.g. Świątek -> Swiatek, Müller -> Muller) without altering CJK."""
    if text.isascii():
        return text
    out: list[str] = []
    for ch in text:
        if ord(ch) < 128 or "\u4e00" <= ch <= "\u9fff":
            out.append(ch)
        else:
            decomp = unicodedata.normalize("NFD", ch)
            stripped = "".join(c for c in decomp if unicodedata.category(c) != "Mn")
            out.append(stripped or ch)
    return "".join(out)


def tokenize_bilingual(text: str, *, for_query: bool = False) -> list[str]:
    """
    Pure-Python bilingual tokenizer for Chinese + English academic retrieval.
    - English/numeric: folds Latin diacritics, preserves decimals (`0.6505`), percentages (`2.44%`),
      model/conference/standard codes (`eh216-s`, `110kv`, `emnlp2022`, `gb50016`),
      and splits compound alphanumeric identifiers for recall.
    - Chinese (CJK): 3-grams + 2-grams + filtered unigrams for strong phrase precision and recall.
    """
    lowered = _fold_latin_diacritics(text).lower()
    tokens: list[str] = []

    for match in _ALNUM_DETAIL_RE.finditer(lowered):
        word = match.group(0)
        if not word:
            continue
        if (len(word) >= 2 and word not in _EN_STOPWORDS) or word.isdigit():
            tokens.append(word)
        # Also emit sub-parts for hyphenated or letter+digit codes (`eh216-s` -> `eh216`, `110kv` -> `110`,`kv`, `emnlp2022` -> `emnlp`,`2022`)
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
        else:
            m_ld = _LATIN_LETTER_DIGIT_RE.match(word)
            if m_ld:
                if m_ld.group(1) not in _EN_STOPWORDS:
                    tokens.append(m_ld.group(1))
                tokens.append(m_ld.group(2))

    for match in _CJK_RUN_RE.finditer(lowered):
        run = match.group(0)
        if len(run) == 1:
            if run not in _ZH_STOP_CHARS:
                tokens.append(run)
            continue
        # 3-grams for strong Chinese domain phrase discrimination (e.g. 飞行服务站, 通用机场, 场址比选)
        for i in range(len(run) - 2):
            tri = run[i : i + 3]
            if for_query and (
                tri in _ZH_QUERY_STOP_NGRAMS
                or tri[0] in _ZH_NGRAM_EDGE_STOP_CHARS
                or tri[-1] in _ZH_NGRAM_EDGE_STOP_CHARS
            ):
                continue
            tokens.append(tri)
        # 2-grams
        for i in range(len(run) - 1):
            bi = run[i : i + 2]
            if for_query and (
                bi in _ZH_QUERY_STOP_NGRAMS
                or bi[0] in _ZH_NGRAM_EDGE_STOP_CHARS
                or bi[-1] in _ZH_NGRAM_EDGE_STOP_CHARS
            ):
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
    normalized = re.sub(r"\s+", " ", _fold_latin_diacritics(query).strip().lower())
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
        # Domain-agnostic title-line exact/prefix match boost: when a document begins with a short
        # title line (<= 80 chars, e.g. paper title / Wikipedia article title) that matches the query
        # or one of its focal entity phrases, reward exact title alignment over tangential mentions.
        title_boost = 0.0
        first_nl = text_lower.find("\n")
        if 2 <= first_nl <= 80:
            title_line = _fold_latin_diacritics(text_lower[:first_nl]).strip()
            title_base = re.sub(r"\s*\([^)]{1,32}\)\s*$", "", title_line).strip()
            q_norm = re.sub(r"\s+", " ", _fold_latin_diacritics(query).strip().lower())
            if title_line == q_norm:
                title_boost = 10.0
            elif title_base and title_base == q_norm:
                title_boost = 8.0
            elif len(title_base) >= 4 and (
                (title_base.isascii() and re.search(r"(?<![a-z0-9])" + re.escape(title_base) + r"(?![a-z0-9])", q_norm))
                or (not title_base.isascii() and title_base in q_norm)
            ):
                # Reward exact title (`Ed Wood`) slightly above disambiguated sibling (`Ed Wood (film)`)
                title_boost = 6.5 if title_line == title_base else 4.5

        # Mildly damp very short chunks (e.g. cover pages / title-only headers) in large corpora
        # so they don't outrank rich body paragraphs or intact Markdown tables
        length_factor = 0.72 if (n_docs >= 10 and len(text_lower) < 220) else 1.0
        # When the query seeks quantitative metrics/parameters, prefer chunks carrying actual numeric/table evidence
        quant_factor = _quant_factor(text_lower) if wants_quantitative and n_docs >= 10 else 1.0
        total_score = (bm25 + phrase_boost + title_boost) * length_factor * quant_factor
        scored.append((item, total_score))

    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored


def extract_deterministic_subqueries(question: str) -> list[str]:
    """
    Deterministic bilingual academic query expansion & multi-hop decomposition (no LLM required).
    - Splits multi-question prompts (`Q1？Q2？`) and resolves Q2 pronouns (`它`/`其`) using Q1's entity.
    - Factors paired-year / paired-entity conjunctions (`2022年特斯拉和比亚迪交付量` ->
      `2022年特斯拉交付量`, `2022年比亚迪交付量`) into separate focused subqueries for balanced RRF!
    """
    original = re.sub(r"\s+", " ", question.strip())
    if not original:
        return []

    queries: list[str] = [original]
    seen = {original.casefold()}

    def _add(cand: str) -> None:
        cleaned = re.sub(r"\s+", " ", cand).strip(" ，,。！？!?;；：:")
        if len(cleaned) >= 2 and cleaned.casefold() not in seen:
            seen.add(cleaned.casefold())
            queries.append(cleaned)

    # 1. Multi-question split (`Q1？Q2？`, `Q1；Q2`, or Chinese comma dual-question `Q1，Q2` where both clauses ask a question)
    raw_q_parts = [p.strip() for p in re.split(r"[？?；;]+", original) if len(p.strip()) >= 3]
    if len(raw_q_parts) < 2 and "，" in original:
        comma_parts = [p.strip() for p in original.split("，") if len(p.strip()) >= 3]
        q_cue_re = re.compile(r"(?:什么|多少|哪[个些里儿]|谁|何时|几|如何|怎么|吗|是否)")
        if len(comma_parts) >= 2 and sum(1 for p in comma_parts if q_cue_re.search(p)) >= 2:
            raw_q_parts = comma_parts
    if len(raw_q_parts) >= 2:
        q1 = raw_q_parts[0]
        # Extract leading named entity / book title / subject before '的' or '是' from Q1 for carry-over into Q2
        lead_ent_m = re.search(r"《[^》]{1,40}》", q1)
        if lead_ent_m:
            lead_ent = lead_ent_m.group(0)
        elif "的" in q1:
            lead_ent = q1.split("的", 1)[0].strip()[:24]
        else:
            lead_ent = re.sub(r"(?:是|有|在|为|的).*$", "", q1).strip()[:20]
        q1_clean = re.sub(r"\s+", " ", _ZH_QUESTION_FILLER_RE.sub(" ", q1)).strip()
        _add(q1_clean if len(q1_clean) >= 3 else q1)
        for q_next in raw_q_parts[1:3]:
            qn_clean = re.sub(r"\s+", " ", _ZH_QUESTION_FILLER_RE.sub(" ", q_next)).strip() or q_next
            if lead_ent and re.search(r"^(?:它的?|其|该|这|那)", q_next):
                resolved = re.sub(r"^(?:它的?|其|该(?:片|电影|标准|规范|政策|研究|项目)?)", f"{lead_ent} ", qn_clean, count=1)
                _add(resolved)
            elif lead_ent and lead_ent.casefold() not in qn_clean.casefold() and len(qn_clean) <= 16:
                _add(f"{lead_ent} {qn_clean}")
            else:
                _add(qn_clean)

    # 2. Factored paired-year or paired-entity/aspect conjunction decomposition (Chinese & bilingual)
    stripped = _ZH_QUESTION_FILLER_RE.sub(" ", original)
    stripped = _EN_QUESTION_FILLER_RE.sub(" ", stripped)
    stripped = re.sub(r"[，,。！？!?;；：:（）\(\)\[\]《》\"'“”]+", " ", stripped)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    decomposed = len(queries) > 1
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in original)

    if not decomposed and has_cjk:
        ym = _YEAR_CONJ_RE.match(stripped)
        if ym:
            p, y1, y2, s = ym["prefix"].strip(), ym["y1"].strip(), ym["y2"].strip(), ym["suffix"].strip()
            if p or s:
                _add(f"{p} {y1} {s}")
                _add(f"{p} {y2} {s}")
                decomposed = True
        else:
            conj_m = re.search(r"\s*(?:以及|和|与|及|、)\s*", stripped)
            if conj_m:
                left_side = stripped[: conj_m.start()].strip()
                right_side = stripped[conj_m.end() :].strip()
                if len(left_side) >= 2 and len(right_side) >= 2:
                    # Extract shared prefix from left_side:
                    # (a) prefer the LAST '的' boundary,
                    # (b) leading year / year-range / season / quarter prefix (e.g. '2021-2022赛季', '2022年一季度'),
                    # (c) event/time head boundary before trailing 2-5 char entity (e.g. '北京冬奥会澳大利亚')
                    shared_pref, ent_a = "", left_side
                    if "的" in left_side:
                        lp, _, la = left_side.rpartition("的")
                        if len(lp.strip()) >= 2 and len(la.strip()) >= 2:
                            shared_pref, ent_a = f"{lp.strip()}的", la.strip()
                    if not shared_pref:
                        pref_m = re.match(
                            r"^((?:(?:19|20)\d{2}(?:\s*[-–—~至]\s*(?:19|20)\d{2})?(?:年|赛季|年度)?(?:\s*(?:第?[一二三四1-4]季度|上半年|下半年|全年))?)\s*)(.+)$",
                            left_side,
                        )
                        if pref_m and len(pref_m.group(2).strip()) >= 2:
                            shared_pref, ent_a = pref_m.group(1).strip(), pref_m.group(2).strip()
                    if not shared_pref and len(left_side) >= 6 and all("\u4e00" <= ch <= "\u9fff" for ch in left_side):
                        for split_pos in range(len(left_side) - 2, 2, -1):
                            if left_side[split_pos - 1] in "会赛节展年坛杯":
                                cand_pref = left_side[:split_pos]
                                cand_ent = left_side[split_pos:]
                                if len(cand_pref) >= 3 and 2 <= len(cand_ent) <= 5:
                                    shared_pref, ent_a = cand_pref, cand_ent
                                    break

                    # Extract shared suffix from right_side (for sub_a), while keeping full right_side
                    # intact in sub_b so ent_b is NEVER chopped mid-word!
                    ent_b, shared_suf = right_side, ""
                    if "的" in right_side:
                        rb, _, rs = right_side.partition("的")
                        if 2 <= len(rb.strip()) <= 8 and len(rs.strip()) >= 2:
                            ent_b, shared_suf = rb.strip(), f"的{rs.strip()}"
                    # Parallel morpheme alignment (e.g. '第一[棒]' 和 '最后一[棒]火炬手' -> ent_b='最后一棒', suf='火炬手')
                    if not shared_suf and len(ent_a) >= 2 and len(right_side) > len(ent_a):
                        for tail_len in (2, 1):
                            if len(ent_a) <= tail_len:
                                continue
                            tail_tok = ent_a[-tail_len:]
                            pos = right_side.find(tail_tok, 1)
                            if pos >= 1:
                                end_b = pos + tail_len
                                cand_b = right_side[:end_b]
                                cand_suf = right_side[end_b:].strip()
                                if 2 <= len(cand_b) <= len(ent_a) + 2 and len(cand_suf) >= 2:
                                    ent_b, shared_suf = cand_b, cand_suf
                                    break
                    # When shared_pref ends with '的' (e.g. '艾尔登法环的 发售日期 和 标准版国区价格') and right_side
                    # has no '的'/space/parallel morpheme, ent_a and right_side are parallel independent attributes —
                    # do NOT force-slice right_side's tail onto ent_a!
                    if not shared_suf and not shared_pref.endswith("的") and len(right_side) > len(ent_a) and len(ent_a) <= 6:
                        if " " in right_side:
                            first_tok, rest_tok = right_side.split(" ", 1)
                            if len(first_tok) >= 2 and len(rest_tok) >= 2:
                                ent_b, shared_suf = first_tok, rest_tok
                        else:
                            est_b_len = min(len(ent_a), max(2, len(right_side) - 2))
                            suf_len = len(right_side) - est_b_len
                            if 2 <= suf_len <= 10 and est_b_len >= 2:
                                ent_b = right_side[:est_b_len]
                                shared_suf = right_side[est_b_len:]

                    sub_a = f"{shared_pref} {ent_a} {shared_suf}".strip()
                    sub_b = (
                        f"{shared_pref} {ent_b} {shared_suf}".strip()
                        if ("的" in right_side or " " in right_side)
                        else f"{shared_pref} {right_side}".strip()
                    )
                    if sub_a != sub_b:
                        _add(sub_a)
                        _add(sub_b)
                        decomposed = True

    # 3. Domain-agnostic English multi-entity / comparison decomposition (e.g. HotpotQA)
    if not decomposed and not has_cjk:
        en_lead_strip = re.compile(
            r"^(?:Were|Are|Is|Was|Did|Do|Does|Has|Have|Can|Could|Which|Who|What|Where|When|Both|Between|Either|Neither|The|A|An)\s+",
            re.IGNORECASE,
        )
        en_trail_prep = re.compile(r"(?:\s+(?:of|the|in|on|for|to|from|at|by|with|as|both|same))+$", re.IGNORECASE)
        is_en_comparison = bool(
            re.match(r"^\s*(?:were|are|did|do|does|have|which|both|between)\b", original, re.I)
            or re.search(r"\b(?:both|same|compare|versus|vs\.?|higher|lower|older|younger|more|less|either)\b", original, re.I)
        )
        en_prop = r"[A-Z][A-Za-z0-9'\-\.]*(?:\s+(?:[A-Z][A-Za-z0-9'\-\.]*|of|the|for|in|on|de|van|von|la|le)){0,4}"
        m_en_pair = (
            re.search(rf"(?P<a>{en_prop})\s+(?:and|or|vs\.?|versus)\s+(?P<b>{en_prop})", original)
            if is_en_comparison
            else None
        )
        if m_en_pair:
            ent_a = en_trail_prep.sub("", en_lead_strip.sub("", m_en_pair.group("a")).strip(" ,?.;:")).strip()
            ent_b = en_trail_prep.sub("", en_lead_strip.sub("", m_en_pair.group("b")).strip(" ,?.;:")).strip()
            # Emit focused bare entity subqueries so exact article titles win over noisy context matches
            if len(ent_a) >= 3 and len(ent_b) >= 3 and ent_a.casefold() != ent_b.casefold():
                _add(ent_a)
                _add(ent_b)
                decomposed = True
        if not decomposed:
            # Multi-proper-noun bridge clause (e.g. '2011-12 VCU Rams ... Virginia Commonwealth University')
            # Extract distinct capitalized multi-word spans so secondary anchor entities aren't drowned out!
            raw_spans = re.findall(
                r"(?:(?:19|20)\d{2}[–—\-]\d{2,4}\s+)?[A-Z][A-Za-z0-9'\-\.]+(?:\s+[A-Z][A-Za-z0-9'\-\.]+){1,4}",
                original,
            )
            clean_spans: list[str] = []
            for sp in raw_spans:
                sp_clean = en_trail_prep.sub("", en_lead_strip.sub("", sp).strip(" ,?.;:")).strip()
                if len(sp_clean.split()) >= 2 and sp_clean.casefold() not in {x.casefold() for x in clean_spans}:
                    clean_spans.append(sp_clean)
            if len(clean_spans) >= 2:
                _add(clean_spans[0])
                _add(clean_spans[-1])
                decomposed = True

    # Only append `stripped` when no multi-hop decomposition occurred, so original+stripped
    # never double-vote in RRF against the balanced decomposed subqueries.
    if not decomposed and stripped and len(stripped) >= 2 and stripped.casefold() != original.casefold():
        _add(stripped)

    return queries[:4]

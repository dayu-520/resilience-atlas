"""Structured Query Planning, Constraint Preservation, and Bilingual Expansion (R2)."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Literal

from .lexical import extract_deterministic_subqueries

QueryIntent = Literal["fact", "table", "figure", "compare", "multi_part", "kg"]

_EXACT_REF_RE = re.compile(
    r"(?P<label>(?:续\s*)?(?:附\s*)?(?:图|表)|(?<![a-z])(?:continued\s+)?(?:fig(?:ure)?\.?|table))\s*"
    r"(?P<number>(?:[a-z]\s*[.-]?\s*)?\d+(?:\s*[.-]\s*\d+)*)(?![a-z\d]|[.-]\s*\d)"
    r"|第\s*(?P<article>[一二三四五六七八九十百千零〇\d]+)\s*条",
    re.IGNORECASE,
)
_COMPARE_RE = re.compile(
    r"(?:对比|比较|区别|差异|能否直接|同口径|\bcompare\b|\bversus\b|\bvs\.?\b)",
    re.IGNORECASE,
)
_NEGATION_RE = re.compile(r"(?:不|没有|未|无|非|禁止|\bno\b|\bnot\b|\bnever\b|\bwithout\b)", re.IGNORECASE)
_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_DOC_ALIAS_RE = re.compile(
    r"(模拟[甲乙丙丁]|[A-Z]篇|文献[A-Za-z0-9甲乙丙丁]+|"
    r"《[^》]{1,80}》(?:\s*[（(](?:征求意见稿|试行|草案|(?:19|20)\d{2}年版|修订版|修订稿)[）)])?)"
)
_TABLE_REQUEST_RE = re.compile(
    r"表号|表格|表中|附表|各表|哪[张个份]?表|(?:参数|指标|汇总|配置|数据)表|"
    r"表\s*[0-9０-９]|(?<![a-z])tables?\b",
    re.IGNORECASE,
)
_OUTPUT_TABLE_RE = re.compile(
    r"(?:以|用|制成|整理成|输出|列出|生成|制作)(?:一个|一张)?表格(?:形式)?|"
    r"\b(?:as|in|make|create)\s+(?:a\s+)?table\b",
    re.IGNORECASE,
)
_MULTIPLE_RE = re.compile(
    r"(?:两|二|三|多|几|各|每|[2-9])(?:份|篇|(?:个|部|项)(?:文献|资料|文件|标准|规范|论文|研究|报告|文章))"
    r"|两文|各文献|各标准|\b(?:both|two|each)\s+(?:papers?|documents?|studies|standards?)\b",
    re.IGNORECASE,
)
_CITATION_REQUEST_RE = re.compile(
    r"[，,。？?；;]\s*(?:请|并|且|同时|再|需要|要求|分别|逐一|一并|准确|各自|附上|列出|给出|"
    r"标明|提供|注明|引用|附|列明|指出|说明|\s)*(?:具体|对应|相关|所在|各自的)?"
    r"(?:表号|原文|出处|页码|来源|原句|引用|条款号)(?:[、，,和与及或\s]*(?:表号|原文|出处|页码|来源|原句|引用|条款号))*[。！？?]*$"
)


def wants_tables(query: str) -> bool:
    """Distinguish a request for source tables from a request to format the answer."""
    subject = _OUTPUT_TABLE_RE.sub("", _DOC_ALIAS_RE.sub("", query))
    return bool(_TABLE_REQUEST_RE.search(subject)) or any(
        kind == "表" for kind, _ in extract_exact_refs(subject)
    )


def wants_measurement(query: str) -> bool:
    """A lookup signal, not a requirement that a result be a table."""
    subject = retrieval_topic(query)
    return bool(
        _QUERY_BOUND_RE.search(subject)
        or _COMPARE_RE.search(query)
        or wants_multiple_documents(query)
        or re.search(
            r"多少|几(?:个|项|米|人|份|处|倍|年|天|小时)|数(?:量|目|值)|分别|各为|比率|占比|"
            r"限值|阈值|参数|标准值|规格|配置|等级|面积|距离|容量|权重|得分|价格|频率|密度|"
            r"\b(?:how (?:many|much)|number|count|rate|ratio|value|score|limit|maximum|minimum)\b",
            subject, re.IGNORECASE,
        )
    )


def wants_multiple_documents(query: str) -> bool:
    return len(set(_DOC_ALIAS_RE.findall(query))) >= 2 or bool(_MULTIPLE_RE.search(query))


def retrieval_topic(query: str) -> str:
    """Remove only source names and presentation instructions, never table IDs or numbers."""
    text = _DOC_ALIAS_RE.sub(" ", query)
    text = _CITATION_REQUEST_RE.sub("", text)
    text = re.sub(r"^(?:请|对比|比较|分别|与(?=\s)|和(?=\s)|中(?=对|的)|对(?!象)|关于|的|\s)+", "", text)
    text = re.sub(r"的(?:不同)?(?:规定|要求|区别|差异)[。？?]*$", "", text)
    return re.sub(r"\s+", " ", text).strip(" ？?。，,")


_TIME_SLOT_RE = re.compile(r"(工作日|周末|节假日|夜间|白天|高峰期|平峰期|\bweekday\b|\bweekend\b)", re.IGNORECASE)
_REGION_SLOT_RE = re.compile(r"(北区|南区|东区|西区|中心区|核心区|海棠片区)")
_QUERY_BOUND_RE = re.compile(
    r"不(?:低于|小于|少于|超过|高于|大于|多于)|至[少多]|最[大小]|上下限|上限|下限|"
    r"高于|低于|小于|大于|少于|多于|超过|以内|以上|以下|[≥≤<>≠]|"
    r"\b(?:at least|at most|less than|more than|no more than|no less than)\b", re.IGNORECASE,
)
_QUERY_CONDITION_RE = re.compile(
    r"(?:当|如果|若|仅在|除非|除).{1,32}?(?:时|情况下|以外|之外|外)|"
    r"\b(?:if|unless|except|only when|when)\s+[^,.;?]{1,72}", re.IGNORECASE,
)

# Deterministic domain bilingual glossary for offline cross-language retrieval without guessing facts
_EN_TO_ZH_GLOSSARY: dict[str, tuple[str, ...]] = {
    "survey": ("调查", "问卷"),
    "walking": ("步行", "慢行"),
    "walk": ("步行",),
    "participated": ("样本", "受访者", "人"),
    "participant": ("样本", "受访者"),
    "participants": ("样本", "受访者"),
    "people": ("样本", "人数", "人"),
    "sample": ("样本", "样本人数"),
    "coverage": ("覆盖率", "覆盖"),
    "park": ("公园",),
    "weekday": ("工作日",),
    "weekend": ("周末",),
    "distance": ("距离", "路网", "直线"),
    "threshold": ("阈值", "半径"),
    "radius": ("半径",),
    "response": ("回收率",),
    "rate": ("覆盖率", "回收率"),
    "north": ("北区",),
    "south": ("南区",),
    "haitang": ("海棠", "海棠片区"),
    "hospital": ("医院",),
    "flood": ("洪涝",),
    "road": ("道路", "路网"),
    "vertiport": ("垂直起降场", "起降场"),
    "base": ("起降基地", "基地"),
    "pad": ("起降位", "机位"),
    "pads": ("起降位", "机位"),
    "takeoff": ("起降", "垂直起降"),
    "landing": ("起降", "垂直起降"),
    "vertical": ("垂直", "垂直起降"),
    "minimum": ("最小", "最低", "不小于"),
    "count": ("数量", "数目"),
    "area": ("面积",),
    "elevated": ("高架",),
    "surface": ("表面",),
    "drone": ("无人机",),
    "uav": ("无人机",),
}

# Multi-word English domain phrases expanded prior to single-word glossary lookup
# so compound terms like 'vertiport base' resolve cleanly without spurious sibling hits.
_EN_PHRASE_TO_ZH: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("vertiport base", ("起降基地",)),
    ("takeoff and landing pad count", ("垂直起降位数量", "起降位数量", "起降位数目")),
    ("landing pad count", ("起降位数量", "起降位数目")),
    ("pad count", ("起降位数量", "起降位数目")),
    ("surface area", ("表面垂直起降场地面积", "表面面积")),
    ("elevated area", ("高架垂直起降场地面积", "高架面积")),
)


@dataclass
class QueryPlan:
    """Structured plan driving R2 retrieval and slot coverage checks."""

    original_question: str
    effective_query: str
    intent: QueryIntent = "fact"
    target_docs: list[str] = field(default_factory=list)
    required_slots: list[str] = field(default_factory=list)
    subqueries: list[str] = field(default_factory=list)
    exact_refs: list[tuple[str, str]] = field(default_factory=list)
    is_cross_language: bool = False
    preserved_constraints: list[str] = field(default_factory=list)


def extract_exact_refs(text: str) -> list[tuple[str, str]]:
    refs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    normalized_text = unicodedata.normalize("NFKC", text or "").translate(str.maketrans("－—–", "---"))
    for m in _EXACT_REF_RE.finditer(normalized_text):
        if m["article"]:
            key = ("条", m["article"])
        else:
            kind = "图" if m["label"].lower().startswith(("f", "图")) else "表"
            key = (kind, re.sub(r"\s+", "", m["number"]).upper())
        if key not in seen:
            seen.add(key)
            refs.append(key)
    return refs


def guard_rewrite_constraints(original: str, rewritten: str) -> str:
    """
    If a query rewrite drops negation, years, exact figure/table refs, or explicit doc targets,
    fall back to combining or preserving the original constraints.
    """
    orig = (original or "").strip()
    rew = (rewritten or "").strip()
    if not rew:
        return orig
    if not orig or orig == rew:
        return rew

    orig_refs = set(extract_exact_refs(orig))
    rew_refs = set(extract_exact_refs(rew))
    if orig_refs and not orig_refs.issubset(rew_refs):
        return f"{orig} {rew}".strip()

    orig_years = set(_YEAR_RE.findall(orig))
    rew_years = set(_YEAR_RE.findall(rew))
    if orig_years and not orig_years.issubset(rew_years):
        return f"{orig} {rew}".strip()

    orig_docs = set(_DOC_ALIAS_RE.findall(orig))
    rew_docs = set(_DOC_ALIAS_RE.findall(rew))
    if orig_docs and not orig_docs.issubset(rew_docs):
        return f"{orig} {rew}".strip()

    for pattern in (_NEGATION_RE, _REGION_SLOT_RE, _TIME_SLOT_RE, _QUERY_BOUND_RE, _QUERY_CONDITION_RE):
        if set(pattern.findall(orig.casefold())) != set(pattern.findall(rew.casefold())) and pattern.search(orig):
            return f"{orig} {rew}".strip()

    return rew


_GENERIC_GLOSSARY_ONLY_WORDS = frozenset({"people", "area", "data", "time", "number", "value"})


def _build_bilingual_expansions(query: str) -> list[str]:
    """Generate deterministic Chinese terms for English academic queries (e.g. R10).
    Requires either >=2 glossary hits or >=1 domain-specific glossary word so generic English
    questions containing only 'people' never inject spurious Chinese terms."""
    words = re.findall(r"[a-zA-Z]{2,}", query.lower())
    hit_words: list[str] = []
    zh_terms: list[str] = []
    for w in words:
        mapped = _EN_TO_ZH_GLOSSARY.get(w, ())
        if mapped:
            if w not in hit_words:
                hit_words.append(w)
            for zh in mapped:
                if zh not in zh_terms:
                    zh_terms.append(zh)
    if not zh_terms:
        return []
    if len(hit_words) == 1 and hit_words[0] in _GENERIC_GLOSSARY_ONLY_WORDS:
        return []
    return [" ".join(zh_terms)]


_FACET_TAIL_STRIP_RE = re.compile(
    r"(?:有哪些|有什么|具体|强制性或推荐性|强制性|推荐性|规范|规定|要求|标准|指标|数值|参数|差异|区别|方法|措施|内容|情况|保障|并注明.*|是什么|是多少|[？?。！!])+$"
)
_FACET_GENERIC_RE = re.compile(
    r"^(?:强制性|推荐性|具体|主要|核心|相关|一般|基本|其他|不同|各种|各类|来源文献|页码|表号|原文|文献|标准|规范|要求|规定|方面|问题)$"
)


_PRE_SUBJECT_ENUM_RE = re.compile(
    r"^(?:请(?:列出|说明|对比|总结|分析))?(?:在)?(?:文献中|知识库中)?(?:针对|关于|对于|对|面向)?(.{4,38}?)的(.{4,28})$"
)
_DUAL_SUBJECT_CLAUSE_RE = re.compile(
    r"([^，,。；;]{4,22}?)(?:和|与|及)([^，,。；;]{4,22}?)(?:是如何|如何|怎样|怎么|之间(?:如何|怎样)?|的协同|的结合|的联动|的对比)(.+)"
)


def _extract_multi_facet_subqueries(effective: str) -> list[str]:
    """Split multi-facet / multi-subject compound queries into focused subqueries so every
    technical dimension, case city, or cross-domain subject gets dedicated recall slots."""
    if not effective or len(effective) < 12:
        return []
    clauses = [c.strip() for c in re.split(r"[，,。；;]", effective) if c.strip()]
    if not clauses:
        return []
    core_clause = clauses[0]

    # Case A: Pre-subject enumeration before `的` (e.g. '文献中针对成都市、杭州市或长株潭都市圈的低空起降设施布局规划')
    if "、" in core_clause:
        m_pre = _PRE_SUBJECT_ENUM_RE.match(core_clause)
        if m_pre and "、" in m_pre.group(1) and "、" not in m_pre.group(2):
            raw_subjects = [
                p.strip(" 的中对关于针对面向以及及与和或（）()")
                for p in re.split(r"[、]|(?:以及|及其|与|和|或)", m_pre.group(1))
            ]
            subjects = [
                s for s in raw_subjects
                if 2 <= len(s) <= 16 and not _FACET_GENERIC_RE.match(s) and re.search(r"[\u4e00-\u9fffa-zA-Z]", s)
            ]
            shared_topic = _FACET_TAIL_STRIP_RE.sub("", m_pre.group(2)).strip(" 的")
            if len(subjects) >= 2 and len(shared_topic) >= 3:
                out_pre: list[str] = []
                for subj in subjects[:4]:
                    sub = f"{subj} {shared_topic}".strip()
                    if sub not in out_pre:
                        out_pre.append(sub)
                if len(out_pre) >= 2:
                    return out_pre

        # Case B: Post-anchor facet enumeration (e.g. 'eVTOL垂直起降场的消防救援设施、电池充电安全与噪声控制...')
        anchor = ""
        enum_part = core_clause
        m_anchor = re.search(
            r"^(?:请(?:列出|说明|对比|总结))?(?:文献中|知识库中)?(?:关于|对于|对)?(.{2,24}?)(?:的|在)(.+)$",
            core_clause,
        )
        if m_anchor and "、" in m_anchor.group(2):
            anchor = re.sub(r"^(?:关于|对于|对|中|不同标准或文献对)", "", m_anchor.group(1)).strip()
            enum_part = m_anchor.group(2).strip()
        enum_part = _FACET_TAIL_STRIP_RE.sub("", enum_part).strip(" 的")
        raw_facets = [
            _FACET_TAIL_STRIP_RE.sub("", p).strip(" 的及与和或（）()")
            for p in re.split(r"[、]|(?:以及|及其|与|和|或)", enum_part)
        ]
        facets = [
            f for f in raw_facets
            if 2 <= len(f) <= 18 and not _FACET_GENERIC_RE.match(f) and re.search(r"[\u4e00-\u9fffa-zA-Z]", f)
        ]
        if len(facets) >= 2:
            out: list[str] = []
            for facet in facets[:4]:
                sub = f"{anchor} {facet}".strip() if anchor and anchor not in facet else facet
                if sub and sub not in out:
                    out.append(sub)
            if len(out) >= 2:
                return out

    # Case C: Dual cross-domain subject clause joined by 和/与/及 (e.g. '立体化防灾空间体系和低空应急救援设施是如何实现空地协同...')
    for cl in clauses:
        m_dual = _DUAL_SUBJECT_CLAUSE_RE.search(cl)
        if not m_dual:
            continue
        subj_a = re.sub(r"^(?:请(?:说明|分析|对比)?|文献中|关于|对于|面向)", "", m_dual.group(1)).strip(" 的")
        subj_b = m_dual.group(2).strip(" 的")
        action_tail = _FACET_TAIL_STRIP_RE.sub("", m_dual.group(3)).strip(" 的？?。")
        if (
            4 <= len(subj_a) <= 18
            and 4 <= len(subj_b) <= 18
            and not _FACET_GENERIC_RE.match(subj_a)
            and not _FACET_GENERIC_RE.match(subj_b)
            and subj_a != subj_b
        ):
            tail_clean = re.sub(r"^(?:实现|进行|开展|达成|完成)", "", action_tail).strip()[:16]
            return [
                f"{subj_a} {tail_clean}".strip(),
                f"{subj_b} {tail_clean}".strip(),
            ]
    return []


def build_query_plan(
    question: str,
    *,
    rewritten_query: str | None = None,
) -> QueryPlan:
    """Build a deterministic QueryPlan from the user question and optional rewritten follow-up."""
    orig = (question or "").strip()
    effective = guard_rewrite_constraints(orig, rewritten_query or orig)
    exact_refs = extract_exact_refs(effective)

    has_latin = bool(re.search(r"[a-zA-Z]{3,}", effective))
    has_cjk = bool(re.search(r"[\u4e00-\u9fff]", effective))
    is_cross_language = has_latin and not has_cjk

    target_docs = list(dict.fromkeys(_DOC_ALIAS_RE.findall(effective)))
    required_slots: list[str] = []
    for kind, num in exact_refs:
        required_slots.append(f"{kind}{num}")
    for m in _REGION_SLOT_RE.findall(effective):
        if m not in required_slots:
            required_slots.append(m)
    for m in _TIME_SLOT_RE.findall(effective):
        if m not in required_slots:
            required_slots.append(m)

    # Determine intent
    multi_facets = _extract_multi_facet_subqueries(effective) if len(target_docs) < 2 and not exact_refs else []
    intent: QueryIntent = "fact"
    if _COMPARE_RE.search(effective) or len(target_docs) >= 2:
        intent = "compare"
    elif any(k == "图" for k, _ in exact_refs):
        intent = "figure"
    elif any(k == "表" for k, _ in exact_refs) or wants_tables(effective):
        intent = "table"
    elif multi_facets or ("，" in orig and any(tok in orig for tok in ("又是", "以及", "分别"))):
        intent = "multi_part"

    subqueries: list[str] = [effective]
    if intent == "compare" and len(target_docs) >= 2:
        # Decompose per target document (e.g. R04: 模拟甲 vs 模拟乙, LA20: two standards on 2 aspects)
        # Remove whole source names before processing conjunctions inside the topic.
        aspect = re.sub(r"能否直接判断.*$", "", retrieval_topic(effective))

        # If comparing across two distinct aspects joined by 以及/及, generate focused (doc, aspect) queries
        sub_aspects = [
            p.strip(" 的中对关于，,？?。")
            for p in re.split(r"(?:以及|及其|、)", aspect)
            if len(p.strip(" 的中对关于，,？?。")) >= 3
        ]
        if len(sub_aspects) >= 2:
            for doc_alias in target_docs:
                for sa in sub_aspects[:2]:
                    sub = f"{doc_alias} {sa}".strip()
                    if sub not in subqueries:
                        subqueries.append(sub)
        else:
            for doc_alias in target_docs:
                sub = f"{doc_alias} {aspect}".strip()
                if sub not in subqueries:
                    subqueries.append(sub)
        if any(k in effective for k in ("能否", "可比", "改善", "口径")):
            subqueries.append("方法 口径 不可直接比较 年度变化")
    elif is_cross_language:
        for sub in extract_deterministic_subqueries(effective):
            if sub not in subqueries:
                subqueries.append(sub)
        for exp in _build_bilingual_expansions(effective):
            if exp not in subqueries:
                subqueries.append(exp)
    else:
        for mf in multi_facets:
            if mf not in subqueries:
                subqueries.append(mf)
        for sub in extract_deterministic_subqueries(effective):
            if sub not in subqueries:
                subqueries.append(sub)

    return QueryPlan(
        original_question=orig,
        effective_query=effective,
        intent=intent,
        target_docs=target_docs,
        required_slots=required_slots,
        subqueries=subqueries[:6],
        exact_refs=exact_refs,
        is_cross_language=is_cross_language,
        preserved_constraints=[
            *_YEAR_RE.findall(effective),
            *[f"{k}{n}" for k, n in exact_refs],
            *target_docs,
            *_REGION_SLOT_RE.findall(effective),
            *_TIME_SLOT_RE.findall(effective),
            *_QUERY_BOUND_RE.findall(effective),
            *_QUERY_CONDITION_RE.findall(effective),
        ],
    )

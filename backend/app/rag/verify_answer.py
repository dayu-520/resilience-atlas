"""Deterministic Answer & Citation Verification against Frozen Evidence (R2)."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal

from ..schemas import LiteratureCitation
from ..services.markdown_tables import (
    is_markdown_table_separator,
    split_markdown_table_row,
    table_label_columns,
    unescape_markdown_table_cell,
)
from .evidence import (
    EvidenceBundle,
    EvidenceItem,
    TableCell,
    _axis_mentions,
    _doc_ref_matches,
    document_version_for,
    has_uncertain_table_marker,
    markdown_table_cells,
    table_mentions,
)
from .query_plan import _DOC_ALIAS_RE, extract_exact_refs
from .table_answer import TABLE_LOOKUP_NOTE, source_rows

AnswerStatus = Literal["answer", "partial", "insufficient", "extracts_only"]

_CITATION_REF_RE = re.compile(r"\[(\d+(?:\s*[,，、]\s*\d+)*)\]")
_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![a-zA-Z0-9.])(?P<value>[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d{1,4})?)"
    r"(?:\s*(?P<unit>百分点|平方千米|平方公里|万平方米|平方米|立方米|千米/小时|公里/小时|米/秒|次/小时|摄氏度|千米|公里|厘米|毫米|米|公顷|"
    r"小时|分钟|秒钟|秒|天|日|千克|毫克|公斤|克|吨|万人|人|例|次|个|级|架次|架|"
    r"万m2|%|°C|°|dB\(A\)|dBA|μg/m3|ug/m3|mg/m3|mm/h|L/s|kWh|kW|MW|kN|"
    r"(?:Mbps|Kbps|Gbps|GHz|MHz|kHz|Hz|dB|hm2|km/h|m/s|kPa|MPa|Pa|MΩ|mA|kV|V|kg|mg|g|t|km|mm|cm|m|min|ms|h|s|d|ha)(?:[23]|\^[23])?))?(?![a-zA-Z0-9]|\.\d)"
)
_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?；;\n]+|\.(?=\s+[A-Z]|$)")
_PART_SPLIT_RE = re.compile(r"[，、：:。！？!?；;]|(?<!\d),|,(?!\d{3}(?!\d))|\s+(?:and|but|whereas)\s+", re.I)
_LIST_MARKER_RE = re.compile(
    r"^\s*(?:(?:#{1,6}\s+|[-+*]\s+)+(?:(?:\d+(?:\.\d+)+)[\.、)]?\s+|\d+[\.、)]\s*|\(\d+\)\s*|[（(][一二三四五六七八九十]+[）)]\s*|[一二三四五六七八九十]+、\s*)?"
    r"|(?:\d+(?:\.\d+)+)[\.、)]?\s+|\d+[\.、)]\s*|\(\d+\)\s*)"
)
_SYMBOLIC_INLINE_MATH_RE = re.compile(
    r"(?<!\$)\$(?!\$)[^$\n]*?(?:\\(?:in|le|ge|leq|geq|sum|prod|min|max|forall|exists|subset|cdot|tag|frac|alpha|beta|gamma|lambda)|[_^]\{?[A-Za-z0-9,]+\}?)[^$\n]*?(?<!\\)\$"
)
_LATEX_BLOCK_MATH_RE = re.compile(r"\$\$[\s\S]*?\$\$")
_LATEX_INLINE_MATH_RE = re.compile(r"(?<!\$)\$(?!\$)(?:\\\$|[^$\n]){1,240}(?<!\\)\$")
_LATEX_TAG_RE = re.compile(r"\\tag\s*\{[^}]+\}")
_EQ_REF_RE = re.compile(r"(?:\bEq(?:uation)?\.?\s*\(?\s*\d+(?:\.\d+)?\s*\)?|公式\s*[（(]?\s*\d+(?:\.\d+)?\s*[）)]?|式\s*[（(]\s*\d+(?:\.\d+)?\s*[）)])", re.I)
_MATH_INTERVAL_PREFIX_RE = re.compile(r"(?:\\in|∈|=|⊂|⊆|\bin\b)\s*$", re.I)
_HEADING_SECTION_PREFIX_RE = re.compile(r"^\s*\d+\.\d+(?=\s+[\u4e00-\u9fff])")
_REF_LABEL_NUM_RE = re.compile(
    r"(?:(?:续\s*)?(?:附\s*)?(?:图|表|第)|\b(?:continued\s+)?(?:fig(?:ure)?\.?|table))\s*"
    r"(?:[A-Za-z]\s*[.\-–—]?\s*)?\d+(?:\s*[.\-–—]\s*\d+)*\s*(?:条|款|章|节|页)?|"
    r"\bP\.\s*\d+(?:\s*[-–—~]\s*\d+)?",
    re.I,
)
_SECTION_NUM_RE = re.compile(r"(?<![a-zA-Z0-9])\d+\.\d+\s*(?:节|条|款|章)")
_TABLE_ABSENCE_CLAIM_RE = re.compile(
    r"(?:原文|文献|文档|标准|该文|全文)?(?:中)?(?:并)?(?:无|没有|未提供|不包含|不存在)(?:直接)?(?:相关)?(?:表号|表格|原表|数据表)"
)
_BOOK_TITLE_RE = re.compile(r"《[^》]{1,80}》")
_STANDARD_CODE_RE = re.compile(
    r"\b(?:GB|GB/T|DB\s*\d+(?:/T)?|JGJ|CJJ|MH(?:/T)?|SJG|T/[A-Z0-9]+|T_[A-Z0-9_]+|RTCA/DO|ISO)\s*[\dA-Z]+(?:[_\-—–./][\dA-Z]+)*",
    re.IGNORECASE,
)
_CLAUSE_NUM_RE = re.compile(r"(?<![a-zA-Z0-9])\d+\.\d+(?:\.\d+)+(?![a-zA-Z0-9])")
_PAREN_YEAR_RE = re.compile(r"[（(]\s*(?:1\d{3}|20\d{2})\s*年?\s*[）)]")
_ZH_DATE_RE = re.compile(
    r"(?:(?:19|20)\d{2}\s*年\s*)?(?:1[0-2]|0?[1-9])\s*月(?:\s*(?:[12]\d|3[01]|0?[1-9])\s*[日号])?"
)
_EN_DATE_RE = re.compile(
    r"\b(?:(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan\.?|feb\.?|mar\.?|apr\.?|jun\.?|jul\.?|aug\.?|sep\.?|sept\.?|oct\.?|nov\.?|dec\.?)\s+\d{1,2}(?:\s*[,/]\s*(?:19|20)\d{2})?|"
    r"\d{1,2}\s+(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan\.?|feb\.?|mar\.?|apr\.?|jun\.?|jul\.?|aug\.?|sep\.?|sept\.?|oct\.?|nov\.?|dec\.?)(?:\s+(?:19|20)\d{2})?)\b",
    re.IGNORECASE,
)
_EN_YEAR_CONTEXT_RE = re.compile(
    r"(?:\b(?:in|for|since|from|until|to|during|of|as\s+of|ended|ending|fy|fiscal\s+year|"
    r"january|february|march|april|may|june|july|august|september|october|november|december|"
    r"jan\.?|feb\.?|mar\.?|apr\.?|jun\.?|jul\.?|aug\.?|sep\.?|sept\.?|oct\.?|nov\.?|dec\.?)"
    r"(?:\s+\d{1,2},?)?\s+$)",
    re.IGNORECASE,
)
_REFUSAL_HINT_RE = re.compile(
    r"(?:尚未|证据不足|不在当前|并未提及|未提及|没有提及|未提供|未找到|未涉及|无法从现有|暂无|未作规定|无相关|"
    r"无法给出确切|缺乏直接依据|无法定位|无法确认|未检索到|未包含|无法提供|无法确定|没有直接提及|没有直接规定|未具体说明|未明确|未列出)"
)
_ABSENCE_RE = re.compile(
    r"并未提及|未提及|没有提及|未提供|未找到|未涉及|暂无|未作规定|无法从现有|缺失|证据不足|"
    r"缺乏直接依据|无法定位|无法确认|未检索到|未明确|未包含|未列出|"
    r"无法确定|无法提供|无法判断|无法核实|无法获取|"
    r"未(?:直接|明确|具体|进一步)?(?:提及|说明|规定|记载|给出|提供|涉及|包含|列出|标注|区分|关联)|"
    r"未与.{1,16}关联|未在.{0,16}(?:提及|规定|说明|列出|记载|出现)|"
    r"没有(?:直接|明确)?(?:提及|规定|说明|涉及|包含|提供|找到)|"
    r"不(?:涉及|包含|包括|构成|存在)|而非|不配置|无(?:需|须)引用"
)
_RECAP_RE = re.compile(
    r"^(?:因此|综上(?:所述)?|由此|总而言之|可见|需注意的是|该要求明确指出)[，,:：]?\s*(?:实际应用中)?(?:可(?=减少|增加|降至|提高))?"
)
_LEADIN_HEADING_RE = re.compile(
    r"^(?:关于|针对|对于|就).{2,80}$|[:：]$|(?:要求如下|规定如下|标准如下|如下)$"
)
_LEADIN_CITE_PREFIX_RE = re.compile(
    r"^(?:[\*`]*[\u4e00-\u9fffA-Za-z0-9（）()]{1,14}[\*`]*\s*[:：]\s*)?"
    r"(?:根据|依据|按照|参考|见|如)?(?:文献|规范|标准|指引|资料|原文|报告|该文|上述)?\s*\[(\d+(?:\s*[,，]\s*\d+)*)\]"
)
_RANGE_SEP_RE = re.compile(r"^\s*(?:[-–—−~～至到×xX*、]|或|和|及)\s*$")
_MD_TABLE_CITE_HEADER_RE = re.compile(r"^(?:引用|引用编号|文献编号|来源编号|来源|出处|参考|编号|citation|ref(?:erence)?)$", re.I)
_MD_TABLE_PAGE_HEADER_RE = re.compile(r"^(?:(?:pdf\s*)?页码?|page)$", re.I)
_MD_TABLE_DOC_HEADER_RE = re.compile(r"^(?:文献|来源文献|标准|规范|文件|document)$", re.I)
_MD_TABLE_ID_HEADER_RE = re.compile(r"^(?:表号|表格|table)$", re.I)
_MD_TABLE_ROW_HEADER_RE = re.compile(r"^(?:原表行名|行名|指标行|row)$", re.I)
_MD_TABLE_COL_HEADER_RE = re.compile(r"^(?:原表列名|列名|column)$", re.I)
_MD_TABLE_VAL_HEADER_RE = re.compile(r"^(?:单元格原文|原值|原文|数值|单元格|value|quote)$", re.I)
_PURE_CITE_CELL_RE = re.compile(r"^(?:\s*\[\d+(?:\s*[,，]\s*\d+)*\]\s*)+$")
_TABLE_DASH_QUOTE_RE = re.compile(r"^(?:[-—–/]+|无|不设|不宜|待定|N/?A)$", re.I)
_QUOTE_PAIRS = {"“": "”", "「": "」", "『": "』"}
_CONDITION_PREFIX_RE = re.compile(
    r"(?:时|情况下|前提下|以外|除外|之前|之后|以前|以后)$|^(?:取得|获得|经).{1,24}[前后]$|"
    r"^(?:only when|unless|if|when)\b", re.I,
)
_CONDITION_RE = re.compile(r"时|前提下|情况下|以外|除非|[以之][前后]|(?:取得|获得|经).{1,24}[前后]|\b(?:when|unless|if)\b")
_RELATION_RE = re.compile(
    r"(?P<ge>不得低于|不应低于|不低于|不得小于|不应小于|不小于|不得少于|不应少于|不少于|大于等于|至少|最低|最小|下限|以上|≥|>=|\bat least\b|\bno less than\b)|"
    r"(?P<le>不得超过|不应超过|不超过|不得高于|不应高于|不高于|不得大于|不应大于|不大于|不得多于|不应多于|不多于|小于等于|至多|最高|最大|上限|以下|以内|≤|<=|\bat most\b|\bno more than\b)|"
    r"(?P<gt>高于|大于|多于|超过|>|\bmore than\b)|(?P<lt>低于|小于|少于|<|\bless than\b)|"
    r"(?P<not>不等于|并不是|不是|并非|非(?!常|城市|密集|核心|机动|居住|承重|住宅|生产|营运|载人|固定|金属|结构)|未达到|未(?!来)|禁止|不得|不能|不允许|无需|不需要|不可|没有|"
    r"不(?!同|锈钢|平等|足|良|便|利|均|易|断|仅|但|论|管|妨|确定|完全|清晰)|无(?!线|人(?:机|驾驶|航空器))|≠|!=|\bnot\b|\bnever\b|\bno\b)", re.I,
)
_TERMINAL_LINK_RE = re.compile(r"(?:\s|=|为|是|的|约|需|须|应保持在|保持在|应保持|保持|应在|在|应|可|必须|达到|要求为|规定为|的要求|的规定|规定|范围)+$")
_INTRO_RE = re.compile(
    r"^(?:关于|针对|对于|对|中|则|而|根据|依据|显示|规定|指出|常规|通常|原文|答案|结果|数值|该值|包括|其中|并且|且|其|"
    r"according\s+to\s+(?:the\s+)?(?:table|chart|text|document|report)\s*,?\s*|"
    r"the\s+(?:table|chart|graph|value)\s+(?:shows|indicates|is)\s*|"
    r"value\s+is\s*)+",
    re.IGNORECASE,
)
_MODAL_RE = re.compile(r"允许|可以|应当|必须|许可|\b(?:may|shall|must|can|allowed to)\b", re.I)
_UNITS = {
    "米": "m", "千米": "km", "公里": "km", "毫米": "mm", "厘米": "cm", "平方米": "m2", "万平方米": "万m2",
    "平方公里": "km2", "平方千米": "km2", "立方米": "m3", "公顷": "ha", "hm2": "ha",
    "千克": "kg", "公斤": "kg", "吨": "t", "克": "g", "毫克": "mg",
    "日": "天", "小时": "h", "分钟": "min", "秒钟": "s", "秒": "s",
    "公里/小时": "km/h", "千米/小时": "km/h", "米/秒": "m/s", "摄氏度": "°C",
    "dBA": "dB", "dB(A)": "dB", "ug/m3": "μg/m3",
}


@dataclass
class VerifiedClaim:
    text: str
    evidence_ids: list[str]
    supported: bool = True
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "evidence_ids": list(self.evidence_ids),
            "supported": self.supported,
            "issues": list(self.issues),
        }


@dataclass
class VerificationResult:
    answer_status: AnswerStatus
    claims: list[VerifiedClaim] = field(default_factory=list)
    evidence: list[EvidenceItem] = field(default_factory=list)
    missing_slots: list[str] = field(default_factory=list)
    issues: list[str] = field(default_factory=list)
    verified: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer_status": self.answer_status,
            "claims": [c.to_dict() for c in self.claims],
            "evidence": [e.to_dict() for e in self.evidence],
            "missing_slots": list(self.missing_slots),
            "issues": list(self.issues),
            "verified": self.verified,
        }


def _strip_latex_math_for_citations(text: str) -> str:
    """Replace LaTeX math spans with spaces before scanning for [n] citation refs so intervals like [0,1] never misfire."""
    if not text or "$" not in text:
        return text or ""
    cleaned = _LATEX_BLOCK_MATH_RE.sub(" ", text)
    return _LATEX_INLINE_MATH_RE.sub(" ", cleaned)


def _extract_citation_indices(text: str) -> list[int]:
    scanned = _strip_latex_math_for_citations(text or "")
    indices: list[int] = []
    for m in _CITATION_REF_RE.finditer(scanned):
        # Ignore bare mathematical intervals like '∈ [0,1]' or 'in [0, 1]' outside $...$
        if _MATH_INTERVAL_PREFIX_RE.search(scanned[max(0, m.start() - 10) : m.start()]):
            continue
        for part in re.split(r"[,，、]", m.group(1)):
            p = part.strip()
            if p.isdigit() and len(p) <= 8:
                indices.append(int(p))
    return indices


@dataclass(frozen=True)
class _NumberFact:
    token: str
    value: Decimal
    unit: str
    relation: tuple[str, ...]
    subject: str


def _fact_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    # Collapse space-separated thousands in GB/T standards (e.g. '1 200 m' -> '1200 m')
    text = re.sub(r"(?<=\d)\s+(?=\d{3}(?:\b|[^\d]))", "", text)
    text = _HEADING_SECTION_PREFIX_RE.sub(" ", text)
    text = _LATEX_BLOCK_MATH_RE.sub(" ", text)
    text = _SYMBOLIC_INLINE_MATH_RE.sub(" ", text)
    # Strip math intervals like [0,1] / {0,1} before citation stripping
    text = re.sub(r"(?:\\in|∈)\s*(?:\\?\{|\[\s*)[0-9,\s.\-]+(?:\]|\\?\})", " ", text)
    for pattern in (
        _LATEX_TAG_RE,
        _EQ_REF_RE,
        _CITATION_REF_RE,
        _BOOK_TITLE_RE,
        _STANDARD_CODE_RE,
        _REF_LABEL_NUM_RE,
        _SECTION_NUM_RE,
        _CLAUSE_NUM_RE,
        _PAREN_YEAR_RE,
        _ZH_DATE_RE,
        _EN_DATE_RE,
    ):
        text = pattern.sub(" ", text)
    return text.translate(str.maketrans("", "", '*`"“”「」『』'))


def _subject(text: str) -> str:
    text = _RELATION_RE.sub("", text.casefold()).strip(" -=:：~～–—、×")
    if text in {"至", "到", "或", "和", "及", "x", "*"}:
        return ""
    text = _INTRO_RE.sub("", text)
    text = re.sub(r"^(?:当|如果|若)(?=.{1,32}(?:时|情况下))", "", text)
    text = _TERMINAL_LINK_RE.sub("", text)
    text = _INTRO_RE.sub("", text)
    return re.sub(r"[\s的,，]", "", _TERMINAL_LINK_RE.sub("", text))


def _number_facts(phrase: str) -> list[_NumberFact]:
    cleaned = _fact_text(_LIST_MARKER_RE.sub("", phrase))
    raw_items: list[tuple[int, int, str, _NumberFact]] = []
    last_end = 0
    for match in _NUMERIC_TOKEN_RE.finditer(cleaned):
        raw_val = match["value"]
        start = match.start()
        sep_prefix = ""
        # Treat leading '-'/'−' as a range separator (not unary minus) whenever immediately
        # preceded by a previous number/unit token (e.g. '40-100 ㎡', '100米-200米', '4000 ㎡-10000 ㎡').
        if raw_val.startswith(("-", "−")) and raw_items and not cleaned[raw_items[-1][1]:start].strip():
            sep_prefix = raw_val[0]
            raw_val = raw_val[1:]
            start += 1
        number = raw_val.replace(",", "").replace("−", "-")
        unit = match["unit"] or ""
        if not unit and re.fullmatch(r"(?:19|20)\d{2}", number):
            if cleaned[match.end():].lstrip().startswith("年") or _EN_YEAR_CONTEXT_RE.search(cleaned[:start]):
                continue
        left = cleaned[last_end:start]
        right = cleaned[match.end():]
        postfix = re.match(r"\s*(?:以上|以下|以内)", right)
        relations = [m.lastgroup or "" for m in _RELATION_RE.finditer(left)]
        if postfix:
            relations.append("ge" if postfix.group().strip() == "以上" else "le")
        token_text = match.group()
        if sep_prefix and token_text.startswith(sep_prefix):
            token_text = token_text[len(sep_prefix):]
        fact = _NumberFact(
            token=re.sub(r"\s+", "", token_text),
            value=Decimal(number),
            unit=_UNITS.get(unit, unit).replace("^", ""),
            relation=tuple(dict.fromkeys(relations)),
            subject=_subject(left),
        )
        end_pos = match.end() + (postfix.end() if postfix else 0)
        # Propagate right-bound unit right-to-left across direct range/dimension/list separators
        # (e.g. '4000-10000 ㎡', '20×20 m', '30、60、90分钟').
        if raw_items and fact.unit:
            cur_match_start = match.start()
            cur_sep = sep_prefix
            for back_idx in range(len(raw_items) - 1, -1, -1):
                prev_start, prev_end, prev_sep, prev_fact = raw_items[back_idx]
                between = cleaned[prev_end:cur_match_start] + cur_sep
                if prev_fact.unit or not _RANGE_SEP_RE.match(between):
                    break
                raw_items[back_idx] = (
                    prev_start,
                    prev_end,
                    prev_sep,
                    _NumberFact(
                        token=prev_fact.token,
                        value=prev_fact.value,
                        unit=fact.unit,
                        relation=prev_fact.relation,
                        subject=prev_fact.subject,
                    ),
                )
                cur_match_start = prev_start
                cur_sep = prev_sep
        raw_items.append((start, end_pos, sep_prefix, fact))
        last_end = end_pos
    return [item[3] for item in raw_items]


def _same_subject(claim: str, source: str) -> bool:
    if not claim or claim == source:
        return True
    if len(claim) < 2 or not source.endswith(claim):
        return False
    prefix = source.removesuffix(claim)
    if prefix.endswith("非"):
        return False
    return not (re.search(r"[东西南北上下内外甲乙丙丁]$", prefix) and re.match(r"[东西南北上下内外甲乙丙丁]", claim))


def _recap_subject_matches(claim: str, source: str) -> bool:
    if _same_subject(claim, source):
        return True
    if len(claim) >= 4 and len(source) > len(claim):
        # Allow abbreviated recap subjects that keep both the leading qualifier and trailing head noun
        # (e.g. '城市密集区安全距离' recapping '城市密集区垂直起降场地边界与周边敏感目标安全距离'),
        # provided the omitted middle contains no conditional clause.
        for split_at in range(2, len(claim) - 1):
            prefix = claim[:split_at]
            suffix = claim[split_at:]
            if source.startswith(prefix) and source.endswith(suffix):
                middle = source[len(prefix):len(source) - len(suffix)]
                if middle and not _CONDITION_RE.search(middle):
                    return True
    if len(source) >= 4 and len(claim) > len(source) and claim.endswith(source):
        # Allow a recap sentence that uses a slightly fuller noun phrase than the cited clause
        # (e.g. '监控视频存储周期' recapping '视频存储周期'), provided the added prefix carries
        # no directional, regional, or conditional qualifiers.
        added_prefix = claim.removesuffix(source)
        if not _CONDITION_RE.search(added_prefix) and not re.search(
            r"[东西南北上下内外甲乙丙丁非无高架表面]", added_prefix
        ):
            return True
    return False


def _match_number(claim: _NumberFact, source: _NumberFact) -> bool:
    return (
        claim.value == source.value and claim.unit == source.unit
        and claim.relation == source.relation and _same_subject(claim.subject, source.subject)
        and not _CONDITION_RE.search(source.subject.removesuffix(claim.subject))
    )


def _split_sentences(text: str) -> list[str]:
    """Split prose into sentences while keeping multi-sentence verbatim quotes bound to their closing citation."""
    sentences: list[str] = []
    buf: list[str] = []
    closing_stack: list[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in _QUOTE_PAIRS:
            close_ch = _QUOTE_PAIRS[ch]
            if text.find(close_ch, i + 1, min(n, i + 400)) != -1:
                closing_stack.append(close_ch)
            buf.append(ch)
            i += 1
            continue
        if closing_stack and ch == closing_stack[-1]:
            closing_stack.pop()
            buf.append(ch)
            i += 1
            continue
        if not closing_stack:
            # Soft single-newline line-wrap inside an English sentence (e.g. "achieved\nbetween 2019")
            # should NOT detach a clause from its trailing [n] citation.
            if ch == "\n" and i + 1 < n and text[i + 1].isascii() and text[i + 1].islower():
                buf.append(" ")
                i += 1
                continue
            if ch in "。！？!?；;\n":
                s = "".join(buf).strip()
                if s:
                    sentences.append(s)
                buf = []
                i += 1
                continue
            if ch == "." and (i + 1 == n or (i + 2 < n and text[i + 1].isspace() and text[i + 2].isupper())):
                s = "".join(buf).strip()
                if s:
                    sentences.append(s)
                buf = []
                i += 1
                continue
        buf.append(ch)
        i += 1
    tail = "".join(buf).strip()
    if tail:
        sentences.append(tail)
    return sentences


def _prose_parts(text: str) -> list[str]:
    parts: list[str] = []
    condition = ""
    # Protect LaTeX math spans (e.g. $p_{ij} \in [0,1]$) so commas inside intervals never split mid-formula
    protected_math: list[str] = []

    def _stash_math(m: re.Match[str]) -> str:
        protected_math.append(m.group(0))
        return f"\x00M{len(protected_math) - 1}\x00"

    masked = _LATEX_BLOCK_MATH_RE.sub(_stash_math, text)
    masked = _LATEX_INLINE_MATH_RE.sub(_stash_math, masked)
    tokens = re.split(r"([，：:。！？!?；;]|(?<!\d)、|、(?!\d)|(?<!\d),|,(?!\d{3}(?!\d))|\s+(?:and|but|whereas)\s+)", masked, flags=re.I)
    if protected_math:
        tokens = [
            re.sub(r"\x00M(\d+)\x00", lambda m: protected_math[int(m.group(1))], tok)
            for tok in tokens
        ]
    for idx in range(0, len(tokens), 2):
        part = tokens[idx].strip()
        sep = tokens[idx + 1] if idx + 1 < len(tokens) else ""
        if not part:
            continue
        if _CONDITION_PREFIX_RE.search(part):
            condition = f"{part}，"
        elif (
            sep in {":", "："}
            and len(part) <= 16
            and not _NUMERIC_TOKEN_RE.search(part)
            and not _ABSENCE_RE.search(part)
            and not re.search(r"(?:指出|规定|显示|表明|说明|如下|提到|载明|要求|称|说)$", part)
        ):
            condition = f"{condition}{part}" if condition else f"{part}"
        else:
            parts.append(f"{condition}{part}")
            condition = ""
    if condition:
        parts.append(condition.rstrip("，"))
    return parts


def _source_parts(text: str) -> list[str]:
    lines = [
        line
        for line in text.splitlines()
        if not line.lstrip().startswith("|")
        and "注：表格待核" not in line
        and "【符号待核】" not in line
        and "【字符待核】" not in line
    ]
    return [part for sent in _SENTENCE_SPLIT_RE.split("\n".join(lines)) for part in _prose_parts(sent)]


def _supporting_cells(
    number: _NumberFact, phrase: str, sentence: str, cells: Sequence[TableCell], pinned: Sequence[TableCell],
) -> list[TableCell]:
    requested_tables = {f"表{num}" for kind, num in extract_exact_refs(sentence) if kind == "表"}
    target = [cell for cell in cells if not requested_tables or cell.table in requested_tables]
    rows = (
        table_mentions(phrase, [cell.row for cell in target])
        or _axis_mentions(phrase, [cell.row for cell in target], allow_approximate=False)
        or table_mentions(sentence, [cell.row for cell in target])
        or _axis_mentions(sentence, [cell.row for cell in target], allow_approximate=False)
    )
    cols = (
        table_mentions(phrase, [cell.column for cell in target])
        or _axis_mentions(phrase, [cell.column for cell in target], allow_approximate=False)
        or table_mentions(sentence, [cell.column for cell in target])
        or _axis_mentions(sentence, [cell.column for cell in target], allow_approximate=False)
    )
    def _scan(pool: Sequence[TableCell]) -> list[TableCell]:
        found: list[TableCell] = []
        for cell in pool:
            if cell not in target or (rows and cell.row not in rows) or (cols and cell.column not in cols):
                continue
            if not rows and not cols and len(pinned) != 1:
                continue
            if not rows and cols and len(pinned) != 1:
                continue
            if not rows and not cols and number.subject:
                continue
            unit_hint = re.search(r"\(([^()]+)\)\s*$", unicodedata.normalize("NFKC", cell.column))
            column_unit = _number_facts(f"0{unit_hint.group(1)}") if unit_hint else []
            col_no_parens = re.sub(r"[（(][^（）()]*[）)]", "", cell.column)
            column_relation = tuple(dict.fromkeys(m.lastgroup for m in _RELATION_RE.finditer(col_no_parens)))
            matched_cell = False
            for value in _number_facts(cell.value):
                unit = value.unit or (column_unit[0].unit if column_unit else "")
                if number.value == value.value and number.unit == unit and number.relation == (value.relation or column_relation):
                    found.append(cell)
                    matched_cell = True
                    break
            if not matched_cell:
                for raw_header in (cell.column, cell.row):
                    cleaned_header = re.sub(r"^\s*\d+[.、]\s*", "", raw_header or "")
                    for hval in _number_facts(cleaned_header):
                        is_year_hdr = not hval.unit and not hval.relation and bool(
                            re.fullmatch(r"(?:19|20)\d{2}", str(hval.value))
                        )
                        if (hval.unit or hval.relation or is_year_hdr) and (
                            number.value == hval.value
                            and number.unit == hval.unit
                            and number.relation == hval.relation
                        ):
                            found.append(cell)
                            matched_cell = True
                            break
                    if matched_cell:
                        break
        return found

    supports = _scan(pinned or target)
    # When a broad comparison answer cites additional columns of an already-matched row
    # in the same table beyond the initially pinned subset, verify against that table's matching row.
    if not supports and pinned and rows:
        supports = _scan(target)
    return supports


def _contradicts_pinned_cells(
    sentence: str,
    refs: Sequence[int],
    bundle: EvidenceBundle | None,
    citations: Sequence[LiteratureCitation],
) -> list[str]:
    """Flag absence claims that directly contradict a populated pinned table cell."""
    if bundle is None or not _ABSENCE_RE.search(sentence):
        return []
    if re.search(r"[“\"「『][—–\-][”\"」』]|标注为[—–\-]|为[—–\-]", sentence):
        return []
    pinned_items = [
        item for item in bundle.evidence
        if item.row and item.column and item.quote and not _TABLE_DASH_QUOTE_RE.match(item.quote.strip())
    ]
    if not pinned_items:
        return []
    sent_docs = _DOC_ALIAS_RE.findall(sentence)
    ref_set = set(refs)
    found_issues: list[str] = []
    compact_sent = re.sub(r"\s+", "", unicodedata.normalize("NFKC", sentence))
    for item in pinned_items:
        doc_targeted = (
            item.citation_index in ref_set
            or any(_doc_ref_matches(d, item.document_title) for d in sent_docs)
            or (len(citations) == 1 and not sent_docs)
        )
        if not doc_targeted:
            continue
        row_hit = bool(
            table_mentions(sentence, [item.row])
            or _axis_mentions(sentence, [item.row], allow_approximate=True)
        )
        col_hit = bool(
            table_mentions(sentence, [item.column])
            or _axis_mentions(sentence, [item.column], allow_approximate=True)
        )
        if row_hit and col_hit:
            compact_quote = re.sub(r"\s+", "", unicodedata.normalize("NFKC", item.quote))
            if compact_quote and compact_quote in compact_sent:
                continue
            code = f"unsupported_absence:{item.table or 'table'}"
            if code not in found_issues:
                found_issues.append(code)
    return found_issues


def _polarity_issue(phrase: str, source_parts: Sequence[str]) -> bool:
    cleaned = _fact_text(phrase).strip()
    polarity = any(m.lastgroup == "not" for m in _RELATION_RE.finditer(cleaned))
    base = _subject(_MODAL_RE.sub("", cleaned))
    if not base:
        return False
    compatible_polarities: set[bool] = set()
    for raw_part in source_parts:
        part = _fact_text(raw_part)
        source_polarity = any(m.lastgroup == "not" for m in _RELATION_RE.finditer(part))
        if _same_subject(base, _subject(_MODAL_RE.sub("", part))):
            compatible_polarities.add(source_polarity)
    if compatible_polarities:
        return polarity not in compatible_polarities
    # Avoid false-positive polarity flags on cross-lingual summaries (e.g. Chinese claim grounded in English source)
    if polarity and source_parts:
        phrase_has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in base)
        src_sample = " ".join(source_parts[:20])
        src_has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in src_sample)
        if phrase_has_cjk != src_has_cjk:
            return False
    return polarity


@dataclass(frozen=True)
class _TableClaimUnit:
    display_text: str
    value_text: str
    phrase_ctx: str
    sentence_ctx: str
    subject_hint: str
    refs: list[int]


def _extract_markdown_table_units(
    lines: Sequence[str],
    verified_rows: dict[str, EvidenceItem],
) -> tuple[list[str], list[VerifiedClaim], list[_TableClaimUnit]]:
    """Separate verified literal rows, non-literal Markdown table cells, and normal prose lines."""
    prose: list[str] = []
    literal_claims: list[VerifiedClaim] = []
    table_units: list[_TableClaimUnit] = []

    idx = 0
    total = len(lines)
    while idx < total:
        stripped = lines[idx].strip()
        if item := verified_rows.get(stripped):
            literal_claims.append(VerifiedClaim(stripped, [item.id]))
            idx += 1
            continue
        if stripped == TABLE_LOOKUP_NOTE:
            idx += 1
            continue

        # Detect Markdown table block: header row + separator row + 0+ body rows
        if (
            stripped.startswith("|")
            and idx + 1 < total
            and is_markdown_table_separator(lines[idx + 1].strip())
        ):
            raw_headers = split_markdown_table_row(stripped) or []
            headers = [unescape_markdown_table_cell(h) for h in raw_headers]
            sep_cells = split_markdown_table_row(lines[idx + 1].strip()) or []
            if headers and len(headers) == len(sep_cells):
                idx += 2
                label_cols, data_start = table_label_columns(headers)
                cite_cols = {i for i, h in enumerate(headers) if _MD_TABLE_CITE_HEADER_RE.match(h.strip())}
                page_cols = {i for i, h in enumerate(headers) if _MD_TABLE_PAGE_HEADER_RE.match(h.strip())}
                doc_col = next((i for i, h in enumerate(headers) if _MD_TABLE_DOC_HEADER_RE.match(h.strip())), None)
                tbl_col = next((i for i, h in enumerate(headers) if _MD_TABLE_ID_HEADER_RE.match(h.strip())), None)
                row_col = next((i for i, h in enumerate(headers) if _MD_TABLE_ROW_HEADER_RE.match(h.strip())), None)
                col_col = next((i for i, h in enumerate(headers) if _MD_TABLE_COL_HEADER_RE.match(h.strip())), None)
                val_col = next((i for i, h in enumerate(headers) if _MD_TABLE_VAL_HEADER_RE.match(h.strip())), None)
                is_source_cell_table = (val_col is not None) and (row_col is not None or col_col is not None)

                while idx < total and lines[idx].strip().startswith("|"):
                    row_str = lines[idx].strip()
                    idx += 1
                    if item := verified_rows.get(row_str):
                        literal_claims.append(VerifiedClaim(row_str, [item.id]))
                        continue
                    if is_markdown_table_separator(row_str):
                        continue
                    raw_cells = split_markdown_table_row(row_str)
                    if not raw_cells or len(raw_cells) != len(headers):
                        prose.append(row_str)
                        continue
                    cells = [unescape_markdown_table_cell(c) for c in raw_cells]

                    row_refs: list[int] = []
                    effective_cite_cols = set(cite_cols)
                    if not effective_cite_cols:
                        for ci_probe, cell_val in enumerate(cells):
                            if _PURE_CITE_CELL_RE.match(cell_val):
                                effective_cite_cols.add(ci_probe)
                    for ci in sorted(effective_cite_cols):
                        row_refs.extend(_extract_citation_indices(cells[ci]))

                    if is_source_cell_table and val_col is not None:
                        val_text = cells[val_col].strip()
                        if not val_text or _TABLE_DASH_QUOTE_RE.match(val_text):
                            continue
                        cell_refs = _extract_citation_indices(val_text) or row_refs
                        doc_txt = cells[doc_col].strip() if doc_col is not None else ""
                        tbl_txt = cells[tbl_col].strip() if tbl_col is not None else ""
                        row_txt = cells[row_col].strip() if row_col is not None else ""
                        col_txt = cells[col_col].strip() if col_col is not None else ""
                        ctx_parts = [p for p in (doc_txt, tbl_txt, row_txt, col_txt, val_text) if p]
                        subj_src = re.sub(r"^\s*\d+[.、]\s*", "", row_txt)
                        table_units.append(
                            _TableClaimUnit(
                                display_text=row_str,
                                value_text=val_text,
                                phrase_ctx=" ".join(p for p in (row_txt, col_txt, val_text) if p),
                                sentence_ctx=" ".join(ctx_parts),
                                subject_hint=_subject(subj_src),
                                refs=cell_refs,
                            )
                        )
                    else:
                        row_label = " ".join(cells[i].strip() for i in label_cols if i < len(cells) and cells[i].strip())
                        clean_row_label = re.sub(r"^\s*\d+[.、]\s*", "", row_label)
                        tbl_prefix = cells[tbl_col].strip() if tbl_col is not None and tbl_col not in label_cols else ""
                        for j in range(data_start, len(cells)):
                            if j in effective_cite_cols or j in page_cols or j == doc_col or j == tbl_col:
                                continue
                            val_text = cells[j].strip()
                            if not val_text or _TABLE_DASH_QUOTE_RE.match(val_text):
                                continue
                            cell_refs = _extract_citation_indices(val_text) or row_refs
                            col_hdr = headers[j].strip()
                            phrase_ctx = " ".join(p for p in (row_label, col_hdr, val_text) if p)
                            sent_ctx = " ".join(p for p in (tbl_prefix, row_label, col_hdr, val_text) if p)
                            table_units.append(
                                _TableClaimUnit(
                                    display_text=f"{row_label} | {col_hdr}: {val_text}",
                                    value_text=val_text,
                                    phrase_ctx=phrase_ctx,
                                    sentence_ctx=sent_ctx,
                                    subject_hint=_subject(clean_row_label),
                                    refs=cell_refs,
                                )
                            )
                continue

        prose.append(lines[idx])
        idx += 1

    return prose, literal_claims, table_units


def _is_verified_table_derivation(
    sentence: str,
    verified_rows: dict[str, EvidenceItem],
) -> bool:
    """Deterministically verify a table-derived summary sentence (row count, extremum, or exact 2-3 operand arithmetic)
    STRICTLY against already-verified source rows. Returns False on any mismatch or hallucinated number."""
    if not verified_rows or not sentence:
        return False
    items = list(verified_rows.values())
    # 1. Exact row count: '根据原表逐行统计，共 **N** 项 [1]。'
    m_cnt = re.search(r"逐行统计[，,]\s*共\s*\*?\*?(\d+)\*?\*?\s*项", sentence)
    if m_cnt:
        uniq_rows = {it.row for it in items if it.row}
        return int(m_cnt.group(1)) == len(uniq_rows)

    # Extract all numeric cell values AND header/row-label numbers from verified rows
    paren_neg_re = re.compile(r"^\s*(?:[$€£¥￥]\s*)?\(\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)\s*%?\s*\)\s*$")
    num_re = re.compile(r"[+−-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+)")
    cell_vals: list[Decimal] = []
    label_vals: list[Decimal] = []
    for it in items:
        q_raw = (it.quote or "").replace("−", "-").strip()
        mp = paren_neg_re.match(q_raw)
        if mp:
            try:
                cell_vals.append(-Decimal(mp.group(1).replace(",", "")))
            except Exception:
                pass
        else:
            m = num_re.search(q_raw)
            if m:
                try:
                    cell_vals.append(Decimal(m.group(0).replace(",", "")))
                except Exception:
                    pass
        for lbl_txt in (it.row or "", it.column or ""):
            for hm in num_re.finditer(lbl_txt.replace("−", "-")):
                try:
                    label_vals.append(Decimal(hm.group(0).replace(",", "")))
                except Exception:
                    pass
    if not cell_vals:
        return False

    def _in_cells(v: Decimal) -> bool:
        return any(abs(v - cv) <= Decimal("0.0001") for cv in cell_vals)

    def _in_cells_or_labels(v: Decimal) -> bool:
        return _in_cells(v) or any(abs(v - lv) <= Decimal("0.0001") for lv in label_vals)

    # 2. Exact difference: '**D**（由 A 与 B 相减所得）'
    m_diff = re.search(r"\*\*([+-]?\d+(?:\.\d+)?)\*\*（由\s*([+-]?\d+(?:\.\d+)?)\s*与\s*([+-]?\d+(?:\.\d+)?)\s*相减所得）", sentence)
    if m_diff:
        res, a, b = Decimal(m_diff.group(1)), Decimal(m_diff.group(2)), Decimal(m_diff.group(3))
        return _in_cells(a) and _in_cells(b) and (
            abs(res - (a - b)) <= Decimal("0.015") or abs(res - (b - a)) <= Decimal("0.015")
        )

    # 3. Exact ratio / percentage / percentage-change / simple mean
    m_pct = re.search(r"\*\*([+-]?\d+(?:\.\d+)?)%\*\*（([+-]?\d+(?:\.\d+)?)\s*/\s*([+-]?\d+(?:\.\d+)?)\s*×\s*100%?", sentence)
    if m_pct:
        res, a, b = Decimal(m_pct.group(1)), Decimal(m_pct.group(2)), Decimal(m_pct.group(3))
        return _in_cells(a) and _in_cells(b) and b != 0 and abs(res - (a / b * Decimal(100))) <= Decimal("0.05")

    m_ret = re.search(r"\*\*([+-]?\d+(?:\.\d+)?)%\*\*（\(([+-]?\d+(?:\.\d+)?)\s*-\s*([+-]?\d+(?:\.\d+)?)\)\s*/\s*([+-]?\d+(?:\.\d+)?)\s*×\s*100%", sentence)
    if m_ret:
        res, a, b, c = Decimal(m_ret.group(1)), Decimal(m_ret.group(2)), Decimal(m_ret.group(3)), Decimal(m_ret.group(4))
        return (
            _in_cells(a)
            and _in_cells(b)
            and abs(b) == abs(c)
            and c != 0
            and abs(res - ((a - b) / c * Decimal(100))) <= Decimal("0.15")
        )

    m_mean = re.search(r"\*\*([+-]?\d+(?:\.\d+)?)\*\*（\(([^）]+)\)\s*/\s*(\d+)）", sentence)
    if m_mean:
        res = Decimal(m_mean.group(1))
        nums = [Decimal(x) for x in re.findall(r"[+-]?\d+(?:\.\d+)?", m_mean.group(2))]
        cnt = int(m_mean.group(3))
        return bool(nums) and len(nums) == cnt and all(_in_cells(x) for x in nums) and abs(res - sum(nums, Decimal(0)) / Decimal(cnt)) <= Decimal("0.02")

    m_ratio = re.search(r"\*\*([+-]?\d+(?:\.\d+)?)\*\*（([+-]?\d+(?:\.\d+)?)\s*/\s*([+-]?\d+(?:\.\d+)?)）", sentence)
    if m_ratio:
        res, a, b = Decimal(m_ratio.group(1)), Decimal(m_ratio.group(2)), Decimal(m_ratio.group(3))
        return _in_cells(a) and _in_cells(b) and b != 0 and abs(res - (a / b)) <= Decimal("0.02")

    # 4. Exact boolean comparisons: '**Yes/No**（a + b = S vs T）' / '**Yes/No**（a + b = S vs c + d = T）' / '**Yes/No**（row：val）'
    m_sum2 = re.search(r"\*\*(Yes|No)\*\*（([^）]+)=\s*([+-]?\d+(?:\.\d+)?)\s*vs\s*([^）]+)=\s*([+-]?\d+(?:\.\d+)?)）", sentence)
    if m_sum2:
        lhs_nums = [Decimal(x) for x in re.findall(r"[+-]?\d+(?:\.\d+)?", m_sum2.group(2))]
        rhs_nums = [Decimal(x) for x in re.findall(r"[+-]?\d+(?:\.\d+)?", m_sum2.group(4))]
        s_val, t_val = Decimal(m_sum2.group(3)), Decimal(m_sum2.group(5))
        return (
            bool(lhs_nums)
            and bool(rhs_nums)
            and all(_in_cells(x) for x in (*lhs_nums, *rhs_nums))
            and abs(sum(lhs_nums, Decimal(0)) - s_val) <= Decimal("0.015")
            and abs(sum(rhs_nums, Decimal(0)) - t_val) <= Decimal("0.015")
        )
    m_sum_r = re.search(r"\*\*(Yes|No)\*\*（([+-]?\d+(?:\.\d+)?)\s*vs\s*([^）]+)=\s*([+-]?\d+(?:\.\d+)?)）", sentence)
    if m_sum_r:
        lhs_v = Decimal(m_sum_r.group(2))
        rhs_nums = [Decimal(x) for x in re.findall(r"[+-]?\d+(?:\.\d+)?", m_sum_r.group(3))]
        t_val = Decimal(m_sum_r.group(4))
        return _in_cells(lhs_v) and bool(rhs_nums) and all(_in_cells(x) for x in rhs_nums) and abs(sum(rhs_nums, Decimal(0)) - t_val) <= Decimal("0.015")
    m_sum = re.search(r"\*\*(Yes|No)\*\*（([^）]+)=\s*([+-]?\d+(?:\.\d+)?)\s*vs\s*([+-]?\d+(?:\.\d+)?)）", sentence)
    if m_sum:
        lhs_nums = [Decimal(x) for x in re.findall(r"[+-]?\d+(?:\.\d+)?", m_sum.group(2))]
        s_val, t_val = Decimal(m_sum.group(3)), Decimal(m_sum.group(4))
        return bool(lhs_nums) and all(_in_cells(x) for x in lhs_nums) and _in_cells(t_val) and abs(sum(lhs_nums, Decimal(0)) - s_val) <= Decimal("0.015")
    m_bool_single = re.search(r"\*\*(Yes|No)\*\*（([^）]+)）", sentence)
    if m_bool_single:
        no_cites = _CITATION_REF_RE.sub(" ", m_bool_single.group(2))
        nums = [Decimal(x.replace(",", "")) for x in num_re.findall(no_cites.replace("−", "-"))]
        if nums and all(_in_cells_or_labels(v) for v in nums):
            return True

    # 5. Extremum / k-th rank / direct percentage cell citing verified row/col label + cell value
    if sentence.startswith(("原表中最低", "原表中最高", "第 ", "**")):
        no_cites = _CITATION_REF_RE.sub(" ", sentence)
        sent_nums = [Decimal(x.replace(",", "")) for x in num_re.findall(no_cites.replace("−", "-"))]
        if sent_nums and all(_in_cells_or_labels(v) for v in sent_nums):
            return True

    return False


def verify_answer_against_evidence(
    answer: str,
    citations: Sequence[LiteratureCitation],
    *,
    bundle: EvidenceBundle | None = None,
    is_extracts_only: bool = False,
    question: str | None = None,
) -> VerificationResult:
    """Match generated quantities and polarity to locally cited paragraphs or cells."""
    text = (answer or "").strip()
    evidence_items = list(bundle.evidence) if bundle is not None else [
        EvidenceItem(
            id=f"e{idx}",
            citation_index=idx,
            document_id=str(c.document_id),
            document_version=document_version_for(c),
            document_title=c.document_title,
            chunk_id=str(c.chunk_id),
            quote=re.sub(r"\s+", " ", (c.snippet or "").strip())[:160],
            page=c.page_number,
            section_title=c.section_title,
            score=float(c.score),
        )
        for idx, c in enumerate(citations, start=1)
    ]
    missing_slots = list(bundle.missing_slots) if bundle is not None else []
    issues: list[str] = []

    if bundle is not None and bundle.coverage_status == "insufficient":
        return VerificationResult(
            answer_status="insufficient",
            claims=[],
            evidence=evidence_items,
            missing_slots=missing_slots,
            issues=issues,
            verified=True,
        )

    if is_extracts_only:
        fallback_status: AnswerStatus = (
            "partial" if (bundle is not None and bundle.coverage_status == "partial") else "extracts_only"
        )
        return VerificationResult(
            answer_status=fallback_status,
            claims=[],
            evidence=evidence_items,
            missing_slots=missing_slots,
            issues=issues,
            verified=True,
        )

    max_idx = len(citations)
    all_indices = _extract_citation_indices(text)
    seen_oob: set[int] = set()
    for idx in all_indices:
        if (idx < 1 or idx > max_idx) and idx not in seen_oob:
            seen_oob.add(idx)
            issues.append(f"out_of_range_citation:[{idx}]")

    valid_refs = [idx for idx in all_indices if 1 <= idx <= max_idx]

    # Claiming "there is no table" requires evidence; when retrieved citations contain
    # actual tables or uncertain tables (or when no exhaustive evidence exists), flag it.
    if _TABLE_ABSENCE_CLAIM_RE.search(text):
        has_any_table_evidence = any(
            c.chunk_kind == "table" or has_uncertain_table_marker(c.snippet) or bool(markdown_table_cells(c))
            for c in citations
        )
        if has_any_table_evidence:
            issues.append("unsupported_table_absence")

    evidence_by_ref = {
        idx: [item for item in evidence_items if item.citation_index == idx]
        for idx in dict.fromkeys(valid_refs)
    }
    cited_tables = {idx: markdown_table_cells(citations[idx - 1]) for idx in evidence_by_ref}
    cited_parts: dict[int, list[str]] = {}
    for idx in evidence_by_ref:
        cit = citations[idx - 1]
        parts = _source_parts(cit.snippet)
        # Non-table prompts include `parent_context` under `[idx]`; allow verifying prose claims
        # against it too. Table chunks intentionally keep citation context local to `snippet`.
        if cit.parent_context and cit.chunk_kind != "table" and not cited_tables[idx]:
            parts.extend(_source_parts(cit.parent_context))
        cited_parts[idx] = parts
    cited_numbers = {idx: [value for part in parts for value in _number_facts(part)] for idx, parts in cited_parts.items()}
    pinned_tables = {
        idx: [TableCell(item.table, item.row, item.column, item.quote) for item in items if item.row and item.column]
        for idx, items in evidence_by_ref.items()
    }
    target_tables = set(bundle.table_refs if bundle else ())
    candidate_refs = {
        idx: set(extract_exact_refs(f"{citations[idx - 1].figure_label or ''}\n{citations[idx - 1].snippet}"))
        for idx in evidence_by_ref
    }
    claims: list[VerifiedClaim] = []
    supported_numbers: list[tuple[_NumberFact, list[str]]] = []
    pending_recap_checks: list[tuple[VerifiedClaim, _NumberFact]] = []

    # Check literal source rows as tuples and parse any LLM-generated Markdown tables cell-by-cell.
    verified_rows = source_rows(bundle, citations) if bundle and "|" in text else {}
    prose, literal_claims, table_units = _extract_markdown_table_units(text.splitlines(), verified_rows)
    claims.extend(literal_claims)

    def _verify_number_against_refs(
        number: _NumberFact,
        part_ctx: str,
        sent_ctx: str,
        ref_ids: Sequence[int],
    ) -> list[str]:
        sent_table_refs = {(k, n) for k, n in extract_exact_refs(sent_ctx) if k == "表"}
        matched: list[str] = []
        for idx in ref_ids:
            # Enforce target table ref when citing a table chunk or when the sentence itself
            # references a table; allow non-table companion prose chunks on mixed queries.
            if target_tables and (cited_tables[idx] or sent_table_refs):
                if not target_tables.intersection(candidate_refs[idx]):
                    continue
            cells = _supporting_cells(number, part_ctx, sent_ctx, cited_tables[idx], pinned_tables[idx])
            prose_allowed = not pinned_tables[idx] and not (
                cited_tables[idx] and (target_tables or sent_table_refs)
            )
            if cells or (prose_allowed and any(_match_number(number, value) for value in cited_numbers[idx])):
                matched.extend(
                    item.id for item in evidence_by_ref[idx]
                    if not item.row or TableCell(item.table, item.row, item.column or "", item.quote) in cells
                )
        return matched

    for unit in table_units:
        ref_ids = [idx for idx in dict.fromkeys(unit.refs) if idx in evidence_by_ref]
        ev_ids = [item.id for idx in ref_ids for item in evidence_by_ref[idx]]
        matched_ids: list[str] = []
        claim_issues = [f"out_of_range_citation:[{idx}]" for idx in dict.fromkeys(unit.refs) if idx not in ref_ids]
        raw_nums = _number_facts(unit.value_text)
        for num in raw_nums:
            effective_num = (
                num
                if num.subject or not unit.subject_hint
                else _NumberFact(num.token, num.value, num.unit, num.relation, unit.subject_hint)
            )
            matched = _verify_number_against_refs(effective_num, unit.phrase_ctx, unit.sentence_ctx, ref_ids)
            if not matched and effective_num is not num:
                # Fallback with bare subject only when matching table cells that already pinned row+col
                for idx in ref_ids:
                    if target_tables and (cited_tables[idx] or any(k == "表" for k, _ in extract_exact_refs(unit.sentence_ctx))):
                        if not target_tables.intersection(candidate_refs[idx]):
                            continue
                    cells = _supporting_cells(num, unit.phrase_ctx, unit.sentence_ctx, cited_tables[idx], pinned_tables[idx])
                    if cells:
                        matched.extend(
                            item.id for item in evidence_by_ref[idx]
                            if not item.row or TableCell(item.table, item.row, item.column or "", item.quote) in cells
                        )
            if matched:
                supported_numbers.append((effective_num, matched))
                matched_ids.extend(matched)
            else:
                code = "unsupported_number" if unit.refs else "uncited_numeric_claim"
                claim_issues.append(f"{code}:{num.token}")
        if not raw_nums and not _ABSENCE_RE.search(unit.value_text):
            sources = [phrase for idx in ref_ids for phrase in cited_parts[idx]]
            if _polarity_issue(unit.phrase_ctx, sources):
                claim_issues.append("unsupported_condition" if unit.refs else "uncited_condition_claim")
        if unit.refs or raw_nums or claim_issues:
            issues.extend(claim_issues)
            claims.append(
                VerifiedClaim(
                    unit.display_text,
                    list(dict.fromkeys(matched_ids or ev_ids)),
                    not claim_issues,
                    claim_issues,
                )
            )

    # Keep bullet/numbered-list lines bound to their closing [n] across internal semicolons/clauses
    # while still joining soft-wrapped non-bullet English prose lines for _split_sentences.
    prose_sentences: list[str] = []
    prose_buf: list[str] = []

    def _flush_prose_buf() -> None:
        if prose_buf:
            prose_sentences.extend(_split_sentences("\n".join(prose_buf)))
            prose_buf.clear()

    for raw_line in prose:
        stripped_ln = raw_line.strip()
        if not stripped_ln:
            _flush_prose_buf()
            continue
        is_bullet_line = bool(re.match(r"^(?:[-+*]\s+|\d+[\.、)]\s+)", stripped_ln))
        if is_bullet_line:
            _flush_prose_buf()
            line_sents = _split_sentences(stripped_ln)
            if len(line_sents) >= 2:
                tail_refs = _extract_citation_indices(line_sents[-1])
                if tail_refs:
                    suffix = " " + " ".join(f"[{r}]" for r in dict.fromkeys(tail_refs))
                    line_sents = [
                        s if _extract_citation_indices(s) else f"{s}{suffix}"
                        for s in line_sents
                    ]
            prose_sentences.extend(line_sents)
        else:
            prose_buf.append(raw_line)
    _flush_prose_buf()
    all_prose_parts = [
        part
        for raw_sent in prose_sentences
        if (cleaned_sent := _LIST_MARKER_RE.sub("", raw_sent.strip()))
        for part in _prose_parts(cleaned_sent)
    ]
    all_absence_clauses = bool(all_prose_parts) and not verified_rows and not table_units and all(
        (_ABSENCE_RE.search(p) or _REFUSAL_HINT_RE.search(p)) and not _number_facts(p)
        for p in all_prose_parts
    )
    is_refusal_answer = bool(_REFUSAL_HINT_RE.search(text)) and (not valid_refs or all_absence_clauses)
    if not valid_refs and not is_refusal_answer:
        issues.append("missing_citations")

    for raw_sent in prose_sentences:
        sent = _LIST_MARKER_RE.sub("", raw_sent.strip())
        if not sent:
            continue
        if verified_rows and _is_verified_table_derivation(sent, verified_rows):
            ev_ids = list(dict.fromkeys(it.id for it in verified_rows.values()))
            claims.append(VerifiedClaim(sent, ev_ids, True, []))
            continue
        recap = _RECAP_RE.match(sent)
        is_leadin = bool(_LEADIN_HEADING_RE.search(sent))
        sent_refs = _extract_citation_indices(sent)
        absence_contradictions = _contradicts_pinned_cells(sent, sent_refs, bundle, citations)
        if absence_contradictions:
            issues.extend(absence_contradictions)
            ev_ids = [item.id for idx in dict.fromkeys(sent_refs) if idx in evidence_by_ref for item in evidence_by_ref[idx]]
            claims.append(VerifiedClaim(sent, list(dict.fromkeys(ev_ids)), False, list(absence_contradictions)))
            continue

        parts = _prose_parts(sent[recap.end():] if recap else sent)
        # Backward propagation within sentence (standard trailing [n])
        next_refs: list[int] = []
        parts_with_refs: list[tuple[str, list[int]]] = []
        for part in reversed(parts):
            next_refs = _extract_citation_indices(part) or next_refs
            parts_with_refs.append((part, next_refs))
        ordered_parts = list(reversed(parts_with_refs))

        # Forward propagation within sentence from explicit lead-in source citations
        # (e.g. '根据文献 [1]，A，B' or '文献 [2] 规定 A，B')
        lead_refs: list[int] = []
        propagated_parts: list[tuple[str, list[int]]] = []
        for part, refs in ordered_parts:
            own_refs = _extract_citation_indices(part)
            if own_refs and (not _number_facts(part) or _LEADIN_CITE_PREFIX_RE.match(part)):
                lead_refs = own_refs
            effective_refs = refs or lead_refs
            propagated_parts.append((part, effective_refs))

        for part, refs in propagated_parts:
            ref_ids = [idx for idx in dict.fromkeys(refs) if idx in evidence_by_ref]
            ev_ids = [item.id for idx in ref_ids for item in evidence_by_ref[idx]]
            matched_ids: list[str] = []
            claim_issues = [f"out_of_range_citation:[{idx}]" for idx in dict.fromkeys(refs) if idx not in ref_ids]
            factual_nums = _number_facts(part)
            deferred_nums: list[_NumberFact] = []
            for number in factual_nums:
                matched = _verify_number_against_refs(number, part, sent, ref_ids)
                if matched:
                    supported_numbers.append((number, matched))
                elif not refs and (recap or is_leadin) and number.subject:
                    deferred_nums.append(number)
                else:
                    code = "unsupported_number" if refs else "uncited_numeric_claim"
                    claim_issues.append(f"{code}:{number.token}")
                matched_ids.extend(matched)

            if not factual_nums and not _ABSENCE_RE.search(part):
                sources = [phrase for idx in ref_ids for phrase in cited_parts[idx]]
                if _polarity_issue(part, sources):
                    claim_issues.append("unsupported_condition" if refs else "uncited_condition_claim")

            if refs or factual_nums or claim_issues:
                issues.extend(claim_issues)
                claim = VerifiedClaim(part, list(dict.fromkeys(matched_ids or ev_ids)), not claim_issues, claim_issues)
                claims.append(claim)
                for dnum in deferred_nums:
                    pending_recap_checks.append((claim, dnum))

    # Pass 2: resolve uncited recap / question-echo lead-in numbers against all cited numbers verified in the answer
    for claim, number in pending_recap_checks:
        matched: list[str] = []
        for prior, prior_ids in reversed(supported_numbers):
            if (number.value, number.unit, number.relation) == (
                prior.value, prior.unit, prior.relation
            ) and _recap_subject_matches(number.subject, prior.subject):
                matched = prior_ids
                break
        if matched:
            for eid in matched:
                if eid not in claim.evidence_ids:
                    claim.evidence_ids.append(eid)
        else:
            issue_code = f"uncited_numeric_claim:{number.token}"
            claim.issues.append(issue_code)
            claim.supported = False
            issues.append(issue_code)

    # Optional intent-output consistency guard for table answers when `question` is provided:
    # prevent a raw uncomputed cell dump or raw absolute number from passing as verified when the
    # question explicitly demands a percentage calculation, arithmetic change, or Yes/No boolean verdict.
    if question and verified_rows:
        q_low = question.casefold()
        first_prose = next((ln.strip() for ln in prose if ln.strip()), "")
        if re.search(
            r"\b(?:percent(?:age)?\s+(?:change|of\s+(?:the\s+)?(?:total|constitution|proportion|composition)|"
            r"constitution|proportion|composition|increase|decrease|decline|higher|lower)|"
            r"growth\s+rate|rate\s+of\s+growth)\b",
            q_low,
        ):
            if not first_prose or "%" not in first_prose:
                issues.append("intent_mismatch:expected_percentage")
        elif re.search(r"\b(?:increase\s*/\s*\(?decrease\)?|(?:net\s+)?(?:increase|decrease)\s+in|difference\s+between)\b", q_low):
            if not first_prose:
                issues.append("intent_mismatch:expected_computed_difference")
        elif re.match(r"^\s*(?:is|are|was|were|does|do|did)\b", q_low):
            if not re.search(r"\b(?:yes|no)\b|是否|是的|不是", first_prose, re.I):
                issues.append("intent_mismatch:expected_boolean")

    if not citations:
        status: AnswerStatus = "insufficient"
    elif issues:
        status = "partial"
    elif bundle is not None and bundle.coverage_status == "partial":
        status = "partial"
    elif is_refusal_answer:
        status = "insufficient"
    else:
        status = "answer"
    return VerificationResult(
        answer_status=status,
        claims=claims,
        evidence=evidence_items,
        missing_slots=missing_slots,
        issues=list(dict.fromkeys(issues)),
        verified=not issues,
    )

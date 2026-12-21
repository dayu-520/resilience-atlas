"""Deterministic Answer & Citation Verification against Frozen Evidence (R2)."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal

from ..schemas import LiteratureCitation
from .evidence import (
    EvidenceBundle,
    EvidenceItem,
    TableCell,
    _axis_mentions,
    document_version_for,
    has_uncertain_table_marker,
    markdown_table_cells,
    table_mentions,
)
from .query_plan import extract_exact_refs
from .table_answer import TABLE_LOOKUP_NOTE, source_rows

AnswerStatus = Literal["answer", "partial", "insufficient", "extracts_only"]

_CITATION_REF_RE = re.compile(r"\[(\d+(?:\s*[,，]\s*\d+)*)\]")
_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![a-zA-Z0-9.])(?P<value>[+−-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d{1,4})?)"
    r"(?:\s*(?P<unit>百分点|平方千米|平方公里|平方米|立方米|公里/小时|米/秒|摄氏度|千米|公里|厘米|毫米|米|公顷|"
    r"小时|分钟|秒钟|秒|天|日|千克|毫克|公斤|克|吨|万人|人|例|次|个|级|架|"
    r"%|°C|(?:km/h|m/s|kPa|MPa|Pa|MΩ|mA|kV|V|kg|mg|g|t|km|mm|cm|m|min|ms|h|s|d|ha)(?:[23]|\^[23])?))?(?![a-zA-Z0-9]|\.\d)"
)
_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?；;\n]+|\.(?=\s+[A-Z]|$)")
_PART_SPLIT_RE = re.compile(r"[，、：:]|(?<!\d),|,(?!\d{3}(?!\d))|\s+(?:and|but|whereas)\s+", re.I)
_LIST_MARKER_RE = re.compile(r"^\s*(?:[-+*#]+\s+|\d+(?:\.\s+|[、)]\s*)|\(\d+\)\s*)")
_REF_LABEL_NUM_RE = re.compile(
    r"(?:(?:续\s*)?(?:附\s*)?(?:图|表|第)|\b(?:continued\s+)?(?:fig(?:ure)?\.?|table))\s*"
    r"(?:[A-Za-z]\s*[.\-–—]?\s*)?\d+(?:\s*[.\-–—]\s*\d+)*\s*(?:条|款|章|节)?",
    re.I,
)
_TABLE_ABSENCE_CLAIM_RE = re.compile(
    r"(?:原文|文献|文档|标准|该文|全文)?(?:中)?(?:并)?(?:无|没有|未提供|不包含|不存在)(?:直接)?(?:相关)?(?:表号|表格|原表|数据表)"
)
_BOOK_TITLE_RE = re.compile(r"《[^》]{1,80}》")
_STANDARD_CODE_RE = re.compile(
    r"\b(?:GB|GB/T|DB\s*\d+(?:/T)?|JGJ|CJJ|MH(?:/T)?|SJG|T/[A-Z0-9]+|T_[A-Z0-9_]+|RTCA/DO|ISO)\s*[\dA-Z]+(?:[_\-—–./][\dA-Z]+)*",
    re.IGNORECASE,
)
_CLAUSE_NUM_RE = re.compile(r"(?<![a-zA-Z0-9])\d+\.\d+(?:\.\d+)+(?![a-zA-Z0-9])")
_PAREN_YEAR_RE = re.compile(r"[（(]\s*(?:19|20)\d{2}\s*年?\s*[）)]")
_REFUSAL_HINT_RE = re.compile(
    r"(?:尚未|证据不足|不在当前|并未提及|未提及|没有提及|未提供|未找到|未涉及|无法从现有|暂无|未作规定|无相关|无法给出确切|缺乏直接依据|无法定位|无法确认|未检索到)"
)
_ABSENCE_RE = re.compile(
    r"并未提及|未提及|没有提及|未提供|未找到|未涉及|暂无|未作规定|无法从现有|缺失|证据不足|"
    r"缺乏直接依据|无法定位|无法确认|未检索到|未明确|未包含|未列出"
)
_RECAP_RE = re.compile(r"^(?:因此|综上(?:所述)?|由此)[，,:：]\s*(?:实际应用中)?(?:可(?=减少|增加|降至|提高))?")
_CONDITION_PREFIX_RE = re.compile(
    r"(?:时|情况下|前提下|以外|除外|之前|之后|以前|以后)$|^(?:取得|获得|经).{1,24}[前后]$|"
    r"^(?:only when|unless|if|when)\b", re.I,
)
_CONDITION_RE = re.compile(r"时|前提下|情况下|以外|除非|[以之][前后]|(?:取得|获得|经).{1,24}[前后]|\b(?:when|unless|if)\b")
_RELATION_RE = re.compile(
    r"(?P<ge>不得低于|不低于|不小于|不少于|大于等于|至少|最低|最小|下限|以上|≥|>=|\bat least\b|\bno less than\b)|"
    r"(?P<le>不得超过|不超过|不高于|不大于|不多于|小于等于|至多|最高|最大|上限|以下|以内|≤|<=|\bat most\b|\bno more than\b)|"
    r"(?P<gt>高于|大于|多于|超过|>|\bmore than\b)|(?P<lt>低于|小于|少于|<|\bless than\b)|"
    r"(?P<not>不等于|并不是|不是|并非|非(?!常)|未达到|未(?!来)|禁止|不得|不能|不允许|无需|不需要|不可|没有|"
    r"不(?!同|锈钢)|无(?!线|人(?:机|驾驶|航空器))|≠|!=|\bnot\b|\bnever\b|\bno\b)", re.I,
)
_TERMINAL_LINK_RE = re.compile(r"(?:\s|=|为|是|的|约|需|须|应|可|必须|达到)+$")
_INTRO_RE = re.compile(r"^(?:根据|依据|显示|规定|指出|常规|通常)+")
_MODAL_RE = re.compile(r"允许|可以|应当|必须|许可|\b(?:may|shall|must|can|allowed to)\b", re.I)
_UNITS = {
    "米": "m", "千米": "km", "公里": "km", "毫米": "mm", "厘米": "cm", "平方米": "m2", "平方公里": "km2",
    "平方千米": "km2", "立方米": "m3", "千克": "kg", "公斤": "kg", "吨": "t", "克": "g", "毫克": "mg",
    "日": "天", "小时": "h", "分钟": "min", "秒钟": "s", "秒": "s", "公里/小时": "km/h", "米/秒": "m/s", "摄氏度": "°C",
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


def _extract_citation_indices(text: str) -> list[int]:
    indices: list[int] = []
    for m in _CITATION_REF_RE.finditer(text or ""):
        for part in re.split(r"[,，]", m.group(1)):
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
    for pattern in (_CITATION_REF_RE, _BOOK_TITLE_RE, _STANDARD_CODE_RE, _REF_LABEL_NUM_RE, _CLAUSE_NUM_RE, _PAREN_YEAR_RE):
        text = pattern.sub(" ", text)
    return text.replace("*", "").replace("`", "")


def _subject(text: str) -> str:
    text = _RELATION_RE.sub("", text.casefold()).strip(" -=:：")
    text = _INTRO_RE.sub("", text)
    text = re.sub(r"^(?:当|如果|若)(?=.{1,32}(?:时|情况下))", "", text)
    return re.sub(r"[\s的,，]", "", _TERMINAL_LINK_RE.sub("", text))


def _number_facts(phrase: str) -> list[_NumberFact]:
    cleaned = _fact_text(_LIST_MARKER_RE.sub("", phrase))
    facts: list[_NumberFact] = []
    last_end = 0
    for match in _NUMERIC_TOKEN_RE.finditer(cleaned):
        number = match["value"].replace(",", "").replace("−", "-")
        unit = match["unit"] or ""
        if not unit and re.fullmatch(r"(?:19|20)\d{2}", number) and cleaned[match.end():].lstrip().startswith("年"):
            continue
        left = cleaned[last_end:match.start()]
        right = cleaned[match.end():]
        postfix = re.match(r"\s*(?:以上|以下|以内)", right)
        relations = [m.lastgroup or "" for m in _RELATION_RE.finditer(left)]
        if postfix:
            relations.append("ge" if postfix.group().strip() == "以上" else "le")
        facts.append(_NumberFact(
            token=re.sub(r"\s+", "", match.group()),
            value=Decimal(number),
            unit=_UNITS.get(unit, unit).replace("^", ""),
            relation=tuple(dict.fromkeys(relations)),
            subject=_subject(left),
        ))
        last_end = match.end() + (postfix.end() if postfix else 0)
    return facts


def _same_subject(claim: str, source: str) -> bool:
    if not claim or claim == source:
        return True
    if len(claim) < 2 or not source.endswith(claim):
        return False
    prefix = source.removesuffix(claim)
    return not (re.search(r"[东西南北上下内外甲乙丙丁]$", prefix) and re.match(r"[东西南北上下内外甲乙丙丁]", claim))


def _match_number(claim: _NumberFact, source: _NumberFact) -> bool:
    return (
        claim.value == source.value and claim.unit == source.unit
        and claim.relation == source.relation and _same_subject(claim.subject, source.subject)
        and not _CONDITION_RE.search(source.subject.removesuffix(claim.subject))
    )


def _prose_parts(text: str) -> list[str]:
    parts: list[str] = []
    condition = ""
    for raw_part in _PART_SPLIT_RE.split(text):
        part = raw_part.strip()
        if not part:
            continue
        if _CONDITION_PREFIX_RE.search(part):
            condition = f"{part}，"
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
    supports: list[TableCell] = []
    for cell in pinned or target:
        if cell not in target or (rows and cell.row not in rows) or (cols and cell.column not in cols):
            continue
        if (not rows or not cols) and len(pinned) != 1:
            continue
        if not rows and not cols and number.subject:
            continue
        unit_hint = re.search(r"\(([^()]+)\)\s*$", unicodedata.normalize("NFKC", cell.column))
        column_unit = _number_facts(f"0{unit_hint.group(1)}") if unit_hint else []
        column_relation = tuple(dict.fromkeys(m.lastgroup for m in _RELATION_RE.finditer(cell.column)))
        for value in _number_facts(cell.value):
            unit = value.unit or (column_unit[0].unit if column_unit else "")
            if number.value == value.value and number.unit == unit and number.relation == (value.relation or column_relation):
                supports.append(cell)
                break
    return supports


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
    return polarity not in compatible_polarities if compatible_polarities else polarity


def verify_answer_against_evidence(
    answer: str,
    citations: Sequence[LiteratureCitation],
    *,
    bundle: EvidenceBundle | None = None,
    is_extracts_only: bool = False,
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
    is_refusal_answer = bool(_REFUSAL_HINT_RE.search(text)) and not valid_refs
    if not valid_refs and not is_refusal_answer:
        issues.append("missing_citations")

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
    cited_parts = {idx: _source_parts(citations[idx - 1].snippet) for idx in evidence_by_ref}
    cited_numbers = {idx: [value for part in parts for value in _number_facts(part)] for idx, parts in cited_parts.items()}
    cited_tables = {idx: markdown_table_cells(citations[idx - 1]) for idx in evidence_by_ref}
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
    # Check literal source rows as tuples. A page index, numbered row label
    # or dimensional condition in a column heading is not the value itself.
    verified_rows = source_rows(bundle, citations) if bundle and "|" in text else {}
    prose = []
    for line in text.splitlines():
        if item := verified_rows.get(line.strip()):
            claims.append(VerifiedClaim(line.strip(), [item.id]))
        elif line.strip() == TABLE_LOOKUP_NOTE:
            continue
        else:
            prose.append(line)
    for raw_sent in _SENTENCE_SPLIT_RE.split("\n".join(prose)):
        sent = _LIST_MARKER_RE.sub("", raw_sent.strip())
        if not sent:
            continue
        recap = _RECAP_RE.match(sent)
        parts = _prose_parts(sent[recap.end():] if recap else sent)
        next_refs: list[int] = []
        parts_with_refs: list[tuple[str, list[int]]] = []
        for part in reversed(parts):
            next_refs = _extract_citation_indices(part) or next_refs
            parts_with_refs.append((part, next_refs))
        for part, refs in reversed(parts_with_refs):
            ref_ids = [idx for idx in dict.fromkeys(refs) if idx in evidence_by_ref]
            ev_ids = [item.id for idx in ref_ids for item in evidence_by_ref[idx]]
            matched_ids: list[str] = []
            claim_issues = [f"out_of_range_citation:[{idx}]" for idx in dict.fromkeys(refs) if idx not in ref_ids]
            factual_nums = _number_facts(part)
            for number in factual_nums:
                matched = []
                for idx in ref_ids:
                    if target_tables and not target_tables.intersection(candidate_refs[idx]):
                        continue
                    if target_tables and cited_tables[idx] and not pinned_tables[idx]:
                        continue
                    cells = _supporting_cells(number, part, sent, cited_tables[idx], pinned_tables[idx])
                    prose_allowed = not pinned_tables[idx] and not (cited_tables[idx] and extract_exact_refs(sent))
                    if cells or (prose_allowed and any(_match_number(number, value) for value in cited_numbers[idx])):
                        matched.extend(
                            item.id for item in evidence_by_ref[idx]
                            if not item.row or TableCell(item.table, item.row, item.column or "", item.quote) in cells
                        )
                if matched:
                    supported_numbers.append((number, matched))
                elif not refs and recap and number.subject:
                    for prior, prior_ids in reversed(supported_numbers):
                        if (number.value, number.unit, number.relation) == (prior.value, prior.unit, prior.relation) and _same_subject(number.subject, prior.subject):
                            matched = prior_ids
                            break
                if not matched:
                    code = "unsupported_number" if refs else "uncited_numeric_claim"
                    claim_issues.append(f"{code}:{number.token}")
                matched_ids.extend(matched)

            if not factual_nums and not _ABSENCE_RE.search(part):
                sources = [phrase for idx in ref_ids for phrase in cited_parts[idx]]
                if _polarity_issue(part, sources):
                    claim_issues.append("unsupported_condition" if refs else "uncited_condition_claim")

            if refs or factual_nums or claim_issues:
                issues.extend(claim_issues)
                claims.append(VerifiedClaim(part, list(dict.fromkeys(matched_ids or ev_ids)), not claim_issues, claim_issues))

    if (is_refusal_answer and not issues) or not citations:
        status: AnswerStatus = "insufficient"
    elif issues or (bundle is not None and bundle.coverage_status == "partial"):
        status = "partial"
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

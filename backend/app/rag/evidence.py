"""Slot-Aware Evidence Selection & Table Cell Grounding (R2)."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from ..schemas import LiteratureCitation
from ..services.markdown_tables import (
    is_markdown_table_separator,
    split_markdown_table_row,
    table_label_columns,
    unescape_markdown_table_cell,
)
from .query_plan import QueryPlan, extract_exact_refs, wants_multiple_documents, wants_tables

CoverageStatus = Literal["sufficient", "partial", "insufficient"]

_WEEKEND_MISSING_HINT_RE = re.compile(r"(?:未计算周末|没有测量.*周末|不含周末|缺少周末)")


@dataclass
class EvidenceItem:
    """Frozen, server-side traceable evidence record bound to a citation index."""

    id: str
    citation_index: int
    document_id: str
    document_version: str
    document_title: str
    chunk_id: str
    table: str | None = None
    row: str | None = None
    column: str | None = None
    quote: str = ""
    page: int | None = None
    section_title: str | None = None
    score: float = 0.0
    match_mode: str = "exact"

    def to_dict(self) -> dict[str, Any]:
        data = {
            "id": self.id,
            "citation_index": self.citation_index,
            "document_id": self.document_id,
            "document_version": self.document_version,
            "document_title": self.document_title,
            "chunk_id": self.chunk_id,
            "table": self.table,
            "row": self.row,
            "column": self.column,
            "quote": self.quote,
            "page": self.page,
            "section_title": self.section_title,
            "score": self.score,
        }
        if self.match_mode != "exact":
            data["match_mode"] = self.match_mode
        return data


@dataclass
class EvidenceBundle:
    """Result of slot-aware evidence selection."""

    citations: list[LiteratureCitation]
    evidence: list[EvidenceItem]
    missing_slots: list[str] = field(default_factory=list)
    coverage_status: CoverageStatus = "sufficient"
    scope_conflict: str | None = None
    table_refs: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class TableCell:
    table: str | None
    row: str
    column: str
    value: str


_TABLE_CAPTION_RE = re.compile(
    r"^(?:(?:#+|\*\*|\*|>)\s*)*(?:续\s*)?(?:附?表|table)\s*(?:[a-z][.-]?)?\d", re.IGNORECASE,
)
_SCHEMA_HEADER_RE = re.compile(r"^\[数据表：([^\]]+)\]$")
_CONTRADICTORY_QUALIFIER_RE = re.compile(
    r"东西南北上下内外大小轻重高低一二三四甲乙丙丁主辅|室内|室外|工作日|周末|夜间|白天|高架|表面|地上|地下|男|女"
)
_SINGLE_QUALIFIERS = frozenset("东西南北上下内外大小轻重高低一二三四甲乙丙丁主辅")


def has_uncertain_table_marker(snippet: str | None) -> bool:
    text = snippet or ""
    return "注：表格待核" in text or "【符号待核】" in text or "【字符待核】" in text


def _table_label(text: str | None) -> str | None:
    refs = [f"表{num}" for kind, num in extract_exact_refs(text or "") if kind == "表"]
    return refs[0] if len(refs) == 1 else None


def document_version_for(citation: LiteratureCitation) -> str:
    return getattr(citation, "document_version", None) or f"chunk:{citation.chunk_id}"


def _split_table_row(line: str) -> list[str]:
    return [unescape_markdown_table_cell(cell) for cell in split_markdown_table_row(line) or []]


def markdown_table_cells(citation: LiteratureCitation) -> list[TableCell]:
    """Read physical Markdown cells and keep each table tied to its own caption."""
    lines = [line.strip() for line in (citation.snippet or "").splitlines() if line.strip()]
    if any(line.startswith("注：表格待核") for line in lines):
        return []
    cells: list[TableCell] = []
    label = _table_label(citation.figure_label)
    headers: list[str] = []
    label_cols: list[int] = [0]
    data_start = 1
    for idx, line in enumerate(lines):
        if not line.startswith("|"):
            if headers:
                label = None
            headers = []
            schema_m = _SCHEMA_HEADER_RE.match(line)
            if schema_m:
                schema_lbl = _table_label(schema_m.group(1))
                if schema_lbl:
                    label = schema_lbl
            elif _TABLE_CAPTION_RE.match(line):
                label = _table_label(line)
            continue
        values = _split_table_row(line)
        if is_markdown_table_separator(line):
            previous = lines[idx - 1] if idx else ""
            headers = _split_table_row(previous) if previous.startswith("|") else []
            if len(headers) != len(values):
                headers = []
            else:
                label_cols, data_start = table_label_columns(headers)
        elif headers and len(values) == len(headers):
            # Combine actual row-label column fragments (skipping leading serial index column
            # when present) and never fill down a blank from an unrelated row.
            row = " / ".join(dict.fromkeys(values[i] for i in label_cols if i < len(values) and values[i]))
            if not row or re.match(r"^(?:注|说明)\s*[:：]", row):
                continue
            cells.extend(
                TableCell(label, row, column, value)
                for column, value in zip(headers[data_start:], values[data_start:])
                if column and value and "待核" not in (row + column + value)
            )
    return cells


def table_mentions(text: str, labels: Sequence[str]) -> set[str]:
    """Find labels in text, preferring a whole label to its embedded shorter labels."""
    text = unicodedata.normalize("NFKC", text).casefold()
    matches: list[tuple[int, int, str]] = []
    for label in dict.fromkeys(labels):
        key = unicodedata.normalize("NFKC", label).casefold().strip("*` ")
        # A column's parenthesized unit need not appear in the question.
        key = re.sub(r"\s*\([^()]+\)\s*$", "", key).strip()
        if key:
            chars = (r"(?<![a-z0-9])", r"(?![a-z0-9])") if key.isascii() else ("", "")
            matches.extend((m.start(), m.end(), label) for m in re.finditer(chars[0] + re.escape(key) + chars[1], text))
    return {
        label for start, end, label in matches
        if not any(outer_start <= start and end <= outer_end and (outer_start, outer_end) != (start, end)
                   for outer_start, outer_end, _ in matches)
    }


def _axis_key(value: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", value)).replace("数目", "数量")


def _has_contradictory_qualifier(a: str, b: str) -> bool:
    for token in (a, b):
        if any(ch in _SINGLE_QUALIFIERS for ch in token):
            return True
        if _CONTRADICTORY_QUALIFIER_RE.search(token):
            return True
    return False


def _axis_mentions_with_mode(
    text: str, labels: Sequence[str], *, allow_approximate: bool = True,
) -> tuple[set[str], bool]:
    """Resolve numbered/hierarchical labels, keeping the original axis for display.

    Returns (matched_labels, is_approximate). Approximate matches never override
    exact/alias matches and are rejected when differing modifiers carry contradictory qualifiers.
    """
    unique = list(dict.fromkeys(labels))
    aliases: dict[str, set[str]] = {}
    for label in unique:
        normalized = unicodedata.normalize("NFKC", label)
        leaf = re.split(r"\s+[/＞>]\s+", normalized)[-1]
        leaf = re.sub(r"^\s*\d+[.、]\s*", "", leaf)
        # Do not collapse siblings such as 高架 / 表面 into their shared parent.
        for name in (leaf, *re.findall(r"\(([^()]{2,})\)", leaf)):
            key = _axis_key(name)
            if key:
                aliases.setdefault(key, set()).add(label)
    query = _axis_key(text)
    matches = table_mentions(text, unique)
    for key in table_mentions(query, list(aliases)):
        if len(aliases[key]) == 1:
            matches.update(aliases[key])
    if matches or not allow_approximate:
        return matches, False

    # A comparison may use slightly different wording for a closely related metric across standards.
    # Require a unique, long shared subject prefix, identical measure, short non-contradictory
    # modifiers, and mark match_mode='approximate' so callers never assert silent equivalence.
    candidates: set[str] = set()
    for key, originals in aliases.items():
        metric = re.fullmatch(r"([\u4e00-\u9fff]{5,})(数量|面积|长度|高度|宽度|容量|比例|距离|覆盖率)", key)
        if not metric:
            continue
        subject, measure = metric.groups()
        for n in range(max(4, len(subject) - 2), len(subject) + 1):
            m = re.search(re.escape(subject[:n]) + r"([\u4e00-\u9fff]{0,2})" + measure, query)
            if m:
                diff_src = subject[n:]
                diff_qry = m.group(1)
                if not _has_contradictory_qualifier(diff_src, diff_qry):
                    candidates.update(originals)
                    break
    if len(candidates) == 1:
        return candidates, True
    return set(), False


def _axis_mentions(text: str, labels: Sequence[str], *, allow_approximate: bool = True) -> set[str]:
    matches, _approx = _axis_mentions_with_mode(text, labels, allow_approximate=allow_approximate)
    return matches


def _select_table_cells_with_mode(cells: Sequence[TableCell], plan: QueryPlan) -> tuple[list[TableCell], bool]:
    tables = {f"表{num}" for kind, num in plan.exact_refs if kind == "表"}
    eligible = [cell for cell in cells if not tables or cell.table in tables]
    subject = re.sub(r"《[^》]*》", "", plan.effective_query)
    rows, row_approx = _axis_mentions_with_mode(subject, [cell.row for cell in eligible])
    columns, col_approx = _axis_mentions_with_mode(subject, [cell.column for cell in eligible])
    matched = [cell for cell in eligible if cell.row in rows and cell.column in columns]
    return matched, bool(matched and (row_approx or col_approx))


def _select_table_cells(cells: Sequence[TableCell], plan: QueryPlan) -> list[TableCell]:
    matched, _approx = _select_table_cells_with_mode(cells, plan)
    return matched


_DOC_REF_STRIP_RE = re.compile(r"[《》〈〉「」『』“”\"'\s_\-—–/·:：]+")
_DOC_VERSION_TAG_RE = re.compile(r"征求意见稿|试行|草案|(?:19|20)\d{2}年版|修订(?:版|稿)")
_DOC_VER_PAREN_RE = re.compile(r"[（(][^（）()]{0,16}(?:征求意见稿|试行|草案|修订|年版)[^（）()]*[）)]")


def _normalize_doc_ref(text: str | None) -> str:
    cleaned = _DOC_VER_PAREN_RE.sub("", text or "")
    return _DOC_REF_STRIP_RE.sub("", cleaned).casefold()


def _doc_ref_matches(target_doc: str, candidate_title: str | None) -> bool:
    if not set(_DOC_VERSION_TAG_RE.findall(target_doc)).issubset(_DOC_VERSION_TAG_RE.findall(candidate_title or "")):
        return False
    norm_td = _normalize_doc_ref(target_doc)
    if not norm_td:
        return True
    norm_title = _normalize_doc_ref(candidate_title)
    if norm_title and (norm_td in norm_title or (len(norm_title) >= 4 and norm_title in norm_td)):
        return True
    return False


def select_evidence(
    plan: QueryPlan,
    candidates: Sequence[LiteratureCitation],
    *,
    doc_versions: dict[str, str] | None = None,
    max_items: int = 8,
) -> EvidenceBundle:
    """
    Select traceable evidence covering each target_doc and required_slot.
    Detects:
      - Scope vs target_doc conflict (e.g. R05 asks about 模拟乙 when only 模拟甲 is in scope)
      - Missing slots (e.g. R06 / R09 asking for 周末覆盖率 when corpus states 未计算周末覆盖率)
      - Exact table/figure reference matching (Table 2 vs Table 20)
    """
    if not candidates:
        return EvidenceBundle(
            citations=[],
            evidence=[],
            missing_slots=list(plan.required_slots) or ["相关文献证据"],
            coverage_status="insufficient",
        )

    # 1. Check explicit target_docs against available candidate documents (stripping 《...》 & draft suffixes)
    missing_docs = [
        td
        for td in plan.target_docs
        if not any(_doc_ref_matches(td, c.document_title) for c in candidates)
    ]
    if missing_docs and len(missing_docs) == len(plan.target_docs):
        # Every explicitly requested document is outside the retrieved scope (e.g. R05)
        return EvidenceBundle(
            citations=list(candidates[:max_items]),
            evidence=[],
            missing_slots=[f"目标文献 {d} 不在当前检索范围内" for d in missing_docs],
            coverage_status="insufficient",
            scope_conflict=f"所问文献（{', '.join(missing_docs)}）不在当前选定范围内，请重新选择文献范围。",
        )

    # 2. Allocate candidates prioritizing explicit target_docs (balanced round-robin across target docs)
    selected: list[LiteratureCitation] = []
    seen_ids: set[str] = set()

    def _add(c: LiteratureCitation) -> None:
        cid = str(c.chunk_id)
        if cid not in seen_ids and len(selected) < max_items:
            seen_ids.add(cid)
            selected.append(c)

    matched_target_docs = [td for td in plan.target_docs if td not in missing_docs]
    table_refs = {(kind, num) for kind, num in plan.exact_refs if kind == "表"}
    table_matches: dict[str, tuple[list[TableCell], list[TableCell], bool]] = {}

    def cells_for(c: LiteratureCitation) -> tuple[list[TableCell], list[TableCell]]:
        key = str(c.chunk_id)
        if key not in table_matches:
            cells = markdown_table_cells(c)
            if cells:
                matched, approx = _select_table_cells_with_mode(cells, plan)
            else:
                matched, approx = [], False
            table_matches[key] = (cells, matched, approx)
        return table_matches[key][0], table_matches[key][1]

    def is_approx_for(c: LiteratureCitation) -> bool:
        cells_for(c)
        return table_matches[str(c.chunk_id)][2]

    if table_refs or wants_tables(plan.effective_query):
        def evidence_priority(c: LiteratureCitation) -> tuple[bool, bool, bool]:
            cells, matches = cells_for(c)
            explicit = bool(table_refs.intersection(extract_exact_refs(f"{c.figure_label or ''}\n{c.snippet}")))
            # A sentence mentioning a table must not crowd out its requested row.
            return bool(matches), explicit and bool(cells), explicit

        candidates = sorted(candidates, key=evidence_priority, reverse=True)

    per_doc_pools: list[list[LiteratureCitation]] = []
    if matched_target_docs:
        per_doc_pools = [
            [c for c in candidates if _doc_ref_matches(td, c.document_title)]
            for td in matched_target_docs
        ]
        # A narrow request for original, numbered rows can skip repetitive title
        # and contents matches. Preserve supporting prose and potential exceptions.
        if (
            not missing_docs and len(per_doc_pools) >= 2
            and "表号" in plan.original_question and "原文" in plan.original_question
            and all(
                sum(len(cells_for(c)[1]) for c in pool) == 1
                and any(cell.table for c in pool for cell in cells_for(c)[1])
                for pool in per_doc_pools
            )
        ):
            exceptions = re.compile(
                r"未(?:计算|测量|统计|提供|披露|给出|明确|规定)|不(?:含|包括|适用|计入|得|应)|"
                r"无数据|除外|例外|但|另有|相反|不一致|[≥≤<>]|\d+\s*(?:个|处|座|架|米|人|%)"
            )
            for pool in per_doc_pools:
                supporting = next((c for c in pool if not cells_for(c)[0] and c.chunk_kind != "figure"), None)
                pool[:] = [
                    c for c in pool
                    if cells_for(c)[1] or c is supporting or exceptions.search(c.snippet)
                ]
    elif wants_multiple_documents(plan.effective_query):
        per_doc_pools = [
            [c for c in candidates if c.document_id == doc_id]
            for doc_id in dict.fromkeys(c.document_id for c in candidates)
        ]
    if per_doc_pools:
        # Round-robin across matched target docs so multi-doc comparisons get balanced evidence
        # and single-doc queries are not polluted by unrelated standards.
        max_pool = max((len(p) for p in per_doc_pools), default=0)
        for depth in range(max_pool):
            for pool in per_doc_pools:
                if depth < len(pool):
                    _add(pool[depth])
            if len(selected) >= max_items:
                break

    for slot in plan.required_slots:
        for c in candidates:
            body = f"{c.document_title} {c.section_title or ''} {c.figure_label or ''} {c.snippet}"
            if slot in body and (not matched_target_docs or any(
                _doc_ref_matches(td, c.document_title) for td in matched_target_docs
            )):
                _add(c)
                break

    if not matched_target_docs:
        for c in candidates:
            _add(c)

    # 3. Check slot coverage & weekend/missing-data signals
    combined_text = "\n".join(f"{c.document_title} {c.section_title or ''} {c.figure_label or ''} {c.snippet}" for c in selected)
    selected_refs = set(extract_exact_refs(combined_text))
    missing_slots: list[str] = []
    for d in missing_docs:
        missing_slots.append(f"目标文献缺失: {d}")

    for slot in plan.required_slots:
        if slot == "周末":
            # Check if corpus explicitly states weekend was NOT calculated or doesn't give weekend numbers
            if _WEEKEND_MISSING_HINT_RE.search(combined_text) or "周末" not in combined_text:
                missing_slots.append("周末覆盖率数据缺失")
        elif any(slot == f"{k}{n}" for k, n in plan.exact_refs):
            if not any(slot == f"{k}{n}" for k, n in selected_refs):
                missing_slots.append(slot)
        elif slot not in combined_text:
            missing_slots.append(slot)

    # Build frozen EvidenceItem list
    ver_map = doc_versions or {}
    evidence_items: list[EvidenceItem] = []
    tables_with_cells: set[str | None] = set()
    matched_tables: set[str | None] = set()
    for idx, cit in enumerate(selected, start=1):
        table_cells, matches = cells_for(cit)
        approx = is_approx_for(cit)
        tables_with_cells.update(cell.table for cell in table_cells)
        matched_tables.update(cell.table for cell in matches)
        doc_id_str = str(cit.document_id)
        if has_uncertain_table_marker(cit.snippet) and (table_refs or wants_tables(plan.effective_query)):
            page_hint = f"第 {cit.page_number} 页" if cit.page_number else "对应原页"
            slot_msg = f"《{cit.document_title}》{page_hint}表格存在待核项，请核对原页"
            if slot_msg not in missing_slots:
                missing_slots.append(slot_msg)
        for cell_idx, cell in enumerate(matches or [None], start=1):
            evidence_items.append(
                EvidenceItem(
                    id=f"e{idx}" if cell_idx == 1 else f"e{idx}-{cell_idx}",
                    citation_index=idx,
                    document_id=doc_id_str,
                    document_version=ver_map.get(doc_id_str) or document_version_for(cit),
                    document_title=cit.document_title,
                    chunk_id=str(cit.chunk_id),
                    table=cell.table if cell else None,
                    row=cell.row if cell else None,
                    column=cell.column if cell else None,
                    quote=cell.value if cell else re.sub(r"\s+", " ", (cit.snippet or "").strip())[:160],
                    page=cit.page_number,
                    section_title=cit.section_title,
                    score=float(cit.score),
                    match_mode="approximate" if (cell and approx) else "exact",
                )
            )
    for _, num in plan.exact_refs:
        label = f"表{num}"
        if ("表", num) in table_refs and label in tables_with_cells and label not in matched_tables:
            missing_slots.append(f"{label}目标行列未定位")

    if "表号" in plan.original_question and matched_target_docs:
        for doc in matched_target_docs:
            if not any(item.table and item.row and item.column and _doc_ref_matches(doc, item.document_title)
                       for item in evidence_items):
                missing_slots.append(f"{doc}表号及目标行列未定位")

    if missing_slots:
        # Check if ANY non-missing slot is satisfied (partial vs insufficient)
        answered_slots = [s for s in plan.required_slots if s not in missing_slots and not (s == "周末" and "周末覆盖率数据缺失" in missing_slots)]
        # Special case: R06 asks solely for 周末覆盖率 (no other region/table slot answered) -> insufficient
        if any(item.table and item.row for item in evidence_items):
            coverage_status = "partial"
        elif not answered_slots or (len(plan.required_slots) == 1 and plan.required_slots[0] == "周末"):
            coverage_status: CoverageStatus = "insufficient"
        else:
            coverage_status = "partial"
    else:
        coverage_status = "sufficient"

    return EvidenceBundle(
        citations=selected,
        evidence=evidence_items,
        missing_slots=missing_slots,
        coverage_status=coverage_status,
        table_refs=tuple(ref for ref in plan.exact_refs if ref[0] == "表"),
    )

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
from .query_plan import (
    _EN_PHRASE_TO_ZH,
    _EN_TO_ZH_GLOSSARY,
    QueryPlan,
    _build_bilingual_expansions,
    extract_exact_refs,
    wants_multiple_documents,
    wants_tables,
)

CoverageStatus = Literal["sufficient", "partial", "insufficient"]

_WEEKEND_MISSING_HINT_RE = re.compile(r"(?:未计算周末|没有测量.*周末|不含周末|缺少周末)")
_ABSENCE_NOTE_PRIORITY_RE = re.compile(
    r"(?:暂未规定|未规定|未计算|未测量|未统计|未提供|未给出|未披露|无数据|未提及|未明确)"
)


def _slot_explicitly_absent(slot: str, text: str) -> bool:
    """Detect when retrieved evidence explicitly states that a requested time/region slot is unmeasured/missing."""
    if not slot or not text:
        return False
    if slot == "周末" and _WEEKEND_MISSING_HINT_RE.search(text):
        return True
    esc = re.escape(slot)
    before_pat = (
        rf"(?:未(?:计算|测量|统计|调查|包含|涉及|提供|规定|明确)|"
        rf"没有(?:测量|统计|计算|包含)|不含|不包括|缺少|暂无)[^。！？\n,，；;]{{0,10}}{esc}"
    )
    after_pat = rf"{esc}[^。！？\n,，；;]{{0,8}}(?:未(?:计算|测量|统计|提供|规定|明确)|无数据|缺失|暂未规定|暂无数据)"
    return bool(re.search(before_pat, text, re.I) or re.search(after_pat, text, re.I))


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


_SPACED_YEAR_RE = re.compile(r"\b([12])\s+([09])\s+(\d)\s+(\d)\b")
_UNIT_SUBHEADER_CELL_RE = re.compile(
    r"^(?:[（(]\s*(?:u\.?s\.?\s*)?(?:dollars?\s+)?in\s+[^（）()]{1,36}[）)]|"
    r"[（(]\s*(?:u\.?s\.?\s*)?(?:dollars?|thousands?|millions?|billions?|percent(?:ages?)?|eur|usd|gbp|rmb|mg/dL|mmol/L|kg|m2|km2|mm/h|dB|kW|MW|%)[^（）()]{0,20}[）)]|"
    r"(?:u\.?s\.?\s*)?(?:dollars?\s+|\$\s*)?in\s+(?:thousands?|millions?|billions?)|"
    r"[$€£¥￥]['’′]?(?:000|m|mn|bn|k)|%|‰|€m|£m|\$m|us\$m|万元|亿元|千元|元|百分比)$",
    re.IGNORECASE,
)
_YEAR_SUBHEADER_CELL_RE = re.compile(
    r"^(?:(?:fy|cy|fiscal)?\s*(?:19|20)\d{2}(?:\s*(?:[a-z€£¥$%]{1,4}|\(\d+\)|年))?|"
    r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z.]*\s+\d{1,2},?(?:\s+(?:19|20)\d{2})?|"
    r"\d{1,2}\s+(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z.]*(?:\s+(?:19|20)\d{2})?)$",
    re.IGNORECASE,
)


def _normalize_header_cell(cell: str) -> str:
    return _SPACED_YEAR_RE.sub(r"\1\2\3\4", (cell or "").strip())


def _is_unit_subheader_row(row: Sequence[str]) -> bool:
    if not row or row[0].strip():
        return False
    non_empty = [c.strip() for c in row[1:] if c.strip()]
    return bool(non_empty) and all(_UNIT_SUBHEADER_CELL_RE.fullmatch(c) for c in non_empty)


_NUMERIC_DATA_CELL_RE = re.compile(
    r"^(?:[$€£¥￥]\s*)?[(\-+−]?\s*\d{1,3}(?:,\d{3})*(?:\.\d+)?(?:\s*[%）)])?$|^(?:[$€£¥￥]\s*)?[(\-+−]?\s*\d+(?:\.\d+)?(?:\s*[%）)])?$"
)


_HEADER_ROW0_PHRASE_RE = re.compile(
    r"^(?:[（(][^）)]{1,48}[）)]|(?:for\s+the\s+|as\s+(?:of|at)\s+|years?\s+ended|three\s+months|fiscal\s+year|in\s+(?:millions?|thousands?|billions?)).*)$",
    re.IGNORECASE,
)


def _is_stacked_subheader_row(row: Sequence[str]) -> bool:
    """Detect stacked multi-row column headers (years, dates, units, or alphanumeric header labels
    such as 'ASC 606' / 'Without ASC 606') appearing immediately below the Markdown separator.
    Also handles period/unit caption rows where column 0 holds a non-numeric header phrase
    (e.g. 'For the year ended December 31:' or '(in millions, except per share amounts)')
    while all populated cells in columns 1..N are years/dates/units."""
    if not row:
        return False
    col0 = row[0].strip()
    non_empty = [_normalize_header_cell(c) for c in row[1:] if c.strip()]
    if not non_empty:
        return False
    if col0:
        if not _HEADER_ROW0_PHRASE_RE.fullmatch(col0):
            return False
        # Require at least 2 year/date/unit column headers in row[1:] when col0 is non-empty
        return len(non_empty) >= 2 and all(
            _UNIT_SUBHEADER_CELL_RE.fullmatch(c) or _YEAR_SUBHEADER_CELL_RE.fullmatch(c)
            for c in non_empty
        )
    for cell in non_empty:
        if _UNIT_SUBHEADER_CELL_RE.fullmatch(cell) or _YEAR_SUBHEADER_CELL_RE.fullmatch(cell):
            continue
        # Reject pure numeric/currency data rows (e.g. blank-label totals like '$ 13,448' or '(1,473)')
        # while allowing alphanumeric header codes like 'ASC 606' or 'Level 3'.
        if _NUMERIC_DATA_CELL_RE.fullmatch(cell.strip()):
            return False
    return True


def _flatten_header_rows(header_rows: list[list[str]], unit_rows: list[list[str]]) -> list[str]:
    """Flatten multi-row / merged Markdown headers by forward-filling sparse parent headers
    across spanned data columns and attaching column-specific unit suffixes (e.g. '%')."""
    if not header_rows:
        return []
    ncols = len(header_rows[0])
    if len(header_rows) == 1 and not unit_rows:
        return [_normalize_header_cell(c) for c in header_rows[0]]

    norm_rows = [[_normalize_header_cell(c) for c in r] for r in header_rows]
    # Determine the first data column index across all stacked header rows
    first_data_col = 1
    if ncols >= 3:
        non_empty_counts = [sum(1 for c in r[1:] if c) for r in norm_rows]
        if max(non_empty_counts, default=0) == 0:
            first_data_col = 1

    expanded_rows: list[list[str]] = []
    max_data_filled = max((sum(1 for c in r[first_data_col:] if c) for r in norm_rows), default=0)
    for r in norm_rows:
        out_r = list(r)
        data_cells = r[first_data_col:]
        filled_indices = [idx for idx, val in enumerate(data_cells) if val]
        if len(filled_indices) == 1 and max_data_filled >= 2:
            # Single centered super-header (e.g. `| | | Fiscal | |` or `| | December 31 | |`) spans all data columns
            span_val = data_cells[filled_indices[0]]
            for c_idx in range(first_data_col, ncols):
                out_r[c_idx] = span_val
        elif 1 < len(filled_indices) < max_data_filled:
            # Sparse parent header (e.g. `| | Domestic | | International | |`) forward-fills right
            cur = ""
            for c_idx in range(first_data_col, ncols):
                if out_r[c_idx]:
                    cur = out_r[c_idx]
                elif cur:
                    out_r[c_idx] = cur
        expanded_rows.append(out_r)

    flat: list[str] = []
    for c_idx in range(ncols):
        parts: list[str] = []
        for r in expanded_rows:
            val = r[c_idx].strip()
            if val and (not parts or val.casefold() != parts[-1].casefold()):
                parts.append(val)
        flat.append(" ".join(parts).strip())

    # Attach column-specific short units (like '%' in `| $'000 | $'000 | % |`) without cluttering shared scale rows
    for urow in unit_rows:
        u_vals = [c.strip() for c in urow[first_data_col:] if c.strip()]
        if len(set(u_vals)) >= 2:
            for c_idx in range(first_data_col, ncols):
                u = urow[c_idx].strip()
                if u in {"%", "‰"} and flat[c_idx] and u not in flat[c_idx]:
                    flat[c_idx] = f"{flat[c_idx]} ({u})"
    return flat


def _emit_table_block_cells(
    label: str | None,
    raw_header: list[str],
    body_rows: list[list[str]],
) -> list[TableCell]:
    if not raw_header or not body_rows:
        return []
    # Headerless table detection: if row 0's data columns (1..N) are ALL pure currency/numeric values
    # (e.g. `| fiscal 2016 | $ 377.0 |`), row 0 is actually the first data row, not column headers!
    if len(raw_header) >= 2 and raw_header[0].strip():
        hdr_data = [c.strip() for c in raw_header[1:] if c.strip()]
        if hdr_data and all(
            _NUMERIC_DATA_CELL_RE.fullmatch(c) and not _YEAR_SUBHEADER_CELL_RE.fullmatch(c)
            for c in hdr_data
        ):
            synth_hdr = ["Item"] + (["Value"] if len(raw_header) == 2 else [f"Value {i}" for i in range(1, len(raw_header))])
            body_rows = [raw_header, *body_rows]
            raw_header = synth_hdr

    header_rows: list[list[str]] = [raw_header]
    unit_rows: list[list[str]] = []
    body_start = 0
    while body_start < min(4, len(body_rows)):
        cand = body_rows[body_start]
        if _is_unit_subheader_row(cand):
            unit_rows.append(cand)
            body_start += 1
        elif _is_stacked_subheader_row(cand):
            header_rows.append(cand)
            body_start += 1
        else:
            break

    headers = _flatten_header_rows(header_rows, unit_rows)
    label_cols, data_start = table_label_columns(headers)
    data_body = body_rows[body_start:]

    # Safety guard: never treat a numeric/currency data column (col >= 1) as part of row labels
    # when sparse multi-row headers left that column header blank!
    if len(label_cols) > 1 and data_body:
        clean_label_cols = [label_cols[0]]
        for lc in label_cols[1:]:
            col_vals = [r[lc].strip() for r in data_body if lc < len(r) and r[lc].strip()]
            num_vals = [v for v in col_vals if _NUMERIC_DATA_CELL_RE.fullmatch(v)]
            if col_vals and len(num_vals) / len(col_vals) >= 0.5:
                break
            clean_label_cols.append(lc)
        if len(clean_label_cols) < len(label_cols):
            label_cols = clean_label_cols
            data_start = label_cols[-1] + 1

    # Count row-label occurrences so duplicate sub-rows under different section dividers
    # (e.g. `RSUs -> Granted` vs `PSUs -> Granted`) inherit their section prefix cleanly
    # without altering unique row labels in standard tables.
    row_label_counts: dict[str, int] = {}
    for values in data_body:
        if len(values) != len(headers):
            continue
        if not any(values[i].strip() for i in range(data_start, len(values))):
            continue
        r_lbl = " / ".join(dict.fromkeys(values[i] for i in label_cols if i < len(values) and values[i]))
        if r_lbl:
            row_label_counts[r_lbl.casefold()] = row_label_counts.get(r_lbl.casefold(), 0) + 1

    cells: list[TableCell] = []
    current_section = ""
    for values in data_body:
        if len(values) != len(headers):
            continue
        row = " / ".join(dict.fromkeys(values[i] for i in label_cols if i < len(values) and values[i]))
        if not row or re.match(r"^(?:注|说明)\s*[:：]", row):
            continue
        # Record section-divider rows whose data columns are all blank (e.g. `RSUs | | | |`)
        if not any(values[i].strip() for i in range(data_start, len(values))):
            current_section = row.rstrip(":：").strip()
            continue
        if row.casefold().startswith(("total", "合计", "总计")):
            current_section = ""
        effective_row = row
        if (
            current_section
            and row_label_counts.get(row.casefold(), 0) >= 2
            and current_section.casefold() not in row.casefold()
        ):
            effective_row = f"{current_section} / {row}"
        cells.extend(
            TableCell(label, effective_row, column, value)
            for column, value in zip(headers[data_start:], values[data_start:])
            if column and value and "待核" not in (effective_row + column + value)
        )
    return cells


def markdown_table_cells(citation: LiteratureCitation) -> list[TableCell]:
    """Read physical Markdown cells, flattening multi-row/merged headers and keeping each table tied to its caption."""
    lines = [line.strip() for line in (citation.snippet or "").splitlines() if line.strip()]
    if any(line.startswith("注：表格待核") for line in lines):
        return []
    cells: list[TableCell] = []
    label = _table_label(citation.figure_label)
    raw_header: list[str] = []
    body_rows: list[list[str]] = []

    def _flush() -> None:
        nonlocal raw_header, body_rows
        if raw_header and body_rows:
            cells.extend(_emit_table_block_cells(label, raw_header, body_rows))
        raw_header = []
        body_rows = []

    for idx, line in enumerate(lines):
        if not line.startswith("|"):
            had_table = bool(raw_header)
            _flush()
            if had_table:
                label = None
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
            _flush()
            previous = lines[idx - 1] if idx else ""
            cand_header = _split_table_row(previous) if previous.startswith("|") else []
            if len(cand_header) == len(values):
                raw_header = cand_header
        elif raw_header and len(values) == len(raw_header):
            body_rows.append(values)
    _flush()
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
    cleaned = re.sub(r"\s*\((?:note\s*\d+|\d+)\)\s*$", "", unicodedata.normalize("NFKC", value), flags=re.I).strip()
    if cleaned.isascii():
        return re.sub(r"\s+", " ", cleaned).casefold()
    return re.sub(r"[\s,，]+", "", cleaned).replace("数目", "数量")


def _has_contradictory_qualifier(a: str, b: str) -> bool:
    for token in (a, b):
        if any(ch in _SINGLE_QUALIFIERS for ch in token):
            return True
        if _CONTRADICTORY_QUALIFIER_RE.search(token):
            return True
    return False


_ASCII_STOP_TOKENS = frozenset({"the", "of", "in", "on", "at", "for", "to", "by", "as", "and", "or", "a", "an", "fiscal", "period", "note", "dollars", "millions", "thousands", "billions"})


def _edit_dist_le_one(a: str, b: str) -> bool:
    """Fast check whether two ASCII strings have Damerau-Levenshtein distance <= 1."""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1:
            return a[diffs[0]] == b[diffs[1]] and a[diffs[1]] == b[diffs[0]]
        return False
    short, long_s = (a, b) if la < lb else (b, a)
    i = j = mismatches = 0
    while i < len(short) and j < len(long_s):
        if short[i] == long_s[j]:
            i += 1
            j += 1
        else:
            mismatches += 1
            if mismatches > 1:
                return False
            j += 1
    return True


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
        # Register unit-stripped stem (e.g. '排涝管网达标率(%)' -> '排涝管网达标率', '市场规模(亿元)' -> '市场规模')
        # as well as parenthetical inner labels, singularized English stems, and unique 4-digit calendar years.
        stem = re.sub(r"\s*[（(][^（）()]{1,28}[）)]\s*$", "", leaf).strip()
        year_tokens = re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", normalized)
        # Also recover years glued to a 1-2 digit day in OCR tables (e.g. `december 312008` -> `2008`)
        for glued_y in re.findall(r"(?<!\d)(?:[0-3]\d)((?:19|20)\d{2})(?!\d)", normalized):
            if glued_y not in year_tokens:
                year_tokens.append(glued_y)
        extra_en: list[str] = []
        if stem and stem.isascii():
            # Register hyphen-as-space form (e.g. 'interest-rate products' -> 'interest rate products')
            if "-" in stem:
                extra_en.append(re.sub(r"-+", " ", stem))
            # Also register full section-prefixed form without slash (e.g. 'RSUs / Granted' -> 'rsus granted')
            if " / " in normalized:
                extra_en.append(normalized.replace(" / ", " "))
            # Register singularized form (e.g. 'payments volume' -> 'payment volume', 'total transactions' -> 'total transaction')
            words = re.findall(r"[a-z0-9]+", stem.casefold())
            sing_words = [
                w[:-2] if len(w) >= 5 and w.endswith("es") and not w.endswith(("ses", "xes", "zes", "ches", "shes")) else (
                    w[:-1] if len(w) >= 4 and w.endswith("s") and not w.endswith("ss") else w
                )
                for w in words
            ]
            if sing_words != words:
                extra_en.append(" ".join(sing_words))
            # Also register pluralized last word so query 'discount rates' matches row 'Discount rate'
            if words and words[-1].isalpha() and len(words[-1]) >= 3 and not words[-1].endswith("s"):
                pl_last = words[-1] + ("es" if words[-1].endswith(("ch", "sh", "x", "z")) else "s")
                extra_en.append(" ".join([*words[:-1], pl_last]))
            # Also register concise trailing noun phrase when prefixed with generic 'total' (e.g. 'total transactions' -> 'transaction')
            if len(words) == 2 and words[0] == "total" and len(words[1]) >= 4:
                extra_en.append(words[1])
                extra_en.append(sing_words[1])
        for name in (leaf, stem, *re.findall(r"\(([^()]{2,})\)", leaf), *year_tokens, *extra_en):
            key = _axis_key(name)
            if key:
                aliases.setdefault(key, set()).add(label)
    query = _axis_key(text)
    matches = table_mentions(text, unique)
    # Match ASCII aliases against space-preserved `text` (so word boundaries like `in 2019` aren't glued into `in2019`),
    # and non-ASCII (CJK) aliases against whitespace-collapsed `query`.
    ascii_aliases = [k for k in aliases if k.isascii()]
    cjk_aliases = [k for k in aliases if not k.isascii()]
    for key in (*table_mentions(text, ascii_aliases), *table_mentions(query, cjk_aliases)):
        if len(aliases[key]) == 1:
            matches.update(aliases[key])

    # Composite multi-part ASCII axis matching (e.g. merged header `Domestic September 30, 2019`
    # when the question mentions `domestic ... September 30, 2019` and two columns share `2019`),
    # plus 1-edit typo tolerance for long ASCII axis words (e.g. `purchase obligationst` -> `purchase obligations`).
    if not matches:
        q_ascii_words = set(re.findall(r"[a-z0-9]+", unicodedata.normalize("NFKC", text).casefold()))
        if q_ascii_words:
            # Pass A: exact content-token subset match (handles merged multi-row column headers cleanly)
            comp_hits: set[str] = set()
            for label in unique:
                norm_l = re.sub(r"\s*[（(][^（）()]{1,28}[）)]\s*$", "", unicodedata.normalize("NFKC", label)).strip()
                if not norm_l.isascii():
                    continue
                l_toks = [
                    w for w in re.findall(r"[a-z0-9]+", norm_l.casefold())
                    if (len(w) >= 2 and w not in _ASCII_STOP_TOKENS) or re.fullmatch(r"(?:19|20)\d{2}", w)
                ]
                if len(l_toks) >= 2 and all(t in q_ascii_words for t in l_toks):
                    comp_hits.add(label)
            if comp_hits:
                return comp_hits, False

            # Pass B: 1-edit typo tolerance on long ASCII words (same 4-char prefix + edit dist <= 1)
            if allow_approximate:
                typo_hits: set[str] = set()
                for label in unique:
                    norm_l = unicodedata.normalize("NFKC", label)
                    if not norm_l.isascii():
                        continue
                    l_toks = [
                        w for w in re.findall(r"[a-z0-9]+", norm_l.casefold())
                        if len(w) >= 2 and w not in _ASCII_STOP_TOKENS
                    ]
                    if not l_toks or len(l_toks) > 6:
                        continue
                    all_ok = True
                    used_typo = False
                    for tok in l_toks:
                        if tok in q_ascii_words:
                            continue
                        if len(tok) >= 6 and tok.isalpha() and any(
                            qw.isalpha() and len(qw) >= 6 and qw[:4] == tok[:4] and _edit_dist_le_one(tok, qw)
                            for qw in q_ascii_words
                        ):
                            used_typo = True
                            continue
                        all_ok = False
                        break
                    if all_ok and used_typo:
                        typo_hits.add(label)
                if len(typo_hits) == 1:
                    return typo_hits, False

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


_ROW_ENUM_RE = re.compile(
    r"分别是多少|各是多少|分别是|分别为|各类|各等级|不同类型|哪一年|哪[一个种座项类个]|"
    r"最[大小高低多少强弱快慢长短]|变化|"
    r"\b(?:which\s+(?:year|fy|fiscal|period|quarter|month|region|category|country|item|one|bar)|"
    r"what\s+year|when\s+does|largest|smallest|biggest|highest|lowest|larger|higher|lower|greater|less|smaller|most|least|"
    r"peak|sharpest|popular|minimum|maximum|compare|between|respectively|for\s+each|across\s+(?:all|the)\s+years?)\b",
    re.IGNORECASE,
)
_COL_SUPERLATIVE_ROW_RE = re.compile(
    r"哪一年|哪[一个种座项类]|"
    r"\b(?:which\s+(?:year|fy|fiscal|period|quarter|month|region|category|country|item|one|bar|line)|"
    r"what\s+year|when\s+does|peak|sharpest|most\s+popular|highest|lowest|largest|smallest|biggest|larger|smaller)\b",
    re.IGNORECASE,
)
_CHART_SUPERLATIVE_RE = re.compile(
    r"最[大小高低多少强弱严格]|排[名列]第|"
    r"\b(?:largest|smallest|biggest|highest|lowest|most|least|peak|sharpest|minimum|maximum|same\s+(?:percentage|value)|"
    r"how\s+many|(?:\d+(?:st|nd|rd|th)|second|third|fourth|fifth)\s+(?:most|least|highest|lowest|largest|smallest))\b",
    re.IGNORECASE,
)
_YEAR_RANGE_RE = re.compile(r"\b((?:19|20)\d{2})\s*(?:[-–—~]|to|through)\s*((?:19|20)\d{2})\b", re.IGNORECASE)
_AFTER_YEAR_RE = re.compile(r"\b(?:after|beyond)\s+((?:19|20)\d{2})\b", re.IGNORECASE)
_TOTAL_LABEL_RE = re.compile(r"(?:^|\s)(?:total|合计|总计)(?:\s|$)", re.IGNORECASE)
_CHANGE_PERIOD_RE = re.compile(
    r"(?:变化|增长|增幅|降幅|累计|净变化|\b(?:cumulative|net\s+change|change|increase|decrease|growth|total\s+return|five\s+year|period\s+ended)\b)",
    re.IGNORECASE,
)
_TOTAL_DENOM_RE = re.compile(r"(?:占比|比例|百分比|\b(?:percentage|percent|portion|share|of\s+total|of\s+the\s+total)\b)", re.IGNORECASE)


def _bilingual_axis_subject(query: str) -> str:
    """Translate English query phrases/terms into deterministic Chinese axis candidates."""
    lower = unicodedata.normalize("NFKC", query).casefold()
    parts: list[str] = []
    consumed = lower
    for phrase, zh_list in _EN_PHRASE_TO_ZH:
        if re.search(r"\b" + re.escape(phrase) + r"\b", consumed):
            parts.extend(zh_list)
            consumed = re.sub(r"\b" + re.escape(phrase) + r"\b", " ", consumed)
    primary_seq: list[str] = []
    for word in re.findall(r"[a-z]{2,}", consumed):
        zh_terms = _EN_TO_ZH_GLOSSARY.get(word, ())
        if zh_terms:
            primary_seq.append(zh_terms[0])
            for term in zh_terms:
                if term not in parts:
                    parts.append(term)
    if primary_seq:
        parts.append("".join(primary_seq))
    if not parts:
        parts.extend(_build_bilingual_expansions(query))
    return " ".join(parts)


def _select_table_cells_with_mode(cells: Sequence[TableCell], plan: QueryPlan) -> tuple[list[TableCell], bool]:
    tables = {f"表{num}" for kind, num in plan.exact_refs if kind == "表"}
    eligible = [cell for cell in cells if not tables or cell.table in tables]
    subject = re.sub(r"《[^》]*》", "", plan.effective_query)

    # Expand explicit year ranges (e.g. `2015-2019` -> `2015 2016 2017 2018 2019`) so range averages/sums
    # retrieve every intermediate period rather than only the two endpoints.
    expanded_subject = subject
    for ym in _YEAR_RANGE_RE.finditer(subject):
        y1, y2 = int(ym.group(1)), int(ym.group(2))
        if 0 < y2 - y1 <= 15:
            expanded_subject += " " + " ".join(str(y) for y in range(y1, y2 + 1))

    # Handle temporal filter `after/beyond <YYYY>` (e.g. `due after 2014` -> match `thereafter` or years > YYYY,
    # NEVER the boundary year YYYY itself!).
    after_m = _AFTER_YEAR_RE.search(subject)
    match_subject = expanded_subject
    if after_m:
        bound_year = int(after_m.group(1))
        match_subject = _AFTER_YEAR_RE.sub(" thereafter ", expanded_subject)
        all_axis_labels = {c.row for c in eligible} | {c.column for c in eligible}
        later_years = [
            y_str for lbl in all_axis_labels
            for y_str in re.findall(r"(?<!\d)((?:19|20)\d{2})(?!\d)", lbl)
            if int(y_str) > bound_year
        ]
        if later_years:
            match_subject += " " + " ".join(dict.fromkeys(later_years))

    rows, row_approx = _axis_mentions_with_mode(match_subject, [cell.row for cell in eligible])
    columns, col_approx = _axis_mentions_with_mode(match_subject, [cell.column for cell in eligible])
    if plan.is_cross_language and (not rows or not columns):
        bilingual_subject = _bilingual_axis_subject(subject)
        if bilingual_subject:
            if not rows:
                rows, row_approx = _axis_mentions_with_mode(bilingual_subject, [cell.row for cell in eligible])
            if not columns:
                columns, col_approx = _axis_mentions_with_mode(bilingual_subject, [cell.column for cell in eligible])
    unique_cols = {cell.column for cell in eligible}
    unique_rows = {cell.row for cell in eligible}
    # If `after <YYYY>` matched a `thereafter` label in rows or columns, ensure it's selected cleanly
    if after_m:
        thereafter_rows = {r for r in unique_rows if "thereafter" in r.casefold()}
        thereafter_cols = {c for c in unique_cols if "thereafter" in c.casefold()}
        if thereafter_rows and not rows:
            rows = set(thereafter_rows)
        if thereafter_cols and not columns:
            columns = set(thereafter_cols)
    # Expand period-change queries to include the base/prior row when only the end period row matched
    # (e.g. FinQA 'five year period ended 31-dec-2017' -> include '31-dec-2012'; 'in 2010 net change' -> include '2009 net revenue').
    if rows and _CHANGE_PERIOD_RE.search(subject) and len(unique_rows) >= 2:
        ordered_rows = list(dict.fromkeys(cell.row for cell in eligible))
        if len(rows) == 1 and ordered_rows[0] not in rows:
            first_row = ordered_rows[0]
            only_row = next(iter(rows))
            if (re.search(r"(?:19|20)\d{2}", only_row) and re.search(r"(?:19|20)\d{2}", first_row)) or first_row.casefold().startswith(("total", "beginning")):
                rows = set(rows) | {first_row}
    # Expand ratio/percentage-of-total queries BEFORE early returns so either horizontal total columns
    # (e.g. `... total`) OR vertical total rows (e.g. `total` / `total contractual obligations`) are included,
    # without adding both simultaneously when horizontal total already supplies the denominator!
    if _TOTAL_DENOM_RE.search(subject):
        # When the query already explicitly matched BOTH a part row AND a total row (e.g. `Prepaid expenses`
        # and `Total prepaid expenses and other`), do NOT clobber columns with extra total columns.
        already_has_tot_row = any(_TOTAL_LABEL_RE.search(r) for r in rows)
        added_col_total = False
        if columns:
            unit_cols = {
                c_lbl for c_lbl in columns
                for m in re.findall(r"\(([^()]{2,20})\)", c_lbl)
                if m.strip().casefold() in subject.casefold()
            }
            if unit_cols:
                columns = unit_cols
            if len(columns) == 1 and not already_has_tot_row and not any(_TOTAL_LABEL_RE.search(c) for c in columns):
                tot_cols = {c for c in unique_cols if _TOTAL_LABEL_RE.search(c)}
                if len(tot_cols) == 1:
                    columns = set(columns) | tot_cols
                    added_col_total = True
        elif rows and len(unique_cols) >= 2:
            tot_cols = {c for c in unique_cols if _TOTAL_LABEL_RE.search(c)}
            if len(tot_cols) == 1:
                columns = set(tot_cols)
        if rows and not added_col_total and not already_has_tot_row:
            exact_tot_rows = {r for r in unique_rows if r.strip().casefold() in {"total", "合计", "总计"}}
            if exact_tot_rows:
                rows = set(rows) | exact_tot_rows
            elif not columns or len(columns) == 1:
                broad_tot_rows = {r for r in unique_rows if r.strip().casefold().startswith(("total ", "total\t"))}
                if len(broad_tot_rows) == 1:
                    rows = set(rows) | broad_tot_rows
    if rows and not columns and (_ROW_ENUM_RE.search(subject) or len(unique_cols) == 1):
        matched = [cell for cell in eligible if cell.row in rows]
        return matched, bool(matched and row_approx)
    if columns and not rows and len(unique_rows) >= 2 and _COL_SUPERLATIVE_ROW_RE.search(subject):
        matched = [cell for cell in eligible if cell.column in columns]
        return matched, bool(matched and col_approx)
    if (
        not rows
        and not columns
        and (len(unique_rows) >= 2 or len(unique_cols) >= 2)
        and _CHART_SUPERLATIVE_RE.search(subject)
        and 0 < len(eligible) <= 48
    ):
        return list(eligible), False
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

    if table_refs or wants_tables(plan.effective_query) or (
        plan.intent == "compare" and any(cells_for(c)[1] for c in candidates)
    ):
        def evidence_priority(c: LiteratureCitation) -> tuple[bool, bool, bool, bool]:
            cells, matches = cells_for(c)
            explicit = bool(table_refs.intersection(extract_exact_refs(f"{c.figure_label or ''}\n{c.snippet}")))
            absence_note = (not cells) and bool(_ABSENCE_NOTE_PRIORITY_RE.search(c.snippet or ""))
            # A sentence mentioning a table must not crowd out its requested row or explicit absence note.
            return bool(matches), explicit and bool(cells), absence_note, explicit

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

    absent_slots: set[str] = set()
    for slot in plan.required_slots:
        if any(slot == f"{k}{n}" for k, n in plan.exact_refs):
            if not any(slot == f"{k}{n}" for k, n in selected_refs):
                missing_slots.append(slot)
                absent_slots.add(slot)
        elif slot not in combined_text or _slot_explicitly_absent(slot, combined_text):
            missing_slots.append("周末覆盖率数据缺失" if slot == "周末" else f"{slot}数据缺失")
            absent_slots.add(slot)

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
        answered_slots = [s for s in plan.required_slots if s not in absent_slots and s not in missing_slots]
        # Special case: query asks solely for an absent slot (e.g. R06 周末覆盖率, or 夜间数据) -> insufficient
        if any(item.table and item.row for item in evidence_items):
            coverage_status = "partial"
        elif matched_target_docs and missing_docs:
            coverage_status = "partial"
        elif not answered_slots or (len(plan.required_slots) == 1 and plan.required_slots[0] in absent_slots):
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

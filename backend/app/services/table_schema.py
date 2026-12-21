"""Unified structured table model and canonical label/unit helpers shared across the RAG pipeline."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from .markdown_tables import (
    is_markdown_table_separator,
    split_markdown_table_row,
    unescape_markdown_table_cell,
)

Bbox = tuple[float, float, float, float]

# Unified table reference regex: handles 表4.1, 表4.1-1, 表A.1, 附表B-1, 续表5.3.2, Table A1, Table 2 (not matching Table 20 as Table 2).
TABLE_LABEL_RE = re.compile(
    r"(?:(?:续\s*)?(?:附\s*)?表\s*|(?<![a-z])(?:continued\s+)?table\s+)"
    r"(?P<number>(?:[a-z]\s*[.\-–—]?\s*)?\d+(?:\s*[.\-–—]\s*\d+)*)"
    r"(?![a-z\d]|[.\-–—]\s*\d)",
    re.IGNORECASE,
)
_CONTINUATION_RE = re.compile(
    r"(?:^续\s*(?:附\s*)?表|[（(]\s*续\s*[）)]|\bcont(?:inued)?\.?\b)",
    re.IGNORECASE,
)
_UNIT_HINT_RE = re.compile(
    r"[（(]\s*([^（）()]{1,24})\s*[）)]\s*$"
)
_UNIT_TOKEN_RE = re.compile(
    r"^(?:%|‰|℃|°C|°|dB(?:\([AC]\))?|km/h|m/s|m2|m3|㎡|m²|m³|km2|km²|kPa|MPa|Pa|"
    r"kW|MW|kV|mA|MΩ|Hz|kHz|MHz|GHz|Mbps|Kbps|Gbps|ms|min|hr|hrs|h|s|d|"
    r"km|cm|mm|m|kg|mg|g|t|ha|"
    r"米|千米|公里|厘米|毫米|平方米|平方千米|平方公里|立方米|公顷|"
    r"千克|公斤|克|毫克|吨|小时|分钟|秒钟|秒|天|日|年|月|"
    r"个|处|座|架|台|套|组|人|万人|次|级|%|百分点|元|万元|亿元|"
    r"kg/m²|kg/m2|kN/m²|kN/m2|N/mm²|d/mm|hb)$",
    re.IGNORECASE,
)
_UNCERTAIN_MARKER_RE = re.compile(r"【(?:符号|字符)待核】|表格待核")


def normalize_table_number(raw_number: str) -> str:
    """Canonicalize a table number such as '4. 1–1' or 'a . 1' -> '4.1-1' or 'A.1'."""
    text = unicodedata.normalize("NFKC", raw_number or "")
    text = text.translate(str.maketrans("－—–", "---"))
    text = re.sub(r"\s+", "", text).upper()
    return text


def normalize_table_label(text: str | None) -> str | None:
    """Extract a single canonical table label (e.g. '表4.1-1', '表A.1') from a caption or tag."""
    if not text:
        return None
    normalized = unicodedata.normalize("NFKC", text)
    matches = list(TABLE_LABEL_RE.finditer(normalized))
    if not matches:
        return None
    numbers = list(dict.fromkeys(normalize_table_number(m.group("number")) for m in matches))
    if len(numbers) != 1:
        return None
    return f"表{numbers[0]}"


def extract_table_labels(text: str | None) -> list[str]:
    """Extract all canonical table labels appearing in text in order."""
    if not text:
        return []
    normalized = unicodedata.normalize("NFKC", text)
    seen: set[str] = set()
    labels: list[str] = []
    for m in TABLE_LABEL_RE.finditer(normalized):
        lbl = f"表{normalize_table_number(m.group('number'))}"
        if lbl not in seen:
            seen.add(lbl)
            labels.append(lbl)
    return labels


def is_continuation_caption(text: str | None) -> bool:
    return bool(text and _CONTINUATION_RE.search(unicodedata.normalize("NFKC", text)))


def extract_unit_hint(text: str | None) -> str | None:
    """Extract a trailing parenthesized measurement unit from a header or row label."""
    if not text:
        return None
    m = _UNIT_HINT_RE.search(text.strip())
    if not m:
        return None
    candidate = m.group(1).strip()
    if _UNIT_TOKEN_RE.match(candidate) or "/" in candidate and len(candidate) <= 12:
        return candidate
    return None


def column_signature(columns: Sequence[str]) -> tuple[str, ...]:
    """Normalized column signature used to verify whether a continuation table matches its parent."""
    sig: list[str] = []
    for col in columns:
        cleaned = re.sub(r"\s+", "", unicodedata.normalize("NFKC", col or "")).casefold()
        sig.append(cleaned)
    return tuple(sig)


def make_stable_table_id(
    *,
    page_number: int | None,
    label: str | None,
    columns: Sequence[str],
    bbox: Bbox | None = None,
    ordinal: int = 0,
) -> str:
    """Build a deterministic stable table ID from page, label, column signature and coarse position."""
    parts = [
        f"p={page_number or 0}",
        f"lbl={label or ''}",
        f"cols={'|'.join(column_signature(columns))}",
        f"ord={ordinal}",
    ]
    if bbox is not None:
        parts.append(f"box={round(bbox[0]):d},{round(bbox[1]):d},{round(bbox[2]):d},{round(bbox[3]):d}")
    digest = hashlib.sha256(";".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"tbl_{digest}"


@dataclass(frozen=True)
class StructuredTableCell:
    """A single structured cell preserving span, hierarchy path, unit, and uncertainty state."""

    row: int
    col: int
    row_span: int = 1
    col_span: int = 1
    row_path: tuple[str, ...] = ()
    col_path: tuple[str, ...] = ()
    raw_text: str = ""
    unit: str | None = None
    bbox: Bbox | None = None
    uncertain: bool = False
    uncertain_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "row": self.row,
            "col": self.col,
            "row_span": self.row_span,
            "col_span": self.col_span,
            "row_path": list(self.row_path),
            "col_path": list(self.col_path),
            "raw_text": self.raw_text,
            "unit": self.unit,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "uncertain": self.uncertain,
            "uncertain_reason": self.uncertain_reason,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StructuredTableCell:
        raw_bbox = data.get("bbox")
        bbox = tuple(float(v) for v in raw_bbox) if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4 else None
        return cls(
            row=int(data.get("row", 0)),
            col=int(data.get("col", 0)),
            row_span=int(data.get("row_span", 1)),
            col_span=int(data.get("col_span", 1)),
            row_path=tuple(str(x) for x in (data.get("row_path") or ())),
            col_path=tuple(str(x) for x in (data.get("col_path") or ())),
            raw_text=str(data.get("raw_text") or ""),
            unit=data.get("unit"),
            bbox=bbox,  # type: ignore[arg-type]
            uncertain=bool(data.get("uncertain", False)),
            uncertain_reason=data.get("uncertain_reason"),
        )


@dataclass(frozen=True)
class StructuredTable:
    """Canonical structured table persisted alongside Markdown for lossless retrieval & verification."""

    table_id: str
    page_number: int | None
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    header_rows: tuple[tuple[str, ...], ...] = ()
    cells: tuple[StructuredTableCell, ...] = ()
    caption: str | None = None
    label: str | None = None
    bbox: Bbox | None = None
    page_end: int | None = None
    notes: tuple[str, ...] = ()
    method: str = "ruled"
    confidence: float = 1.0
    quality_issues: tuple[str, ...] = ()
    source_version: str | None = None
    is_continuation: bool = False
    continued_from_table_id: str | None = None
    row_pages: tuple[int | None, ...] = ()
    schema_version: int = 1
    units_by_column: tuple[str | None, ...] = field(default=())

    def __post_init__(self) -> None:
        if not self.units_by_column and self.columns:
            object.__setattr__(
                self,
                "units_by_column",
                tuple(extract_unit_hint(col) for col in self.columns),
            )
        if not self.row_pages and self.rows:
            object.__setattr__(self, "row_pages", (self.page_number,) * len(self.rows))

    @property
    def has_uncertain_cells(self) -> bool:
        return bool(self.quality_issues) or any(c.uncertain for c in self.cells) or any(
            _UNCERTAIN_MARKER_RE.search(cell)
            for row in (*self.header_rows, self.columns, *self.rows)
            for cell in row
        )

    def to_markdown(self) -> str:
        def escape(value: str) -> str:
            return value.replace("\\", "\\\\").replace("|", r"\|")

        def line(row: Sequence[str]) -> str:
            return "| " + " | ".join(escape(v) for v in row) + " |"

        body = [
            line(self.columns),
            line(("---",) * len(self.columns)),
            *(line(row) for row in self.rows),
        ]
        if self.caption:
            body.insert(0, self.caption)
        if self.notes:
            body.extend(("", *self.notes))
        return "\n".join(body)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "table_id": self.table_id,
            "source_version": self.source_version,
            "page_number": self.page_number,
            "page_end": self.page_end or self.page_number,
            "bbox": list(self.bbox) if self.bbox is not None else None,
            "caption": self.caption,
            "label": self.label,
            "header_rows": [list(r) for r in self.header_rows],
            "columns": list(self.columns),
            "rows": [list(r) for r in self.rows],
            "units_by_column": list(self.units_by_column),
            "cells": [c.to_dict() for c in self.cells],
            "notes": list(self.notes),
            "method": self.method,
            "confidence": self.confidence,
            "quality_issues": list(self.quality_issues),
            "is_continuation": self.is_continuation,
            "continued_from_table_id": self.continued_from_table_id,
            "row_pages": list(self.row_pages),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StructuredTable:
        raw_bbox = data.get("bbox")
        bbox = tuple(float(v) for v in raw_bbox) if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4 else None
        return cls(
            schema_version=int(data.get("schema_version", 1)),
            table_id=str(data.get("table_id") or ""),
            source_version=data.get("source_version"),
            page_number=data.get("page_number"),
            page_end=data.get("page_end"),
            bbox=bbox,  # type: ignore[arg-type]
            caption=data.get("caption"),
            label=data.get("label"),
            header_rows=tuple(tuple(str(x) for x in r) for r in (data.get("header_rows") or ())),
            columns=tuple(str(x) for x in (data.get("columns") or ())),
            rows=tuple(tuple(str(x) for x in r) for r in (data.get("rows") or ())),
            units_by_column=tuple(data.get("units_by_column") or ()),
            cells=tuple(StructuredTableCell.from_dict(c) for c in (data.get("cells") or ())),
            notes=tuple(str(n) for n in (data.get("notes") or ())),
            method=str(data.get("method") or "markdown"),
            confidence=float(data.get("confidence", 1.0)),
            quality_issues=tuple(str(q) for q in (data.get("quality_issues") or ())),
            is_continuation=bool(data.get("is_continuation", False)),
            continued_from_table_id=data.get("continued_from_table_id"),
            row_pages=tuple(data.get("row_pages") or ()),
        )

    @classmethod
    def from_markdown(
        cls,
        markdown: str,
        *,
        page_number: int | None = None,
        caption: str | None = None,
        method: str = "markdown",
        source_version: str | None = None,
        ordinal: int = 0,
    ) -> StructuredTable | None:
        """Build a StructuredTable from a canonical Markdown table block (fallback for legacy docs)."""
        lines = [ln.strip() for ln in (markdown or "").splitlines() if ln.strip()]
        cap = caption
        notes: list[str] = []
        table_start = -1
        for i, ln in enumerate(lines):
            if ln.startswith("|") and i + 1 < len(lines) and is_markdown_table_separator(lines[i + 1]):
                table_start = i
                if cap is None and i > 0 and not lines[i - 1].startswith("|") and not lines[i - 1].startswith("[数据表"):
                    cap = lines[i - 1]
                break
        if table_start < 0:
            return None
        raw_header = split_markdown_table_row(lines[table_start])
        if not raw_header:
            return None
        columns = tuple(unescape_markdown_table_cell(c) for c in raw_header)
        rows: list[tuple[str, ...]] = []
        idx = table_start + 2
        while idx < len(lines) and lines[idx].startswith("|"):
            raw_row = split_markdown_table_row(lines[idx])
            if raw_row and len(raw_row) == len(columns):
                rows.append(tuple(unescape_markdown_table_cell(c) for c in raw_row))
            idx += 1
        while idx < len(lines):
            if not lines[idx].startswith("|"):
                notes.append(lines[idx])
            idx += 1
        label = normalize_table_label(cap)
        issues: list[str] = []
        if any("表格待核" in n for n in notes):
            issues.append("unverified_table")
        if any(_UNCERTAIN_MARKER_RE.search(c) for r in (columns, *rows) for c in r):
            issues.append("unreadable_glyph")
        units = tuple(extract_unit_hint(c) for c in columns)
        cells: list[StructuredTableCell] = []
        for r_idx, row in enumerate(rows):
            row_path = tuple(p.strip() for p in row[0].split(" / ") if p.strip()) if row else ()
            for c_idx, val in enumerate(row):
                col_path = tuple(p.strip() for p in columns[c_idx].split(" / ") if p.strip())
                uncertain = bool(_UNCERTAIN_MARKER_RE.search(val))
                cells.append(
                    StructuredTableCell(
                        row=r_idx,
                        col=c_idx,
                        row_path=row_path,
                        col_path=col_path,
                        raw_text=val,
                        unit=units[c_idx] or extract_unit_hint(row[0] if row else ""),
                        uncertain=uncertain,
                        uncertain_reason="unreadable_glyph" if uncertain else None,
                    )
                )
        tid = make_stable_table_id(page_number=page_number, label=label, columns=columns, ordinal=ordinal)
        return cls(
            table_id=tid,
            source_version=source_version,
            page_number=page_number,
            page_end=page_number,
            caption=cap,
            label=label,
            header_rows=(columns,),
            columns=columns,
            rows=tuple(rows),
            cells=tuple(cells),
            notes=tuple(notes),
            method=method,
            confidence=0.85 if not issues else 0.5,
            quality_issues=tuple(dict.fromkeys(issues)),
            is_continuation=is_continuation_caption(cap),
            units_by_column=units,
        )


def link_continuation_tables(tables: Sequence[StructuredTable]) -> list[StructuredTable]:
    """Link cross-page continuation tables strictly when label/column signature/adjacent page/signal agree.

    Never fills down across unrelated tables or blindly merges identically headed tables.
    Every table keeps its own real page_number; continuation tables inherit canonical label/title context
    and record continued_from_table_id.
    """
    linked: list[StructuredTable] = []
    for tbl in tables:
        if linked and tbl.page_number is not None:
            prev = linked[-1]
            adjacent_page = prev.page_number is not None and tbl.page_number == (prev.page_end or prev.page_number) + 1
            same_cols = len(tbl.columns) == len(prev.columns) and column_signature(tbl.columns) == column_signature(prev.columns)
            same_label = bool(prev.label and tbl.label and prev.label == tbl.label)
            explicit_cont = tbl.is_continuation or is_continuation_caption(tbl.caption)
            # Link ONLY when adjacent page AND same column signature AND either:
            # 1) explicit continuation signal with matching or absent label, OR
            # 2) exact same table label on the immediately following page.
            should_link = adjacent_page and same_cols and (
                (explicit_cont and (not tbl.label or same_label))
                or same_label
            )
            if should_link:
                root_id = prev.continued_from_table_id or prev.table_id
                inherited_label = tbl.label or prev.label
                inherited_caption = tbl.caption
                if prev.caption and (
                    not inherited_caption
                    or re.fullmatch(r"(?:续\s*)?(?:附\s*)?表\s*[A-Za-z0-9.\-]+|table\s+[A-Za-z0-9.\-]+\.?\s*cont\.?",
                                    unicodedata.normalize("NFKC", inherited_caption).strip(), re.IGNORECASE)
                ):
                    base_cap = re.sub(r"[（(]\s*续\s*[）)]|\bcont(?:inued)?\.?$", "", prev.caption, flags=re.IGNORECASE).strip()
                    inherited_caption = f"{base_cap}（续）"
                linked.append(
                    StructuredTable(
                        table_id=tbl.table_id,
                        source_version=tbl.source_version,
                        page_number=tbl.page_number,
                        page_end=tbl.page_end,
                        bbox=tbl.bbox,
                        caption=inherited_caption,
                        label=inherited_label,
                        header_rows=tbl.header_rows,
                        columns=tbl.columns,
                        rows=tbl.rows,
                        cells=tbl.cells,
                        notes=tbl.notes,
                        method=tbl.method,
                        confidence=tbl.confidence,
                        quality_issues=tbl.quality_issues,
                        is_continuation=True,
                        continued_from_table_id=root_id,
                        row_pages=tbl.row_pages,
                        schema_version=tbl.schema_version,
                        units_by_column=tbl.units_by_column,
                    )
                )
                continue
        linked.append(tbl)
    return linked

"""Recover PDF tables from ruling lines and reproducible text geometry."""

from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from statistics import median

from .table_schema import (
    Bbox,
    StructuredTable,
    StructuredTableCell,
    extract_unit_hint,
    is_continuation_caption,
    make_stable_table_id,
    normalize_table_label,
)
from .text_cleaner import has_exotic_script_mojibake

logger = logging.getLogger(__name__)

_CJK = r"[\u3400-\u9fff]"
_CAPTION = re.compile(
    r"^(?:(?:续\s*)?(?:附\s*)?表\s*|(?:continued\s+)?table\s+)(?P<number>(?:[a-z]\s*[.\-–—]?\s*)?\d+(?:\s*[.\-–—]\s*\d+)*)"
    r"(?![a-z\d]|[.\-–—]\s*\d)"
    r"(?!\s*(?:所列|显示|给出|可知|列出|如下|所示|规定|要求|shows?\b|lists?\b|presents?\b)"
    r"|\s*中(?:的|所|列|给|规|显|可|未|不|均|各|，|。|；)"
    r"|中(?![国心小大型等压继间央低高远近长短]))",
    re.IGNORECASE,
)
_APPENDIX_TABLE_CAPTION = re.compile(
    r"^(?P<number>[A-Z]\.\d+(?:\.\d+)?)\s+[^\n]{2,40}表$"
)
_TOC_DOTS = re.compile(r"(?:\.{3,}|·{3,}|…{2,})\s*[IⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ\d]{1,4}\s*$")
_PROSE_REF_END = re.compile(r"(?:所示|的规定|的要求)[。.;；]?$")
_NUMERIC_DATA = re.compile(r"^(?:[<>≤≥~～±]?\s*[+−-]?\d|[-—–/]+$)")
_DATA_MARKER = re.compile(
    r"^(?:[<>≤≥~～±]?\s*[+−-]?\d|[-—–/]+$|[■□●○◆◇▲△★☆√✓✔×✕•·]+$|"
    r"(?:必配|选配|可选|适用|不适用|无|有|是|否)(?:[①-⑩\d])?$)"
)
_FOOTNOTE = re.compile(r"^(?:注\s*[：:]|notes?\s*[:.])", re.IGNORECASE)
_BROKEN_GLYPH = re.compile(r"[\ufffd\ue000-\uf8ff]|\(cid:\d+\)")
_QUALITY_TEXT = {
    "unreadable_glyph": "存在未识别的符号或字符",
    "unknown_header": "表头未确认",
    "ambiguous_header": "多级表头范围未确认",
    "unruled_geometry": "无框表行列由文本位置推定",
}

_GE_TEMPLATE = (
    "##......",
    "..##....",
    ".....##.",
    ".......#",
    ".....##.",
    "..###...",
    "##......",
    "........",
    "########",
)
# Exact visible transparent comparison glyphs, cropped to ink bounds (≥ and its horizontal mirror ≤).
_BITMAP_OPERATORS = {
    _GE_TEMPLATE: "≥",
    tuple(row[::-1] for row in _GE_TEMPLATE): "≤",
}


@dataclass(frozen=True)
class PdfTableCell:
    """A physical cell with zero-based row and column positions in the ruled grid."""

    row: int
    column: int
    row_span: int
    column_span: int
    text: str
    bbox: Bbox


@dataclass(frozen=True)
class PdfTable:
    """Physical cells and logical Markdown rows of a table on one PDF page."""

    page_number: int
    bbox: Bbox
    cells: tuple[PdfTableCell, ...]
    header_rows: tuple[tuple[str, ...], ...]
    columns: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    caption: str | None = None
    label: str | None = None
    caption_bbox: Bbox | None = None
    notes: tuple[str, ...] = ()
    method: str = "ruled"
    quality_issues: tuple[str, ...] = ()
    caption_bboxes: tuple[Bbox, ...] = ()

    def to_markdown(self) -> str:
        def line(row: tuple[str, ...]) -> str:
            return "| " + " | ".join(value.replace("|", r"\|") for value in row) + " |"

        body = [
            line(self.columns),
            line(("---",) * len(self.columns)),
            *(line(row) for row in self.rows),
        ]
        if self.caption:
            body.insert(0, self.caption)
        footnotes = list(self.notes)
        if self.quality_issues:
            footnotes.append(
                "注：表格待核（"
                + "；".join(_QUALITY_TEXT.get(issue, issue) for issue in self.quality_issues)
                + "）"
            )
        if footnotes:
            body.extend(("", *footnotes))
        return "\n".join(body)

    def to_structured_table(
        self,
        *,
        source_version: str | None = None,
        ordinal: int = 0,
    ) -> StructuredTable:
        """Convert to the unified StructuredTable representation preserving spans, units and uncertainty."""
        tid = make_stable_table_id(
            page_number=self.page_number,
            label=self.label,
            columns=self.columns,
            bbox=self.bbox,
            ordinal=ordinal,
        )
        units = tuple(extract_unit_hint(col) for col in self.columns)
        header_count = len(self.header_rows)
        structured_cells: list[StructuredTableCell] = []
        for cell in self.cells:
            is_uncertain = "符号待核" in cell.text or "字符待核" in cell.text
            if cell.row < header_count:
                col_path = (cell.text,) if cell.text else ()
                row_path: tuple[str, ...] = ()
                unit = extract_unit_hint(cell.text)
            else:
                data_row_idx = cell.row - header_count
                col_idx = min(cell.column, len(self.columns) - 1) if self.columns else 0
                col_name = self.columns[col_idx] if self.columns else ""
                col_path = tuple(p.strip() for p in col_name.split(" / ") if p.strip())
                row_label = self.rows[data_row_idx][0] if 0 <= data_row_idx < len(self.rows) and self.rows[data_row_idx] else ""
                row_path = tuple(p.strip() for p in row_label.split(" / ") if p.strip())
                unit = (units[col_idx] if col_idx < len(units) else None) or extract_unit_hint(row_label)
            structured_cells.append(
                StructuredTableCell(
                    row=cell.row,
                    col=cell.column,
                    row_span=cell.row_span,
                    col_span=cell.column_span,
                    row_path=row_path,
                    col_path=col_path,
                    raw_text=cell.text,
                    unit=unit,
                    bbox=cell.bbox,
                    uncertain=is_uncertain,
                    uncertain_reason="unreadable_glyph" if is_uncertain else None,
                )
            )
        confidence_base = {"ruled": 0.98, "three_line": 0.90, "borderless": 0.72}.get(self.method, 0.85)
        if self.quality_issues:
            confidence_base = min(confidence_base, 0.55)
        return StructuredTable(
            table_id=tid,
            source_version=source_version,
            page_number=self.page_number,
            page_end=self.page_number,
            bbox=self.bbox,
            caption=self.caption,
            label=self.label,
            header_rows=self.header_rows,
            columns=self.columns,
            rows=self.rows,
            cells=tuple(structured_cells),
            notes=self.notes,
            method=self.method,
            confidence=confidence_base,
            quality_issues=self.quality_issues,
            is_continuation=is_continuation_caption(self.caption),
            row_pages=(self.page_number,) * len(self.rows),
            units_by_column=units,
        )


def _clean(value: str | None) -> str:
    if not value:
        return ""
    value = re.sub(rf"(?<={_CJK})\s*\n\s*(?={_CJK})", "", value)
    return re.sub(r"\s+", " ", _BROKEN_GLYPH.sub("【字符待核】", value)).strip()


def _coords(box: Iterable[float]) -> Bbox:
    x0, y0, x1, y1 = box
    return float(x0), float(y0), float(x1), float(y1)


def _axis(values: Iterable[float]) -> list[float]:
    edges: list[float] = []
    for value in sorted(set(values)):
        if not edges or value - edges[-1] > 2:
            edges.append(value)
    return edges


def _edge_index(axis: list[float], value: float) -> int:
    return min(range(len(axis)), key=lambda index: abs(axis[index] - value))


def _physical_grid(
    page, table, page_dict: dict
) -> tuple[tuple[PdfTableCell, ...], list[list[PdfTableCell | None]]]:
    boxes = {_coords(box) for box in table.cells if box is not None}
    if not boxes:
        return (), []
    x_edges = _axis(value for box in boxes for value in (box[0], box[2]))
    y_edges = _axis(value for box in boxes for value in (box[1], box[3]))
    texts = {
        _coords(box): _clean(text)
        for row, values in zip(table.rows, table.extract())
        for box, text in zip(row.cells, values)
        if box is not None
    }
    text_with_rasters = _small_raster_cells(page_dict, boxes, texts)
    grid: list[list[PdfTableCell | None]] = [
        [None] * (len(x_edges) - 1) for _ in range(len(y_edges) - 1)
    ]
    cells: list[PdfTableCell] = []
    for box in sorted(boxes, key=lambda item: (item[1], item[0], item[3], item[2])):
        x0, y0, x1, y1 = box
        column, column_end = _edge_index(x_edges, x0), _edge_index(x_edges, x1)
        row, row_end = _edge_index(y_edges, y0), _edge_index(y_edges, y1)
        if row == row_end or column == column_end:
            continue
        text = texts[box] if box in texts else _clean(page.get_textbox(box))
        if box in text_with_rasters:
            text = f"{text_with_rasters[box]}{text}"
        cell = PdfTableCell(row, column, row_end - row, column_end - column, text, box)
        cells.append(cell)
        for grid_row in grid[row:row_end]:
            grid_row[column:column_end] = [cell] * (column_end - column)
    return tuple(cells), grid


def _has_internal_vertical_rules(page, bbox: Bbox) -> bool:
    x0, y0, x1, y1 = bbox
    margin = 4.0
    for path in page.get_drawings():
        for item in path["items"]:
            if item[0] == "l" and abs(item[1].x - item[2].x) <= 0.8:
                vx = (item[1].x + item[2].x) / 2
                vy0, vy1 = min(item[1].y, item[2].y), max(item[1].y, item[2].y)
                if x0 + margin < vx < x1 - margin and vy1 - vy0 >= 12 and vy0 <= y1 and vy1 >= y0:
                    return True
            elif item[0] == "re" and item[1].width <= 2.0 and item[1].height >= 12:
                vx = (item[1].x0 + item[1].x1) / 2
                if x0 + margin < vx < x1 - margin and item[1].y0 <= y1 and item[1].y1 >= y0:
                    return True
    return False


_TABLE_HEADER_FIG_RE = re.compile(r"(?:图\s*\d+|Fig(?:ure)?\.?\s*\d+)", re.IGNORECASE)
_PROSE_SENTENCE_END_RE = re.compile(r"[。！？]|(?<=[a-z])\.\s+[A-Z]")


def _table_looks_like_prose_or_garbled(
    columns: tuple[str, ...],
    rows: tuple[tuple[str, ...], ...],
) -> bool:
    """Reject pseudo-tables that swallowed body prose / figure captions or broken-font gibberish."""
    all_text = " ".join(
        cell for row in (columns, *rows[:25]) for cell in row if cell
    )
    if has_exotic_script_mojibake(all_text, min_exotic=6, min_ratio=0.10):
        return True
    header_cells = [c.strip() for c in columns if c and c.strip()]
    if not header_cells:
        return True
    max_header_len = max(len(c) for c in header_cells)
    total_header_len = sum(len(c) for c in header_cells)
    header_joined = " ".join(header_cells)
    sentence_ends = len(_PROSE_SENTENCE_END_RE.findall(header_joined))
    # Reject tables whose header swallowed a multi-sentence body paragraph or figure caption
    if max_header_len > 180 and sentence_ends >= 1:
        return True
    if total_header_len > 520 and sentence_ends >= 2:
        return True
    if any(len(c) > 45 and _TABLE_HEADER_FIG_RE.search(c) for c in header_cells):
        return True
    # Reject degenerate single-column-effective prose blocks (e.g. a boxed paragraph)
    if len(columns) >= 2 and rows:
        nonempty_cols = sum(
            1
            for col_idx in range(len(columns))
            if (columns[col_idx].strip() or any(col_idx < len(r) and r[col_idx].strip() for r in rows))
        )
        if nonempty_cols < 2:
            return True
    return False


def _ruled_grid_looks_corrupted(page, bbox: Bbox, columns: tuple[str, ...], rows: tuple[tuple[str, ...], ...]) -> bool:
    """Reject find_tables() outputs that hallucinate vertical splits across unruled text or swallow prose/gibberish."""
    if _table_looks_like_prose_or_garbled(columns, rows):
        return True
    if _has_internal_vertical_rules(page, bbox):
        return False
    # Without internal vertical rules, check if columns have empty headers or mid-word ASCII splits.
    empty_headers = sum(1 for c in columns if not c.strip())
    midword_splits = 0
    for row in (columns, *rows[:20]):
        for a, b in zip(row, row[1:]):
            if a and b and re.search(r"[A-Za-z]{1,4}$", a) and re.match(r"^[a-z]{2,}", b):
                midword_splits += 1
    return midword_splits >= 2 or (empty_headers >= 2 and midword_splits >= 1)


def _header_depth(grid: list[list[PdfTableCell | None]]) -> int:
    if len(grid) < 2:
        return 0
    depth = 1
    while depth < len(grid) - 1:
        previous = {cell for cell in grid[depth - 1] if cell and cell.text}
        current = {cell for cell in grid[depth] if cell and cell.text and cell.row == depth}
        if not current or any(_DATA_MARKER.match(cell.text) for cell in current):
            break
        nested = False
        for parent in previous:
            if parent.column_span <= 1:
                continue
            # Parent must finish on the immediately preceding header row.
            if parent.row + parent.row_span != depth:
                continue
            # If the leftmost leader spans multiple columns across header rows while all
            # non-leader value columns are already leaf columns (colspan == 1), a split
            # under the leader is the first data row (e.g. Category | Sub-item | ■ | ■), not a header.
            if parent.column == 0:
                right_peers = [c for c in previous if c.column >= parent.column + parent.column_span]
                if right_peers and all(c.column_span == 1 for c in right_peers):
                    continue
            if any(
                parent.column <= cell.column
                and cell.column + cell.column_span <= parent.column + parent.column_span
                and cell.column_span < parent.column_span
                for cell in current
            ):
                nested = True
                break
        if not nested:
            break
        depth += 1
    return depth


def pdf_text_lines(page_dict: dict) -> Iterable[tuple[Bbox, str]]:
    for block in page_dict.get("blocks", ()):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", ()):
            spans = line.get("spans", ())
            text = _clean("".join(span.get("text", "") for span in spans))
            if text:
                yield _coords(line["bbox"]), text


def pdf_visual_lines(page_dict: dict) -> list[tuple[Bbox, str, tuple[Bbox, ...]]]:
    """Merge horizontally split same-baseline fragments (e.g. '表2' + '低空航空器业务链路指标要求（续）')."""
    raw_lines = list(pdf_text_lines(page_dict))
    if not raw_lines:
        return []
    ordered = sorted(raw_lines, key=lambda item: ((item[0][1] + item[0][3]) / 2, item[0][0]))
    groups: list[list[tuple[Bbox, str]]] = []
    anchors: list[tuple[float, float]] = []  # (yc, height)
    for box, text in ordered:
        yc = (box[1] + box[3]) / 2
        h = max(1.0, box[3] - box[1])
        if groups and abs(yc - anchors[-1][0]) <= 3.0 and abs(h - anchors[-1][1]) <= 4.0:
            groups[-1].append((box, text))
        else:
            groups.append([(box, text)])
            anchors.append((yc, h))

    merged: list[tuple[Bbox, str, tuple[Bbox, ...]]] = []
    for group in groups:
        group.sort(key=lambda item: item[0][0])
        cur_boxes = [group[0][0]]
        cur_texts = [group[0][1]]
        for box, text in group[1:]:
            prev_box = cur_boxes[-1]
            gap = box[0] - prev_box[2]
            prev_joined = " ".join(cur_texts)
            is_cap_lead = bool(_CAPTION.match(unicodedata.normalize("NFKC", prev_joined)))
            max_gap = 36.0 if is_cap_lead else 14.0
            if -4.0 <= gap <= max_gap and len(prev_joined) + len(text) <= 135:
                cur_boxes.append(box)
                cur_texts.append(text)
            else:
                merged.append((_union_box(cur_boxes), " ".join(cur_texts), tuple(cur_boxes)))
                cur_boxes = [box]
                cur_texts = [text]
        merged.append((_union_box(cur_boxes), " ".join(cur_texts), tuple(cur_boxes)))
    return merged


def _bitmap_operator(image: dict) -> str | None:
    import pymupdf

    if not isinstance(image.get("mask"), bytes) or not isinstance(image.get("image"), bytes):
        return None
    try:
        mask = pymupdf.Pixmap(image["mask"])
        bitmap = pymupdf.Pixmap(image["image"])
    except (RuntimeError, ValueError):
        return None
    if mask.n != 1 or (mask.width, mask.height) != (bitmap.width, bitmap.height):
        return None
    alpha = mask.samples
    pixels = bitmap.samples
    ink = [(i % mask.width, i // mask.width) for i, opacity in enumerate(alpha) if opacity >= 128]
    if not ink:
        return None
    offsets = [(y * mask.width + x) * bitmap.n for x, y in ink]
    if any(max(pixels[offset : offset + min(3, bitmap.n)]) > 12 for offset in offsets):
        return None
    left, right = min(x for x, _ in ink), max(x for x, _ in ink)
    top, bottom = min(y for _, y in ink), max(y for _, y in ink)
    shape = tuple(
        "".join("#" if alpha[y * mask.width + x] >= 128 else "." for x in range(left, right + 1))
        for y in range(top, bottom + 1)
    )
    return _BITMAP_OPERATORS.get(shape)


def _small_raster_cells(
    page_dict: dict, boxes: set[Bbox], texts: dict[Bbox, str]
) -> dict[Bbox, str]:
    images = [
        block
        for block in page_dict.get("blocks", ())
        if block.get("type") == 1
        and 1 <= block.get("width", 0) <= 64
        and 1 <= block.get("height", 0) <= 64
    ]
    if not images:
        return {}
    text_lines = list(pdf_text_lines(page_dict))
    prefixes: dict[Bbox, str] = {}
    for image in images:
        ix0, iy0, ix1, iy1 = _coords(image["bbox"])
        transform = image.get("transform", ())
        if not (2 <= ix1 - ix0 <= 28 and 2 <= iy1 - iy0 <= 22):
            continue
        for box in boxes:
            cx0, cy0, cx1, cy1 = box
            value = texts.get(box, "")
            if not (cx0 - 0.5 <= ix0 < ix1 <= cx1 + 0.5 and cy0 - 0.5 <= iy0 < iy1 <= cy1 + 0.5):
                continue
            prefix = any(
                value.startswith(text)
                and re.match(r"^\d", text)
                and -0.7 <= tx0 - ix1 <= 2.5
                and cx0 <= tx0 < tx1 <= cx1
                and cy0 <= ty0 < ty1 <= cy1
                and min(iy1, ty1) - max(iy0, ty0) >= 0.55 * min(iy1 - iy0, ty1 - ty0)
                for (tx0, ty0, tx1, ty1), text in text_lines
            )
            upright = (
                len(transform) == 6
                and abs(transform[1]) <= 0.01
                and abs(transform[2]) <= 0.01
                and transform[0] > 0
                and transform[3] > 0
            )
            operator = _bitmap_operator(image) if prefix and upright and box not in prefixes else None
            prefixes[box] = operator or "【符号待核】"
    return prefixes


def _flatten_grid(
    grid: list[list[PdfTableCell | None]], depth: int
) -> tuple[
    tuple[tuple[str, ...], ...],
    tuple[str, ...],
    tuple[tuple[str, ...], ...],
    tuple[str, ...],
]:
    header_rows = tuple(tuple(cell.text if cell else "" for cell in row) for row in grid[:depth])
    columns = (
        tuple(" / ".join(dict.fromkeys(filter(None, values))) for values in zip(*header_rows))
        if header_rows
        else ("",) * len(grid[0])
    )
    leader = grid[0][0] if depth else None
    label_width = (
        leader.column_span
        if (
            leader
            and 1 < leader.column_span < len(columns)
            and columns[: leader.column_span] == (columns[0],) * leader.column_span
        )
        else 1
    )
    notes: list[str] = []
    rows: list[tuple[str, ...]] = []
    for row in grid[depth:]:
        nonempty = tuple(dict.fromkeys(cell for cell in row if cell and cell.text))
        if not nonempty:
            continue
        if (
            len(nonempty) == 1
            and nonempty[0].column_span == len(row)
            and _FOOTNOTE.match(nonempty[0].text)
        ):
            notes.append(nonempty[0].text)
            continue
        label = " / ".join(
            dict.fromkeys(cell.text for cell in row[:label_width] if cell and cell.text)
        )
        values = []
        for col in range(label_width, len(row)):
            cell = row[col]
            parent = grid[0][col] if depth else None
            shared_under_parent = (
                parent
                and cell
                and parent.column <= cell.column
                and cell.column + cell.column_span <= parent.column + parent.column_span
            )
            values.append(cell.text if cell and (cell.column == col or shared_under_parent) else "")
        rows.append((label, *values))
    return header_rows, (columns[0], *columns[label_width:]), tuple(rows), tuple(notes)


def _caption_for_table(
    bbox: Bbox, candidates: list[tuple[Bbox, str, tuple[Bbox, ...]]]
) -> tuple[str | None, str | None, Bbox | None, tuple[Bbox, ...]]:
    x0, y0, x1, y1 = bbox
    table_center = (x0 + x1) / 2
    choices: list[tuple[float, Bbox, str, str, tuple[Bbox, ...]]] = []
    for caption_box, caption, raw_boxes in candidates:
        if len(caption) > 135 or _TOC_DOTS.search(caption):
            continue
        normalized = unicodedata.normalize("NFKC", caption).strip()
        if _PROSE_REF_END.search(normalized):
            continue
        cx0, cy0, cx1, cy1 = caption_box
        center = (cx0 + cx1) / 2
        if not x0 - 12 <= center <= x1 + 12:
            continue
        match = _CAPTION.match(normalized)
        appendix_match = None
        if not match:
            # Allow centered appendix captions that omit the leading '表' (e.g. 'B.4 气象设施分级配置表')
            # strictly when immediately above and centered over the table.
            if 0 <= y0 - cy1 <= 26 and abs(center - table_center) <= 55:
                appendix_match = _APPENDIX_TABLE_CAPTION.match(normalized)
            if not appendix_match:
                continue
        if cy1 <= y0 + 2:
            distance = max(0.0, y0 - cy1)
        elif cy0 >= y1 - 2 and match:
            distance = max(0.0, cy0 - y1) + 12.0
        else:
            continue
        if distance > 55:
            continue
        if match:
            label = normalize_table_label(f"表{match['number']}")
        else:
            label = normalize_table_label(f"表{appendix_match['number']}")  # type: ignore[index]
        if label:
            choices.append((distance, caption_box, caption, label, raw_boxes))
    if not choices:
        return None, None, None, ()
    _, caption_bbox, caption, label, raw_boxes = min(choices, key=lambda item: item[0])
    return caption, label, caption_bbox, raw_boxes


def _table_fragments(page_dict: dict) -> list[tuple[Bbox, str]]:
    fragments: list[tuple[Bbox, str]] = []
    for block in page_dict.get("blocks", ()):
        if block.get("type") != 0:
            continue
        for line in block.get("lines", ()):
            direction = line.get("dir", (1, 0))
            if abs(direction[1]) > 0.1:
                continue
            pending = []
            for span in line.get("spans", ()):
                if not span.get("text", "").strip():
                    continue
                if pending and span["bbox"][0] - pending[-1]["bbox"][2] > max(6, span.get("size", 9)):
                    fragments.append(
                        (
                            _union_box(_coords(part["bbox"]) for part in pending),
                            _clean("".join(part["text"] for part in pending)),
                        )
                    )
                    pending = []
                pending.append(span)
            if pending:
                fragments.append(
                    (
                        _union_box(_coords(part["bbox"]) for part in pending),
                        _clean("".join(part["text"] for part in pending)),
                    )
                )
    return fragments


def _union_box(boxes: Iterable[Bbox]) -> Bbox:
    x0, y0, x1, y1 = zip(*boxes)
    return min(x0), min(y0), max(x1), max(y1)


def _horizontal_rules(page) -> list[tuple[float, float, float]]:
    rules = set()
    for path in page.get_drawings():
        for item in path["items"]:
            if item[0] == "l" and abs(item[1].y - item[2].y) <= 0.6:
                line = (min(item[1].x, item[2].x), (item[1].y + item[2].y) / 2, max(item[1].x, item[2].x))
            elif item[0] == "re" and item[1].height <= 2.0:
                line = (item[1].x0, (item[1].y0 + item[1].y1) / 2, item[1].x1)
            else:
                continue
            if line[2] - line[0] >= 74:
                rules.add(tuple(round(value, 1) for value in line))
    return sorted(rules, key=lambda rule: rule[1])


def _row_bands(fragments: Iterable[tuple[Bbox, str]]) -> list[list[tuple[Bbox, str]]]:
    bands: list[list[tuple[Bbox, str]]] = []
    baselines: list[float] = []
    for box, text in sorted(fragments, key=lambda item: (item[0][3], item[0][0])):
        if bands and box[3] - baselines[-1] <= 3.2:
            bands[-1].append((box, text))
        else:
            bands.append([(box, text)])
            baselines.append(box[3])
    return [sorted(band, key=lambda item: item[0][0]) for band in bands]


def _x_center(box: Bbox) -> float:
    return (box[0] + box[2]) / 2


def _column_bounds(rows: list[list[tuple[Bbox, str]]], minimum: int) -> list[float]:
    counts = Counter(len(row) for row in rows)
    if not counts:
        return []
    width, support = counts.most_common(1)[0]
    if width < 2 or width > 16 or support < minimum or support < len(rows) * 0.75:
        return []
    regular = [row for row in rows if len(row) == width]
    middle = [median(_x_center(row[index][0]) for row in regular) for index in range(width)]
    boundaries = []
    for index in range(width - 1):
        right_edge = median(row[index][0][2] for row in regular)
        left_edge = median(row[index + 1][0][0] for row in regular)
        if left_edge - right_edge < 5 or middle[index + 1] - middle[index] < 12:
            return []
        boundaries.append((right_edge + left_edge) / 2)
    if any(
        sum(row[index][0][0] > edge for edge in boundaries) != index
        for row in regular
        for index in range(width)
    ):
        return []
    return boundaries


def _parse_text_grid(
    page_number: int,
    bbox: Bbox,
    header_bands: list[list[tuple[Bbox, str]]],
    body: list[list[tuple[Bbox, str]]],
    method: str,
    *,
    minimum_rows: int,
    page_dict: dict,
) -> PdfTable | None:
    boundaries = _column_bounds(body, minimum_rows)
    if not boundaries or not header_bands:
        return None
    width = len(boundaries) + 1
    numeric_rows = sum(any(_NUMERIC_DATA.match(text) for _, text in row[1:]) for row in body)
    if (method == "borderless" and numeric_rows < 2 and width < 3) or len(header_bands) > 3:
        return None

    def column_at(x: float) -> int:
        return sum(x > edge for edge in boundaries)

    # Track each column's actual data x-range so wide wrapped headers over narrow numeric columns
    # are not misclassified as ambiguous multi-column spans.
    col_data_min = [bbox[2]] * width
    col_data_max = [bbox[0]] * width
    for fragments in body:
        for box, _ in fragments:
            c = column_at(_x_center(box))
            col_data_min[c] = min(col_data_min[c], box[0])
            col_data_max[c] = max(col_data_max[c], box[2])

    physical: list[PdfTableCell] = []
    headers: list[tuple[str, ...]] = []
    issues: list[str] = ["unruled_geometry"] if method == "borderless" else []
    for row_index, fragments in enumerate(header_bands):
        header: list[list[str]] = [[] for _ in range(width)]
        for box, text in fragments:
            center = column_at(_x_center(box))
            left = column_at(box[0] + 2)
            right = column_at(box[2] - 2)
            if left < right and row_index + 1 < len(header_bands):
                physical.append(PdfTableCell(row_index, left, 1, right - left + 1, text, box))
                for values in header[left : right + 1]:
                    values.append(text)
            else:
                if left < right:
                    # Only flag ambiguous_header if this header fragment actually overlaps
                    # a neighboring column's data interval (not just whitespace padding).
                    overlaps_neighbor = any(
                        other != center and box[0] < col_data_max[other] - 2 and box[2] > col_data_min[other] + 2
                        for other in range(left, right + 1)
                    )
                    if overlaps_neighbor:
                        issues.append("ambiguous_header")
                header[center].append(text)
                physical.append(PdfTableCell(row_index, center, 1, 1, text, box))
        headers.append(tuple(" ".join(dict.fromkeys(parts)) for parts in header))
    columns = tuple(" / ".join(dict.fromkeys(filter(None, parts))) for parts in zip(*headers))
    if sum(bool(value) for value in columns) < 2:
        return None
    if not all(columns):
        issues.append("ambiguous_header")

    pending: dict[Bbox, tuple[int, int, str]] = {}
    for data_row, fragments in enumerate(body):
        if len(fragments) < 2:
            return None
        occupied = set()
        for box, text in fragments:
            column = column_at(_x_center(box))
            if column in occupied or (column_at(box[0] + 2) != column_at(box[2] - 2) and len(text) > 6):
                return None
            occupied.add(column)
            left = bbox[0] if column == 0 else boundaries[column - 1]
            right = bbox[2] if column == width - 1 else boundaries[column]
            cell_region = (left, box[1] - 2, right, box[3] + 2)
            pending[cell_region] = (data_row, column, text)
    rasters = _small_raster_cells(page_dict, set(pending), {box: cell[2] for box, cell in pending.items()})
    rows: list[list[str]] = [[""] * width for _ in body]
    for box, (data_row, column, text) in pending.items():
        value = rasters.get(box, "") + text
        rows[data_row][column] = value
        physical.append(PdfTableCell(data_row + len(headers), column, 1, 1, value, box))
    if any("符号待核" in cell.text or "字符待核" in cell.text for cell in physical):
        issues.append("unreadable_glyph")
    return PdfTable(
        page_number,
        bbox,
        tuple(physical),
        tuple(headers),
        columns,
        tuple(tuple(row) for row in rows),
        method=method,
        quality_issues=tuple(dict.fromkeys(issues)),
    )


def _between(
    fragments: list[tuple[Bbox, str]], left: float, top: float, right: float, bottom: float,
) -> list[tuple[Bbox, str]]:
    return [
        (box, text)
        for box, text in fragments
        if left - 2 <= box[0] and box[2] <= right + 2 and top - 1 <= (box[1] + box[3]) / 2 < bottom + 1
    ]


def _substantial_overlap(a: Bbox, b: Bbox) -> bool:
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return width > 0 and height > 0 and width * height > 0.45 * min(area_a, area_b)


def _contains_caption_or_toc(fragments: Iterable[tuple[Bbox, str]]) -> bool:
    for _, text in fragments:
        normalized = unicodedata.normalize("NFKC", text).strip()
        if _CAPTION.match(normalized) or _TOC_DOTS.search(normalized):
            return True
    return False


def _join_wrapped_cell(prev: str, nxt: str) -> str:
    if not prev:
        return nxt
    if not nxt:
        return prev
    if re.search(rf"{_CJK}$", prev) and re.match(rf"^{_CJK}", nxt):
        return f"{prev}{nxt}"
    return f"{prev} {nxt}"


def _parse_wrapped_three_line_grid(
    page_number: int,
    bbox: Bbox,
    header_bands: list[list[tuple[Bbox, str]]],
    body: list[list[tuple[Bbox, str]]],
    *,
    minimum_rows: int,
    page_dict: dict,
) -> PdfTable | None:
    """Recover academic three-line tables whose prose cells wrap across multiple lines.

    Standard `_parse_text_grid` requires every body row to have >=2 fragments on the same baseline,
    which drops nearly all humanities/planning literature comparison tables where one wide column
    wraps onto continuation lines. When top/header/bottom rules already frame the table, derive
    column intervals from header fragments + x-projection gutters and merge wrapped continuations.
    """
    if not header_bands or len(body) < minimum_rows:
        return None

    # 1. Merge closely adjacent header spans on the lowest header band (leaf column headers)
    leaf_band = sorted(header_bands[-1], key=lambda item: item[0][0])
    header_cols: list[tuple[Bbox, str]] = []
    for box, text in leaf_band:
        if header_cols and box[0] - header_cols[-1][0][2] <= 8.0:
            pbox, ptxt = header_cols[-1]
            header_cols[-1] = (_union_box((pbox, box)), _join_wrapped_cell(ptxt, text))
        else:
            header_cols.append((box, text))

    # If leaf header has < 2 distinct columns, try merging all header bands by x-cluster
    if len(header_cols) < 2 and len(header_bands) > 1:
        all_h = sorted((item for band in header_bands for item in band), key=lambda item: item[0][0])
        header_cols = []
        for box, text in all_h:
            if header_cols and box[0] <= header_cols[-1][0][2] + 8.0:
                pbox, ptxt = header_cols[-1]
                header_cols[-1] = (_union_box((pbox, box)), _join_wrapped_cell(ptxt, text))
            else:
                header_cols.append((box, text))

    width = len(header_cols)
    if not (2 <= width <= 10):
        return None

    # 2. Compute column boundaries using header intervals refined by body fragment x-coverage
    col_x0 = [box[0] for box, _ in header_cols]
    col_x1 = [box[2] for box, _ in header_cols]
    # Check if header columns are strictly ordered with positive gap
    if any(col_x0[i + 1] - col_x1[i] < 2.0 for i in range(width - 1)):
        return None

    # Also locate x-projection gutters across body fragments so centered narrow headers
    # over wide body columns align with actual column splits
    all_body_boxes = [box for band in body for box, _ in band]
    x_min, x_max = int(bbox[0]), int(bbox[2]) + 1
    if x_max - x_min < 40:
        return None
    coverage = [0] * (x_max - x_min)
    for bx0, _, bx1, _ in all_body_boxes:
        s = max(0, int(bx0) - x_min)
        e = min(x_max - x_min, int(bx1) - x_min + 1)
        for p in range(s, e):
            coverage[p] += 1

    boundaries: list[float] = []
    for i in range(width - 1):
        # Search for lowest-coverage gutter between the centers of col i and col i+1
        c_left = int(((col_x0[i] + col_x1[i]) / 2.0) - x_min)
        c_right = int(((col_x0[i + 1] + col_x1[i + 1]) / 2.0) - x_min)
        if c_right - c_left < 8:
            return None
        search_lo = max(0, c_left + 2)
        search_hi = min(len(coverage) - 1, c_right - 2)
        if search_lo >= search_hi:
            boundaries.append((col_x1[i] + col_x0[i + 1]) / 2.0)
            continue
        min_cov = min(coverage[search_lo : search_hi + 1])
        # Pick the midpoint of the widest minimal-coverage run
        best_run = (search_lo, search_lo)
        cur_start: int | None = None
        for p in range(search_lo, search_hi + 1):
            if coverage[p] <= min_cov:
                if cur_start is None:
                    cur_start = p
            else:
                if cur_start is not None:
                    if (p - 1 - cur_start) >= (best_run[1] - best_run[0]):
                        best_run = (cur_start, p - 1)
                    cur_start = None
        if cur_start is not None and (search_hi - cur_start) >= (best_run[1] - best_run[0]):
            best_run = (cur_start, search_hi)
        gutter_x = x_min + (best_run[0] + best_run[1]) / 2.0
        boundaries.append(gutter_x)

    if any(boundaries[i + 1] - boundaries[i] < 14.0 for i in range(len(boundaries) - 1)):
        return None

    def col_of(box: Bbox) -> int:
        # Use left-biased anchor for wide wrapped cells so left-aligned columns stay in their column
        anchor = box[0] + min(8.0, (box[2] - box[0]) * 0.25)
        return sum(anchor > edge for edge in boundaries)

    # 3. Assign header bands to columns
    headers: list[tuple[str, ...]] = []
    physical: list[PdfTableCell] = []
    for r_idx, band in enumerate(header_bands):
        h_cols: list[list[str]] = [[] for _ in range(width)]
        for box, text in band:
            c = col_of(box)
            h_cols[c].append(text)
            physical.append(PdfTableCell(r_idx, c, 1, 1, text, box))
        headers.append(tuple(" ".join(dict.fromkeys(parts)) for parts in h_cols))
    columns = tuple(" / ".join(dict.fromkeys(filter(None, parts))) for parts in zip(*headers))
    if sum(bool(c.strip()) for c in columns) < 2:
        return None

    # 4. Group visual body bands into logical rows (merging wrapped continuation lines)
    band_gaps: list[float] = []
    for prev_b, cur_b in zip(body, body[1:]):
        gap = min(b[1] for b, _ in cur_b) - max(b[3] for b, _ in prev_b)
        if gap > 0:
            band_gaps.append(gap)
    typical_line_gap = median(band_gaps) if band_gaps else 3.0

    logical_rows: list[list[str]] = []
    logical_boxes: list[list[list[Bbox]]] = []
    prev_bottom: float | None = None

    for band in body:
        row_cells = [""] * width
        row_boxes: list[list[Bbox]] = [[] for _ in range(width)]
        for box, text in band:
            c = col_of(box)
            row_cells[c] = _join_wrapped_cell(row_cells[c], text)
            row_boxes[c].append(box)
        if not any(row_cells):
            continue

        cur_top = min(b[1] for b, _ in band)
        cur_bottom = max(b[3] for b, _ in band)
        nonempty_cols = [i for i, v in enumerate(row_cells) if v]

        is_continuation = False
        if logical_rows:
            prev_row = logical_rows[-1]
            v_gap = (cur_top - prev_bottom) if prev_bottom is not None else 999.0
            # Continuation heuristics for wrapped prose cells in three-line tables:
            # (a) Column 0 is empty while previous row has Column 0 -> clearly a wrapped line of the same entry
            # (b) Only 1 column is populated and vertical gap is close to tight line wrapping
            # (c) Column 0 continues an unclosed sentence/phrase with tight spacing and right columns also wrap
            if not row_cells[0] and prev_row[0]:
                is_continuation = True
            elif len(nonempty_cols) == 1 and v_gap <= max(5.5, typical_line_gap * 1.45):
                is_continuation = True
            elif (
                v_gap <= max(4.2, typical_line_gap * 1.15)
                and len(nonempty_cols) < width
                and not _NUMERIC_DATA.match(row_cells[0])
                and prev_row[0]
                and not prev_row[0].endswith(("。", ".", "）", ")"))
                and len(row_cells[0]) <= 12
                and all(row_cells[i] == "" or prev_row[i] != "" for i in nonempty_cols)
            ):
                is_continuation = True

        if is_continuation:
            for i in range(width):
                if row_cells[i]:
                    logical_rows[-1][i] = _join_wrapped_cell(logical_rows[-1][i], row_cells[i])
                    logical_boxes[-1][i].extend(row_boxes[i])
        else:
            logical_rows.append(row_cells)
            logical_boxes.append(row_boxes)
        prev_bottom = cur_bottom

    if len(logical_rows) < minimum_rows:
        return None
    # Ensure at least half of logical rows populate >=2 columns so prose blocks never masquerade as tables
    multi_col_rows = sum(1 for r in logical_rows if sum(1 for v in r if v) >= 2)
    if multi_col_rows < max(minimum_rows, int(len(logical_rows) * 0.6)):
        return None

    rows_tuple = tuple(tuple(r) for r in logical_rows)
    if _table_looks_like_prose_or_garbled(columns, rows_tuple):
        return None

    for r_i, (r_vals, r_bxs) in enumerate(zip(logical_rows, logical_boxes)):
        for c_i, val in enumerate(r_vals):
            if not val:
                continue
            cbox = _union_box(r_bxs[c_i]) if r_bxs[c_i] else bbox
            physical.append(PdfTableCell(r_i + len(headers), c_i, 1, 1, val, cbox))

    issues: list[str] = []
    if any("符号待核" in cell.text or "字符待核" in cell.text for cell in physical):
        issues.append("unreadable_glyph")
    return PdfTable(
        page_number,
        bbox,
        tuple(physical),
        tuple(headers),
        columns,
        rows_tuple,
        method="three_line",
        quality_issues=tuple(dict.fromkeys(issues)),
    )


def _three_line_tables(
    page,
    page_dict: dict,
    fragments: list[tuple[Bbox, str]],
    taken: list[Bbox],
    captions: list[tuple[Bbox, str, tuple[Bbox, ...]]],
) -> list[PdfTable]:
    tables: list[PdfTable] = []
    rules = _horizontal_rules(page)
    for index, (left, top, right) in enumerate(rules):
        peers = [
            y
            for x0, y, x1 in rules[index + 1 :]
            if 4 <= y - top <= 640 and abs(x0 - left) <= 5 and abs(x1 - right) <= 5
        ]
        if len(peers) < 2:
            continue
        for bottom in reversed(peers[:10]):
            if not 22 <= bottom - top <= 640:
                continue
            bbox = (left, top, right, bottom)
            if any(_substantial_overlap(bbox, old) for old in taken):
                continue
            # Never swallow a table caption (e.g., when a page header rule shares left/right x-edges).
            region_frags = _between(fragments, left - 4, top + 0.5, right + 4, bottom - 0.5)
            if _contains_caption_or_toc(region_frags):
                continue
            caption, label, caption_box, caption_raw_boxes = _caption_for_table(bbox, captions)
            minimum = 2 if caption else 3
            internal = [y for y in peers if y < bottom and y - top <= 96]
            for header_end in reversed(internal[:3]):
                body = _row_bands(_between(fragments, left - 2, header_end + 0.5, right + 2, bottom - 0.5))
                if len(body) < minimum or bottom - max(box[3] for box, _ in body[-1]) > 32:
                    continue
                start = top
                header_bands = []
                for edge in (y for y in internal if y <= header_end):
                    header = _between(fragments, left - 2, start + 0.5, right + 2, edge - 0.5)
                    if header:
                        header_bands.append(sorted(header, key=lambda item: (round(item[0][3] / 3), item[0][0])))
                    start = edge
                table = _parse_text_grid(
                    page.number + 1,
                    bbox,
                    header_bands,
                    body,
                    "three_line",
                    minimum_rows=minimum,
                    page_dict=page_dict,
                )
                if table is None and caption:
                    table = _parse_wrapped_three_line_grid(
                        page.number + 1,
                        bbox,
                        header_bands,
                        body,
                        minimum_rows=minimum,
                        page_dict=page_dict,
                    )
                if table and _table_looks_like_prose_or_garbled(table.columns, table.rows):
                    table = None
                if table and (
                    caption or sum(any(_NUMERIC_DATA.match(text) for text in row[1:]) for row in table.rows) >= 2
                ):
                    tables.append(
                        replace(
                            table,
                            caption=caption,
                            label=label,
                            caption_bbox=caption_box,
                            caption_bboxes=caption_raw_boxes,
                        )
                    )
                    taken.append(bbox)
                    if caption_box:
                        captions[:] = [c for c in captions if c[0] != caption_box]
                    break
            else:
                continue
            break
    return tables


def _borderless_tables(
    page,
    page_dict: dict,
    fragments: list[tuple[Bbox, str]],
    taken: list[Bbox],
    captions: list[tuple[Bbox, str, tuple[Bbox, ...]]],
) -> list[PdfTable]:
    tables: list[PdfTable] = []
    # Only consider genuine caption candidates so ordinary prose is never scanned as a borderless table.
    caption_candidates = [
        item
        for item in captions
        if len(item[1]) <= 135
        and not _TOC_DOTS.search(item[1])
        and not _PROSE_REF_END.search(unicodedata.normalize("NFKC", item[1]).strip())
        and _CAPTION.match(unicodedata.normalize("NFKC", item[1]).strip())
    ]
    for caption_box, caption, raw_boxes in sorted(caption_candidates, key=lambda item: item[0][1]):
        page_width = float(page.rect.width)
        next_caption_y = min(
            (box[1] for box, _, _ in caption_candidates if 6 < box[1] - caption_box[3]),
            default=float(page.rect.height),
        )
        lower_bound = min(next_caption_y - 2, caption_box[3] + 320)
        bands = _row_bands(_between(fragments, 0, caption_box[3] + 2, page_width, lower_bound))
        if not bands or min(box[1] for box, _ in bands[0]) - caption_box[3] > 28:
            continue
        for depth in range(1, 4):
            body: list[list[tuple[Bbox, str]]] = []
            for band in bands[depth:]:
                if len(band) < 2 or any(
                    _FOOTNOTE.match(text) or _CAPTION.match(unicodedata.normalize("NFKC", text)) or _TOC_DOTS.search(text)
                    for _, text in band
                ):
                    break
                if body and min(box[1] for box, _ in band) - max(box[3] for box, _ in body[-1]) > 12:
                    break
                body.append(band)
            if len(body) < 3:
                continue
            bbox = _union_box(box for band in [*bands[:depth], *body] for box, _ in band)
            if any(_substantial_overlap(bbox, other) for other in taken):
                continue
            if any(_NUMERIC_DATA.match(text) for band in bands[:depth] for _, text in band):
                continue
            header = [[part for band in bands[:depth] for part in band]]
            table = _parse_text_grid(
                page.number + 1,
                bbox,
                header,
                body,
                "borderless",
                minimum_rows=3,
                page_dict=page_dict,
            )
            if table:
                normalized = _caption_for_table(bbox, [(caption_box, caption, raw_boxes)])
                if normalized[0]:
                    tables.append(
                        replace(
                            table,
                            caption=normalized[0],
                            label=normalized[1],
                            caption_bbox=caption_box,
                            caption_bboxes=raw_boxes,
                        )
                    )
                    taken.append(bbox)
                    captions[:] = [c for c in captions if c[0] != caption_box]
                    break
    return tables


def extract_pdf_tables(page, *, page_dict: dict | None = None) -> list[PdfTable]:
    """Extract ruled, three-line, and borderless tables in priority order with overlap deduplication."""
    if page_dict is None:
        page_dict = page.get_text("dict")
    captions = pdf_visual_lines(page_dict)
    extracted: list[PdfTable] = []
    taken: list[Bbox] = []

    # 1. Ruled tables via PyMuPDF border geometry
    try:
        ruled_candidates = page.find_tables().tables
    except Exception:
        logger.debug("PDF ruled table discovery failed on page %s", page.number + 1, exc_info=True)
        ruled_candidates = []

    for table in sorted(ruled_candidates, key=lambda item: (item.bbox[1], item.bbox[0])):
        try:
            cells, grid = _physical_grid(page, table, page_dict)
        except Exception:
            logger.debug("PDF cell extraction failed on page %s", page.number + 1, exc_info=True)
            continue
        depth = _header_depth(grid)
        if not depth:
            continue
        header_rows, columns, rows, notes = _flatten_grid(grid, depth)
        if not any(columns) or not rows:
            continue
        bbox = _coords(table.bbox)
        if _ruled_grid_looks_corrupted(page, bbox, columns, rows):
            logger.debug("Skipping corrupted unruled find_tables candidate on page %s", page.number + 1)
            continue
        if any(_substantial_overlap(bbox, old) for old in taken):
            continue
        issues: list[str] = []
        if any("符号待核" in cell.text or "字符待核" in cell.text for cell in cells):
            issues.append("unreadable_glyph")
        caption, label, caption_bbox, caption_raw_boxes = _caption_for_table(bbox, captions)
        if caption_bbox:
            captions[:] = [c for c in captions if c[0] != caption_bbox]
        extracted.append(
            PdfTable(
                page.number + 1,
                bbox,
                cells,
                header_rows,
                columns,
                rows,
                caption,
                label,
                caption_bbox,
                notes,
                method="ruled",
                quality_issues=tuple(issues),
                caption_bboxes=caption_raw_boxes,
            )
        )
        taken.append(bbox)

    # 2. Three-line academic tables (top, header-bottom, bottom horizontal rules without vertical grid)
    fragments = _table_fragments(page_dict)
    try:
        three_line = _three_line_tables(page, page_dict, fragments, taken, captions)
        extracted.extend(three_line)
    except Exception:
        logger.debug("PDF three-line table discovery failed on page %s", page.number + 1, exc_info=True)

    # 3. Borderless aligned tables anchored by an explicit table caption
    try:
        borderless = _borderless_tables(page, page_dict, fragments, taken, captions)
        extracted.extend(borderless)
    except Exception:
        logger.debug("PDF borderless table discovery failed on page %s", page.number + 1, exc_info=True)

    extracted.sort(key=lambda item: (item.bbox[1], item.bbox[0]))
    return extracted

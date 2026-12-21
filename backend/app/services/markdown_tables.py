"""Canonical Markdown pipe tables used by native text and Word conversion."""

from __future__ import annotations

import re
from collections.abc import Sequence

_DIVIDER_CELL = re.compile(r":?-+:?")
_INDENTED_CODE = re.compile(r"^(?: {4}| {0,3}\t)")
_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
_NON_TABLE_LINE = re.compile(r"^ {0,3}(?:#{1,6}(?:[ \t]|$)|>|<!--|(?:[-+*]|\d+[.)])[ \t])")
_SERIAL_HEADER = re.compile(r"^(?:序号|编号|序|no\.?|index|id)$", re.IGNORECASE)


def table_label_columns(headers: Sequence[str]) -> tuple[list[int], int]:
    """Return (row_label_column_indices, first_data_column_index) shared by indexing & evidence.

    Handles legacy blank/repeated leader columns AND leading serial columns (序号/No./ID)
    when at least 3 columns exist so the real entity/metric column becomes the row label.
    """
    if not headers:
        return [], 0
    if len(headers) == 1:
        return [0], 1
    first = headers[0].strip()
    if len(headers) >= 3 and _SERIAL_HEADER.fullmatch(first):
        label_start = 1
        data_start = next(
            (i for i in range(2, len(headers)) if headers[i].strip() and headers[i].strip() != headers[1].strip()),
            len(headers),
        )
        return list(range(label_start, data_start)), data_start
    data_start = next(
        (i for i in range(1, len(headers)) if headers[i].strip() and headers[i].strip() != first),
        len(headers),
    )
    return list(range(0, data_start)), data_start


def split_markdown_table_row(line: str) -> list[str] | None:
    """Split structural pipes, keeping the original Markdown escapes in each cell."""
    line = line.strip()
    boundaries: list[int] = []
    backslashes = 0
    for index, char in enumerate(line):
        if char == "|" and backslashes % 2 == 0:
            boundaries.append(index)
        backslashes = backslashes + 1 if char == "\\" else 0
    if not boundaries:
        return None

    start = 1 if boundaries[0] == 0 else 0
    end = len(line) - 1 if boundaries[-1] == len(line) - 1 else len(line)
    cells: list[str] = []
    for boundary in boundaries:
        if start <= boundary < end:
            cells.append(line[start:boundary].strip())
            start = boundary + 1
    if start <= end:
        cells.append(line[start:end].strip())
    return cells


def is_markdown_table_separator(line: str) -> bool:
    cells = split_markdown_table_row(line)
    return bool(cells and all(_DIVIDER_CELL.fullmatch(cell) for cell in cells))


def unescape_markdown_table_cell(cell: str) -> str:
    return re.sub(r"\\([\\|])", r"\1", cell)


def format_markdown_table(
    header: Sequence[str], rows: Sequence[Sequence[str]], alignment: Sequence[str] | None = None,
) -> str:
    """Format a column-aligned table whose cells already contain Markdown escapes."""
    dividers = [
        (":" if cell.startswith(":") else "") + "---" + (":" if cell.endswith(":") else "")
        for cell in alignment or [""] * len(header)
    ]
    return "\n".join("| " + " | ".join(row) + " |" for row in (header, dividers, *rows))


def _candidate_row(line: str) -> list[str] | None:
    if _INDENTED_CODE.match(line) or _FENCE.match(line) or _NON_TABLE_LINE.match(line):
        return None
    return split_markdown_table_row(line)


def normalize_markdown_tables(text: str) -> str:
    """Normalize top-level pipe tables, preserving fenced code and all other lines."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    normalized: list[str] = []
    fence = ""
    index = 0
    while index < len(lines):
        line = lines[index]
        match = _FENCE.match(line)
        if fence or match:
            if match:
                marker, suffix = match.groups()
                if fence:
                    if marker.startswith(fence) and not suffix.strip():
                        fence = ""
                elif marker[0] != "`" or "`" not in suffix:
                    fence = marker
            normalized.append(line)
            index += 1
            continue

        header = _candidate_row(line)
        divider = _candidate_row(lines[index + 1]) if header and index + 1 < len(lines) else None
        if not header or not divider or len(divider) != len(header) or not all(
            _DIVIDER_CELL.fullmatch(cell) for cell in divider
        ):
            normalized.append(line)
            index += 1
            continue

        index += 2
        rows: list[list[str]] = []
        while index < len(lines):
            row = _candidate_row(lines[index])
            if not row or len(row) > len(header):
                break
            rows.append(row + [""] * (len(header) - len(row)))
            index += 1
        if normalized and normalized[-1].strip():
            normalized.append("")
        normalized.append(format_markdown_table(header, rows, divider))
        if index < len(lines) and lines[index].strip():
            normalized.append("")

    return "\n".join(normalized).strip("\n")

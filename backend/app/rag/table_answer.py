"""Render exact source cells for direct table lookup requests without asking a model to transcribe values."""
from __future__ import annotations

import re
from collections.abc import Sequence

from ..schemas import LiteratureCitation
from .evidence import (
    EvidenceBundle,
    EvidenceItem,
    TableCell,
    _doc_ref_matches,
    has_uncertain_table_marker,
    markdown_table_cells,
)
from .query_plan import build_query_plan, wants_measurement, wants_tables

_HEADER = "| 文献 | PDF 页码 | 表号 | 原表行名 | 原表列名 | 单元格原文 | 引用 |\n| --- | --- | --- | --- | --- | --- | --- |"
TABLE_LOOKUP_NOTE = "注：各文献原表行名与单位均按原文列示，未作指标等价折算，请结合原表口径核对。"
_REASONING_RE = re.compile(
    r"解释|是否|为何|原因|分析|总结|推导|差异|区别|判断|计算|条款|说明|建议|为什么|一致|"
    r"依据是什么|如何|怎么|意义|影响|机制|评价|优缺点|可行|能否|合理性|对比分析"
)
_DIRECT_LOOKUP_RE = re.compile(
    r"表号|原文|原表|表中|附表|多少|几(?:个|项|米|处|座|架|台|套|组|人|倍|年|天|小时)|"
    r"规定|数值|参数|限值|阈值|标准值|配置|分别|各为|查询|查一下|列出"
)


def _literal(value: str) -> str:
    # Source text must not generate spurious citation links or extra Markdown cells.
    return value.replace("\n", " ").replace("|", r"\|").replace("[", "［").replace("]", "］")


def render_cell_row(item: EvidenceItem) -> str:
    page_label = f"第 {item.page} 页" if item.page is not None else "页码未标"
    fields = [
        f"《{item.document_title}》",
        page_label,
        item.table or "",
        item.row or "",
        item.column or "",
        item.quote,
    ]
    return "| " + " | ".join(map(_literal, fields)) + f" | [{item.citation_index}] |"


def source_rows(bundle: EvidenceBundle, citations: Sequence[LiteratureCitation]) -> dict[str, EvidenceItem]:
    """Independently check the complete displayed tuple, including the citation and page."""
    result: dict[str, EvidenceItem] = {}
    for item in bundle.evidence:
        if not (item.table and item.row and item.column and item.quote):
            continue
        if not (1 <= item.citation_index <= len(citations)):
            continue
        citation = citations[item.citation_index - 1]
        if has_uncertain_table_marker(citation.snippet) or "待核" in item.quote:
            continue
        if (item.document_id, item.chunk_id, item.document_title, item.page) != (
            str(citation.document_id),
            str(citation.chunk_id),
            citation.document_title,
            citation.page_number,
        ):
            continue
        cell = TableCell(item.table, item.row, item.column, item.quote)
        if cell in markdown_table_cells(citation):
            result[render_cell_row(item)] = item
    return result


def table_lookup_answer(question: str, bundle: EvidenceBundle) -> str | None:
    """Bypass free-form generation for unambiguous direct table lookups (single/multi-row, column, or doc).

    Defers to the LLM whenever reasoning/interpretation is requested, coverage is not sufficient,
    or any matched cell/table has uncertain/待核 markers.
    """
    if bundle.coverage_status != "sufficient":
        return None
    subject = re.sub(r"《[^》]+》", "", question)
    if _REASONING_RE.search(subject):
        return None

    plan = build_query_plan(question)
    has_table_ref = any(kind == "表" for kind, _ in plan.exact_refs)
    is_verbatim_req = "表号" in question and "原文" in question
    is_direct_table_lookup = is_verbatim_req or (
        (has_table_ref or wants_tables(question) or (bool(plan.target_docs) and wants_measurement(question)))
        and bool(_DIRECT_LOOKUP_RE.search(subject))
    )
    if not is_direct_table_lookup:
        return None

    rows = source_rows(bundle, bundle.citations)
    if not rows:
        return None

    targets = plan.target_docs
    ordered: list[tuple[str, EvidenceItem]] = []
    if targets:
        if is_verbatim_req and not all(doc.startswith("《") for doc in targets):
            return None
        for doc in targets:
            found = [(row, item) for row, item in rows.items() if _doc_ref_matches(doc, item.document_title)]
            if not found:
                return None
            # For strict verbatim single-slot requests keep clean deterministic ordering;
            # allow multi-row / multi-column results per document up to a reasonable display bound.
            ordered.extend(found)
    else:
        if not (has_table_ref or wants_tables(question)):
            return None
        ordered = list(rows.items())

    if not ordered or len(ordered) > 16:
        return None

    # Deduplicate rows while preserving order
    deduped: list[tuple[str, EvidenceItem]] = []
    seen_rows: set[str] = set()
    for row_text, item in ordered:
        if "待核" in item.quote or "待核" in (item.row or "") or "待核" in (item.column or ""):
            return None
        if row_text not in seen_rows:
            seen_rows.add(row_text)
            deduped.append((row_text, item))

    lines = [_HEADER, *(row_text for row_text, _ in deduped)]
    has_approx = any(item.match_mode == "approximate" for _, item in deduped)
    if has_approx and not is_verbatim_req:
        lines.append("")
        lines.append(TABLE_LOOKUP_NOTE)
    return "\n".join(lines)

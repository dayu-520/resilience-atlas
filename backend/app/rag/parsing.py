from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

from ..deps import normalize_tags
from ..services.pdf_tables import PdfTable, extract_pdf_tables, pdf_text_lines

DOCUMENT_MEDIA_TYPES: dict[str, str] = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".md": "text/markdown; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
}

SUPPORTED_DOCUMENT_EXTENSIONS = frozenset(DOCUMENT_MEDIA_TYPES.keys())

_YEAR_RE = re.compile(r"(?<!\d)(19[89]\d|20[0-2]\d|2030)(?!\d)")
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_ABSTRACT_INLINE_RE = re.compile(
    r"(?im)^(?:#{1,6}\s*)?(?:abstract|摘\s*要)\s*[：:\-—]?\s*(.*)$"
)
_KEYWORDS_INLINE_RE = re.compile(
    r"(?im)^(?:#{1,6}\s*)?(?:keywords?|key\s+words|关\s*键\s*词)\s*[：:\-—]?\s*(.*)$"
)
_AUTHORS_INLINE_RE = re.compile(
    r"(?im)^(?:authors?|作\s*者)\s*[：:]\s*(.+)$"
)
_REFERENCES_HEADING_RE = re.compile(
    r"^(?:#{1,6}\s*)?(?:(?:\d+(?:\.\d+)*|[一二三四五六七八九十]+)[\.、\s]+)?(?:references|bibliography|works\s+cited|参\s*考\s*文\s*献)\s*[：:]?$",
    re.IGNORECASE,
)
_ACADEMIC_HEADING_RE = re.compile(
    r"^(?:"
    r"第[一二三四五六七八九十\d]+[章节部分]\s*.*"
    r"|[一二三四五六七八九十]+、\s*\S.*"
    r"|(?:[1-9]\d?(?:\.\d+){0,2})[\.\s、]+\S.*"
    r"|(?:abstract|introduction|background|study\s+area|data(?:\s+and\s+methods?)?|materials?(?:\s+and\s+methods?)?|methodology|methods?|results?(?:\s+and\s+discussion)?|findings|discussion|conclusions?(?:\s+and\s+outlook)?|references|bibliography)\b.*"
    r"|(?:摘\s*要|引\s*言|绪\s*论|前\s*言|研究区(?:域|概况)?|数据(?:来源|与方法)?|研究方法|方法(?:与数据|论)?|指标体系|模型构建|结果(?:与分析)?|实证分析|讨\s*论|结\s*论(?:与展望)?|参\s*考\s*文\s*献)\b.*"
    r")$",
    re.IGNORECASE,
)
_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
_GENERIC_TITLES = frozenset(
    {"untitled", "document", "microsoft word", "slide 1", "无标题", "新建文档"}
)


class DocumentTooLargeError(ValueError):
    """Raised when an uploaded document exceeds settings.max_document_mb."""


@dataclass
class ParsedSegment:
    text: str
    page_number: int | None = None
    section_title: str | None = None
    is_table: bool = False
    pdf_table: PdfTable | None = None


@dataclass
class ParsedDocument:
    segments: list[ParsedSegment]
    title: str
    authors: str | None = None
    year: int | None = None
    abstract: str | None = None
    keywords: list[str] = field(default_factory=list)
    page_count: int = 0


def _clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    lines = [line.rstrip() for line in text.split("\n")]
    cleaned = "\n".join(lines)
    # Rejoin decimal numbers broken across newlines by PDF/OCR line wraps (e.g. '186.\n35' -> '186.35')
    cleaned = re.sub(r"(?<=\d)\.\s*\n+\s*(?=\d)", ".", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _decode_text_bytes(content: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk", "utf-16"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="replace")


def _is_references_heading(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 48:
        return False
    return bool(_REFERENCES_HEADING_RE.match(stripped))


def _detect_academic_heading(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or len(stripped) > 72:
        return None
    md_match = _MD_HEADING_RE.match(stripped)
    if md_match:
        return md_match.group(2).strip()[:240]
    # Avoid treating full prose sentences ending with punctuation as headings
    if stripped[-1] in {"。", ".", "；", ";", "，", ",", "！", "!", "？", "?"}:
        return None
    if _ACADEMIC_HEADING_RE.match(stripped):
        return stripped[:240]
    return None


def _format_markdown_table(rows: Sequence[Sequence[str]]) -> str:
    """Render rows as a clean Markdown table without splitting mid-row."""
    cleaned_rows: list[list[str]] = []
    for row in rows:
        cells = [re.sub(r"\s+", " ", str(cell or "")).strip().replace("|", r"\|") for cell in row]
        if any(cells):
            cleaned_rows.append(cells)
    if not cleaned_rows:
        return ""
    col_count = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (col_count - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    separator = "| " + " | ".join(["---"] * col_count) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, separator, *body])


def _extract_year(text: str, filename: str = "") -> int | None:
    match = _YEAR_RE.search(text[:3000])
    if match:
        return int(match.group(1))
    match = _YEAR_RE.search(filename)
    if match:
        return int(match.group(1))
    match = _YEAR_RE.search(text)
    if match:
        return int(match.group(1))
    return None


def _extract_abstract(full_text: str) -> str | None:
    lines = full_text.split("\n")
    for idx, line in enumerate(lines[:120]):
        stripped = line.strip()
        match = _ABSTRACT_INLINE_RE.match(stripped)
        if not match:
            continue
        collected: list[str] = []
        inline_rest = match.group(1).strip()
        if inline_rest:
            collected.append(inline_rest)
        for follow in lines[idx + 1 : idx + 25]:
            f_strip = follow.strip()
            if not f_strip:
                if collected:
                    break
                continue
            if (
                _MD_HEADING_RE.match(f_strip)
                or _KEYWORDS_INLINE_RE.match(f_strip)
                or _is_references_heading(f_strip)
            ):
                break
            if re.match(r"^(?:1[\.\s、]|引言|绪论|introduction)\b", f_strip, re.IGNORECASE):
                break
            collected.append(f_strip)
            if sum(len(part) for part in collected) >= 900:
                break
        if collected:
            return " ".join(collected)[:1200].strip()

    body_lines = [
        line.strip()
        for line in lines
        if line.strip()
        and not _MD_HEADING_RE.match(line.strip())
        and not line.strip().startswith("|")
    ]
    if not body_lines:
        return None
    fallback = " ".join(body_lines)
    if len(fallback) <= 400:
        return fallback
    return fallback[:400].rstrip() + "…"


def _extract_keywords(full_text: str, meta_keywords: str | None = None) -> list[str]:
    raw_items: list[str] = []
    if meta_keywords:
        raw_items.append(meta_keywords)
    lines = full_text.split("\n")
    for idx, line in enumerate(lines[:160]):
        stripped = line.strip()
        match = _KEYWORDS_INLINE_RE.match(stripped)
        if not match:
            continue
        inline_rest = match.group(1).strip()
        if inline_rest:
            raw_items.append(inline_rest)
        elif idx + 1 < len(lines) and lines[idx + 1].strip():
            raw_items.append(lines[idx + 1].strip())
        break
    if not raw_items:
        return []
    merged = "；".join(raw_items)
    parts = re.split(r"[,，;；、/|]+", merged)
    return normalize_tags(parts)


def _extract_authors(full_text: str, meta_author: str | None = None) -> str | None:
    if meta_author and meta_author.strip():
        return meta_author.strip()[:300]
    for line in full_text.split("\n")[:40]:
        match = _AUTHORS_INLINE_RE.match(line.strip())
        if match and match.group(1).strip():
            return match.group(1).strip()[:300]
    return None


def _pick_title(
    filename: str,
    meta_title: str | None,
    heading_title: str | None,
    full_text: str,
) -> str:
    for candidate in (meta_title, heading_title):
        if candidate:
            cleaned = re.sub(r"\s+", " ", candidate).strip()
            if cleaned and cleaned.casefold() not in _GENERIC_TITLES:
                return cleaned[:240]
    for line in full_text.split("\n")[:5]:
        cleaned = re.sub(r"^#+\s*", "", line).strip()
        if not cleaned:
            continue
        # Only use the first non-empty line as title if it is not a metadata or section marker
        if (
            2 <= len(cleaned) <= 160
            and not _ABSTRACT_INLINE_RE.match(cleaned)
            and not _KEYWORDS_INLINE_RE.match(cleaned)
            and not _AUTHORS_INLINE_RE.match(cleaned)
            and _detect_academic_heading(cleaned) is None
            and not cleaned.startswith("|")
        ):
            return cleaned[:240]
        break
    stem = Path(filename).stem.strip()
    return (stem or filename or "未命名文献")[:240]


def _split_lines_with_academic_structure(
    text: str,
    *,
    page_number: int | None,
    initial_section: str | None,
    allow_references_cutoff: bool,
) -> tuple[list[ParsedSegment], str | None, bool]:
    """
    Split text into structure-aware segments tracking academic section headers,
    preserving Markdown tables intact, and truncating at trailing References / 参考文献.
    Returns (segments, last_section_title, hit_references).
    """
    lines = text.split("\n")
    segments: list[ParsedSegment] = []
    current_section = initial_section
    buffer: list[str] = []
    hit_references = False

    def flush_buffer() -> None:
        if buffer:
            body = _clean_text("\n".join(buffer))
            if body:
                segments.append(
                    ParsedSegment(
                        text=body,
                        page_number=page_number,
                        section_title=current_section,
                        is_table=False,
                    )
                )
            buffer.clear()

    idx = 0
    while idx < len(lines):
        raw_line = lines[idx]
        stripped = raw_line.strip()

        # Detect Markdown table block (header row + |---| separator + body rows)
        if (
            "|" in stripped
            and idx + 1 < len(lines)
            and _MD_TABLE_SEP_RE.match(lines[idx + 1].strip())
        ):
            flush_buffer()
            table_lines = [stripped, lines[idx + 1].strip()]
            idx += 2
            while idx < len(lines) and "|" in lines[idx].strip():
                table_lines.append(lines[idx].strip())
                idx += 1
            segments.append(
                ParsedSegment(
                    text="\n".join(table_lines),
                    page_number=page_number,
                    section_title=current_section,
                    is_table=True,
                )
            )
            continue

        # Detect trailing References / 参考文献 section and stop collecting bibliography noise
        if _is_references_heading(stripped) and (allow_references_cutoff or segments or buffer):
            flush_buffer()
            hit_references = True
            break

        detected_heading = _detect_academic_heading(stripped)
        if detected_heading is not None:
            flush_buffer()
            current_section = detected_heading
            # Keep inline abstract/keywords line content if it appeared on the same line
            if _ABSTRACT_INLINE_RE.match(stripped) or _KEYWORDS_INLINE_RE.match(stripped):
                buffer.append(stripped)
            idx += 1
            continue

        buffer.append(raw_line)
        idx += 1

    flush_buffer()
    return segments, current_section, hit_references


def _parse_pdf_bytes(filename: str, content: bytes) -> ParsedDocument:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("后端未安装 PyMuPDF (fitz)，无法解析 PDF 文献") from exc

    segments: list[ParsedSegment] = []
    meta_title: str | None = None
    meta_author: str | None = None
    meta_keywords: str | None = None
    page_count = 0

    try:
        doc = fitz.open(stream=content, filetype="pdf")
    except Exception as exc:
        raise ValueError(f"PDF 文件损坏或无法打开：{exc}") from exc

    try:
        page_count = len(doc)
        metadata = doc.metadata or {}
        meta_title = (metadata.get("title") or "").strip() or None
        meta_author = (metadata.get("author") or "").strip() or None
        meta_keywords = (metadata.get("keywords") or "").strip() or None

        current_section: str | None = None
        for page_idx in range(page_count):
            page = doc[page_idx]
            page_num = page_idx + 1
            page_dict = page.get_text("dict")
            page_tables = extract_pdf_tables(page, page_dict=page_dict)
            if page_tables:
                caption_regions = [
                    fitz.Rect(box)
                    for table in page_tables
                    for box in (table.caption_bboxes or ((table.caption_bbox,) if table.caption_bbox else ()))
                ]
                table_regions = [fitz.Rect(table.bbox) for table in page_tables]
                prose = []
                for bbox, line in pdf_text_lines(page_dict):
                    region = fitz.Rect(bbox)
                    area = max(1.0, region.get_area())
                    if any((region & cap_region).get_area() >= 0.45 * area for cap_region in caption_regions):
                        continue
                    if not any((region & table_region).get_area() >= 0.5 * area for table_region in table_regions):
                        prose.append(line)
                raw_text = _clean_text("\n".join(prose))
            else:
                raw_text = _clean_text(page.get_text("text") or "")

            if not raw_text and not page_tables:
                continue

            page_segments, current_section, hit_references = _split_lines_with_academic_structure(
                raw_text,
                page_number=page_num,
                initial_section=current_section,
                allow_references_cutoff=bool(segments),
            )
            segments.extend(page_segments)

            if not hit_references:
                for table in page_tables:
                    segments.append(
                        ParsedSegment(
                            text=table.to_markdown(),
                            page_number=page_num,
                            section_title=current_section,
                            is_table=True,
                            pdf_table=table,
                        )
                    )
            else:
                # Truncate all trailing reference pages once References / 参考文献 begins
                break
    finally:
        doc.close()

    if not segments:
        raise ValueError("未能从 PDF 中提取到有效文本内容（如为扫描件请先进行 OCR）")

    full_text = "\n\n".join(seg.text for seg in segments)
    return ParsedDocument(
        segments=segments,
        title=_pick_title(filename, meta_title, None, full_text),
        authors=_extract_authors(full_text, meta_author),
        year=_extract_year(full_text, filename),
        abstract=_extract_abstract(full_text),
        keywords=_extract_keywords(full_text, meta_keywords),
        page_count=page_count,
    )


def _parse_docx_bytes(filename: str, content: bytes) -> ParsedDocument:
    try:
        import docx
        from docx.oxml.table import CT_Tbl
        from docx.oxml.text.paragraph import CT_P
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("后端未安装 python-docx，无法解析 DOCX 文献") from exc

    try:
        doc = docx.Document(BytesIO(content))
    except Exception as exc:
        raise ValueError(f"DOCX 文件损坏或无法打开：{exc}") from exc

    core = doc.core_properties
    meta_title = (core.title or "").strip() or None
    meta_author = (core.author or "").strip() or None
    meta_keywords = (core.keywords or "").strip() or None

    segments: list[ParsedSegment] = []
    heading_title: str | None = None
    current_section: str | None = None

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = _clean_text(para.text)
            if not text:
                continue
            style_name = (para.style.name if para.style is not None else "") or ""
            lower_style = style_name.casefold()
            is_heading = (
                lower_style.startswith("heading")
                or lower_style == "title"
                or "标题" in style_name
            )
            if _is_references_heading(text) and segments:
                break
            if is_heading:
                if heading_title is None:
                    heading_title = text[:240]
                current_section = text[:240]
                continue
            detected = _detect_academic_heading(text)
            if detected is not None:
                current_section = detected
                if _ABSTRACT_INLINE_RE.match(text) or _KEYWORDS_INLINE_RE.match(text):
                    segments.append(
                        ParsedSegment(text=text, page_number=None, section_title=current_section)
                    )
                continue
            segments.append(
                ParsedSegment(text=text, page_number=None, section_title=current_section)
            )
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            table_rows: list[list[str]] = []
            for row in table.rows:
                cells: list[str] = []
                prev_tc = None
                for cell in row.cells:
                    # Deduplicate horizontally merged cells by underlying XML element
                    if cell._tc is prev_tc:
                        continue
                    prev_tc = cell._tc
                    cells.append(re.sub(r"\s+", " ", cell.text).strip())
                if any(cells):
                    table_rows.append(cells)
            md_table = _format_markdown_table(table_rows)
            if md_table:
                segments.append(
                    ParsedSegment(
                        text=md_table,
                        page_number=None,
                        section_title=current_section,
                        is_table=True,
                    )
                )

    if not segments:
        raise ValueError("未能从 DOCX 文档中提取到有效文本内容")

    full_text = "\n\n".join(seg.text for seg in segments)
    estimated_pages = max(1, math.ceil(len(full_text) / 2200))
    return ParsedDocument(
        segments=segments,
        title=_pick_title(filename, meta_title, heading_title, full_text),
        authors=_extract_authors(full_text, meta_author),
        year=_extract_year(full_text, filename),
        abstract=_extract_abstract(full_text),
        keywords=_extract_keywords(full_text, meta_keywords),
        page_count=estimated_pages,
    )


def _parse_markdown_or_text_bytes(filename: str, content: bytes) -> ParsedDocument:
    decoded = _clean_text(_decode_text_bytes(content))
    if not decoded:
        raise ValueError("文档内容为空，无法解析")

    heading_title: str | None = None
    for line in decoded.split("\n")[:20]:
        md_match = _MD_HEADING_RE.match(line.strip())
        if md_match and len(md_match.group(1)) <= 2:
            heading_title = md_match.group(2).strip()[:240]
            break

    segments, _last_section, _hit_refs = _split_lines_with_academic_structure(
        decoded,
        page_number=None,
        initial_section=None,
        allow_references_cutoff=False,
    )

    if not segments:
        segments.append(ParsedSegment(text=decoded, page_number=None, section_title=heading_title))

    estimated_pages = max(1, math.ceil(len(decoded) / 2200))
    return ParsedDocument(
        segments=segments,
        title=_pick_title(filename, None, heading_title, decoded),
        authors=_extract_authors(decoded),
        year=_extract_year(decoded, filename),
        abstract=_extract_abstract(decoded),
        keywords=_extract_keywords(decoded),
        page_count=estimated_pages,
    )


def parse_document_bytes(filename: str, content: bytes) -> ParsedDocument:
    """Parse PDF, DOCX, Markdown, or plain text bytes into structured segments and metadata."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_DOCUMENT_EXTENSIONS:
        raise ValueError("不支持的文献格式，目前支持 PDF (.pdf)、Word (.docx)、Markdown (.md) 和纯文本 (.txt)")
    if not content:
        raise ValueError("上传的文献文件为空")

    if suffix == ".pdf":
        return _parse_pdf_bytes(filename, content)
    if suffix == ".docx":
        return _parse_docx_bytes(filename, content)
    return _parse_markdown_or_text_bytes(filename, content)

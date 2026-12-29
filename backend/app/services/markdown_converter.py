"""
Two-stage document normalization & hierarchy-first semantic Markdown chunking pipeline.

Stage 1: PDF / DOCX / MD / TXT -> Standardized, lossless, information-rich Markdown
  - Column-aware reading order (1-col, 2-col, 3-col with full-width horizontal band preservation)
  - Horizontal line-fragment merging & punctuation/spacing-aware paragraph reconstruction (no mid-sentence wraps)
  - Accurate heading hierarchy (# / ## / ### / ####) combining in-place PDF bookmarks + structural numbering depth + typography
  - Extracts bordered tables as intact Markdown tables (collapsing embedded cell newlines) without duplicating text
  - Repairs broken CJK line wraps, decimal spacing (`6. 6` -> `6.6`), and English span spacing & hyphenation
  - Strips repeated running headers/footers and marks Table-of-Contents pages cleanly
  - Auto-detects document type (`report` | `paper` | `general`) and NEVER truncates reports at TOC

Stage 2: Standardized Markdown -> Hierarchy-First Semantic RAG Chunks
  - Strictly respects Markdown heading boundaries (never merges across unrelated headings)
  - Preserves full heading breadcrumbs (`第一章 概述 > 1.2 政策趋势`) and embeds leaf heading context inside each chunk
  - Keeps an entire leaf section intact as ONE semantic chunk whenever it fits within `soft_max` (up to ~1.45x chunk_size)
  - Splits oversized sections strictly on semantic boundaries: legal articles (`第X条`) / paragraphs / complete sentences
  - Sentence-boundary overlap only (NEVER slices mid-word or mid-sentence!)
  - Keeps Markdown tables intact with preceding captions (`表A.1`) and trailing footnotes (`注：...` / `总分=...`) attached
"""

from __future__ import annotations

import logging
import math
import re
import statistics
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

logger = logging.getLogger(__name__)

from .external_parser import try_parse_pdf_via_external_gateway
from .figure_extractor import (
    ExtractedFigure,
    extract_figures_from_pdf_page,
    find_in_text_figure_explanations,
    find_in_text_figure_explanations_detailed,
    format_figure_chunk_markdown,
)
from .formula_parser import (
    ExtractedFormula,
    decode_symbol_pua_text,
    extract_formulas_from_pdf_page,
    find_formula_context_explanations,
    format_formula_chunk_markdown,
)
from .markdown_tables import (
    format_markdown_table, is_markdown_table_separator, normalize_markdown_tables, split_markdown_table_row,
)
from .pdf_tables import Bbox, extract_pdf_tables
from .table_schema import (
    StructuredTable,
    column_signature,
    is_continuation_caption,
    link_continuation_tables,
    normalize_table_label,
)
from .text_cleaner import (
    clean_inline_typography,
    clean_markdown_noise_and_bilingual,
    dehyphenate_and_join_lines,
    detect_document_language,
    has_exotic_script_mojibake,
    is_bold_font,
    sanitize_raw_unicode,
    semantic_unit_count,
)

if TYPE_CHECKING:
    from docx.table import Table

SUPPORTED_DOCUMENT_EXTENSIONS = {".pdf", ".docx", ".md", ".txt"}

DEFAULT_CHUNK_SIZE = 720
DEFAULT_CHUNK_OVERLAP = 120
DEFAULT_MIN_CHUNK_CHARS = 90

_CJK_CHAR = r"\u4e00-\u9fff\u3400-\u4dbf"
_CJK_BREAK_SPACE_RE = re.compile(rf"(?<=[{_CJK_CHAR}，。；：！？、（）《》「」“”])\s+(?=[{_CJK_CHAR}])")
# Collapse spaces between CJK and numbers inside prose, EXCEPT leading section numbers like `1 范围` or `6.1 分级原则`
_CJK_NUM_SPACE_INNER_RE = re.compile(rf"(?<=[{_CJK_CHAR}])\s+(?=\d)|(?<=\d)\s+(?=[{_CJK_CHAR}])")
_LEADING_SEC_NUM_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3})\s+(.+)$")
_DECIMAL_SPACE_RE = re.compile(r"(?<=\d)\.\s+(?=\d)")
_THOUSAND_SPACE_RE = re.compile(r"(?<=\d)\s+(?=\d{3}(?:[\.\s,，。%]|$))")
_PUA_RE = re.compile(r"[\uf000-\uf8ff]")
_MATH_NOISE_RE = re.compile(r"[∑∫∏√∞≈≠≤≥∈∉∀∃∂∇λθμσΩαβγδε]")
_MEANINGFUL_TEXT_RE = re.compile(rf"[{_CJK_CHAR}A-Za-z]")

_PAGE_NUM_ONLY_RE = re.compile(r"^[\-\s—–·•第页共/]*\d{1,4}[\-\s—–·•页]*$")
_TOC_DOT_LINE_RE = re.compile(r".{2,65}(?:[\.·•…_\-]{3,}|\s{2,})\s*[IⅠⅡⅢⅣⅤⅥⅦⅧⅨⅩ\d]{1,4}\s*$")
_TOC_HEADING_RE = re.compile(r"^(?:目\s*[录次]|contents|table\s+of\s+contents)$", re.IGNORECASE)
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TABLE_CAPTION_RE = re.compile(
    r"^(?:\*{1,2})?(?:续\s*)?(?:附?表|table)\s*[A-Za-z0-9.\-]+",
    re.IGNORECASE,
)
_FIG_CAPTION_RE = re.compile(
    r"^(?:图\s*[A-Za-z0-9\.\-]+|fig(?:ure)?\.?\s*[A-Za-z0-9\.\-]+|图表\s*[A-Za-z0-9\.\-]+|algorithm\s*\d+)",
    re.IGNORECASE,
)
_PAGE_MARKER_RE = re.compile(r"^<!--\s*page:\s*(\d+)\s*-->$")
_TOC_MARKER_RE = re.compile(r"^<!--\s*toc-page\s*-->$")
_REFS_MARKER_RE = re.compile(r"^<!--\s*references-start\s*-->$")

# Structured heading patterns with explicit hierarchy levels:
# Level 2 (##): chapters, appendices, top-level numbered sections (`1 范围`, `1. Introduction`, `一、...`), major standalone sections
_H2_CHAPTER_RE = re.compile(r"^第[一二三四五六七八九十百千0-9]+[章节篇部]\s*[^\n。；;]{0,36}$")
_H2_APPENDIX_RE = re.compile(r"^(?:附\s*录\s*[A-Z](?:\s+[^\n。；;]{0,32})?|appendix\s+[A-Z0-9][^\n。；;]{0,44})$", re.IGNORECASE)
_H2_CN_ENUM_RE = re.compile(r"^[一二三四五六七八九十]+[、\.．]\s*(?![二三四五六七八九十]?[级类期批次种项步等])[^\n。；;，,]{2,32}$")
# Strictly CASE-SENSITIVE on `[A-Z]` so math expressions like `0 w jk C v` NEVER match!
_UNIT_BLOCK_RE = (
    r"(?:km|cm|mm|ft|in|yd|mi|m|kg|mg|lb|oz|g|t|ms|min|hr|hrs|h|d|yr|yrs|s|"
    r"hz|khz|mhz|ghz|db|dba|kw|mw|kv|mah|ah|v|w|g-?a?)"
)
_H2_NUM_TOP_RE = re.compile(
    rf"^(?:0|[1-9]\d?)(?:\.\s+|\s+)(?![年月日天时分秒万亿元个项条种类级次倍米吨家人处座架辆台套%°℃])(?!(?i:{_UNIT_BLOCK_RE})\b)(?=[{_CJK_CHAR}A-Z“\"])[^\n。；;]{{2,44}}$"
)
_H2_STANDALONE_RE = re.compile(
    r"^(?:引\s*言|绪\s*论|前\s*言|摘\s*要|结\s*论(?:与展望)?|结\s*语|结束语|参\s*考\s*文\s*献|报告编委会[^\n]{0,16}|"
    r"abstract|introduction|related\s+works?|literature\s+review|materials?\s+and\s+methods?|methodology|"
    r"methods?(?:\s+used\s+in\s+the\s+analysis)?|modelling\s+results|experimental\s+results|"
    r"results(?:\s+and\s+discussion)?|discussion(?:[,\s]+implications\s+and\s+conclusions?)?|conclusions?|references)$",
    re.IGNORECASE,
)
# Level 3 (###): `1.1 标题` / `5.2 Performance Analysis` (case-sensitive start on CJK or uppercase `[A-Z]`)
_H3_NUM_RE = re.compile(rf"^[1-9]\d?\.\d{{1,2}}(?:\.\s+|\s+)?(?=[{_CJK_CHAR}A-Z“\"])[^\n。；;]{{2,48}}$")
# Level 4 (####): `2.2.1 标题` / `8.1.3 建设条件要求`
_H4_NUM_RE = re.compile(rf"^[1-9]\d?\.\d{{1,2}}\.\d{{1,2}}(?:\.\d{{1,2}})?(?:\.\s+|\s+)?(?=[{_CJK_CHAR}A-Z“\"])[^\n。；;]{{2,48}}$")

_GENERIC_TITLE_RE = re.compile(
    r"^(?:团体标准|国家标准|地方标准|行业标准|企业标准|标准名称|征求意见稿|草案|送审稿|报批稿|"
    r"中华人民共和[国]?[^\n]{0,16}标准|[^\n]{2,18}(?:地方标准|团体标准|行业标准|企业标准)|"
    r"[^\n]{2,24}关于提请审议[^\n]{0,40}的请示|"
    r"前\s*言|目\s*[录次]|摘\s*要|引\s*言|绪\s*论|附\s*录.*|第[一二三四五六七八九十0-9]+[章节篇部].*|"
    r"(?:ICS|CCS)\s*[:：]?\s*[A-Z0-9\.\s/]+|[A-Z]{1,6}|[A-Z]{1,4}/[A-Z0-9\s\-—–]+|"
    r"transportation\s+research\s+part\s+[a-z](?:\s*[:：].*)?|"
    r"journal\s+of\s+[a-z\s,&\-]{3,60}|"
    r"untitled|document|microsoft\s+word.*|slide\s*\d+|无标题|新建文档)$",
    re.IGNORECASE,
)
_REFERENCES_STANDALONE_RE = re.compile(
    r"^[\[\【\(（]?\s*(?:\d+[\.\s]*)?(?:参\s*考\s*文\s*献|references|bibliography|works\s+cited)(?:\s+references)?\s*[\]\】\)）]?\s*[:：]?$",
    re.IGNORECASE,
)
_REFERENCE_ENTRY_RE = re.compile(
    r"^\s*(?:\[\d+\]|\d+\.\s+[A-Z\u4e00-\u9fff])|\[(?:J|M|C|D|S|Z|R|N|P|A/OL|EB/OL|J/OL|CrossRef)\]|et\s+al\.|doi\s*[:：]",
    re.IGNORECASE,
)
_PAPER_BOILERPLATE_PREFIX_RE = re.compile(
    r"^(?:[\[\【]\s*(?:文章编号|中图分类号|文献标志码|引文格式|引用格式|收稿日期|修回日期|录用日期|基金项目|作者简介|第一作者|通信作者|通讯作者)\s*[\]\】]|"
    r"(?:网络首发时间|网络首发地址|引用格式|引文格式|文章编号|中图分类号|文献标志码|收稿日期|修回日期|录用日期|基金项目|作者简介|第一作者|通信作者|通讯作者|DOI|doi)\s*[:：]|"
    r"(?:Citation|Academic\s+Editor|Received|Revised|Accepted|Published|Copyright|Publisher['’]s\s+Note|Correspondence|"
    r"Author\s+Contributions|Funding|Institutional\s+Review\s+Board\s+Statement|Informed\s+Consent\s+Statement|"
    r"Data\s+Availability\s+Statement|Conflicts?\s+of\s+Interest|Acknowledgments?|Acknowledgements?)\s*[:：])",
    re.IGNORECASE,
)
_PAPER_TAIL_META_HEADING_RE = re.compile(
    r"^(?:致\s*谢|鸣\s*谢|利益冲突(?:声明)?|作者贡献(?:声明)?|基金资助|acknowledgments?|acknowledgements?|"
    r"conflicts?\s+of\s+interest|author\s+contributions|funding|data\s+availability(?:\s+statement)?|"
    r"institutional\s+review\s+board\s+statement|informed\s+consent\s+statement)\s*[:：]?$",
    re.IGNORECASE,
)
_JOURNAL_MASTHEAD_RE = re.compile(
    r"^(?:(?:20\d{2}\s*年\s*\d{1,2}\s*月|Vol\.?\s*\d+|No\.?\s*\d+|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[\s\.\d,，/:-]*|"
    r"Journal\s+of\s+[^\n]{0,100}|J\.\s+[A-Z][^\n]{0,80}20\d{2}[^\n]{0,20}|"
    r"(?:doi|ISSN|CN)\s*[:：]?\s*[0-9A-Za-z\.\-/ ]{6,})$|"
    r"(?:doi\s*[:：]\s*10\.\d{4}|Vol\.?\s*\d+\s*No\.?\s*\d+)",
    re.IGNORECASE,
)
_AFFILIATION_HINT_RE = re.compile(
    r"(?:大学|学院|研究院|研究所|实验室|测绘院|规划院|中心|University|Institute|Department|Faculty|College|School|Laboratory|@|\b\d{6}\b)",
    re.IGNORECASE,
)
_HEADING_AFFILIATION_BLOCK_RE = re.compile(
    r"^(?:\d{1,2}[\.\s]+)?[\u4e00-\u9fffA-Za-z\s]{0,12}(?:大学|学院|研究院|研究所|实验室|测绘院|规划院|University|Institute|School|College)\b",
    re.IGNORECASE,
)
_LEGAL_ARTICLE_RE = re.compile(r"^第[一二三四五六七八九十百千0-9]+条(?:\s|$|[\u4e00-\u9fff])")
_LIST_OR_CLAUSE_START_RE = re.compile(
    r"^(?:第[一二三四五六七八九十百千0-9]+条|\[\d+\]|[（(][一二三四五六七八九十0-9]+[）)]|\d+\)|[a-z]\)|[•●▪√]\s?)"
)
_LIST_ITEM_RE = re.compile(r"^(?:[（(][一二三四五六七八九十0-9]+[）)]|\d+[\)）]|[a-z][\)）]|[•●▪√])")
_TERMINAL_PUNCT = ("。", "！", "？", ".", "!", "?", "；", ";", "：", ":")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？!?])\s*|(?<=[a-z\)\]]\.)\s+(?=[A-Z])|\n+")
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[；;，,：:])\s*")
_YEAR_RE = re.compile(r"\b(19[89]\d|20[0-3]\d)\b")

_STRONG_REPORT_SIGNAL_RE = re.compile(
    r"白皮书|蓝皮书|研究报告|发展报告|行业报告|年度报告|调研报告|评估报告|编委会|主\s*编[:：]"
)
_POLICY_SIGNAL_RE = re.compile(
    r"管理办法|暂行办法|实施办法|暂行条例|条例|实施细则|若干措施|若干意见|指导意见|实施意见|行动方案|工作方案|"
    r"人民政府令|政府令|〔\s*20\d{2}\s*〕|\[\s*20\d{2}\s*\]\s*\d+\s*号|规划纲要|通\s*知$"
)
_STANDARD_SIGNAL_RE = re.compile(
    r"团体标准|国家标准|地方标准|行业标准|企业标准|技术导则|技术规程|设计规范|技术规范|技术标准|选址指南|布设指南|建设指南|"
    r"\bGB/?T?\s*\d|\bT/[A-Z]{2,}|\bDB\d{2}/|\bMH/T|\bCJJ|\bJGJ|\bICS\s+\d|\bCCS\s+[A-Z]"
)
_LEGAL_ARTICLE_LINE_RE = re.compile(r"(?m)^\s*第[一二三四五六七八九十百千0-9]+条")
_PAPER_SIGNAL_RE = re.compile(
    r"(?:关键词|keywords)\s*[:：]|doi\s*[:：/]|中图分类号|文献标志码|文章编号|基金项目|issn\s*\d|"
    r"journal\s+of|received:.*accepted:|citation:",
    re.IGNORECASE,
)
_TABLE_FOOTNOTE_RE = re.compile(
    r"^(?:注\s*[:：]|说明\s*[:：]|note\s*[:：]|总分\s*[=＝]|计算公式|评分说明|注\d)",
    re.IGNORECASE,
)
_CJK_RUN_RE = re.compile(rf"[{_CJK_CHAR}]+")
_LATIN_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-\.]*")


@dataclass
class ConvertedDocument:
    markdown: str
    title: str
    authors: str | None
    year: int | None
    abstract: str | None
    keywords: list[str]
    page_count: int
    detected_doc_type: str  # "paper" | "report" | "policy" | "standard" | "general"
    doc_lang: str = "zh"  # "zh" | "en"
    figures: list[ExtractedFigure] = field(default_factory=list)
    formulas: list[ExtractedFormula] = field(default_factory=list)
    tables: list[StructuredTable] = field(default_factory=list)


@dataclass
class MarkdownChunk:
    chunk_index: int
    content: str
    page_number: int | None = None
    section_title: str | None = None
    token_count: int = 0
    is_table: bool = False
    chunk_level: str = "child"  # "parent" | "child"
    parent_chunk_index: int | None = None
    chunk_kind: str = "section"  # "section" | "clause" | "table" | "figure" | "paragraph"
    heading_path: list[str] = field(default_factory=list)
    page_end: int | None = None
    figure_label: str | None = None
    image_bytes: bytes | None = None
    table_id: str | None = None
    table_row_range: tuple[int, int] | None = None


@dataclass
class _PageLine:
    bbox: tuple[float, float, float, float]
    text: str
    avg_size: float
    is_bold: bool
    kind: str = "para"  # "para" | "heading" | "table"
    heading_level: int = 0


def estimate_token_count(text: str) -> int:
    return semantic_unit_count(text)


def _normalize_whitespace(text: str) -> str:
    text = sanitize_raw_unicode(text)
    text = text.replace("\u3000", " ").replace("\u2003", " ").replace("\u2002", " ").replace("\xa0", " ")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _clean_inline_spacing(text: str) -> str:
    return clean_inline_typography(text)


def _format_heading_text(text: str) -> str:
    """Normalize a detected heading to clean readable form (`1.2飞行平台` -> `1.2 飞行平台`, `第一章概述` -> `第一章 概述`)."""
    cleaned = _clean_inline_spacing(text)
    # Insert clean space between leading section number and CJK/Latin title if missing
    cleaned = re.sub(rf"^(\d{{1,2}}(?:\.\d{{1,2}}){{0,3}})([{_CJK_CHAR}A-Za-z“\"])", r"\1 \2", cleaned)
    cleaned = re.sub(rf"^(第[一二三四五六七八九十百千0-9]+[章节篇部])([{_CJK_CHAR}A-Za-z])", r"\1 \2", cleaned)
    cleaned = re.sub(r"^附\s*录\s*([A-Z])\s*", r"附录 \1 ", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _repair_cjk_wrapping(text: str) -> str:
    """Join soft line wraps and de-hyphenate cleanly across Chinese & English prose."""
    return dehyphenate_and_join_lines(text)


def _format_markdown_table(rows: Sequence[Sequence[str | None]]) -> str:
    def literal_cell(value: str | None) -> str:
        text = re.sub(r"[\r\n\t]+", " ", sanitize_raw_unicode(value or "")).strip()
        return text.replace("\\", "\\\\").replace("|", "\\|")

    width = max(map(len, rows), default=0)
    cells = [[literal_cell(cell) for cell in row] + [""] * (width - len(row)) for row in rows]
    if not any(any(row) for row in cells):
        return ""
    return format_markdown_table(cells[0], cells[1:])


def _bbox_overlaps(a: tuple[float, float, float, float], b: tuple[float, float, float, float], pad: float = 2.0) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0 = max(ax0, bx0 - pad)
    iy0 = max(ay0, by0 - pad)
    ix1 = min(ax1, bx1 + pad)
    iy1 = min(ay1, by1 + pad)
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1.0, (ax1 - ax0) * (ay1 - ay0))
    return (inter / area_a) >= 0.45


def _is_toc_page_text(lines: list[str]) -> bool:
    if not lines:
        return False
    non_empty = [ln.strip() for ln in lines if ln.strip()]
    if not non_empty:
        return False
    has_toc_title = any(_TOC_HEADING_RE.match(ln) for ln in non_empty[:6])
    dot_hits = sum(1 for ln in non_empty if _TOC_DOT_LINE_RE.match(ln))
    short_num_hits = sum(
        1 for ln in non_empty if _PAGE_NUM_ONLY_RE.match(ln) or re.match(r"^.{2,36}\s+[IⅠⅡⅢⅣ\d]{1,3}$", ln)
    )
    if has_toc_title and (dot_hits >= 2 or short_num_hits >= 4 or len(non_empty) <= 40):
        return True
    if dot_hits >= 5 and dot_hits / max(1, len(non_empty)) >= 0.35:
        return True
    return False


DOC_TYPES = ("paper", "report", "policy", "standard", "general")


def _detect_document_type(filename: str, full_text: str, page_count: int, requested: str = "auto") -> str:
    """
    Stage 0 five-template routing (inspired by RAGFlow templates):
      policy   -> laws / regulations / government policy (atomic `第X条` articles)
      standard -> national / industry / group standards & guidelines (numbered clauses + parameter tables)
      paper    -> academic journal / conference papers (abstract, sections, references tail)
      report   -> research reports / white papers / planning reports (chapters & themes)
      general  -> everything else
    Only filename + front matter are inspected for type signals so body mentions don't mislead.
    """
    if requested in DOC_TYPES:
        return requested
    stem = Path(filename).stem
    front = full_text[:1800]
    article_lines = len(_LEGAL_ARTICLE_LINE_RE.findall(full_text))

    if _POLICY_SIGNAL_RE.search(stem) or article_lines >= 8 or (
        _POLICY_SIGNAL_RE.search(front[:600]) and article_lines >= 3
    ):
        return "policy"
    if _STANDARD_SIGNAL_RE.search(stem) or len(_STANDARD_SIGNAL_RE.findall(front)) >= 2:
        return "standard"

    paper_sample = full_text[:6000]
    strong_paper = bool(
        re.search(r"中图分类号|文献标志码|文章编号|\bdoi\s*[:：/]|\bissn\b|journal\s+of", paper_sample, re.IGNORECASE)
    )
    has_kw_abs = bool(re.search(r"(?:关键词|keywords)\s*[:：]?", paper_sample, re.IGNORECASE)) and bool(
        re.search(r"摘\s*要|abstract", paper_sample, re.IGNORECASE)
    )
    if (strong_paper or has_kw_abs) and page_count <= 60:
        return "paper"
    if _STRONG_REPORT_SIGNAL_RE.search(f"{stem}\n{front}"):
        return "report"

    tail_sample = full_text[-8000:] if len(full_text) > 8000 else full_text
    has_refs_tail = bool(
        re.search(
            r"(?:^|\n)\s*(?:#{1,4}\s*)?(?:\d+[\.\s]*)?(?:参\s*考\s*文\s*献|references)\b",
            tail_sample,
            re.IGNORECASE,
        )
    )
    if has_refs_tail and page_count <= 40 and _PAPER_SIGNAL_RE.search(paper_sample):
        return "paper"
    if page_count >= 25:
        return "report"
    return "general"


def _extract_year(text: str, filename: str = "") -> int | None:
    for source in (filename, text[:3000]):
        m = _YEAR_RE.search(source)
        if m:
            y = int(m.group(1))
            if 1980 <= y <= 2035:
                return y
    return None


def _extract_abstract(markdown: str) -> str | None:
    m = re.search(
        r"(?:^|\n)(?:#{1,3}\s*)?(?:摘\s*要|abstract)\s*[:：]?\s*(?:\n+|\s+)(.+?)(?=\n#{1,3}\s|\n<!--|\n\s*(?:关键词|keywords)\s*[:：]|\Z)",
        markdown,
        re.IGNORECASE | re.DOTALL,
    )
    if m:
        cleaned = re.sub(r"\s+", " ", m.group(1)).strip()
        if len(cleaned) >= 30:
            return cleaned[:1000]
    for para in markdown.split("\n\n"):
        p = para.strip()
        if not p or p.startswith("#") or p.startswith("<!--") or p.startswith("|"):
            continue
        plain = re.sub(r"\s+", " ", p)
        if len(plain) >= 60:
            return plain[:600]
    return None


def _extract_keywords(text: str, meta_keywords: str | None = None) -> list[str]:
    found: list[str] = []
    if meta_keywords:
        found.extend(re.split(r"[,，;；、\n]+", meta_keywords))
    m = re.search(r"(?:^|\n)\s*(?:关键词|keywords)\s*[:：]\s*([^\n]{2,240})", text[:6000], re.IGNORECASE)
    if m:
        found.extend(re.split(r"[,，;；、]+", m.group(1)))
    result: list[str] = []
    seen: set[str] = set()
    for item in found:
        cleaned = item.strip().strip("。.；;，,")
        if 1 < len(cleaned) <= 40 and cleaned.casefold() not in seen:
            seen.add(cleaned.casefold())
            result.append(cleaned)
    return result[:12]


_MOJIBAKE_CHAR_RE = re.compile(
    r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f"
    r"\u00a1-\u00ff\u0152\u0153\u0160\u0161\u0178\u017d\u017e\u0192\u2020\u2021\u2030\u2039\u203a\u2122]"
)
_MOJIBAKE_HARD_SYMBOL_RE = re.compile(r"[ÞßÐð¡¢£¤¥¦§¨ª¬®¯±²³µ¶¹º»¼½¾¿†‡‰‹›œŒ]")
_WEIRD_ASCII_NOISE_RE = re.compile(r"[*~^`$|\\<>?@#]")


def _looks_like_mojibake(text: str) -> bool:
    """Detect garbled PDF metadata strings (e.g. GBK/UTF-16 bytes decoded as Latin-1/PDFDocEncoding)."""
    if not text:
        return True
    if "\ufffd" in text or re.search(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]", text):
        return True
    cjk_count = len(_CJK_RUN_RE.findall(text))
    moji_hits = len(_MOJIBAKE_CHAR_RE.findall(text))
    hard_hits = len(_MOJIBAKE_HARD_SYMBOL_RE.findall(text))
    if hard_hits >= 2:
        return True
    if cjk_count == 0:
        if moji_hits >= 2 and (moji_hits / max(1, len(text))) >= 0.08:
            return True
        noise_hits = len(_WEIRD_ASCII_NOISE_RE.findall(text))
        real_words = re.findall(r"\b[A-Za-z]{4,}\b", text)
        if noise_hits >= 3 and len(real_words) < 2:
            return True
        if moji_hits >= 1 and noise_hits >= 2 and len(real_words) < 2:
            return True
    return False


def _is_valid_title_candidate(text: str | None) -> bool:
    if not text:
        return False
    cleaned = _clean_inline_spacing(text)
    if not (4 <= len(cleaned) <= 240):
        return False
    if _looks_like_mojibake(cleaned) or has_exotic_script_mojibake(cleaned, min_exotic=3, min_ratio=0.08):
        return False
    if _PAGE_NUM_ONLY_RE.match(cleaned):
        return False
    if _GENERIC_TITLE_RE.match(cleaned):
        return False
    if _PUA_RE.search(cleaned) or _MATH_NOISE_RE.search(cleaned):
        return False
    if re.match(r"^\d+(?:\.\d+)*\s+", cleaned):
        return False
    if len(_MEANINGFUL_TEXT_RE.findall(cleaned)) < 4:
        return False
    return True


def _pick_title(filename: str, meta_title: str | None, first_heading: str | None) -> str:
    stem = Path(filename).stem.strip() or filename
    stem_cjk_len = len(_CJK_RUN_RE.findall(stem))
    for cand in (meta_title, first_heading):
        if _is_valid_title_candidate(cand):
            cleaned = _clean_inline_spacing(cand or "")[:200]
            # If the extracted cover heading is merely a truncated prefix of a richer Chinese filename, keep filename
            if stem_cjk_len > 0 and len(cleaned) < len(stem) - 2 and stem.startswith(cleaned):
                return stem[:200]
            return cleaned
    return stem[:200]


def _is_valid_heading_text(text: str) -> bool:
    cleaned = _clean_inline_spacing(text)
    if not (2 <= len(cleaned) <= 72):
        return False
    if _PUA_RE.search(cleaned) or _MATH_NOISE_RE.search(cleaned):
        return False
    if _TABLE_CAPTION_RE.match(cleaned) or _FIG_CAPTION_RE.match(cleaned):
        return False
    if _LEGAL_ARTICLE_RE.match(cleaned):
        return False
    # Never allow sentence-ending punctuation, math operators, or lowercase ASCII start in a heading
    if any(ch in cleaned for ch in ("。", "；", ";", "=", "》", "《", "≤", "≥", "≠", "≈", "±")):
        return False
    if cleaned.endswith((".", "，", ",", "、", "：", ":", "?", "？", "!", "！")):
        return False
    if cleaned[0].isascii() and cleaned[0].islower():
        return False
    if len(_MEANINGFUL_TEXT_RE.findall(cleaned)) < 2:
        return False
    # Reject math variable sequences like `0 w jk C v` (>= 2 isolated lowercase tokens)
    low_tokens = [tok for tok in cleaned.split() if len(tok) <= 2 and tok.isascii() and tok.isalpha() and tok.islower()]
    if len(low_tokens) >= 2 and not re.search(r"\b(?:in|of|to|on|by|or|vs|at|as|an)\b", " ".join(low_tokens)):
        return False
    # Reject English prose sentences exceeding 15 words
    if len(cleaned.split()) > 15:
        return False
    if re.match(r"^(?:sample\s+from|where\s+|note:|source:|gb/t|mh/t|t/|ics\s|ccs\s)", cleaned, re.IGNORECASE):
        return False
    if _HEADING_AFFILIATION_BLOCK_RE.search(cleaned) and not re.match(r"^(?:第[一二三四五六七八九十0-9]+[章节]|0|[1-9]\d?\s+(?:引言|概述|结论|背景))", cleaned):
        return False
    if re.match(rf"^\d+(?:\.\d+)?\s*(?:{_UNIT_BLOCK_RE}|年|月|日|%|or\s+more)\b", cleaned, re.IGNORECASE):
        return False
    # Reject software version phrases (`4.3.0 软件...`)
    if re.match(r"^\d+\.\d+\.\d+\s*(?:软件|版本|版|系统)", cleaned):
        return False
    if cleaned.count("，") + cleaned.count(",") > 1:
        return False
    return True


def _classify_heading_level(text: str, avg_size: float, body_font: float, is_bold: bool, page_num: int) -> int | None:
    """
    Determine Markdown heading level (2, 3, or 4) from explicit hierarchical numbering first,
    then typography for genuine short titles. Returns None if not a heading.
    """
    cleaned = _clean_inline_spacing(text)
    if not _is_valid_heading_text(cleaned):
        return None
    if _TOC_HEADING_RE.match(cleaned):
        return None

    # 1. Explicit 3-level numbering (`2.2.1 匹配场景...`, `8.1.3 建设条件要求`) -> H4
    #    Guard against full regulatory prose clauses (`1.0.1 为深入贯彻...`, `5.1.1 民用建筑新型基础设施应...`)
    if _H4_NUM_RE.match(cleaned):
        body_after_num = re.sub(r"^\d+(?:\.\d+){2}\s*", "", cleaned).strip()
        if not is_bold and (
            len(body_after_num) > 22
            or re.search(r"^(?:为|本|当|若|除)|(?:应当|应|宜|不得|不应|不宜|严禁|必须|符合下列|下列规定)", body_after_num)
        ):
            return None
        return 4

    # 2. Explicit 2-level numbering (`1.1 概念界定`, `6.2 分级要求`, `5.2 Performance Analysis`) -> H3
    if _H3_NUM_RE.match(cleaned):
        if re.match(r"^\d+\.\d+\s*$", cleaned):
            return None
        return 3

    # 3. Explicit chapter / appendix / Chinese enum / top-level numbered section -> H2
    if _H2_CHAPTER_RE.match(cleaned) or _H2_APPENDIX_RE.match(cleaned) or _H2_STANDALONE_RE.match(cleaned):
        return 2
    if _H2_CN_ENUM_RE.match(cleaned):
        return 2
    if _H2_NUM_TOP_RE.match(cleaned):
        if re.match(r"^(?:19|20)\d{2}", cleaned):
            return None
        if re.match(rf"^\d{{1,4}}\s*(?:人|个|家|项|条|万元|亿元|{_UNIT_BLOCK_RE})\b", cleaned, re.IGNORECASE):
            return None
        if is_bold or avg_size >= body_font * 1.04 or (len(cleaned) <= 28 and "，" not in cleaned and "," not in cleaned):
            return 2

    # 4. Typography-driven heading (strictly guarded against diagram OCR noise & cover-page logos!)
    if page_num > 1 and len(cleaned) <= 36 and "，" not in cleaned and "," not in cleaned:
        if re.match(r"^[A-Z0-9\s\-/]+$", cleaned) and len(cleaned) <= 10:
            return None
        if re.match(r"^[A-Z]类$", cleaned):
            return None
        if avg_size >= body_font * 1.38 and len(_MEANINGFUL_TEXT_RE.findall(cleaned)) >= 3:
            return 2
        if avg_size >= body_font * 1.20 and is_bold and len(_MEANINGFUL_TEXT_RE.findall(cleaned)) >= 4:
            return 3

    return None


def _norm_for_bm_match(text: str) -> str:
    return re.sub(r"[\s\u3000\xa0\u2003\.\-—–:：、，,]+", "", text).casefold()


def _norm_heading_stem(text: str) -> str:
    """Normalize a heading after stripping leading section/chapter numbers so PDF bookmarks deduplicate cleanly."""
    stripped_num = re.sub(
        r"^(?:第[一二三四五六七八九十百千0-9]+[章节篇部]|(?:0|[1-9]\d?)(?:\.\d{1,2}){0,3}\.?|[一二三四五六七八九十]+[、\.．])\s*",
        "",
        text.strip(),
    )
    return _norm_for_bm_match(stripped_num)


def _detect_column_mode(lines: list[_PageLine], page_w: float) -> int:
    """Detect whether a page band is 3-column, 2-column, or 1-column."""
    narrow_lines = [ln for ln in lines if ln.kind != "table" and (ln.bbox[2] - ln.bbox[0]) < page_w * 0.48]
    if len(narrow_lines) < 6 or page_w <= 0:
        return 1

    # Check 3-column layout (e.g. 规划师): require substantive lines in all 3 columns AND few lines crossing t1/t2
    t1, t2 = page_w / 3.0, page_w * 2.0 / 3.0
    substantive = [ln for ln in narrow_lines if (ln.bbox[2] - ln.bbox[0]) >= page_w * 0.12]
    cross_t1_t2 = sum(
        1
        for ln in substantive
        if (ln.bbox[0] < t1 - 8 and ln.bbox[2] > t1 + 8) or (ln.bbox[0] < t2 - 8 and ln.bbox[2] > t2 + 8)
    )
    c3_a = [ln for ln in substantive if (ln.bbox[2] - ln.bbox[0]) < page_w * 0.35 and ln.bbox[2] <= t1 + page_w * 0.04]
    c3_b = [ln for ln in substantive if (ln.bbox[2] - ln.bbox[0]) < page_w * 0.35 and ln.bbox[0] >= t1 - page_w * 0.04 and ln.bbox[2] <= t2 + page_w * 0.04]
    c3_c = [ln for ln in substantive if (ln.bbox[2] - ln.bbox[0]) < page_w * 0.35 and ln.bbox[0] >= t2 - page_w * 0.04]
    if (
        len(c3_a) >= 4
        and len(c3_b) >= 4
        and len(c3_c) >= 4
        and cross_t1_t2 <= max(2, int(len(substantive) * 0.12))
    ):
        return 3

    # Check 2-column layout (e.g. CNKI / 前瞻科技 / 中国安全生产科学技术)
    mid = page_w * 0.5
    c2_l = [ln for ln in narrow_lines if ln.bbox[2] <= mid + page_w * 0.03]
    c2_r = [ln for ln in narrow_lines if ln.bbox[0] >= mid - page_w * 0.03]
    if len(c2_l) >= 4 and len(c2_r) >= 4:
        l_ys = [ln.bbox[1] for ln in c2_l]
        r_ys = [ln.bbox[1] for ln in c2_r]
        overlap_top = max(min(l_ys), min(r_ys))
        overlap_bot = min(max(l_ys), max(r_ys))
        if overlap_bot - overlap_top >= 80.0:
            return 2

    return 1


def _merge_horizontal_line_fragments(lines: list[_PageLine], body_font: float) -> list[_PageLine]:
    """
    Merge horizontally adjacent fragments sitting on the same visual baseline within a single column.
    Uses vertical-center clustering (with superscript tolerance) before sorting left-to-right by x0,
    so inline superscripts like `[1]` never split above the line they belong to.
    """
    if len(lines) <= 1:
        return lines

    non_tables = [ln for ln in lines if ln.kind != "table"]
    if len(non_tables) <= 1:
        return lines

    y_tol = max(4.5, body_font * 0.55)
    sup_y_tol = max(7.0, body_font * 0.85)
    x_gap_max = max(36.0, body_font * 3.8)

    # Sort all items by vertical center first, then group into visual rows
    by_yc = sorted(lines, key=lambda ln: ((ln.bbox[1] + ln.bbox[3]) * 0.5, ln.bbox[0]))
    rows: list[list[_PageLine]] = []
    row_anchors: list[tuple[float, float, float]] = []  # (yc, y0, y1)

    for ln in by_yc:
        yc = (ln.bbox[1] + ln.bbox[3]) * 0.5
        if ln.kind == "table" or not rows or rows[-1][0].kind == "table":
            rows.append([ln])
            row_anchors.append((yc, ln.bbox[1], ln.bbox[3]))
            continue
        anc_yc, anc_y0, anc_y1 = row_anchors[-1]
        is_superscript = ln.avg_size <= body_font * 0.80 and len(ln.text) <= 12
        tol = sup_y_tol if is_superscript else y_tol
        vert_overlap = min(ln.bbox[3], anc_y1) - max(ln.bbox[1], anc_y0)
        min_h = max(1.0, min(ln.bbox[3] - ln.bbox[1], anc_y1 - anc_y0))
        same_row = abs(yc - anc_yc) <= tol or (is_superscript and vert_overlap / min_h >= 0.35)
        if same_row:
            rows[-1].append(ln)
            # Keep anchor anchored to body-sized lines so superscripts don't drift the row center
            if not is_superscript:
                new_yc = (anc_yc + yc) * 0.5
                row_anchors[-1] = (new_yc, min(anc_y0, ln.bbox[1]), max(anc_y1, ln.bbox[3]))
        else:
            rows.append([ln])
            row_anchors.append((yc, ln.bbox[1], ln.bbox[3]))

    merged: list[_PageLine] = []
    for row in rows:
        if len(row) == 1 or row[0].kind == "table":
            merged.extend(row)
            continue
        row.sort(key=lambda it: it.bbox[0])
        row_out: list[_PageLine] = [row[0]]
        for ln in row[1:]:
            prev = row_out[-1]
            x_gap = ln.bbox[0] - prev.bbox[2]
            if -8.0 <= x_gap <= x_gap_max:
                no_space_join = (
                    (_CJK_RUN_RE.search(prev.text[-1:]) and _CJK_RUN_RE.search(ln.text[:1]))
                    or ln.text.startswith(("[", "（", "(", "。", "，", "；", "：", "、", "!", "?", "！", "？"))
                    or prev.text.endswith(("(", "（", "《", "“"))
                )
                joiner = "" if no_space_join else " "
                combined_text = _clean_inline_spacing(f"{prev.text}{joiner}{ln.text}")
                # Preserve bold if main title text is bold even when leading section number used a plain number font
                merged_bold = (
                    (prev.is_bold and ln.is_bold)
                    or (ln.is_bold and bool(re.match(r"^\d{1,2}(?:\.\d{1,2}){0,3}\.?$", prev.text.strip())))
                    or (prev.is_bold and len(ln.text.strip()) <= 4)
                )
                row_out[-1] = _PageLine(
                    bbox=(
                        min(prev.bbox[0], ln.bbox[0]),
                        min(prev.bbox[1], ln.bbox[1]),
                        max(prev.bbox[2], ln.bbox[2]),
                        max(prev.bbox[3], ln.bbox[3]),
                    ),
                    text=combined_text,
                    avg_size=max(prev.avg_size, ln.avg_size),
                    is_bold=merged_bold,
                    kind="para",
                    heading_level=0,
                )
            else:
                row_out.append(ln)
        merged.extend(row_out)
    return merged


def _merge_wrapped_heading_lines(lines: list[_PageLine], body_font: float) -> list[_PageLine]:
    """
    Merge 2-line wrapped section headings in narrow multi-column layouts
    (e.g. `1 洪涝灾害“空地一体化”应急救援流程` + `设计` -> `1 洪涝灾害“空地一体化”应急救援流程设计`).
    """
    if len(lines) <= 1:
        return lines
    out: list[_PageLine] = []
    idx = 0
    sec_start_re = re.compile(
        rf"^(?:第[一二三四五六七八九十0-9]+[章节篇部]|(?:0|[1-9]\d?)(?:\.\d{{1,2}}){{0,2}})\s+[{_CJK_CHAR}A-Z“\"]"
    )
    while idx < len(lines):
        cur = lines[idx]
        is_heading_lead = (
            cur.kind == "para"
            and idx + 1 < len(lines)
            and lines[idx + 1].kind == "para"
            and (cur.is_bold or cur.avg_size >= body_font * 1.12)
            and (sec_start_re.match(cur.text) or (cur.is_bold and cur.avg_size >= body_font * 1.12 and len(cur.text) <= 28))
            and not cur.text.endswith(_TERMINAL_PUNCT)
            and not _FIG_CAPTION_RE.match(cur.text)
            and not _TABLE_CAPTION_RE.match(cur.text)
        )
        if is_heading_lead:
            nxt = lines[idx + 1]
            dy = nxt.bbox[1] - cur.bbox[1]
            same_style = (nxt.is_bold == cur.is_bold or nxt.is_bold) and abs(nxt.avg_size - cur.avg_size) <= 0.7
            if (
                0 < dy <= max(body_font * 2.5, 26.0)
                and same_style
                and len(nxt.text) <= 28
                and not nxt.text.endswith(("。", ".", "；", ";"))
                and not sec_start_re.match(nxt.text)
                and not _FIG_CAPTION_RE.match(nxt.text)
                and not _TABLE_CAPTION_RE.match(nxt.text)
            ):
                joined = _repair_cjk_wrapping(f"{cur.text}\n{nxt.text}")
                out.append(
                    _PageLine(
                        bbox=(
                            min(cur.bbox[0], nxt.bbox[0]),
                            min(cur.bbox[1], nxt.bbox[1]),
                            max(cur.bbox[2], nxt.bbox[2]),
                            max(cur.bbox[3], nxt.bbox[3]),
                        ),
                        text=joined,
                        avg_size=cur.avg_size,
                        is_bold=True,
                        kind="para",
                    )
                )
                idx += 2
                continue
        out.append(cur)
        idx += 1
    return out


def _classify_column_headings(
    lines: list[_PageLine],
    *,
    body_font: float,
    page_num: int,
    is_toc_page: bool,
    bm_norm_map: dict[str, tuple[int, str]],
    matched_bms: set[str],
) -> list[_PageLine]:
    """Classify headings AFTER horizontal & 2-line wrapped heading merging, deduplicating PDF bookmarks by stem."""
    if is_toc_page:
        return lines

    lines = _merge_wrapped_heading_lines(lines, body_font)

    stem_to_bm_key: dict[str, str] = {}
    for bm_k, (_b_lvl, b_ttl) in bm_norm_map.items():
        stem = _norm_heading_stem(b_ttl)
        if stem:
            stem_to_bm_key[stem] = bm_k

    for ln in lines:
        if ln.kind == "table":
            continue
        norm_ln = _norm_for_bm_match(ln.text)
        stem_ln = _norm_heading_stem(ln.text)
        matched_key = norm_ln if norm_ln in bm_norm_map else stem_to_bm_key.get(stem_ln)
        if matched_key and matched_key in bm_norm_map:
            lvl, ttl = bm_norm_map[matched_key]
            matched_bms.add(matched_key)
            if not (page_num == 1 and ln.avg_size >= body_font * 1.4):
                # Prefer the text version if it carries explicit section numbering (`3. Methods...`) over unnumbered bookmark
                chosen_txt = ln.text if re.match(r"^\d", ln.text) and not re.match(r"^\d", ttl) else ttl
                num_lvl = _classify_heading_level(chosen_txt, max(ln.avg_size, body_font * 1.15), body_font, True, page_num)
                if num_lvl is not None or _is_valid_heading_text(chosen_txt):
                    ln.kind = "heading"
                    ln.heading_level = num_lvl or min(4, lvl + 1)
                    ln.text = _format_heading_text(chosen_txt)
            continue

        lvl = _classify_heading_level(ln.text, ln.avg_size, body_font, ln.is_bold, page_num)
        if lvl is not None:
            if page_num == 1 and ln.avg_size >= body_font * 1.38 and not _H2_CHAPTER_RE.match(ln.text):
                continue
            ln.kind = "heading"
            ln.heading_level = lvl
            ln.text = _format_heading_text(ln.text)
            if stem_ln in stem_to_bm_key:
                matched_bms.add(stem_to_bm_key[stem_ln])

    return lines


def _merge_column_lines_into_paragraphs(lines: list[_PageLine], body_font: float) -> list[_PageLine]:
    """
    Combine consecutive body lines within the same column into continuous Markdown paragraphs.
    Strong rule: if previous line did NOT end with terminal punctuation (`。！？.!?;:`) and next line is
    not a heading/caption/clause/article, ALWAYS merge within normal line spacing so sentences never shatter mid-word!
    """
    if len(lines) <= 1:
        return lines

    para_lines = [ln for ln in lines if ln.kind == "para"]
    para_x0s = [ln.bbox[0] for ln in para_lines if len(ln.text) >= 10]
    para_widths = [ln.bbox[2] - ln.bbox[0] for ln in para_lines if len(ln.text) >= 10]
    col_left = min(para_x0s) if para_x0s else 0.0
    col_width = (
        statistics.quantiles(para_widths, n=4)[2]
        if len(para_widths) >= 4
        else (max(para_widths) if para_widths else 200.0)
    )

    # Estimate typical intra-paragraph vertical line pitch (top-to-top dy) dynamically for this column.
    # Using y0-to-y0 pitch instead of (y0_curr - y1_prev) avoids false breaks when Chinese PDF fonts have
    # oversized glyph bounding boxes whose y1 overlaps the next line's y0 (e.g. 28.5pt box on 17pt pitch).
    pos_dys = [
        lines[i].bbox[1] - lines[i - 1].bbox[1]
        for i in range(1, len(lines))
        if lines[i].kind == "para"
        and lines[i - 1].kind == "para"
        and body_font * 0.5 <= (lines[i].bbox[1] - lines[i - 1].bbox[1]) <= body_font * 3.0
    ]
    typical_dy = statistics.median(pos_dys) if pos_dys else max(body_font * 1.45, 13.0)
    soft_wrap_dy = max(typical_dy * 1.75, body_font * 2.8, 26.0)
    para_break_dy = max(typical_dy * 1.28, body_font * 1.9, 18.0)

    out: list[_PageLine] = []
    prev_line_y0: float | None = None

    for ln in lines:
        if ln.kind != "para" or not out or out[-1].kind != "para":
            out.append(ln)
            prev_line_y0 = ln.bbox[1]
            continue

        prev = out[-1]
        dy = ln.bbox[1] - (prev_line_y0 if prev_line_y0 is not None else prev.bbox[1])
        prev_width = prev.bbox[2] - prev.bbox[0]
        is_indented_start = (ln.bbox[0] - col_left) >= max(body_font * 1.25, 12.0)
        prev_ended_terminal = prev.text.endswith(_TERMINAL_PUNCT)
        prev_was_short = col_width > 60 and prev_width < col_width * 0.78

        # Hard paragraph boundaries regardless of punctuation
        hard_break = (
            dy < -body_font * 0.5
            or dy > soft_wrap_dy
            or bool(_TABLE_CAPTION_RE.match(ln.text))
            or bool(_FIG_CAPTION_RE.match(ln.text))
            or bool(_TABLE_CAPTION_RE.match(prev.text))
            or bool(_FIG_CAPTION_RE.match(prev.text))
            or bool(_LIST_OR_CLAUSE_START_RE.match(ln.text))
        )

        # Soft paragraph boundary ONLY when previous line ended a complete sentence/clause
        soft_break = prev_ended_terminal and (
            is_indented_start or prev_was_short or dy > para_break_dy
        )

        if hard_break or soft_break:
            out.append(ln)
        else:
            joined = _repair_cjk_wrapping(f"{prev.text}\n{ln.text}")
            out[-1] = _PageLine(
                bbox=(
                    min(prev.bbox[0], ln.bbox[0]),
                    min(prev.bbox[1], ln.bbox[1]),
                    max(prev.bbox[2], ln.bbox[2]),
                    max(prev.bbox[3], ln.bbox[3]),
                ),
                text=joined,
                avg_size=prev.avg_size,
                is_bold=False,
                kind="para",
            )
        prev_line_y0 = ln.bbox[1]
    return out


def _order_and_reconstruct_page(
    lines: list[_PageLine],
    tables: list[_PageLine],
    page_w: float,
    body_font: float,
    *,
    page_num: int,
    is_toc_page: bool,
    bm_norm_map: dict[str, tuple[int, str]],
    matched_bms: set[str],
) -> list[_PageLine]:
    """
    Reconstruct clean reading order for a page:
      1. Detect 1-col / 2-col / 3-col layout
      2. Split into horizontal bands around full-width items (wide headers, abstracts, wide tables)
      3. Within each column: merge horizontal line fragments -> classify headings -> merge body lines into paragraphs
    """
    all_items = lines + tables
    if not all_items:
        return []

    def finalize_stream(stream_items: list[_PageLine]) -> list[_PageLine]:
        prose = [it for it in stream_items if it.kind not in ("table", "formula")]
        atomics = [it for it in stream_items if it.kind in ("table", "formula")]
        hmerged = _merge_horizontal_line_fragments(prose, body_font)
        hmerged = _classify_column_headings(
            hmerged,
            body_font=body_font,
            page_num=page_num,
            is_toc_page=is_toc_page,
            bm_norm_map=bm_norm_map,
            matched_bms=matched_bms,
        )
        ordered = sorted(hmerged + atomics, key=lambda it: (it.bbox[1], it.bbox[0]))
        out: list[_PageLine] = []
        run: list[_PageLine] = []
        for it in ordered:
            if it.kind in ("table", "formula"):
                if run:
                    out.extend(_merge_column_lines_into_paragraphs(run, body_font))
                    run = []
                out.append(it)
            else:
                run.append(it)
        if run:
            out.extend(_merge_column_lines_into_paragraphs(run, body_font))
        return out

    num_cols = _detect_column_mode(lines, page_w)
    if num_cols == 1:
        return finalize_stream(all_items)

    def assign_col(it: _PageLine) -> int | None:
        x0, _y0, x1, _y1 = it.bbox
        w = x1 - x0
        if it.kind in ("table", "formula") and w >= page_w * (0.55 if num_cols == 2 else 0.40):
            return None
        if num_cols == 2:
            mid = page_w * 0.5
            if x1 <= mid + page_w * 0.035 and w < page_w * 0.52:
                return 0
            if x0 >= mid - page_w * 0.035 and w < page_w * 0.52:
                return 1
            if w < page_w * 0.42 and it.kind not in ("table", "formula"):
                return 0 if (x0 + x1) * 0.5 < mid else 1
            return None
        else:
            t1, t2 = page_w / 3.0, page_w * 2.0 / 3.0
            if w >= page_w * 0.38:
                return None
            xc = (x0 + x1) * 0.5
            if xc < t1:
                return 0
            if xc < t2:
                return 1
            return 2

    wide_items: list[_PageLine] = []
    col_items: list[tuple[int, _PageLine]] = []
    for it in all_items:
        c = assign_col(it)
        if c is None:
            wide_items.append(it)
        else:
            col_items.append((c, it))

    wide_final = finalize_stream(wide_items)

    def process_col_slice(slice_items: list[tuple[int, _PageLine]]) -> list[_PageLine]:
        out_band: list[_PageLine] = []
        for col_idx in range(num_cols):
            c_raw = [it for c, it in slice_items if c == col_idx]
            if c_raw:
                out_band.extend(finalize_stream(c_raw))
        return out_band

    result: list[_PageLine] = []
    used_ids: set[int] = set()

    for w_item in wide_final:
        wy0 = w_item.bbox[1]
        wx0, wx1 = w_item.bbox[0], w_item.bbox[2]
        is_full_width = (wx1 - wx0) >= page_w * 0.72
        above = [
            (c, it)
            for c, it in col_items
            if id(it) not in used_ids
            and (it.bbox[1] + it.bbox[3]) * 0.5 < wy0
            and (is_full_width or (it.bbox[0] < wx1 + 12.0 and it.bbox[2] > wx0 - 12.0))
        ]
        for _, it in above:
            used_ids.add(id(it))
        if above:
            result.extend(process_col_slice(above))
        result.append(w_item)

    remaining = [(c, it) for c, it in col_items if id(it) not in used_ids]
    if remaining:
        result.extend(process_col_slice(remaining))

    return result


def _extract_page_tables(
    page, page_dict: dict, is_toc_hint: bool,
) -> tuple[list[_PageLine], list[Bbox], list[Bbox], list[StructuredTable]]:
    """Keep ruled, three-line, and borderless tables and their captions in reading order."""
    table_items: list[_PageLine] = []
    table_bboxes: list[Bbox] = []
    caption_bboxes: list[Bbox] = []
    structured_tables: list[StructuredTable] = []
    if is_toc_hint:
        return table_items, table_bboxes, caption_bboxes, structured_tables

    for ordinal, table in enumerate(extract_pdf_tables(page, page_dict=page_dict)):
        table_bboxes.append(table.bbox)
        if table.caption_bboxes:
            caption_bboxes.extend(table.caption_bboxes)
        elif table.caption_bbox:
            caption_bboxes.append(table.caption_bbox)
        table_items.append(_PageLine(bbox=table.bbox, text=table.to_markdown(), avg_size=10.0, is_bold=False, kind="table"))
        structured_tables.append(table.to_structured_table(ordinal=ordinal))

    return table_items, table_bboxes, caption_bboxes, structured_tables


def _join_line_spans(spans: Sequence[dict]) -> str:
    """Join PyMuPDF spans within a line, inserting spaces when horizontal gap indicates word separation."""
    out: list[str] = []
    prev_x1: float | None = None
    prev_text = ""
    for sp in spans:
        raw_t = decode_symbol_pua_text(str(sp.get("text") or ""))
        if not raw_t:
            continue
        bbox = sp.get("bbox")
        sz = float(sp.get("size") or 10.0)
        if prev_x1 is not None and bbox is not None:
            gap = float(bbox[0]) - prev_x1
            needs_space = (
                gap > max(1.4, sz * 0.14)
                and prev_text
                and not prev_text[-1].isspace()
                and not raw_t[0].isspace()
            )
            if needs_space:
                out.append(" ")
        out.append(raw_t)
        if bbox is not None:
            prev_x1 = float(bbox[2])
        prev_text = raw_t
    return "".join(out)


def _pdf_to_standard_markdown(
    filename: str,
    content: bytes,
    doc_type: str = "auto",
    ocr_progress_callback: Callable[[int, int, str], None] | None = None,
) -> ConvertedDocument:
    try:
        import pymupdf as fitz
    except ImportError:  # pragma: no cover
        try:
            import fitz  # type: ignore[no-redef]
        except ImportError as exc:
            raise RuntimeError("后端未安装 PyMuPDF，无法解析 PDF") from exc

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

        # 1. Read native PDF TOC bookmarks: page_num -> [(level, title), ...]
        toc_by_page: dict[int, list[tuple[int, str]]] = {}
        try:
            for entry in doc.get_toc() or []:
                if len(entry) >= 3:
                    lvl, ttl, pg = int(entry[0]), _format_heading_text(str(entry[1])), int(entry[2])
                    if ttl and 1 <= pg <= page_count and _is_valid_heading_text(ttl):
                        toc_by_page.setdefault(pg, []).append((max(1, min(lvl, 4)), ttl[:100]))
        except Exception:
            toc_by_page = {}

        # 2. First pass: compute median body font size & repeated header/footer signatures
        font_sizes: list[float] = []
        edge_line_counter: Counter[str] = Counter()
        page_dicts: list[dict] = []

        for page_idx in range(page_count):
            page = doc[page_idx]
            pdict = page.get_text("dict")
            page_dicts.append(pdict)
            page_h = float(page.rect.height or 842.0)
            seen_edges: set[str] = set()
            for block in pdict.get("blocks") or []:
                if block.get("type") != 0:
                    continue
                for line in block.get("lines") or []:
                    lbbox = line.get("bbox") or block["bbox"]
                    ly0, ly1 = float(lbbox[1]), float(lbbox[3])
                    parts: list[str] = []
                    for span in line.get("spans") or []:
                        st = str(span.get("text") or "").strip()
                        if not st:
                            continue
                        parts.append(st)
                        sz = float(span.get("size") or 0)
                        if 6.0 <= sz <= 36.0 and len(st) >= 4:
                            font_sizes.append(round(sz, 1))
                    joined_edge = _clean_inline_spacing(" ".join(parts))
                    edge_sig = re.sub(r"\d+", "#", joined_edge)
                    if joined_edge and len(joined_edge) <= 70 and (ly0 < page_h * 0.10 or ly1 > page_h * 0.90):
                        seen_edges.add(edge_sig)
            for edge in seen_edges:
                edge_line_counter[edge] += 1

        body_font = statistics.median(font_sizes) if font_sizes else 10.5
        repeated_headers = {
            text
            for text, cnt in edge_line_counter.items()
            if page_count >= 4 and cnt >= max(3, int(page_count * 0.25))
        }

        # 3. Second pass: build clean, hierarchy-structured Markdown & extract figures per page
        page_md_by_num: dict[int, str] = {}
        scanned_page_nums: list[int] = []
        first_heading: str | None = None
        raw_text_for_detect: list[str] = []
        raw_figures_per_page: list[tuple[int, dict, list[tuple[float, float, float, float]], bool]] = []
        extracted_tables: list[StructuredTable] = []
        extracted_formulas: list[ExtractedFormula] = []
        page_headings_by_num: dict[int, list[tuple[float, str]]] = {}
        pages_with_native_tables: set[int] = set()

        # Quick document language probe across first few pages for clean figure/formula labeling
        probe_text = "\n".join(
            str(sp.get("text") or "")
            for pd in page_dicts[: min(5, page_count)]
            for blk in (pd.get("blocks") or [])
            if blk.get("type") == 0
            for ln in (blk.get("lines") or [])
            for sp in (ln.get("spans") or [])
        )
        prelim_lang = detect_document_language(probe_text)

        for page_idx in range(page_count):
            page = doc[page_idx]
            page_num = page_idx + 1
            page_w = float(page.rect.width or 595.0)
            page_h = float(page.rect.height or 842.0)
            pdict = page_dicts[page_idx]

            quick_lines: list[str] = []
            for block in pdict.get("blocks") or []:
                if block.get("type") != 0:
                    continue
                for line in block.get("lines") or []:
                    txt = _clean_inline_spacing(_join_line_spans(line.get("spans") or []))
                    if txt:
                        quick_lines.append(txt)
            is_toc_page = _is_toc_page_text(quick_lines)
            table_items, table_bboxes, caption_bboxes, page_tables = _extract_page_tables(page, pdict, is_toc_page)
            if page_tables:
                pages_with_native_tables.add(page_num)
                extracted_tables.extend(page_tables)
            raw_figures_per_page.append((page_idx, pdict, table_bboxes, is_toc_page))

            # Extract numbered display formulas (2.2x PNG + optional VLM LaTeX) BEFORE prose reconstruction
            # so garbled MathType/LaTeX display equation fragments never pollute body paragraphs!
            page_formulas: list[ExtractedFormula] = []
            formula_items: list[_PageLine] = []
            formula_bboxes: list[tuple[float, float, float, float]] = []
            if not is_toc_page:
                try:
                    page_formulas = extract_formulas_from_pdf_page(
                        page,
                        pdict,
                        page_num,
                        table_bboxes,
                        [],
                        doc_lang=prelim_lang,
                        transcribe_vlm=True,
                    )
                except Exception as eq_exc:
                    logger.debug("公式区域检测跳过 (p.%s): %s", page_num, eq_exc)
                    page_formulas = []
                for eq in page_formulas:
                    formula_bboxes.append(eq.bbox)
                    if eq.latex:
                        eq_md = f"<!-- formula: {eq.formula_id} -->\n$$\n{eq.latex.strip()}\n$$"
                    else:
                        eq_md = f"<!-- formula: {eq.formula_id} -->\n**[数学公式 {eq.formula_label}]**（详见公式原图）"
                    formula_items.append(
                        _PageLine(
                            bbox=eq.bbox,
                            text=eq_md,
                            avg_size=body_font,
                            is_bold=False,
                            kind="formula",
                        )
                    )
                extracted_formulas.extend(page_formulas)

            page_lines_objs: list[_PageLine] = []
            for block in pdict.get("blocks") or []:
                if block.get("type") != 0:
                    continue
                for line in block.get("lines") or []:
                    lbbox = tuple(float(v) for v in line["bbox"])
                    if (
                        lbbox in caption_bboxes
                        or any(_bbox_overlaps(lbbox, cb, pad=1.0) for cb in caption_bboxes)  # type: ignore[arg-type]
                        or any(_bbox_overlaps(lbbox, tb) for tb in table_bboxes)  # type: ignore[arg-type]
                        or any(_bbox_overlaps(lbbox, fb, pad=1.0) for fb in formula_bboxes)  # type: ignore[arg-type]
                    ):
                        continue
                    spans = line.get("spans") or []
                    span_sizes: list[float] = []
                    bold_chars = 0
                    total_chars = 0
                    for sp in spans:
                        t = str(sp.get("text") or "").strip()
                        if not t:
                            continue
                        sz = float(sp.get("size") or body_font)
                        span_sizes.append(sz)
                        total_chars += len(t)
                        flags = int(sp.get("flags") or 0)
                        font_name = str(sp.get("font") or "")
                        if is_bold_font(font_name, flags):
                            bold_chars += len(t)
                    if total_chars == 0:
                        continue
                    cleaned = _clean_inline_spacing(_join_line_spans(spans))
                    if not cleaned:
                        continue
                    if _PUA_RE.search(cleaned) and len(_MEANINGFUL_TEXT_RE.findall(cleaned)) < 2:
                        continue
                    compact_sig = re.sub(r"\d+", "#", cleaned)
                    if compact_sig in repeated_headers and (lbbox[1] < page_h * 0.08 or lbbox[3] > page_h * 0.92):
                        continue
                    if re.search(r"\|\s*page\s*\d+\s*$", cleaned, re.IGNORECASE) and len(cleaned) <= 65:
                        continue
                    if _PAGE_NUM_ONLY_RE.match(cleaned) and (lbbox[1] < page_h * 0.065 or lbbox[3] > page_h * 0.935):
                        continue
                    if (lbbox[1] < page_h * 0.09 or lbbox[3] > page_h * 0.91) and re.search(
                        r"第\s*\d+\s*[期卷]|·\s*\d+\s*·|中国安全生产科学技术|规划师|交通运输系统工程", cleaned
                    ) and len(cleaned) <= 45:
                        continue

                    avg_size = statistics.median(span_sizes) if span_sizes else body_font
                    is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.60
                    if page_num == 1 and first_heading is None and avg_size >= body_font * 1.35 and _is_valid_title_candidate(cleaned):
                        first_heading = cleaned

                    page_lines_objs.append(
                        _PageLine(
                            bbox=lbbox,  # type: ignore[arg-type]
                            text=cleaned,
                            avg_size=avg_size,
                            is_bold=is_bold,
                            kind="para",
                        )
                    )

            page_bookmarks = toc_by_page.get(page_num, [])
            bm_norm_map = {
                _norm_for_bm_match(ttl): (lvl, ttl)
                for lvl, ttl in page_bookmarks
                if _norm_for_bm_match(ttl)
            }
            matched_bms: set[str] = set()

            reconstructed = _order_and_reconstruct_page(
                page_lines_objs,
                table_items + formula_items,
                page_w,
                body_font,
                page_num=page_num,
                is_toc_page=is_toc_page,
                bm_norm_map=bm_norm_map,
                matched_bms=matched_bms,
            )
            page_headings = [(it.bbox[1], it.text) for it in reconstructed if it.kind == "heading"]
            if page_headings:
                page_headings_by_num[page_num] = page_headings
                for eq in page_formulas:
                    preceding = [ttl for hy, ttl in page_headings if hy <= eq.y_pos + 6.0]
                    if preceding:
                        eq.section_heading_hint = preceding[-1]

            page_has_images = bool(page.get_images(full=False))
            reconstructed_text = "".join(it.text for it in reconstructed)
            page_meaningful_chars = len(_MEANINGFUL_TEXT_RE.findall(reconstructed_text)) + len(
                re.findall(r"\d", reconstructed_text)
            )
            if not is_toc_page and (
                (page_meaningful_chars < 25 and (page_has_images or page_meaningful_chars < 8))
                or has_exotic_script_mojibake(reconstructed_text, min_exotic=12, min_ratio=0.05)
            ):
                scanned_page_nums.append(page_num)

            if not reconstructed and not page_bookmarks:
                continue

            page_md_lines: list[str] = [f"<!-- page: {page_num} -->"]
            if is_toc_page:
                page_md_lines.append("<!-- toc-page -->")

            unmatched_bms = [
                (lvl, ttl)
                for lvl, ttl in page_bookmarks
                if _norm_for_bm_match(ttl) not in matched_bms and not _TOC_HEADING_RE.match(ttl)
            ]
            if page_num > 1 and len(unmatched_bms) == 1 and not is_toc_page:
                lvl, ttl = unmatched_bms[0]
                num_lvl = _classify_heading_level(ttl, body_font * 1.2, body_font, True, page_num)
                page_md_lines.append(f"{'#' * (num_lvl or min(4, lvl + 1))} {_format_heading_text(ttl)}")

            for it in reconstructed:
                if it.kind == "heading":
                    rendered = f"{'#' * max(2, min(4, it.heading_level or 2))} {it.text}"
                    if first_heading is None and _is_valid_title_candidate(it.text):
                        first_heading = it.text
                else:
                    rendered = it.text
                page_md_lines.append(rendered)
                raw_text_for_detect.append(rendered)

            page_body_md = "\n\n".join(page_md_lines)
            if not is_toc_page and not table_items and not page_formulas:
                try:
                    from .formula_parser import enhance_pdf_page_formulas

                    vlm_md = enhance_pdf_page_formulas(page, pdict, page_body_md)
                    if vlm_md:
                        page_body_md = f"<!-- page: {page_num} -->\n\n{vlm_md}"
                except Exception:
                    pass
            page_md_by_num[page_num] = page_body_md

        joined_raw = "\n".join(raw_text_for_detect)
        doc_lang = detect_document_language(joined_raw)
        resolved_type = _detect_document_type(filename, joined_raw, page_count, requested=doc_type)

        # Extract cropped figures (raster + vector) from non-TOC pages when document is paper/report/standard
        extracted_figures: list[ExtractedFigure] = []
        if resolved_type in {"paper", "report", "standard", "general"}:
            for p_idx, pdict, tbl_bbs, is_toc in raw_figures_per_page:
                if is_toc:
                    continue
                p_figs = extract_figures_from_pdf_page(doc[p_idx], pdict, p_idx + 1, tbl_bbs, doc_lang=doc_lang)
                p_heads = page_headings_by_num.get(p_idx + 1, [])
                if p_heads:
                    for fg in p_figs:
                        preceding = [ttl for hy, ttl in p_heads if hy <= fg.y_pos + 6.0]
                        if preceding:
                            fg.section_heading_hint = preceding[-1]
                extracted_figures.extend(p_figs)
    finally:
        doc.close()

    # Optional External High-Precision Gateway override (MinerU 2.5 / IBM Docling-Serve) when configured.
    # Merge per page so one native table on page P never forces abandoning high-quality external results on other pages.
    ext_md = try_parse_pdf_via_external_gateway(filename, content)
    ext_used_whole = False
    if ext_md and len(ext_md.strip()) >= 100:
        ext_norm = normalize_markdown_tables(_normalize_whitespace(ext_md))
        ext_page_markers = list(re.finditer(r"(?m)^<!--\s*page:\s*(\d+)\s*-->[ \t]*$", ext_norm))
        if not pages_with_native_tables:
            full_md = ext_norm
            ext_used_whole = True
        elif ext_page_markers:
            for idx_m, m in enumerate(ext_page_markers):
                pnum = int(m.group(1))
                if pnum in pages_with_native_tables:
                    continue
                end_pos = ext_page_markers[idx_m + 1].start() if idx_m + 1 < len(ext_page_markers) else len(ext_norm)
                ext_page_block = ext_norm[m.start() : end_pos].strip()
                if ext_page_block:
                    page_md_by_num[pnum] = ext_page_block

    if not ext_used_whole:
        # Automatic per-page dual-engine OCR fallback (cloud VLM + local RapidOCR) for scanned or hybrid PDFs
        plain_extracted_chars = len(re.sub(r"\s+", "", joined_raw))
        # Detect watermark-only scanned PDFs (e.g. "住房城乡建设部信息公开 浏览专用" repeated on every page)
        from collections import Counter as _LineCounter

        _norm_lines = [
            re.sub(r"^#+\s*", "", ln).strip()
            for ln in raw_text_for_detect
            if re.sub(r"^#+\s*", "", ln).strip()
        ]
        _line_freq = _LineCounter(_norm_lines)
        _wm_threshold = max(3, page_count // 3)
        _non_wm_chars = sum(
            len(re.sub(r"\s+", "", ln))
            for ln in _norm_lines
            if _line_freq[ln] < _wm_threshold
        )
        is_whole_scanned = (
            (not page_md_by_num)
            or (page_count >= 1 and plain_extracted_chars < max(40, page_count * 15))
            or (page_count >= 3 and _non_wm_chars < max(60, page_count * 20))
        )
        pages_for_ocr: list[int] = list(range(1, page_count + 1)) if is_whole_scanned else scanned_page_nums
        ocr_diag_summary = ""
        if pages_for_ocr:
            try:
                from .ocr_engine import ocr_pdf_pages

                ocr_res = ocr_pdf_pages(
                    content,
                    page_numbers=pages_for_ocr,
                    progress_callback=ocr_progress_callback,
                )
                if ocr_res.pages:
                    for pnum, ocr_text in ocr_res.pages.items():
                        existing_page_md = page_md_by_num.get(pnum, "")
                        existing_is_garbled = has_exotic_script_mojibake(existing_page_md, min_exotic=12, min_ratio=0.05)
                        if ocr_text.strip() and (
                            existing_is_garbled
                            or not any(is_markdown_table_separator(line) for line in existing_page_md.splitlines())
                        ):
                            page_md_by_num[pnum] = f"<!-- page: {pnum} -->\n\n{normalize_markdown_tables(ocr_text.strip())}"
                    page_count = ocr_res.total_pages or page_count
                    joined_raw = "\n\n".join(page_md_by_num[p] for p in sorted(page_md_by_num.keys()))
                    doc_lang = detect_document_language(joined_raw)
                    resolved_type = _detect_document_type(filename, joined_raw, page_count, requested=doc_type)
                elif ocr_res.diagnostics:
                    ocr_diag_summary = "；".join(ocr_res.diagnostics[:2])
            except Exception as ocr_exc:
                logger.warning("扫描 PDF 自动 OCR 失败: %s", ocr_exc)
                ocr_diag_summary = str(ocr_exc)

        page_md_blocks = [page_md_by_num[p] for p in sorted(page_md_by_num.keys())]
        if not page_md_blocks:
            detail = f"（诊断：{ocr_diag_summary}）" if ocr_diag_summary else "（云端视觉模型与本地 RapidOCR 均未识别到文本）"
            raise ValueError(f"未能从 PDF 中提取到有效文本内容{detail}")
        full_md = _normalize_whitespace("\n\n".join(page_md_blocks))

    full_md = clean_markdown_noise_and_bilingual(
        full_md,
        doc_type=resolved_type,
        doc_lang=doc_lang,
        page_count=page_count,
        references_re=_REFERENCES_STANDALONE_RE,
    )
    full_md = _sanitize_document_headings_globally(full_md, doc_type=resolved_type, page_count=page_count)
    if resolved_type in {"paper", "standard"}:
        full_md = _annotate_trailing_paper_references(full_md, page_count)

    # Filter out any figures located on or after `<!-- references-start -->`
    ref_cut_page: int | None = None
    cur_p = 1
    for ln in full_md.split("\n"):
        st_ln = ln.strip()
        pm = _PAGE_MARKER_RE.match(st_ln)
        if pm:
            cur_p = int(pm.group(1))
        elif _REFS_MARKER_RE.match(st_ln):
            ref_cut_page = cur_p
            break
    if ref_cut_page is not None:
        extracted_figures = [f for f in extracted_figures if f.page_number <= ref_cut_page]
        extracted_formulas = [eq for eq in extracted_formulas if eq.page_number <= ref_cut_page]

    linked_tables = link_continuation_tables(extracted_tables)
    return ConvertedDocument(
        markdown=full_md,
        title=_pick_title(filename, meta_title, first_heading),
        authors=meta_author,
        year=_extract_year(full_md, filename),
        abstract=_extract_abstract(full_md),
        keywords=_extract_keywords(full_md, meta_keywords),
        page_count=page_count,
        detected_doc_type=resolved_type,
        doc_lang=doc_lang,
        figures=extracted_figures,
        formulas=extracted_formulas,
        tables=linked_tables,
    )


def _sanitize_document_headings_globally(markdown: str, *, doc_type: str, page_count: int) -> str:
    """
    Document-level Monotonic Heading State Machine:
      1. Pre-Abstract Lock (`paper`): demotes any heading before Abstract/Introduction on pages 1-2
      2. Primary Chapter Style Lock:
         - `cn_chapter` (`第X章` documents like whitepapers/laws): demotes unnumbered decorative H2s
           (`国家空域基础分类示意图`, `多场景一站式·服务枢纽`) to H3 under the active chapter (or prose before Ch.1)
         - `arabic_num` (`0/1/2/3...` papers & standards): enforces strictly monotonic top-level chapter numbers
           (`0 -> 1 -> 2 -> 3...`), verifies `A.B` matches current chapter `A`, and locks standalone sections
           (`Introduction`, `Conclusions`, `Appendix A`) to top-level `##`!
    """
    lines = markdown.split("\n")
    h2_cn_chap_hits = 0
    h2_arabic_hits = 0
    for ln in lines:
        hm = _MD_HEADING_RE.match(ln.strip())
        if not hm or len(hm.group(1)) != 2:
            continue
        ttl = hm.group(2).strip()
        if _H2_CHAPTER_RE.match(ttl):
            h2_cn_chap_hits += 1
        elif re.match(r"^(?:0|[1-9]\d?)\.?\s+\S", ttl):
            h2_arabic_hits += 1

    primary_style = (
        "cn_chapter"
        if h2_cn_chap_hits >= 2
        else ("arabic_num" if h2_arabic_hits >= 2 else "free")
    )

    out_lines: list[str] = []
    cur_page = 1
    in_toc = False
    seen_body_start = doc_type != "paper"
    seen_first_cn_chap = False
    seen_appendix = False
    last_h2_num: int | None = None
    prev_h2_stem = ""

    for raw in lines:
        st = raw.strip()
        pm = _PAGE_MARKER_RE.match(st)
        if pm:
            cur_page = int(pm.group(1))
            in_toc = False
            out_lines.append(raw)
            continue
        if _TOC_MARKER_RE.match(st):
            in_toc = True
            out_lines.append(raw)
            continue
        if in_toc or not st:
            out_lines.append(raw)
            continue

        if not seen_body_start and re.search(
            r"(?:^|[\[\【\s])(?:摘\s*要|关键词|abstract|keywords)\s*[\]\】]?\s*[:：]?", st, re.IGNORECASE
        ):
            seen_body_start = True

        hm = _MD_HEADING_RE.match(st)
        if not hm:
            out_lines.append(raw)
            continue

        lvl = len(hm.group(1))
        ttl = _format_heading_text(hm.group(2))

        if not _is_valid_heading_text(ttl) and not _REFERENCES_STANDALONE_RE.match(ttl):
            out_lines.append(ttl)
            continue

        is_structural_h2 = bool(
            _H2_STANDALONE_RE.match(ttl)
            or _H2_APPENDIX_RE.match(ttl)
            or _REFERENCES_STANDALONE_RE.match(ttl)
        )
        m_top_num = re.match(r"^(0|[1-9]\d?)\.?\s+(.+)$", ttl)
        m_sub_num = re.match(r"^([1-9]\d?)\.(\d{1,2})(?:\.(\d{1,2}))?\.?\s+(.+)$", ttl)

        # 1. Pre-Abstract Lock for academic papers on pages 1-2
        if doc_type == "paper" and cur_page <= 2 and not seen_body_start:
            if is_structural_h2 or (m_top_num and int(m_top_num.group(1)) in {0, 1}):
                seen_body_start = True
            else:
                # Demote title/affiliation/subtitle false headings to plain text
                out_lines.append(ttl)
                continue

        # 2. Deduplicate adjacent identical/stem-identical headings (e.g. bookmark + body heading)
        cur_stem = _norm_heading_stem(ttl)
        if lvl == 2 and cur_stem and cur_stem == prev_h2_stem:
            continue

        # 3. Primary Style Enforcement
        if primary_style == "cn_chapter":
            if _H2_CHAPTER_RE.match(ttl):
                seen_first_cn_chap = True
                prev_h2_stem = cur_stem
                out_lines.append(f"## {ttl}")
                continue
            if is_structural_h2:
                prev_h2_stem = cur_stem
                out_lines.append(f"## {ttl}")
                continue
            # Decorative / sub-section headings inside a `第X章` report/law must NOT hijack H2!
            if lvl <= 2:
                if seen_first_cn_chap:
                    out_lines.append(f"### {ttl}")
                else:
                    out_lines.append(ttl)
                continue
            out_lines.append(f"{'#' * min(4, lvl)} {ttl}")
            continue

        if primary_style == "arabic_num":
            if is_structural_h2:
                prev_h2_stem = cur_stem
                if _H2_APPENDIX_RE.match(ttl):
                    seen_appendix = True
                if re.match(r"^(?:引\s*言|绪\s*论|introduction)$", ttl, re.IGNORECASE) and last_h2_num is None:
                    last_h2_num = 0
                out_lines.append(f"## {ttl}")
                continue

            if m_top_num:
                n = int(m_top_num.group(1))
                valid_seq = (
                    not seen_appendix
                    and (
                        (last_h2_num is None and n in {0, 1, 2})
                        or (last_h2_num is not None and last_h2_num < n <= last_h2_num + 3)
                    )
                )
                if valid_seq:
                    last_h2_num = n
                    prev_h2_stem = cur_stem
                    out_lines.append(f"## {ttl}")
                else:
                    # Out-of-sequence number (e.g. `0` inside chapter 1, or `95` inside chapter 3) -> plain prose!
                    out_lines.append(ttl)
                continue

            if m_sub_num:
                maj = int(m_sub_num.group(1))
                is_h4 = m_sub_num.group(3) is not None
                if last_h2_num is None and maj in {1, 2}:
                    # Chapter heading was missed or implicit; synthesize clean parent chapter number tracking
                    last_h2_num = maj
                if last_h2_num is not None and (maj == last_h2_num or maj == last_h2_num + 1):
                    if maj == last_h2_num + 1:
                        last_h2_num = maj
                    out_lines.append(f"{'####' if is_h4 else '###'} {ttl}")
                else:
                    out_lines.append(ttl)
                continue

            # Unnumbered typography heading inside an Arabic-numbered paper/standard:
            # Keep as H3 sub-heading if already inside a chapter, never H2!
            if last_h2_num is not None:
                out_lines.append(f"### {ttl}")
            else:
                out_lines.append(ttl)
            continue

        # Free-form documents
        if lvl == 2:
            prev_h2_stem = cur_stem
        out_lines.append(f"{'#' * max(2, min(4, lvl))} {ttl}")

    return "\n".join(out_lines)


def _clean_paper_boilerplate(markdown: str, page_count: int) -> str:
    """
    Strip non-content academic publishing boilerplate from paper Markdown:
      - CNKI Network-First declaration cover pages (`网络首发论文` + `网络首发声明`)
      - Journal mastheads, DOI/citation/classification/funding/author-bio metadata blocks
      - Pure author/affiliation/correspondence blocks on pages 1-2 BEFORE Abstract/摘要
      - Publisher/author-contribution/conflict-of-interest/acknowledgment tail sections
    Always preserves Title, Abstract/摘要, Keywords/关键词, and all body sections/tables/conclusions.
    """
    pages = re.split(r"(?=^<!--\s*page:\s*\d+\s*-->$)", markdown, flags=re.MULTILINE)
    cleaned_pages: list[str] = []
    seen_abstract_or_body = False
    tail_meta_cut_page = max(3, int(page_count * 0.72))

    for page_block in pages:
        if not page_block.strip():
            continue
        pm = re.match(r"^<!--\s*page:\s*(\d+)\s*-->", page_block.strip())
        cur_page = int(pm.group(1)) if pm else 1

        # 1. Drop entire CNKI Network-First declaration cover page
        if cur_page <= 2 and "网络首发" in page_block and ("录用定稿网络首发声明" in page_block or "学术不端" in page_block or "知网" in page_block):
            continue

        paras = page_block.split("\n\n")
        kept: list[str] = []
        skip_tail_meta = False

        for para in paras:
            st = para.strip()
            if not st:
                continue
            if st.startswith("<!--"):
                kept.append(st)
                continue

            # Keep Markdown tables untouched
            if st.startswith("|"):
                skip_tail_meta = False
                kept.append(st)
                continue

            heading_match = _MD_HEADING_RE.match(st)
            heading_plain = heading_match.group(2).strip() if heading_match else st

            # Never drop References heading itself (handled by _annotate_trailing_paper_references)
            if _REFERENCES_STANDALONE_RE.match(heading_plain):
                skip_tail_meta = False
                kept.append(st)
                continue

            # Detect start of Abstract / Keywords / Body
            if re.search(r"(?:^|[\[\【\s）\)])(?:摘\s*要|关键词|abstract|keywords)\s*[\]\】]?\s*[:：]?", st, re.IGNORECASE):
                seen_abstract_or_body = True
                # Strip inline author/affiliation prefix glued before `摘要：` on pages 1-2
                if cur_page <= 2:
                    m_lead_abs = re.search(r"((?:[\[\【]?\s*摘\s*要\s*[\]\】]?|Abstract)\s*[:：]?.*)", st, re.IGNORECASE | re.DOTALL)
                    if m_lead_abs and m_lead_abs.start() > 0:
                        prefix = st[: m_lead_abs.start()]
                        if _AFFILIATION_HINT_RE.search(prefix) or len(prefix) <= 80:
                            st = m_lead_abs.group(1).strip()
                # Strip inline publisher metadata appended after `[ 关键词] ...`
                st = re.sub(
                    r"\s*[\[\【]\s*(?:文章编号|中图分类号|文献标志码|引文格式|引用格式)\s*[\]\】].*$",
                    "",
                    st,
                    flags=re.DOTALL,
                ).strip()
                if not st:
                    continue
            elif heading_match and not _PAPER_TAIL_META_HEADING_RE.match(heading_plain):
                if cur_page >= 2 or re.match(r"^(?:1[\.\s]|引\s*言|绪\s*论|introduction)", heading_plain, re.IGNORECASE):
                    seen_abstract_or_body = True

            # Tail metadata headings (Author Contributions, Funding, Conflicts of Interest, Acknowledgments, 致谢)
            if cur_page >= tail_meta_cut_page and _PAPER_TAIL_META_HEADING_RE.match(heading_plain):
                skip_tail_meta = True
                continue
            if skip_tail_meta:
                if heading_match:
                    skip_tail_meta = False
                else:
                    continue

            # Drop explicit metadata / publisher / citation / funding / author-bio paragraphs
            if _PAPER_BOILERPLATE_PREFIX_RE.match(st):
                # If a citation/author-bio line was merged with Abstract, keep from Abstract onward
                m_abs = re.search(r"((?:[\[\【]?\s*摘\s*要\s*[\]\】]?|Abstract)\s*[:：]?.+)", st, re.IGNORECASE | re.DOTALL)
                if m_abs:
                    seen_abstract_or_body = True
                    kept.append(m_abs.group(1).strip())
                continue

            # Drop journal masthead / running header fragments (e.g. `J. Theor. Appl. ... 2022, 17`, `2025年1月`, `Vol. 21 No. 1`)
            if len(st) <= 120 and _JOURNAL_MASTHEAD_RE.match(st):
                continue

            # Drop English citation duplicate lines on page 1 (e.g., `ZENG Xuefu, ...[J]. Science and Technology Foresight...`)
            if cur_page <= 2 and "[J]." in st and ("doi:" in st.lower() or "10." in st):
                continue

            # Drop pure author/affiliation/email paragraphs on page 1-2 BEFORE Abstract/Body
            if cur_page <= 2 and not seen_abstract_or_body and not heading_match and len(st) <= 260:
                if _AFFILIATION_HINT_RE.search(st) and not re.search(r"(?:本文|研究|提出|构建|分析|基于|针对|this\s+study|we\s+propose)", st, re.IGNORECASE):
                    # If affiliation was glued to Abstract/摘要, salvage the Abstract!
                    m_abs = re.search(r"((?:[\[\【]?\s*摘\s*要\s*[\]\】]?|Abstract|要[:：])\s*[:：]?.+)", st, re.IGNORECASE | re.DOTALL)
                    if m_abs:
                        seen_abstract_or_body = True
                        salvaged = m_abs.group(1).strip()
                        if salvaged.startswith("要:") or salvaged.startswith("要："):
                            salvaged = "摘" + salvaged
                        kept.append(salvaged)
                    continue
                # Short author-list line like `谢冬晴，刘洋，李星，羊钊` or `1,孙延杰`
                if len(st) <= 60 and (
                    re.match(r"^(?:[\u4e00-\u9fff]{2,4}[¹²³⁴⁵⁶⁷⁸⁹\*∗\d]*\s*[,，、]\s*){1,8}[\u4e00-\u9fff]{2,4}[¹²³⁴⁵⁶⁷⁸⁹\*∗\d]*$", st)
                    or re.match(r"^[\d\*∗,\s]+[\u4e00-\u9fff]{1,4}[\d\*∗,\s]*$", st)
                ):
                    continue

            kept.append(st)

        if len(kept) > 1 or (len(kept) == 1 and not kept[0].startswith("<!--")):
            cleaned_pages.append("\n\n".join(kept))

    return _normalize_whitespace("\n\n".join(cleaned_pages))


def _annotate_trailing_paper_references(markdown: str, page_count: int) -> str:
    """
    Insert <!-- references-start --> when a standalone References heading occurs in the final 40% of pages
    (for both `paper` and `standard`), OR when a dense trailing bibliography block starts on the final pages.
    """
    min_page = max(3, int(page_count * 0.60))
    lines = markdown.split("\n")
    current_page = 1
    in_toc = False
    for idx, raw in enumerate(lines):
        stripped = raw.strip()
        pm = _PAGE_MARKER_RE.match(stripped)
        if pm:
            current_page = int(pm.group(1))
            in_toc = False
            continue
        if _TOC_MARKER_RE.match(stripped):
            in_toc = True
            continue
        if in_toc or current_page < min_page:
            continue
        heading_text = _MD_HEADING_RE.sub(r"\2", stripped).strip()
        if _REFERENCES_STANDALONE_RE.match(heading_text):
            lookahead = [
                ln.strip()
                for ln in lines[idx + 1 : idx + 20]
                if ln.strip() and not ln.strip().startswith("<!--")
            ]
            if any(_REFERENCE_ENTRY_RE.search(ln) for ln in lookahead) or current_page >= int(page_count * 0.72):
                lines.insert(idx, "<!-- references-start -->")
                return "\n".join(lines)

    # Fallback: if a paper's References heading was missing/dropped (e.g. merged into a column),
    # detect the first cluster of >=3 bibliography entries (`[J]`/`[M]`/`[CrossRef]`/`[1]`) in the final 30% of pages.
    fallback_min_page = max(4, int(page_count * 0.70))
    current_page = 1
    for idx, raw in enumerate(lines):
        stripped = raw.strip()
        pm = _PAGE_MARKER_RE.match(stripped)
        if pm:
            current_page = int(pm.group(1))
            continue
        if current_page < fallback_min_page or not stripped or stripped.startswith("<!--") or stripped.startswith("|"):
            continue
        if _REFERENCE_ENTRY_RE.search(stripped):
            window = [
                ln.strip()
                for ln in lines[idx : idx + 20]
                if ln.strip() and not ln.strip().startswith("<!--") and not ln.strip().startswith("|")
            ]
            ref_hits = sum(1 for ln in window[:10] if _REFERENCE_ENTRY_RE.search(ln))
            if ref_hits >= 3:
                lines.insert(idx, "<!-- references-start -->")
                return "\n".join(lines)

    return "\n".join(lines)


def _format_docx_table(table: Table) -> str:
    from docx.oxml.ns import qn
    from docx.table import _Cell

    rows: list[list[str]] = []
    header_flags: list[bool] = []
    title: str | None = None
    vertical_spans: dict[tuple[int, int], str] = {}
    source_rows = table.rows
    for row in source_rows:
        before = int(next(iter(row._tr.xpath("./w:trPr/w:gridBefore/@w:val")), 0))
        after = int(next(iter(row._tr.xpath("./w:trPr/w:gridAfter/@w:val")), 0))
        cells = [""] * before
        next_spans: dict[tuple[int, int], str] = {}
        for cell_xml in row._tr.tc_lst:
            width = cell_xml.grid_span
            grid = (len(cells), width)
            value = _Cell(cell_xml, table).text.strip()
            if cell_xml.vMerge == "continue" and not value:
                value = vertical_spans.get(grid, "")
            if cell_xml.vMerge in {"restart", "continue"}:
                next_spans[grid] = value
            cells.extend([value] * width)
        vertical_spans = next_spans
        cells.extend([""] * after)
        is_title_row = (
            not rows and title is None and len(source_rows) > 1
            and len(row._tr.tc_lst) == 1 and len(cells) > 1
            and cells[0] and all(value == cells[0] for value in cells)
        )
        if is_title_row:
            title = cells[0]
        else:
            rows.append(cells)
            labels = row._tr.xpath("./w:trPr/w:tblHeader")
            header_flags.append(bool(labels) and labels[0].get(qn("w:val"), "1").lower() not in {"0", "false", "off"})

    if not rows:
        return title or ""
    header_count = 0
    for marked in header_flags:
        if not marked:
            break
        header_count += 1
    if header_count > 1:
        width = max(map(len, rows))
        heading_rows = [row + [""] * (width - len(row)) for row in rows[:header_count]]
        headings = [" / ".join(dict.fromkeys(value for value in column if value)) for column in zip(*heading_rows)]
        rows = [headings, *rows[header_count:]]

    markdown = _format_markdown_table(rows)
    return "\n\n".join(block for block in (title, markdown) if block)


def _docx_to_standard_markdown(filename: str, content: bytes, doc_type: str = "auto") -> ConvertedDocument:
    try:
        import docx
        from docx.oxml.table import CT_Tbl
        from docx.oxml.text.paragraph import CT_P
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("后端未安装 python-docx，无法解析 DOCX 文件") from exc

    try:
        doc = docx.Document(BytesIO(content))
    except Exception as exc:
        raise ValueError(f"DOCX 文件损坏或无法打开：{exc}") from exc

    core = doc.core_properties
    meta_title = (core.title or "").strip() or None
    meta_author = (core.author or "").strip() or None
    meta_keywords = (core.keywords or "").strip() or None

    blocks: list[str] = ["<!-- page: 1 -->"]
    first_heading: str | None = None

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = _normalize_whitespace(para.text)
            if not text:
                continue
            style_name = (para.style.name if para.style is not None else "") or ""
            lower_style = style_name.casefold()
            lvl_match = re.search(r"(?:heading|标题)\s*(\d)", lower_style)
            if lower_style == "title":
                blocks.append(f"# {text}")
                if first_heading is None and _is_valid_title_candidate(text):
                    first_heading = text
            elif lvl_match:
                lvl = max(1, min(6, int(lvl_match.group(1))))
                blocks.append(f"{'#' * lvl} {_format_heading_text(text)}")
                if first_heading is None and _is_valid_title_candidate(text):
                    first_heading = text
            elif "list bullet" in lower_style:
                blocks.append(f"- {text}")
            else:
                blocks.append(text)
        elif isinstance(child, CT_Tbl):
            md_tbl = _format_docx_table(Table(child, doc))
            if md_tbl:
                blocks.append(md_tbl)

    if len(blocks) <= 1:
        raise ValueError("未能从 DOCX 文档中提取到有效内容")

    full_md = _normalize_whitespace("\n\n".join(blocks))
    est_pages = max(1, math.ceil(len(full_md) / 2200))
    resolved_type = _detect_document_type(filename, full_md, est_pages, requested=doc_type)
    docx_tables = _extract_structured_tables_from_markdown(full_md, method="docx")
    return ConvertedDocument(
        markdown=full_md,
        title=_pick_title(filename, meta_title, first_heading),
        authors=meta_author,
        year=_extract_year(full_md, filename),
        abstract=_extract_abstract(full_md),
        keywords=_extract_keywords(full_md, meta_keywords),
        page_count=est_pages,
        detected_doc_type=resolved_type,
        tables=docx_tables,
    )


def _extract_structured_tables_from_markdown(markdown: str, *, method: str = "markdown") -> list[StructuredTable]:
    blocks = _parse_markdown_to_blocks(markdown, skip_references=False)
    tables: list[StructuredTable] = []
    for ordinal, blk in enumerate(b for b in blocks if b.kind == "table"):
        tbl = StructuredTable.from_markdown(blk.text, page_number=blk.page_number, method=method, ordinal=ordinal)
        if tbl is not None:
            tables.append(tbl)
    return link_continuation_tables(tables)


def _text_to_standard_markdown(filename: str, content: bytes, doc_type: str = "auto") -> ConvertedDocument:
    decoded = ""
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            decoded = content.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    cleaned = normalize_markdown_tables(decoded)
    if not cleaned.strip():
        raise ValueError("文档内容为空，无法解析")

    first_heading: str | None = None
    for ln in cleaned.split("\n")[:25]:
        m = _MD_HEADING_RE.match(ln.strip())
        if m and _is_valid_title_candidate(m.group(2)):
            first_heading = m.group(2).strip()
            break

    est_pages = max(1, math.ceil(len(cleaned) / 2200))
    resolved_type = _detect_document_type(filename, cleaned, est_pages, requested=doc_type)
    text_tables = _extract_structured_tables_from_markdown(cleaned, method="markdown")
    return ConvertedDocument(
        markdown=cleaned,
        title=_pick_title(filename, None, first_heading),
        authors=None,
        year=_extract_year(cleaned, filename),
        abstract=_extract_abstract(cleaned),
        keywords=_extract_keywords(cleaned),
        page_count=est_pages,
        detected_doc_type=resolved_type,
        tables=text_tables,
    )


def convert_to_standard_markdown(
    filename: str,
    content: bytes,
    doc_type: str = "auto",
    ocr_progress_callback: Callable[[int, int, str], None] | None = None,
) -> ConvertedDocument:
    """Stage 1: Convert PDF / DOCX / MD / TXT into standardized, information-rich Markdown."""
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_DOCUMENT_EXTENSIONS:
        raise ValueError("不支持的文献格式，目前支持 PDF (.pdf)、Word (.docx)、Markdown (.md) 和纯文本 (.txt)")
    if not content:
        raise ValueError("上传的文献文件为空")
    if suffix == ".pdf":
        return _pdf_to_standard_markdown(
            filename,
            content,
            doc_type=doc_type,
            ocr_progress_callback=ocr_progress_callback,
        )
    if suffix == ".docx":
        return _docx_to_standard_markdown(filename, content, doc_type=doc_type)
    return _text_to_standard_markdown(filename, content, doc_type=doc_type)


# ==============================================================================
# Stage 2: Standardized Markdown -> Hierarchy-First Semantic Chunks
# ==============================================================================

@dataclass
class _MdBlock:
    kind: str  # "prose" | "table"
    text: str
    page_number: int | None
    section_path: str | None
    heading_path: list[str] = field(default_factory=list)
    leaf_heading: str | None = None
    leaf_level: int = 0
    page_end: int | None = None


@dataclass
class _SectionGroup:
    section_path: str | None
    heading_path: list[str]
    leaf_heading: str | None
    leaf_level: int
    blocks: list[_MdBlock] = field(default_factory=list)


def _table_header_and_caption(table_text: str) -> tuple[str, list[str], int]:
    lines = [ln.strip() for ln in table_text.strip().split("\n") if ln.strip()]
    caption_line = ""
    tbl_start = 0
    if lines and not lines[0].startswith("|") and len(lines) >= 3 and lines[1].startswith("|"):
        caption_line = lines[0]
        tbl_start = 1
    if tbl_start + 1 >= len(lines) or not is_markdown_table_separator(lines[tbl_start + 1]):
        return caption_line, [], 0
    raw_cols = split_markdown_table_row(lines[tbl_start]) or []
    return caption_line, raw_cols, max(0, len(lines) - (tbl_start + 2))


def _enrich_and_split_markdown_table(
    table_text: str,
    section_hint: str | None,
    max_chars: int = 2600,
    *,
    note: str = "",
    caption_override: str | None = None,
    row_offset: int = 0,
) -> list[tuple[str, str | None, tuple[int, int] | None]]:
    """
    Attach a semantic schema header (`[数据表：... | 字段：...]`) and split oversized tables
    strictly on row boundaries while repeating caption, Markdown table header, and notes on every piece.
    Oversized single rows are always kept intact (never truncated mid-row).
    """
    limit = max(1, max_chars - (len(note) + 2 if note else 0))
    cleaned = table_text.strip()
    lines = [ln.strip() for ln in cleaned.split("\n") if ln.strip()]
    caption_line = ""
    tbl_start = 0
    if lines and not lines[0].startswith("|") and len(lines) >= 3 and lines[1].startswith("|"):
        caption_line = lines[0]
        tbl_start = 1
    effective_caption = caption_override or caption_line
    table_label = normalize_table_label(effective_caption)
    if tbl_start + 1 >= len(lines) or not is_markdown_table_separator(lines[tbl_start + 1]):
        rendered = f"{cleaned}\n\n{note}" if note else cleaned
        return [(rendered, table_label, None)]

    raw_cols = [c for c in split_markdown_table_row(lines[tbl_start]) or [] if c]
    cols_summary = ", ".join(raw_cols[:8])
    label_title = effective_caption or section_hint or "结构化参数表"
    data_rows = lines[tbl_start + 2 :]

    def build_header(row_start: int | None = None, row_end: int | None = None) -> str:
        range_part = f" | 行：{row_start}-{row_end}" if row_start is not None and row_end is not None else ""
        schema_prefix = f"[数据表：{label_title}{range_part}" + (f" | 字段：{cols_summary}]" if cols_summary else "]")
        cap_block = f"{effective_caption}\n" if effective_caption else ""
        return f"{schema_prefix}\n{cap_block}{lines[tbl_start]}\n{lines[tbl_start + 1]}"

    base_header = build_header()
    raw_groups: list[tuple[int, list[str]]] = []
    cur: list[str] = []
    cur_start = 0
    cur_len = len(base_header)
    for idx_r, row in enumerate(data_rows):
        if cur and cur_len + 1 + len(row) > limit:
            raw_groups.append((cur_start, cur))
            cur = [row]
            cur_start = idx_r
            cur_len = len(base_header) + 1 + len(row)
        else:
            if not cur:
                cur_start = idx_r
            cur.append(row)
            cur_len += 1 + len(row)
    if cur or not raw_groups:
        raw_groups.append((cur_start, cur))

    results: list[tuple[str, str | None, tuple[int, int] | None]] = []
    multi = len(raw_groups) > 1 or row_offset > 0
    for start_idx, group_rows in raw_groups:
        r_start = row_offset + start_idx + 1 if group_rows else None
        r_end = row_offset + start_idx + len(group_rows) if group_rows else None
        header = build_header(r_start, r_end) if multi else base_header
        body = "\n".join([header, *group_rows])
        rendered = f"{body}\n\n{note}" if note else body
        row_range = (r_start, r_end) if r_start is not None and r_end is not None else None
        results.append((rendered, table_label, row_range))
    return results


def _split_complete_sentences(text: str) -> list[str]:
    """Split a paragraph into complete sentences (never slicing mid-word)."""
    return [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s and s.strip()]


def _join_sentences_smart(sents: Sequence[str]) -> str:
    if not sents:
        return ""
    out = sents[0]
    for nxt in sents[1:]:
        if not nxt:
            continue
        sep = " " if (out[-1:].isascii() and nxt[:1].isascii()) else ""
        out = f"{out}{sep}{nxt}"
    return out.strip()


def _split_oversized_paragraph_by_units(text: str, max_units: int) -> list[str]:
    """Split a single paragraph exceeding `max_units` semantic units strictly on sentence/clause boundaries.
    Atomic display math blocks (`$$...$$`) are NEVER sliced mid-formula."""
    if "$$" in text or estimate_token_count(text) <= max_units:
        return [text]
    sentences = _split_complete_sentences(text)
    if not sentences:
        return [text]

    out: list[str] = []
    cur: list[str] = []
    cur_u = 0

    for sent in sentences:
        su = estimate_token_count(sent)
        if su > max_units:
            if cur:
                out.append(_join_sentences_smart(cur))
                cur = []
                cur_u = 0
            clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sent) if c and c.strip()]
            buf: list[str] = []
            buf_u = 0
            for cl in clauses:
                cu = estimate_token_count(cl)
                if buf and buf_u + cu > max_units:
                    out.append(_join_sentences_smart(buf))
                    buf = [cl]
                    buf_u = cu
                else:
                    buf.append(cl)
                    buf_u += cu
            if buf:
                out.append(_join_sentences_smart(buf))
            continue

        if cur and cur_u + su > max_units:
            out.append(_join_sentences_smart(cur))
            cur = [sent]
            cur_u = su
        else:
            cur.append(sent)
            cur_u += su

    if cur:
        out.append(_join_sentences_smart(cur))
    return out


def _sentence_overlap_tail_by_units(text: str, max_overlap_units: int) -> str:
    """Extract overlap strictly on COMPLETE sentence boundaries measured in semantic units.
    Never slices inside or copies orphan halves of `$$...$$` display math blocks."""
    if max_overlap_units <= 0 or not text:
        return ""
    # Strip any display math blocks up to the last `$$` so overlap only draws from clean trailing prose
    if "$$" in text:
        last_dd = text.rfind("$$")
        trailing_prose = text[last_dd + 2 :].strip()
        if not trailing_prose:
            return ""
        text = trailing_prose
    sentences = _split_complete_sentences(text)
    if len(sentences) <= 1:
        return ""
    cap = int(max_overlap_units * 1.45)
    picked: list[str] = []
    total_u = 0
    for sent in reversed(sentences):
        su = estimate_token_count(sent)
        if su > cap:
            break
        if picked and total_u + su > cap:
            break
        picked.append(sent)
        total_u += su
        if total_u >= max_overlap_units * 0.7:
            break
    if not picked:
        return ""
    picked.reverse()
    return _join_sentences_smart(picked)


_FORMULA_MARKER_RE = re.compile(r"^<!\s*--\s*formula:\s*([^\s>]+)\s*-->$")


def _sanitize_chunk_math_blocks(text: str) -> str:
    """Hard structural post-condition on every emitted chunk (child & parent):
      1. Strip internal `<!-- formula: ... -->` comments.
      2. Guarantee every `$$...$$` display block sits cleanly on standalone lines surrounded by blank lines
         (never glued to adjacent prose like `$$η 为...` or `即: $$ ... $$`).
      3. Guarantee balanced `$$` delimiter parity so an orphan `$$` can never corrupt KaTeX rendering.
    """
    if not text:
        return text
    cleaned = re.sub(r"<!\s*--\s*formula:[^-]*-->\s*\n?", "", text)
    if "$$" not in cleaned:
        return cleaned.strip()

    # Split any glued `$$` onto its own standalone line
    parts = cleaned.split("$$")
    if len(parts) % 2 == 0:
        # Unbalanced (odd) count of `$$`: drop the stray trailing/orphan `$$` cleanly
        rebuilt_chunks: list[str] = []
        # Pair up all complete pairs (parts[0], parts[1], parts[2]...) and leave orphan as plain text
        pair_count = (len(parts) - 1) // 2
        for p_idx in range(pair_count):
            before = parts[2 * p_idx].strip()
            body = parts[2 * p_idx + 1].strip()
            if before:
                rebuilt_chunks.append(before)
            if body:
                rebuilt_chunks.append(f"$$\n{body}\n$$")
        tail = " ".join(p.strip() for p in parts[2 * pair_count :] if p.strip())
        if tail:
            rebuilt_chunks.append(tail)
        return "\n\n".join(rebuilt_chunks).strip()

    rebuilt: list[str] = []
    for idx_p, segment in enumerate(parts):
        seg = segment.strip()
        if idx_p % 2 == 1:
            if seg:
                rebuilt.append(f"$$\n{seg}\n$$")
        else:
            if seg:
                rebuilt.append(seg)
    return "\n\n".join(rebuilt).strip()


def _parse_markdown_to_blocks(markdown: str, skip_references: bool) -> list[_MdBlock]:
    blocks: list[_MdBlock] = []
    heading_stack: list[tuple[int, str]] = []
    current_page: int | None = None
    in_toc_page = False
    in_references = False

    def current_section() -> tuple[str | None, list[str], str | None, int]:
        if not heading_stack:
            return None, [], None, 0
        hpath = [title for _, title in heading_stack[-3:]]
        path = " > ".join(hpath)[:240]
        leaf_lvl, leaf_title = heading_stack[-1]
        return path, hpath, leaf_title, leaf_lvl

    lines = normalize_markdown_tables(markdown).split("\n")
    idx = 0
    prose_buf: list[str] = []
    fence = ""

    def flush_prose() -> None:
        if not prose_buf:
            return
        text = "\n".join(prose_buf).strip()
        prose_buf.clear()
        if text and not in_toc_page and not (skip_references and in_references):
            sec_path, hpath, leaf_title, leaf_lvl = current_section()
            blocks.append(
                _MdBlock(
                    kind="prose",
                    text=text,
                    page_number=current_page,
                    page_end=current_page,
                    section_path=sec_path,
                    heading_path=hpath,
                    leaf_heading=leaf_title,
                    leaf_level=leaf_lvl,
                )
            )

    while idx < len(lines):
        raw = lines[idx]
        stripped = raw.strip()
        marker = re.match(r"^(~{3,}|\x60{3,})", stripped)
        if fence or marker:
            if not fence and marker:
                fence = marker[1]
            elif marker and marker[1].startswith(fence) and marker[1] == stripped:
                fence = ""
            prose_buf.append(raw)
            idx += 1
            continue

        if not stripped:
            flush_prose()
            idx += 1
            continue

        pm = _PAGE_MARKER_RE.match(stripped)
        if pm:
            flush_prose()
            current_page = int(pm.group(1))
            in_toc_page = False
            idx += 1
            continue

        if _TOC_MARKER_RE.match(stripped):
            flush_prose()
            in_toc_page = True
            idx += 1
            continue

        if _REFS_MARKER_RE.match(stripped):
            flush_prose()
            in_references = True
            idx += 1
            continue

        # Atomic display math block (`<!-- formula: N -->` + `$$...$$` or standalone `$$...$$`):
        # Keep verbatim as `kind="formula"` (just like `kind="table"`) so cross-page stitching,
        # CJK line-wrapping, and sentence splitters can NEVER corrupt or glue `$$` delimiters!
        if _FORMULA_MARKER_RE.match(stripped) or stripped.startswith("$$"):
            marker_prefix = ""
            if _FORMULA_MARKER_RE.match(stripped):
                marker_prefix = stripped + "\n"
                idx += 1
                while idx < len(lines) and not lines[idx].strip():
                    idx += 1
                if idx >= len(lines):
                    continue
                stripped = lines[idx].strip()
            if stripped.startswith("$$"):
                flush_prose()
                after_open = stripped[2:]
                same_close = after_open.find("$$")
                math_lines: list[str] = []
                trailing_after_close = ""
                if same_close >= 0:
                    body = after_open[:same_close].strip()
                    if body:
                        math_lines.append(body)
                    trailing_after_close = after_open[same_close + 2 :].strip()
                    idx += 1
                else:
                    if after_open.strip():
                        math_lines.append(after_open.strip())
                    idx += 1
                    closed = False
                    while idx < len(lines):
                        cur_raw = lines[idx]
                        cur_st = cur_raw.strip()
                        cpos = cur_st.find("$$")
                        if cpos >= 0:
                            before_c = cur_st[:cpos].strip()
                            if before_c:
                                math_lines.append(before_c)
                            trailing_after_close = cur_st[cpos + 2 :].strip()
                            idx += 1
                            closed = True
                            break
                        math_lines.append(cur_raw)
                        idx += 1
                    if not closed:
                        # Unclosed `$$` in source markdown: treat lines as ordinary prose instead of broken math
                        for ml in math_lines:
                            if ml.strip():
                                prose_buf.append(ml.strip())
                        continue
                body_str = "\n".join(math_lines).strip()
                if body_str and not in_toc_page and not (skip_references and in_references):
                    sec_path, hpath, leaf_title, leaf_lvl = current_section()
                    blocks.append(
                        _MdBlock(
                            kind="formula",
                            text=f"{marker_prefix}$$\n{body_str}\n$$",
                            page_number=current_page,
                            page_end=current_page,
                            section_path=sec_path,
                            heading_path=hpath,
                            leaf_heading=leaf_title,
                            leaf_level=leaf_lvl,
                        )
                    )
                if trailing_after_close:
                    prose_buf.append(trailing_after_close)
                continue
            elif marker_prefix:
                flush_prose()
                prose_buf.append(marker_prefix.strip())
                prose_buf.append(stripped)
                idx += 1
                continue

        hm = _MD_HEADING_RE.match(stripped)
        if hm:
            flush_prose()
            if _TABLE_CAPTION_RE.match(hm.group(2)) and any(
                line.strip().startswith("|") for line in lines[idx + 1:idx + 3] if line.strip()
            ):
                prose_buf.append(hm.group(2))
                idx += 1
                continue
            lvl = len(hm.group(1))
            title = _format_heading_text(hm.group(2))[:100]
            if not in_toc_page and title:
                while heading_stack and heading_stack[-1][0] >= lvl:
                    heading_stack.pop()
                heading_stack.append((lvl, title))
            idx += 1
            continue

        if stripped.startswith("|") and idx + 1 < len(lines) and is_markdown_table_separator(lines[idx + 1]):
            caption_prefix = ""
            if prose_buf and len(prose_buf[-1]) <= 150 and _TABLE_CAPTION_RE.match(prose_buf[-1]):
                caption_prefix = prose_buf.pop() + "\n"
            elif (
                blocks
                and not prose_buf
                and blocks[-1].kind == "prose"
                and blocks[-1].page_number == current_page
                and blocks[-1].section_path == current_section()[0]
                and "\n" not in blocks[-1].text
                and len(blocks[-1].text) <= 150
                and _TABLE_CAPTION_RE.match(blocks[-1].text)
            ):
                caption_prefix = blocks.pop().text + "\n"
            flush_prose()
            tbl_lines = [stripped]
            idx += 1
            while idx < len(lines) and lines[idx].strip().startswith("|"):
                if idx + 1 < len(lines) and is_markdown_table_separator(lines[idx + 1]):
                    break
                tbl_lines.append(lines[idx].strip())
                idx += 1
            if not in_toc_page and not (skip_references and in_references):
                sec_path, hpath, leaf_title, leaf_lvl = current_section()
                blocks.append(
                    _MdBlock(
                        kind="table",
                        text=caption_prefix + "\n".join(tbl_lines),
                        page_number=current_page,
                        page_end=current_page,
                        section_path=sec_path,
                        heading_path=hpath,
                        leaf_heading=leaf_title,
                        leaf_level=leaf_lvl,
                    )
                )
            continue

        prose_buf.append(stripped)
        idx += 1

    flush_prose()

    # Cross-Page Broken-Sentence Stitching: if a paragraph at the bottom of Page P did not end with
    # terminal punctuation and continues at the top of Page P+1 in the same section, stitch seamlessly!
    stitched: list[_MdBlock] = []
    for blk in blocks:
        if (
            stitched
            and stitched[-1].kind == "prose"
            and blk.kind == "prose"
            and stitched[-1].section_path == blk.section_path
            and stitched[-1].page_end is not None
            and blk.page_number == stitched[-1].page_end + 1
            and not stitched[-1].text.endswith(_TERMINAL_PUNCT)
            and not stitched[-1].text.rstrip().endswith("$$")
            and not stitched[-1].text.lstrip().startswith(("$$", "<!-- formula:"))
            and not blk.text.lstrip().startswith(("$$", "<!-- formula:"))
            and "$$" not in stitched[-1].text
            and "$$" not in blk.text
            and not _LIST_OR_CLAUSE_START_RE.match(blk.text)
            and not _TABLE_CAPTION_RE.match(blk.text)
            and not _FIG_CAPTION_RE.match(blk.text)
        ):
            prev = stitched[-1]
            stitched[-1] = _MdBlock(
                kind="prose",
                text=_repair_cjk_wrapping(f"{prev.text}\n{blk.text}"),
                page_number=prev.page_number,
                page_end=blk.page_end or blk.page_number,
                section_path=prev.section_path,
                heading_path=prev.heading_path,
                leaf_heading=prev.leaf_heading,
                leaf_level=prev.leaf_level,
            )
        else:
            stitched.append(blk)

    return stitched


def _format_chunk_with_heading(body: str, leaf_heading: str | None, leaf_level: int, *, is_table: bool = False) -> str:
    """Prefix chunk with its clean Markdown heading so every chunk is semantically self-contained."""
    cleaned = body.strip()
    if not leaf_heading or is_table:
        return cleaned
    first_line = cleaned.split("\n", 1)[0].strip()
    if _norm_for_bm_match(first_line).startswith(_norm_for_bm_match(leaf_heading)):
        return cleaned
    hashes = "#" * max(2, min(4, leaf_level or 3))
    return f"{hashes} {leaf_heading}\n\n{cleaned}"


def _split_policy_articles(prose_blocks: list[_MdBlock]) -> list[tuple[list[str], int | None, int | None]]:
    articles: list[tuple[list[str], int | None, int | None]] = []
    cur_paras: list[str] = []
    p_start: int | None = None
    p_end: int | None = None

    for blk in prose_blocks:
        if _LEGAL_ARTICLE_RE.match(blk.text) and cur_paras:
            articles.append((cur_paras, p_start, p_end))
            cur_paras = [blk.text]
            p_start = blk.page_number
            p_end = blk.page_end or blk.page_number
        else:
            if not cur_paras:
                p_start = blk.page_number
            cur_paras.append(blk.text)
            if (blk.page_end or blk.page_number) is not None:
                p_end = blk.page_end or blk.page_number
    if cur_paras:
        articles.append((cur_paras, p_start, p_end))
    return articles


def _split_long_article_with_stem_units(paras: list[str], max_units: int) -> list[str]:
    full_text = "\n\n".join(paras).strip()
    if estimate_token_count(full_text) <= int(max_units * 1.35):
        return [full_text]
    if len(paras) >= 2 and any(_LIST_ITEM_RE.match(p) for p in paras[1:]):
        stem = paras[0].strip()
        stem_u = estimate_token_count(stem)
        items = paras[1:]
        out: list[str] = []
        cur: list[str] = [stem]
        cur_u = stem_u
        for item in items:
            iu = estimate_token_count(item)
            if len(cur) > 1 and cur_u + iu > max_units:
                out.append("\n\n".join(cur))
                cur = [stem, item]
                cur_u = stem_u + iu
            else:
                cur.append(item)
                cur_u += iu
        if len(cur) > 1 or not out:
            out.append("\n\n".join(cur))
        return out
    return _split_oversized_paragraph_by_units(full_text, max_units)


_FRONT_MATTER_HEADING_RE = re.compile(
    r"^(?:文档概述|前\s*言|摘\s*要|目\s*[录次]|报告编委会.*|abstract|preface|foreword|executive\s+summary)$",
    re.IGNORECASE,
)
_APPENDIX_HEADING_START_RE = re.compile(r"^(?:附\s*录\s*[A-Z0-9]|appendix\s+[A-Z0-9])", re.IGNORECASE)
_NUMBERED_CLAUSE_HEADING_RE = re.compile(r"^[1-9]\d?\s+\S")


def chunk_standard_markdown(
    markdown: str,
    *,
    doc_type: str = "general",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    min_chunk_chars: int = DEFAULT_MIN_CHUNK_CHARS,
    figures: Sequence[ExtractedFigure] | None = None,
    formulas: Sequence[ExtractedFormula] | None = None,
    doc_title: str = "",
) -> list[MarkdownChunk]:
    """
    Stage 2 (V3.5): Five-Template Parent-Child Semantic Chunking with Unified Multilingual Token Units & Figures.

    Key invariants:
      - Unified Semantic Token-Unit Budget (`1 CJK char = 1 unit`, `1 English word = 1 unit`):
        Default `chunk_size=720` maps to `target_units=350` (`soft_max=490`, `min_units=85`, `overlap=65`),
        yielding sharp Dify-grade retrieval density for BOTH Chinese (~350 chars) and English (~320 words)!
      - Dedicated `chunk_kind == "figure"` Child chunks combining cropped PNG (`image_bytes`), caption, and
        all in-text explanation paragraphs (`如图 N 所示...`).
      - One-Chapter-One-Unique-Parent (`1 章 = 1 唯一父块`, zero duplicate parent titles) + automatic consolidation
        of front-matter (`文档导读`) and consecutive ultra-short clauses/appendices (`1 范围 — 4 缩略语`).
    """
    resolved_type = doc_type if doc_type in DOC_TYPES else "general"
    doc_lang = detect_document_language(markdown)

    # Map legacy character-based `chunk_size` (default 720) to high-density semantic token units (~350 units)
    raw_size = max(200, min(chunk_size, 2500))
    target_units = max(220, min(800, int(raw_size * 0.49))) if raw_size >= 500 else raw_size
    soft_mult = {"report": 1.42, "paper": 1.38, "standard": 1.35, "policy": 1.25, "general": 1.38}[resolved_type]
    soft_section_units = max(target_units, int(target_units * soft_mult))
    overlap_units = max(0, min(int(chunk_overlap * 0.55), target_units // 3))
    min_units = max(45, min(int(min_chunk_chars * 0.85), target_units // 2))

    blocks = _parse_markdown_to_blocks(markdown, skip_references=(resolved_type in {"paper", "standard"}))
    if not blocks:
        plain = re.sub(r"<!--.*?-->", "", markdown).strip()
        if not plain:
            return []
        blocks = [_MdBlock(kind="prose", text=plain, page_number=1, page_end=1, section_path=None, heading_path=[])]

    sections: list[_SectionGroup] = []
    for blk in blocks:
        if sections and sections[-1].section_path == blk.section_path:
            sections[-1].blocks.append(blk)
        else:
            sections.append(
                _SectionGroup(
                    section_path=blk.section_path,
                    heading_path=list(blk.heading_path),
                    leaf_heading=blk.leaf_heading,
                    leaf_level=blk.leaf_level,
                    blocks=[blk],
                )
            )

    def build_section_children(sec: _SectionGroup) -> list[MarkdownChunk]:
        sec_children: list[MarkdownChunk] = []

        def add_child(
            content: str,
            *,
            page_start: int | None,
            page_end: int | None,
            is_table: bool,
            chunk_kind: str,
            figure_label: str | None = None,
            table_row_range: tuple[int, int] | None = None,
        ) -> None:
            rendered = _format_chunk_with_heading(content, sec.leaf_heading, sec.leaf_level, is_table=is_table)
            sec_children.append(
                MarkdownChunk(
                    chunk_index=0,
                    content=rendered,
                    page_number=page_start,
                    page_end=page_end or page_start,
                    section_title=sec.section_path,
                    heading_path=list(sec.heading_path),
                    token_count=estimate_token_count(rendered),
                    is_table=is_table,
                    chunk_level="child",
                    chunk_kind=chunk_kind,
                    figure_label=figure_label,
                    table_row_range=table_row_range,
                )
            )

        def emit_policy_prose(prose_blocks: list[_MdBlock]) -> None:
            articles = _split_policy_articles(prose_blocks)
            target_cap = min(target_units, 340)
            cur_articles: list[str] = []
            cur_u = 0
            cur_p_start: int | None = None
            cur_p_end: int | None = None

            def flush_art() -> None:
                nonlocal cur_articles, cur_u, cur_p_start, cur_p_end
                if not cur_articles:
                    return
                add_child(
                    "\n\n".join(cur_articles),
                    page_start=cur_p_start,
                    page_end=cur_p_end,
                    is_table=False,
                    chunk_kind="clause",
                )
                cur_articles = []
                cur_u = 0
                cur_p_start = None
                cur_p_end = None

            for paras, ps, pe in articles:
                pieces = _split_long_article_with_stem_units(paras, target_cap)
                if len(pieces) > 1:
                    flush_art()
                    for piece in pieces:
                        add_child(piece, page_start=ps, page_end=pe, is_table=False, chunk_kind="clause")
                    continue
                art_text = pieces[0]
                art_u = estimate_token_count(art_text)
                if cur_articles and cur_u + art_u > target_cap:
                    flush_art()
                if not cur_articles:
                    cur_p_start = ps
                cur_articles.append(art_text)
                cur_u += art_u
                if pe is not None:
                    cur_p_end = pe
            flush_art()

        def emit_general_prose(prose_blocks: list[_MdBlock]) -> None:
            if not prose_blocks:
                return
            # Filter out standalone figure caption lines when we are extracting structured figure chunks
            filtered_prose = [
                b
                for b in prose_blocks
                if not (figures and len(b.text) <= 180 and _FIG_CAPTION_RE.match(b.text))
            ]
            if not filtered_prose:
                return

            total_u = sum(estimate_token_count(b.text) for b in filtered_prose)
            first_page = next((b.page_number for b in filtered_prose if b.page_number is not None), None)
            last_page = next(
                (b.page_end or b.page_number for b in reversed(filtered_prose) if (b.page_end or b.page_number) is not None),
                first_page,
            )
            default_kind = "clause" if resolved_type == "standard" else "section"

            has_table_caption_inside = any(_TABLE_CAPTION_RE.match(b.text) for b in filtered_prose[1:])
            if total_u <= soft_section_units and not has_table_caption_inside:
                body = "\n\n".join(b.text for b in filtered_prose).strip()
                add_child(body, page_start=first_page, page_end=last_page, is_table=False, chunk_kind=default_kind)
                return

            cur_parts: list[str] = []
            cur_u = 0
            cur_p_start = first_page
            cur_p_end = first_page
            use_overlap = resolved_type not in {"policy", "standard"}

            def flush_cur() -> str:
                nonlocal cur_parts, cur_u
                body = "\n\n".join(cur_parts).strip()
                cur_parts = []
                cur_u = 0
                if body:
                    add_child(
                        body,
                        page_start=cur_p_start,
                        page_end=cur_p_end,
                        is_table=False,
                        chunk_kind="clause" if resolved_type == "standard" else "paragraph",
                    )
                return body

            for blk in filtered_prose:
                if cur_parts and _TABLE_CAPTION_RE.match(blk.text) and cur_u >= min_units:
                    flush_cur()
                    cur_p_start = blk.page_number
                    cur_p_end = blk.page_end or blk.page_number

                units = _split_oversized_paragraph_by_units(blk.text, target_units)
                for unit in units:
                    uu = estimate_token_count(unit)
                    if cur_parts and cur_u + uu > target_units:
                        prev_body = flush_cur()
                        cur_p_start = blk.page_number
                        cur_p_end = blk.page_end or blk.page_number
                        if use_overlap and not _TABLE_CAPTION_RE.match(unit) and not _LEGAL_ARTICLE_RE.match(unit):
                            tail = _sentence_overlap_tail_by_units(prev_body, overlap_units)
                        else:
                            tail = ""
                        tail_u = estimate_token_count(tail) if tail else 0
                        if tail and tail_u + uu <= int(target_units * 1.18):
                            cur_parts = [tail, unit]
                            cur_u = tail_u + uu
                        else:
                            cur_parts = [unit]
                            cur_u = uu
                    else:
                        if not cur_parts:
                            cur_p_start = blk.page_number
                        cur_parts.append(unit)
                        cur_u += uu
                        if (blk.page_end or blk.page_number) is not None:
                            cur_p_end = blk.page_end or blk.page_number

            if cur_parts:
                flush_cur()

        prose_run: list[_MdBlock] = []
        skip_notes: set[int] = set()
        prev_table_state: dict[str, object] | None = None
        for block_index, blk in enumerate(sec.blocks):
            if block_index in skip_notes:
                continue
            if blk.kind == "table":
                if prose_run:
                    if resolved_type == "policy":
                        emit_policy_prose(prose_run)
                    else:
                        emit_general_prose(prose_run)
                    prose_run = []
                notes = []
                for j in range(block_index + 1, len(sec.blocks)):
                    following = sec.blocks[j]
                    if (following.kind != "prose" or following.page_number != blk.page_number
                            or not _TABLE_FOOTNOTE_RE.match(following.text)
                            or estimate_token_count(following.text) > 120):
                        break
                    notes.append(following.text)
                    skip_notes.add(j)

                # Strict cross-page continuation linking: require adjacent page, matching column signature,
                # and matching table label or explicit continuation signal; preserve each row's real page.
                raw_caption, raw_cols, row_count = _table_header_and_caption(blk.text)
                col_sig = column_signature(raw_cols)
                cur_label = normalize_table_label(raw_caption)
                caption_override: str | None = None
                row_offset = 0
                if (
                    prev_table_state is not None
                    and blk.page_number is not None
                    and prev_table_state["page"] is not None
                    and blk.page_number == int(prev_table_state["page"]) + 1
                    and col_sig
                    and col_sig == prev_table_state["col_sig"]
                ):
                    prev_label = prev_table_state["label"]
                    same_label = bool(prev_label and cur_label and prev_label == cur_label)
                    explicit_cont = is_continuation_caption(raw_caption)
                    if (explicit_cont and (not cur_label or same_label)) or same_label:
                        row_offset = int(prev_table_state["row_total"])
                        prev_cap = str(prev_table_state["caption"] or "")
                        if prev_cap and (
                            not raw_caption
                            or re.fullmatch(
                                r"(?:续\s*)?(?:附\s*)?表\s*[A-Za-z0-9.\-]+|table\s+[A-Za-z0-9.\-]+\.?\s*cont\.?",
                                raw_caption.strip(),
                                re.IGNORECASE,
                            )
                        ):
                            base_cap = re.sub(r"[（(]\s*续\s*[）)]|\bcont(?:inued)?\.?$", "", prev_cap, flags=re.IGNORECASE).strip()
                            caption_override = f"{base_cap}（续）"
                        if not notes and prev_table_state["notes"]:
                            notes = list(prev_table_state["notes"])  # type: ignore[arg-type]

                effective_cap = caption_override or raw_caption
                prev_table_state = {
                    "page": blk.page_end or blk.page_number,
                    "col_sig": col_sig,
                    "label": cur_label or (prev_table_state["label"] if caption_override and prev_table_state else None),
                    "caption": effective_cap,
                    "row_total": row_offset + row_count,
                    "notes": list(notes),
                }
                for piece, tbl_label, row_range in _enrich_and_split_markdown_table(
                    blk.text,
                    sec.leaf_heading or sec.section_path,
                    max_chars=min(2600, max(1000, raw_size * 2)),
                    note="\n".join(notes),
                    caption_override=caption_override,
                    row_offset=row_offset,
                ):
                    add_child(
                        piece,
                        page_start=blk.page_number,
                        page_end=blk.page_end or blk.page_number,
                        is_table=True,
                        chunk_kind="table",
                        figure_label=tbl_label,
                        table_row_range=row_range,
                    )
            else:
                prose_run.append(blk)
        if prose_run:
            if resolved_type == "policy":
                emit_policy_prose(prose_run)
            else:
                emit_general_prose(prose_run)

        return sec_children

    raw_children: list[MarkdownChunk] = []
    for sec in sections:
        raw_children.extend(build_section_children(sec))

    # Attach short trailing table footnotes (`注：...`) and merge sub-minimum trailing fragments within same section
    merged_children: list[MarkdownChunk] = []
    for ch in raw_children:
        body_no_hdr = re.sub(r"^#{1,4}\s+[^\n]+\n+", "", ch.content).strip()
        body_u = estimate_token_count(body_no_hdr)
        if (
            not ch.is_table
            and merged_children
            and merged_children[-1].is_table
            and merged_children[-1].page_number == ch.page_number
            and merged_children[-1].section_title == ch.section_title
            and body_u <= 120
            and _TABLE_FOOTNOTE_RE.match(body_no_hdr)
            and len(merged_children[-1].content) + 2 + len(body_no_hdr) <= 2800
        ):
            prev = merged_children[-1]
            combined = f"{prev.content}\n\n{body_no_hdr}"
            merged_children[-1] = MarkdownChunk(
                chunk_index=prev.chunk_index,
                content=combined,
                page_number=prev.page_number or ch.page_number,
                page_end=ch.page_end or prev.page_end,
                section_title=prev.section_title or ch.section_title,
                heading_path=list(prev.heading_path or ch.heading_path),
                token_count=estimate_token_count(combined),
                is_table=True,
                chunk_level="child",
                chunk_kind="table",
                figure_label=prev.figure_label,
                table_row_range=prev.table_row_range,
            )
            continue

        if (
            not ch.is_table
            and body_u < min_units
            and merged_children
            and not merged_children[-1].is_table
            and merged_children[-1].section_title == ch.section_title
            and merged_children[-1].token_count + body_u <= int(soft_section_units * 1.2)
        ):
            prev = merged_children[-1]
            combined = f"{prev.content}\n\n{body_no_hdr}"
            merged_children[-1] = MarkdownChunk(
                chunk_index=prev.chunk_index,
                content=combined,
                page_number=prev.page_number or ch.page_number,
                page_end=ch.page_end or prev.page_end,
                section_title=prev.section_title,
                heading_path=list(prev.heading_path),
                token_count=estimate_token_count(combined),
                is_table=False,
                chunk_level="child",
                chunk_kind=prev.chunk_kind,
            )
        else:
            merged_children.append(ch)

    clean_children = [
        item
        for item in merged_children
        if item.is_table
        or len(merged_children) == 1
        or estimate_token_count(re.sub(r"^#{1,4}\s+[^\n]+\n+", "", item.content).strip()) >= 18
    ]

    def _resolve_visual_section(
        target_page: int,
        match_re: re.Pattern[str] | None,
        hint_heading: str | None,
        detailed_explanations: list[tuple[int | None, list[str], str | None, str]],
    ) -> tuple[list[str], str | None]:
        """Accurately determine the exact `(heading_path, section_path)` of a figure or formula.

        Fixes the off-by-one-section bug where breaking at the first block of a page attributed
        figures/formulas in `3.3` or `5.2.2` to the trailing paragraph of `3.2` or `5.2.1`.
        """
        page_blocks = [b for b in blocks if b.page_number == target_page and b.heading_path]
        same_page_exps = [
            (hpath, sec)
            for pno, hpath, sec, _txt in detailed_explanations
            if pno == target_page and hpath
        ]

        # 1. Exact block on the same page containing the figure caption or formula marker
        if match_re is not None and page_blocks:
            for idx_b, b in enumerate(page_blocks):
                if match_re.search(b.text):
                    # Handle top-of-page floating figures (`[t]`): if the figure sits before the
                    # new section heading that starts on the same page and discusses it, inherit
                    # that same-page discussion section!
                    if idx_b == 0 and same_page_exps and same_page_exps[0][1] != b.section_path:
                        return list(same_page_exps[0][0]), same_page_exps[0][1]
                    return list(b.heading_path), b.section_path

        # 2. Same-page in-text explanation citing this figure/formula (e.g. `图4展示...`, `As shown in Figure 15`)
        if same_page_exps:
            return list(same_page_exps[0][0]), same_page_exps[0][1]

        # 3. Reading-order PDF heading captured directly above the visual element's y-coordinate
        if hint_heading and page_blocks:
            hint_norm = _norm_for_bm_match(hint_heading)
            if hint_norm:
                for b in page_blocks:
                    if hint_norm in _norm_for_bm_match(b.section_path or "") or (
                        b.leaf_heading and hint_norm == _norm_for_bm_match(b.leaf_heading)
                    ):
                        return list(b.heading_path), b.section_path

        # 4. Adjacent-page explanation if the figure itself floated onto a figure-only page
        if detailed_explanations:
            for pno, hpath, sec, _txt in detailed_explanations:
                if pno is not None and abs(pno - target_page) <= 1 and hpath:
                    return list(hpath), sec

        # 5. Last block on the target page (or nearest preceding page)
        if page_blocks:
            return list(page_blocks[-1].heading_path), page_blocks[-1].section_path
        best_hpath: list[str] = []
        best_sec: str | None = None
        for b in blocks:
            if b.page_number is not None and b.page_number <= target_page and b.heading_path:
                best_hpath = list(b.heading_path)
                best_sec = b.section_path
        return best_hpath, best_sec

    prose_detailed_tuples = [
        (b.page_number, list(b.heading_path), b.section_path, b.text)
        for b in blocks
        if b.kind == "prose"
    ]
    resolved_doc_title = doc_title or "文献正文"
    visual_children: list[MarkdownChunk] = []

    # Build Figure Child Chunks (`chunk_kind == "figure"`) with exact section attribution & cropped PNGs
    if figures:
        for fig in figures:
            detailed_exps = find_in_text_figure_explanations_detailed(fig.figure_id, prose_detailed_tuples)
            esc_id = re.escape(fig.figure_id)
            cap_match_re = re.compile(
                rf"(?:^|\n)\s*(?:图\s*{esc_id}|Fig(?:ure)?\.?\s*{esc_id})(?![0-9\.\-])",
                re.IGNORECASE,
            )
            best_hpath, best_sec = _resolve_visual_section(
                fig.page_number, cap_match_re, fig.section_heading_hint, detailed_exps
            )
            explanations = [(pno, excerpt) for pno, _hp, _sc, excerpt in detailed_exps]
            fig_md = format_figure_chunk_markdown(resolved_doc_title, fig, best_sec, explanations)
            visual_children.append(
                MarkdownChunk(
                    chunk_index=0,
                    content=fig_md,
                    page_number=fig.page_number,
                    page_end=fig.page_number,
                    section_title=best_sec,
                    heading_path=best_hpath,
                    token_count=estimate_token_count(fig_md),
                    is_table=False,
                    chunk_level="child",
                    chunk_kind="figure",
                    figure_label=fig.figure_label,
                    image_bytes=fig.png_bytes,
                )
            )

    # Build Formula Child Chunks (`chunk_kind == "formula"`) with exact section attribution, LaTeX & cropped PNGs
    if formulas:
        for eq in formulas:
            detailed_exps = find_formula_context_explanations(eq.formula_id, eq.page_number, prose_detailed_tuples)
            eq_marker_re = re.compile(rf"<!--\s*formula:\s*{re.escape(eq.formula_id)}\s*-->")
            best_hpath, best_sec = _resolve_visual_section(
                eq.page_number, eq_marker_re, eq.section_heading_hint, detailed_exps
            )
            explanations = [(pno, excerpt) for pno, _hp, _sc, excerpt in detailed_exps]
            eq_md = format_formula_chunk_markdown(resolved_doc_title, eq, best_sec, explanations)
            visual_children.append(
                MarkdownChunk(
                    chunk_index=0,
                    content=eq_md,
                    page_number=eq.page_number,
                    page_end=eq.page_number,
                    section_title=best_sec,
                    heading_path=best_hpath,
                    token_count=estimate_token_count(eq_md),
                    is_table=False,
                    chunk_level="child",
                    chunk_kind="formula",
                    figure_label=eq.formula_label,
                    image_bytes=eq.png_bytes,
                )
            )

    # Strip internal `<!-- formula: ... -->` markers and enforce balanced standalone `$$...$$` invariant
    for ch in clean_children:
        if "<!--" in ch.content or "$$" in ch.content:
            ch.content = _sanitize_chunk_math_blocks(ch.content)

    # Interleave each figure/formula child right after its exact matching subsection/page child
    if visual_children:
        combined_children: list[MarkdownChunk] = []
        pending_vis = list(visual_children)
        for ch in clean_children:
            combined_children.append(ch)
            ch_top = ch.heading_path[0] if ch.heading_path else None
            matched_now = [
                vc
                for vc in pending_vis
                if vc.page_number == ch.page_number
                and (
                    (vc.section_title and vc.section_title == ch.section_title)
                    or (
                        not any(
                            c2.page_number == vc.page_number and c2.section_title == vc.section_title
                            for c2 in clean_children
                        )
                        and (vc.heading_path[0] if vc.heading_path else None) == ch_top
                    )
                )
            ]
            for vc in matched_now:
                combined_children.append(vc)
                pending_vis.remove(vc)
        combined_children.extend(pending_vis)
        clean_children = combined_children

    # ==========================================================================
    # Parent Grouping:
    #   1. Unify all front-matter before Chapter 1 into ONE `文档导读` / `Document Overview` Parent
    #   2. Strict 1-Chapter-1-Unique-Parent (NEVER split a chapter into duplicate same-named Parents!)
    #   3. Consolidate consecutive ultra-short single-child clauses/appendices (`1 范围 — 4 缩略语`)
    # ==========================================================================
    overview_label = "文档导读（摘要与前言）" if doc_lang == "zh" else "Document Overview (Abstract & Preface)"
    seen_first_main_chapter = False
    raw_buckets: list[tuple[str, list[str], list[MarkdownChunk]]] = []

    for ch in clean_children:
        raw_top = ch.heading_path[0] if ch.heading_path else None
        is_front = (
            raw_top is None
            or _FRONT_MATTER_HEADING_RE.match(raw_top)
            or (not seen_first_main_chapter and doc_title and _norm_for_bm_match(raw_top) == _norm_for_bm_match(doc_title))
        )
        if not is_front:
            seen_first_main_chapter = True
            top_key = raw_top or overview_label
        else:
            top_key = overview_label if not seen_first_main_chapter else (raw_top or overview_label)

        # Merge into existing bucket if same `top_key` (guarantees ZERO duplicate Parent titles!)
        existing_idx = next((i for i, (k, _hp, _cs) in enumerate(raw_buckets) if k == top_key), None)
        if existing_idx is not None:
            raw_buckets[existing_idx][2].append(ch)
        else:
            raw_buckets.append((top_key, [top_key], [ch]))

    # Consolidate consecutive micro single-child clauses or appendices (`len == 1` and `<= 165` semantic units)
    consolidated_buckets: list[tuple[str, list[str], list[MarkdownChunk]]] = []
    idx_b = 0
    while idx_b < len(raw_buckets):
        b_title, b_hpath, b_kids = raw_buckets[idx_b]
        b_units = sum(c.token_count for c in b_kids)
        is_micro_clause = len(b_kids) == 1 and b_units <= 165 and bool(_NUMBERED_CLAUSE_HEADING_RE.match(b_title))
        is_micro_appx = len(b_kids) == 1 and b_units <= 200 and bool(_APPENDIX_HEADING_START_RE.match(b_title))

        if is_micro_clause or is_micro_appx:
            merged_titles = [b_title]
            merged_kids = list(b_kids)
            merged_u = b_units
            j = idx_b + 1
            while j < len(raw_buckets):
                nt, _nhp, nkids = raw_buckets[j]
                nu = sum(c.token_count for c in nkids)
                same_cat = (
                    (is_micro_clause and len(nkids) == 1 and nu <= 165 and bool(_NUMBERED_CLAUSE_HEADING_RE.match(nt)))
                    or (is_micro_appx and len(nkids) == 1 and nu <= 200 and bool(_APPENDIX_HEADING_START_RE.match(nt)))
                )
                if same_cat and merged_u + nu <= 680:
                    merged_titles.append(nt)
                    merged_kids.extend(nkids)
                    merged_u += nu
                    j += 1
                else:
                    break
            if len(merged_titles) >= 2:
                group_label = f"{merged_titles[0]} — {merged_titles[-1]}"
                consolidated_buckets.append((group_label, [group_label], merged_kids))
                idx_b = j
                continue

        consolidated_buckets.append((b_title, b_hpath, b_kids))
        idx_b += 1

    # Split oversized buckets (e.g. 100-page appendices or massive multi-table chapters)
    # first by level-2 subsection, then into bounded sequential parts, strictly preserving unique parent titles.
    max_parent_chars = 28000
    max_parent_children = 32
    bounded_buckets: list[tuple[str, list[str], list[MarkdownChunk]]] = []
    used_parent_titles: set[str] = set()

    def _unique_title(base: str) -> str:
        cand = base.strip()[:220] or overview_label
        if cand not in used_parent_titles:
            used_parent_titles.add(cand)
            return cand
        n = 2
        while True:
            suffix = f"（第 {n} 段）" if doc_lang == "zh" else f" (Part {n})"
            trial = f"{cand[:220 - len(suffix)]}{suffix}"
            if trial not in used_parent_titles:
                used_parent_titles.add(trial)
                return trial
            n += 1

    def _emit_chunked_bucket(title_base: str, hpath: list[str], kids: list[MarkdownChunk]) -> None:
        total_c = sum(len(c.content or "") for c in kids)
        if total_c <= max_parent_chars and len(kids) <= max_parent_children:
            u_title = _unique_title(title_base)
            bounded_buckets.append((u_title, hpath if u_title == title_base else [*hpath[:-1], u_title], kids))
            return
        part_kids: list[MarkdownChunk] = []
        part_chars = 0
        part_num = 1
        for kid in kids:
            klen = len(kid.content or "")
            if part_kids and (part_chars + klen > max_parent_chars or len(part_kids) >= max_parent_children):
                suffix = f"（第 {part_num} 段）" if doc_lang == "zh" else f" (Part {part_num})"
                u_title = _unique_title(f"{title_base}{suffix}")
                bounded_buckets.append((u_title, [u_title], part_kids))
                part_kids = []
                part_chars = 0
                part_num += 1
            part_kids.append(kid)
            part_chars += klen
        if part_kids:
            suffix = f"（第 {part_num} 段）" if doc_lang == "zh" else f" (Part {part_num})"
            u_title = _unique_title(f"{title_base}{suffix}" if part_num > 1 else title_base)
            bounded_buckets.append((u_title, [u_title], part_kids))

    for b_title, b_hpath, b_kids in consolidated_buckets:
        total_chars = sum(len(c.content or "") for c in b_kids)
        if total_chars <= max_parent_chars and len(b_kids) <= max_parent_children:
            _emit_chunked_bucket(b_title, b_hpath, b_kids)
            continue
        # Sub-group by level-2 heading (`heading_path[1]`) when available before sequential splitting
        sub_groups: list[tuple[str, list[MarkdownChunk]]] = []
        for kid in b_kids:
            sub_key = kid.heading_path[1] if len(kid.heading_path) >= 2 and kid.heading_path[1] else b_title
            if sub_groups and sub_groups[-1][0] == sub_key:
                sub_groups[-1][1].append(kid)
            else:
                sub_groups.append((sub_key, [kid]))
        if len(sub_groups) >= 2:
            for sub_key, skids in sub_groups:
                sub_title = b_title if sub_key == b_title else f"{b_title} > {sub_key}"
                _emit_chunked_bucket(sub_title, [b_title] if sub_key == b_title else [b_title, sub_key], skids)
        else:
            _emit_chunked_bucket(b_title, b_hpath, b_kids)

    final_chunks: list[MarkdownChunk] = []

    for parent_title, parent_hpath, group in bounded_buckets:
        if not group:
            continue
        p_start = next((c.page_number for c in group if c.page_number is not None), None)
        p_end = next(
            (c.page_end or c.page_number for c in reversed(group) if (c.page_end or c.page_number) is not None),
            p_start,
        )

        parent_parts: list[str] = []
        prev_child_sec: str | None = None
        for idx_in_g, child in enumerate(group):
            if child.chunk_kind in ("figure", "formula"):
                # Keep concise figure/formula reference inside Parent chapter text without duplicating full cards
                parent_parts.append(child.content.split("\n", 1)[0].strip())
                continue
            part = child.content.strip()
            if idx_in_g > 0 and not child.is_table and child.section_title == prev_child_sec:
                part = re.sub(r"^#{1,4}\s+[^\n]+\n+", "", part).strip()
            prev_child_sec = child.section_title
            if part:
                parent_parts.append(part)
        parent_text = _sanitize_chunk_math_blocks("\n\n".join(parent_parts).strip())
        # Prevent inverted parent < child length when a bucket consists primarily of figure/formula cards
        max_child_len = max((len((c.content or "").strip()) for c in group), default=0)
        if len(parent_text) < max_child_len:
            expanded_parts: list[str] = []
            for child in group:
                part = (child.content or "").strip()
                if part:
                    expanded_parts.append(part)
            parent_text = _sanitize_chunk_math_blocks("\n\n".join(expanded_parts).strip())

        parent_idx = len(final_chunks)
        final_chunks.append(
            MarkdownChunk(
                chunk_index=parent_idx,
                content=parent_text,
                page_number=p_start,
                page_end=p_end,
                section_title=parent_title,
                heading_path=parent_hpath,
                token_count=estimate_token_count(parent_text),
                is_table=(len(group) == 1 and group[0].is_table),
                chunk_level="parent",
                parent_chunk_index=None,
                chunk_kind="table" if (len(group) == 1 and group[0].is_table) else "section",
            )
        )
        for child in group:
            final_chunks.append(
                MarkdownChunk(
                    chunk_index=len(final_chunks),
                    content=child.content,
                    page_number=child.page_number,
                    page_end=child.page_end or child.page_number,
                    section_title=child.section_title or parent_title,
                    heading_path=list(child.heading_path) or list(parent_hpath),
                    token_count=child.token_count,
                    is_table=child.is_table,
                    chunk_level="child",
                    parent_chunk_index=parent_idx,
                    chunk_kind=child.chunk_kind,
                    figure_label=child.figure_label,
                    image_bytes=child.image_bytes,
                    table_id=child.table_id,
                    table_row_range=child.table_row_range,
                )
            )

    return final_chunks

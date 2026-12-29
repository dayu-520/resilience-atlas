"""
PDF Figure Detection, High-DPI Raster+Vector Region Cropping, and In-Text Explanation Linker.

Extracts academic/report figures (`图 1` / `Fig. 1` / `Figure 1`), renders clean 2x PNG thumbnails
covering both bitmap images and vector diagrams (flowcharts, Petri nets, spatial maps, charts),
and links every figure with all body paragraphs that reference and explain it (`如图 1 所示...`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .text_cleaner import clean_inline_typography

# Match standalone Figure captions while strictly rejecting wrapped prose mentions (`图3所示`, `Figure 3, consists of...`)
# Support multi-level chapter-scoped numbering with optional spaces/dashes (`图2 - 51`, `图 2-1`, `Fig. 2.1`, `Figure A1`).
_FIG_CAPTION_PARSE_RE = re.compile(
    r"^(?:(图)\s*([A-Za-z]?\d{1,2}(?:\s*[\.\-－–—]\s*\d{1,3})?)|(Fig(?:ure)?)\.?\s*([A-Za-z]?\d{1,2}(?:\s*[\.\-－–—]\s*\d{1,3})?))\s*[\.:：]?\s*(.*)$",
    re.IGNORECASE,
)
_FIG_ID_SEP_NORM_RE = re.compile(r"\s*([.\-－–—])\s*")
_FALSE_CAPTION_TAIL_RE = re.compile(
    r"^(?:所示|表明|显示|给出|可知|可见|看出|中[，,的]|可[知得见]|和图|与图|及图|"
    r",\s+|\.\s+(?:The|This|In|As|It|We)\b|"
    r"(?:shows?|illustrates?|presents?|depicts?|demonstrates?|compares?|displays?|summarizes?|is|are|was|were|has|have|consists?|can|could)\b)",
    re.IGNORECASE,
)
_TABLE_CAPTION_START_RE = re.compile(
    r"^(?:(?:附|续)?表\s*[A-Za-z]?\d|Table\s*[A-Za-z]?\d|Tab\.?\s*[A-Za-z]?\d)",
    re.IGNORECASE,
)
_SECTION_HEADING_START_RE = re.compile(
    r"^(?:第\s*[一二三四五六七八九十百千0-9]+\s*[章节篇部]|\d+(?:\.\d+){0,3}\.?\s+\S)"
)


@dataclass
class ExtractedFigure:
    figure_id: str  # Normalized ID like `"1"`, `"2"`, `"A1"`, `"2-1"`
    figure_label: str  # Display label like `"图 2"` or `"Figure 3"`
    caption: str  # Full cleaned caption (with merged bilingual subtitle if present)
    page_number: int
    y_pos: float
    png_bytes: bytes | None = None
    bbox: tuple[float, float, float, float] | None = None
    section_heading_hint: str | None = None


def parse_figure_caption_line(text: str) -> tuple[str, str, str] | None:
    """
    If `text` is a genuine standalone figure caption, return `(fig_id, label_prefix, title_rest)`.
    Returns `None` if `text` is a body sentence mentioning a figure (`图 3 所示...`, `Figure 3, consists...`).
    """
    cleaned = clean_inline_typography(text)
    if not cleaned or len(cleaned) > 260:
        return None
    m = _FIG_CAPTION_PARSE_RE.match(cleaned)
    if not m:
        return None
    is_cn = bool(m.group(1))
    raw_fig_id = (m.group(2) if is_cn else m.group(4)) or ""
    fig_id = _FIG_ID_SEP_NORM_RE.sub(
        lambda sm: "." if sm.group(1) == "." else "-",
        raw_fig_id.strip(),
    )
    rest = (m.group(5) or "").strip()
    if not fig_id:
        return None
    if rest and _FALSE_CAPTION_TAIL_RE.match(rest):
        return None
    # A caption with no title text at all (`图 1`) is valid only if short standalone; caller merges next line if needed
    label = f"图 {fig_id}" if is_cn else f"Figure {fig_id}"
    return fig_id, label, rest


def _rect_union(rects: list[tuple[float, float, float, float]]) -> tuple[float, float, float, float]:
    return (
        min(r[0] for r in rects),
        min(r[1] for r in rects),
        max(r[2] for r in rects),
        max(r[3] for r in rects),
    )


def _horiz_overlap_ratio(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    inter = min(a[2], b[2]) - max(a[0], b[0])
    if inter <= 0:
        return 0.0
    min_w = max(1.0, min(a[2] - a[0], b[2] - b[0]))
    return inter / min_w


def extract_figures_from_pdf_page(
    page,
    pdict: dict,
    page_num: int,
    table_bboxes: list[tuple[float, float, float, float]],
    *,
    doc_lang: str = "zh",
) -> list[ExtractedFigure]:
    """
    Locate figure captions on a PyMuPDF `page` and crop each figure's visual region (raster + vector) as 2x PNG.
    """
    try:
        import pymupdf as fitz
    except ImportError:  # pragma: no cover
        import fitz  # type: ignore[no-redef]

    page_rect = page.rect
    page_w, page_h = float(page_rect.width), float(page_rect.height)
    if page_w <= 0 or page_h <= 0:
        return []

    # 1. Gather raw text lines in reading order to detect standalone figure captions (and multi-line/bilingual continuations)
    raw_lines: list[tuple[tuple[float, float, float, float], str, float]] = []
    for blk in pdict.get("blocks") or []:
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines") or []:
            spans = ln.get("spans") or []
            if not spans:
                continue
            txt = clean_inline_typography("".join(str(s.get("text") or "") for s in spans))
            if not txt:
                continue
            bb = tuple(float(v) for v in ln.get("bbox", (0, 0, 0, 0)))
            sz = float(spans[0].get("size") or 9.5)
            raw_lines.append((bb, txt, sz))  # type: ignore[arg-type]

    if not raw_lines:
        return []

    raw_lines.sort(key=lambda item: (round(item[0][1] / 4.0), item[0][0]))

    # Merge horizontally split caption tokens on the same visual y-band (`图 1` + `低空起降设施...`)
    merged_lines: list[tuple[tuple[float, float, float, float], str, float]] = []
    for bb, txt, sz in raw_lines:
        if merged_lines:
            p_bb, p_txt, p_sz = merged_lines[-1]
            p_yc = (p_bb[1] + p_bb[3]) * 0.5
            c_yc = (bb[1] + bb[3]) * 0.5
            if abs(c_yc - p_yc) <= max(4.5, p_sz * 0.55) and -6.0 <= (bb[0] - p_bb[2]) <= 42.0:
                comb_bb = (min(p_bb[0], bb[0]), min(p_bb[1], bb[1]), max(p_bb[2], bb[2]), max(p_bb[3], bb[3]))
                merged_lines[-1] = (comb_bb, clean_inline_typography(f"{p_txt} {txt}"), max(p_sz, sz))
                continue
        merged_lines.append((bb, txt, sz))

    # Identify caption blocks (merging wrapped 2nd caption line & immediate English `Fig. N` subtitle)
    caption_entries: list[tuple[str, str, str, tuple[float, float, float, float]]] = []
    idx = 0
    seen_fig_ids: set[str] = set()
    while idx < len(merged_lines):
        bb, txt, sz = merged_lines[idx]
        # Skip running header/footer bands
        if bb[1] < page_h * 0.05 or bb[3] > page_h * 0.95:
            idx += 1
            continue
        parsed = parse_figure_caption_line(txt)
        if parsed is None:
            idx += 1
            continue

        fig_id, fig_label, title_rest = parsed
        cap_bb = bb
        cap_parts = [f"{fig_label} {title_rest}".strip()]

        # Check immediate next 1-3 lines for wrapped caption continuation or bilingual `Fig. N` subtitle
        look = idx + 1
        merged_bilingual = False
        while look < min(len(merged_lines), idx + 4):
            n_bb, n_txt, n_sz = merged_lines[look]
            dy = n_bb[1] - cap_bb[3]
            if dy < -3.0 or dy > max(18.0, sz * 1.9):
                break
            if abs(((n_bb[0] + n_bb[2]) * 0.5) - ((cap_bb[0] + cap_bb[2]) * 0.5)) > page_w * 0.30:
                break
            # Strictly never swallow an adjacent table caption, section heading, or table-interior line!
            if _TABLE_CAPTION_START_RE.match(n_txt) or _SECTION_HEADING_START_RE.match(n_txt):
                break
            if any(
                n_bb[0] >= tb[0] - 4 and n_bb[2] <= tb[2] + 4 and n_bb[1] >= tb[1] - 4 and n_bb[3] <= tb[3] + 4
                for tb in table_bboxes
            ):
                break
            n_parsed = parse_figure_caption_line(n_txt)
            if n_parsed is not None:
                if n_parsed[0].upper() == fig_id.upper():
                    # Bilingual companion caption (`Fig. 2 ...` right below `图 2 ...`)
                    if doc_lang == "zh" and n_parsed[1].startswith("Figure") and n_parsed[2]:
                        cap_parts.append(f"（Fig. {fig_id} {n_parsed[2]}）")
                    elif n_parsed[2]:
                        cap_parts.append(n_parsed[2])
                    cap_bb = _rect_union([cap_bb, n_bb])
                    merged_bilingual = True
                    look += 1
                    continue
                break
            # After merging a bilingual subtitle (`Fig. N ...`), only allow wrapping if it's purely Latin continuation
            if merged_bilingual and any("\u4e00" <= ch <= "\u9fff" for ch in n_txt):
                break
            # Wrapped continuation of a multi-line caption (same small caption font, short width, not body prose)
            if abs(n_sz - sz) <= 0.8 and len(n_txt) <= 85 and not title_rest.endswith(("。", ".")):
                cap_parts.append(n_txt)
                title_rest = n_txt
                cap_bb = _rect_union([cap_bb, n_bb])
                look += 1
                continue
            break

        full_caption = clean_inline_typography(" ".join(cap_parts))
        # Deduplicate same figure ID on the same page (e.g. if Chinese & English were separated)
        norm_id = fig_id.upper()
        if norm_id not in seen_fig_ids and len(full_caption) >= 4:
            seen_fig_ids.add(norm_id)
            caption_entries.append((fig_id, fig_label, full_caption, cap_bb))
        idx = look

    if not caption_entries:
        return []

    # 2. Collect visual graphic boxes (raster images + vector drawings) on this page
    graphic_rects: list[tuple[float, float, float, float]] = []
    try:
        for img_info in page.get_image_info(xrefs=True) or []:
            ibb = tuple(float(v) for v in img_info.get("bbox", (0, 0, 0, 0)))
            iw, ih = ibb[2] - ibb[0], ibb[3] - ibb[1]
            if iw >= 32 and ih >= 24 and not (iw > page_w * 0.94 and ih > page_h * 0.92):
                graphic_rects.append(ibb)  # type: ignore[arg-type]
    except Exception:
        pass

    try:
        for drw in page.get_drawings() or []:
            r = drw.get("rect")
            if not r:
                continue
            dbb = (float(r.x0), float(r.y0), float(r.x1), float(r.y1))
            dw, dh = dbb[2] - dbb[0], dbb[3] - dbb[1]
            # Ignore page border frames, running header rules, and tiny dots
            if dbb[1] < page_h * 0.055 or dbb[3] > page_h * 0.94:
                continue
            if dw > page_w * 0.93 and dh > page_h * 0.90:
                continue
            if dw < 3.0 and dh < 3.0:
                continue
            # Ignore table grid lines
            if any(
                dbb[0] >= tb[0] - 4 and dbb[2] <= tb[2] + 4 and dbb[1] >= tb[1] - 4 and dbb[3] <= tb[3] + 4
                for tb in table_bboxes
            ):
                continue
            graphic_rects.append(dbb)
    except Exception:
        pass

    # Identify long body prose lines (width >= 150pt and not overlapping graphics) to bound figure vertical extent
    prose_barriers = [
        bb
        for bb, txt, sz in merged_lines
        if (bb[2] - bb[0]) >= min(155.0, page_w * 0.26)
        and len(txt) >= 20
        and parse_figure_caption_line(txt) is None
        and bb[1] >= page_h * 0.06
        and bb[3] <= page_h * 0.93
    ]

    # Identify table caption lines below figures so figure crops never spill downward into an adjacent table
    table_caption_bbs = [
        bb
        for bb, txt, _sz in merged_lines
        if _TABLE_CAPTION_START_RE.match(txt)
    ]

    extracted: list[ExtractedFigure] = []
    prev_cap_bottom = page_h * 0.06

    for fig_id, fig_label, full_caption, cap_bb in caption_entries:
        cap_xc = (cap_bb[0] + cap_bb[2]) * 0.5
        # Determine horizontal search zone (single column vs full page width)
        if (cap_bb[2] - cap_bb[0]) >= page_w * 0.45 or (page_w * 0.32 <= cap_xc <= page_w * 0.68):
            zone_x0, zone_x1 = page_w * 0.05, page_w * 0.95
        elif cap_xc < page_w * 0.5:
            zone_x0, zone_x1 = page_w * 0.05, page_w * 0.54
        else:
            zone_x0, zone_x1 = page_w * 0.46, page_w * 0.95

        # Find nearest long prose paragraph or table ABOVE caption in the same horizontal zone
        upper_bound = max(page_h * 0.055, prev_cap_bottom if prev_cap_bottom < cap_bb[1] - 40 else page_h * 0.055)
        for pb in prose_barriers + table_bboxes:
            if pb[3] <= cap_bb[1] - 4.0 and _horiz_overlap_ratio(pb, (zone_x0, 0, zone_x1, 10)) >= 0.35:
                # Only treat as barrier if it's genuinely prose (not short axis/node labels inside a vector flowchart!)
                if pb in table_bboxes or (pb[2] - pb[0]) >= (zone_x1 - zone_x0) * 0.68:
                    if pb[3] > upper_bound and pb[3] < cap_bb[1] - 35.0:
                        upper_bound = pb[3]

        # Find nearest lower barrier (adjacent table caption or table box BELOW this figure caption)
        lower_barrier = page_h * 0.95
        for lb in table_caption_bbs + table_bboxes:
            if lb[1] >= cap_bb[3] - 2.0 and _horiz_overlap_ratio(lb, (zone_x0, 0, zone_x1, 10)) >= 0.25:
                lower_barrier = min(lower_barrier, lb[1] - 2.0)

        # Collect graphics inside `[upper_bound - 6, cap_bb[1] + 8]` horizontally overlapping `[zone_x0, zone_x1]`
        cand_graphics = [
            gr
            for gr in graphic_rects
            if gr[3] >= upper_bound - 6.0
            and gr[1] <= cap_bb[1] + 8.0
            and gr[3] <= lower_barrier
            and gr[2] >= zone_x0
            and gr[0] <= zone_x1
        ]

        if cand_graphics:
            gu = _rect_union(cand_graphics)
            # Also include diagram node/axis text labels sitting inside the graphic vertical band
            diag_texts = [
                bb
                for bb, _t, _s in merged_lines
                if bb[1] >= gu[1] - 14.0
                and bb[3] <= cap_bb[1] + 2.0
                and bb[0] >= zone_x0 - 8.0
                and bb[2] <= zone_x1 + 8.0
            ]
            crop_box = _rect_union([gu, cap_bb, *diag_texts])
        else:
            # Fallback if figure caption was placed ABOVE the figure or graphics were XObject forms:
            below_graphics = [
                gr
                for gr in graphic_rects
                if gr[1] >= cap_bb[3] - 6.0
                and gr[3] <= min(page_h * 0.93, lower_barrier, cap_bb[3] + page_h * 0.45)
                and gr[2] >= zone_x0
                and gr[0] <= zone_x1
            ]
            if below_graphics:
                crop_box = _rect_union([cap_bb, *below_graphics])
            else:
                top_y = max(upper_bound, cap_bb[1] - min(240.0, page_h * 0.32))
                crop_box = (zone_x0, top_y, zone_x1, cap_bb[3])

        # Pad slightly and clamp to page bounds (never spilling past lower_barrier into a table below!)
        pad = 8.0
        x0 = max(0.0, crop_box[0] - pad)
        y0 = max(0.0, crop_box[1] - pad)
        x1 = min(page_w, crop_box[2] + pad)
        y1 = min(page_h, lower_barrier, max(crop_box[3], cap_bb[3]) + pad)
        if y1 < cap_bb[3] + 2.0:
            y1 = min(page_h, cap_bb[3] + 2.0)

        png_data: bytes | None = None
        if (x1 - x0) >= 70.0 and (y1 - y0) >= 45.0:
            try:
                clip = fitz.Rect(x0, y0, x1, y1)
                pix = page.get_pixmap(matrix=fitz.Matrix(2.0, 2.0), clip=clip, alpha=False)
                png_data = pix.tobytes("png")
            except Exception:
                png_data = None

        extracted.append(
            ExtractedFigure(
                figure_id=fig_id,
                figure_label=fig_label,
                caption=full_caption,
                page_number=page_num,
                y_pos=cap_bb[1],
                png_bytes=png_data,
                bbox=(x0, y0, x1, y1),
            )
        )
        prev_cap_bottom = y1

    return extracted


def find_in_text_figure_explanations_detailed(
    fig_id: str,
    prose_blocks: list[tuple[int | None, list[str], str | None, str]],
    *,
    max_excerpts: int = 3,
    max_total_chars: int = 900,
) -> list[tuple[int | None, list[str], str | None, str]]:
    """
    Search all `(page_number, heading_path, section_path, paragraph_text)` blocks in the document for
    paragraphs that explicitly reference and explain `图 <fig_id>` / `Fig. <fig_id>` / `Figure <fig_id>`.
    Preserves exact `(heading_path, section_path)` so figures can inherit their true discussion section
    even when a page starts mid-previous-section or floats a figure to the top of a page.
    """
    escaped = re.sub(r"\\([.\-])", r"\\s*[\-－–—.]\\s*", re.escape(fig_id))
    mention_re = re.compile(
        rf"(?:(?:如图|见图|由图|从图|图)\s*{escaped}(?![0-9\.\-])|\bFig(?:ure)?s?\.?\s*{escaped}(?![0-9\.\-]))",
        re.IGNORECASE,
    )

    matches: list[tuple[int, int | None, list[str], str | None, str]] = []
    for pno, hpath, sec, txt in prose_blocks:
        st = txt.strip()
        if not st or len(st) < 22:
            continue
        # Skip the standalone caption line itself
        if parse_figure_caption_line(st) is not None and len(st) <= 180:
            continue
        if mention_re.search(st):
            priority = 2 if re.search(
                r"(?:所示|表明|显示|可以看出|可知|构建|流程|架构|展示|shows?|illustrates?|depicts?|represents?|architecture|flowchart)",
                st,
                re.IGNORECASE,
            ) else 1
            matches.append((priority, pno, list(hpath), sec, st))

    matches.sort(key=lambda item: (-item[0], item[1] or 9999))
    picked: list[tuple[int | None, list[str], str | None, str]] = []
    used_chars = 0
    seen_texts: set[str] = set()

    for _prio, pno, hpath, sec, st in matches:
        key = st[:80]
        if key in seen_texts:
            continue
        seen_texts.add(key)
        excerpt = st if len(st) <= 420 else (st[:415].rstrip() + "…")
        if picked and used_chars + len(excerpt) > max_total_chars:
            break
        picked.append((pno, hpath, sec, excerpt))
        used_chars += len(excerpt)
        if len(picked) >= max_excerpts:
            break

    return picked


def find_in_text_figure_explanations(
    fig_id: str,
    prose_blocks: list[tuple[int | None, str | None, str]],
    *,
    max_excerpts: int = 3,
    max_total_chars: int = 900,
) -> list[tuple[int | None, str]]:
    """Backward-compatible wrapper returning `(page_number, excerpt)` pairs."""
    detailed = find_in_text_figure_explanations_detailed(
        fig_id,
        [(pno, [], sec, txt) for pno, sec, txt in prose_blocks],
        max_excerpts=max_excerpts,
        max_total_chars=max_total_chars,
    )
    return [(pno, excerpt) for pno, _hpath, _sec, excerpt in detailed]


def format_figure_chunk_markdown(
    doc_title: str,
    fig: ExtractedFigure,
    section_path: str | None,
    explanations: list[tuple[int | None, str]],
) -> str:
    """Build a semantically rich, self-contained Figure Child Chunk for BM25 + Vector retrieval & Q&A."""
    lines = [
        f"### [插图索引] {fig.caption}",
        f"- **所属文献**：《{doc_title}》",
        f"- **图号与位置**：{fig.figure_label}（第 {fig.page_number} 页"
        + (f" · 章节：{section_path}）" if section_path else "）"),
    ]
    if explanations:
        lines.append("- **原文对该图的解释与分析**：")
        for idx, (exp_page, exp_text) in enumerate(explanations, start=1):
            p_tag = f"（P.{exp_page}）" if exp_page else ""
            lines.append(f"  {idx}. {p_tag}{exp_text}")
    else:
        lines.append(f"- **图表说明**：该图位于《{doc_title}》第 {fig.page_number} 页，展示「{fig.caption}」。")
    return "\n".join(lines)

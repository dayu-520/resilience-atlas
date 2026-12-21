from __future__ import annotations

import pymupdf

from app.services.figure_extractor import ExtractedFigure, extract_figures_from_pdf_page
from app.services.formula_parser import (
    ExtractedFormula,
    _normalize_multiline_latex,
    decode_symbol_pua_text,
    extract_formulas_from_pdf_page,
)
from app.services.markdown_converter import chunk_standard_markdown


def test_figure_section_attribution_fixes_multi_section_pages():
    """Figures placed under a new section starting mid-page must inherit that section (3.3 / 5.2.2),
    never the trailing section from the top of the same page (3.2 / 5.2.1)."""
    md_zh = (
        "<!-- page: 11 -->\n\n"
        "## 3 案例分析\n\n"
        "### 3.2 求解结果与算法比较\n\n"
        "算法在收敛速度与解质量方面表现稳定。\n\n"
        "<!-- page: 12 -->\n\n"
        "标值下降0.59%，配对差异不显著，两类偏好的协同有助于提高方案质量。\n\n"
        "### 3.3 参数敏感性与规划含义\n\n"
        "为考察规划结果对关键参数的响应，开展单因素三水平敏感性分析。图4展示主要参数对覆盖率的影响，六类参数结果见表4。\n\n"
        "图4主要规划参数对货运需求覆盖率的影响（Fig. 4 Effects of key planning parameters）\n\n"
        "敏感性结果表明，扩大设施规模和服务半径均能提高货运需求覆盖率。\n"
    )
    fig4 = ExtractedFigure(
        figure_id="4",
        figure_label="图 4",
        caption="图 4 主要规划参数对货运需求覆盖率的影响",
        page_number=12,
        y_pos=320.0,
        png_bytes=b"png",
    )
    chunks_zh = chunk_standard_markdown(md_zh, doc_type="paper", figures=[fig4], doc_title="低空选址研究")
    fig_chunks_zh = [c for c in chunks_zh if c.chunk_kind == "figure"]
    assert len(fig_chunks_zh) == 1
    assert fig_chunks_zh[0].section_title == "3 案例分析 > 3.3 参数敏感性与规划含义"
    assert "3.3 参数敏感性与规划含义" in fig_chunks_zh[0].content
    assert "3.2 求解结果与算法比较" not in fig_chunks_zh[0].content

    md_en = (
        "<!-- page: 22 -->\n\n"
        "## 5. Case Study\n\n"
        "### 5.2. Preliminary Screening of Candidate Vertiport Locations\n\n"
        "#### 5.2.1. Customizing the Evaluation Index System for Shenzhen\n\n"
        "Initial candidate sites were filtered according to land availability.\n\n"
        "<!-- page: 23 -->\n\n"
        "relatively distant locations from key residential zones present challenges.\n\n"
        "#### 5.2.2. Sensitivity to Evaluation Grade Adjustments\n\n"
        "As shown in Figure 15, the Modular Grading Evaluation Index System is organized around three core modules.\n\n"
        "Figure 15. Schematic diagram of Modular Grading Evaluation Index System.\n"
    )
    fig15 = ExtractedFigure(
        figure_id="15",
        figure_label="Figure 15",
        caption="Figure 15. Schematic diagram of Modular Grading Evaluation Index System.",
        page_number=23,
        y_pos=380.0,
        png_bytes=b"png",
    )
    chunks_en = chunk_standard_markdown(md_en, doc_type="paper", figures=[fig15], doc_title="Vertiport Study")
    fig_chunks_en = [c for c in chunks_en if c.chunk_kind == "figure"]
    assert len(fig_chunks_en) == 1
    assert fig_chunks_en[0].section_title is not None
    assert "5.2.2. Sensitivity to Evaluation Grade Adjustments" in fig_chunks_en[0].section_title
    assert "5.2.1" not in fig_chunks_en[0].section_title


def test_figure_caption_and_crop_never_swallow_adjacent_table():
    """A figure immediately followed by `表 4 ...` must stop its caption and crop box strictly above the table."""
    with pymupdf.open() as doc:
        page = doc.new_page(width=595, height=842)
        # Draw vector chart above caption
        page.draw_rect(pymupdf.Rect(90, 120, 500, 260))
        page.draw_line((110, 240), (480, 140))
        page.insert_text((170, 280), "图 4 主要规划参数对货运需求覆盖率的影响", fontsize=9, fontname="china-s")
        page.insert_text((160, 294), "Fig. 4 Effects of key planning parameters", fontsize=9)
        # Immediately below: table caption + table
        page.insert_text((210, 312), "表 4 关键参数敏感性结果", fontsize=9, fontname="china-s")
        page.insert_text((190, 326), "Table 4 Sensitivity results", fontsize=9)
        page.draw_rect(pymupdf.Rect(90, 336, 500, 440))

        figs = extract_figures_from_pdf_page(
            page,
            page.get_text("dict"),
            page_num=12,
            table_bboxes=[(90.0, 336.0, 500.0, 440.0)],
            doc_lang="zh",
        )
        assert len(figs) == 1
        fig = figs[0]
        assert "表 4" not in fig.caption and "Table 4" not in fig.caption
        assert fig.bbox is not None
        assert fig.bbox[3] <= 312.0


def test_symbol_pua_decoding_and_multiline_latex_normalization():
    raw = "\uf0e5 \uf077i uij \uf02d \uf061s \uf0b3 0, \uf022 i \uf0ce I"
    decoded = decode_symbol_pua_text(raw)
    assert decoded == "∑ ωi uij − αs ≥ 0, ∀ i ∈ I"

    multi = r"\sum_{j\in J} u_{ij} \le 1 \\ u_{ij} \le x_j \tag{4}"
    norm = _normalize_multiline_latex(multi)
    assert norm.startswith("\\begin{gathered}")
    assert norm.endswith("\\end{gathered} \\tag{4}")


def test_formula_extraction_and_structured_formula_chunk():
    """Numbered display equation on a PDF page is detected, cropped to PNG, and turned into a `formula` chunk."""
    with pymupdf.open() as doc:
        page = doc.new_page(width=595, height=842)
        page.insert_text((85, 110), "1.3 固定规模两级设施选址模型", fontsize=11, fontname="china-s")
        page.insert_text(
            (85, 132),
            "在给定两级设施建设规模的条件下，综合考虑需求覆盖与建设成本，目标函数为：",
            fontsize=10,
            fontname="china-s",
        )
        # Display equation with math operators + right-aligned tag `(3)`
        page.insert_text((210, 175), "max Z = ∑ ω_i u_ij − α_s ∑ c_j x_j", fontsize=10, fontname="china-s")
        page.insert_text((495, 175), "(3)", fontsize=10)
        page.insert_text(
            (85, 215),
            "式中，Z 为综合目标值，c_j 为候选位置建设成本代理值。",
            fontsize=10,
            fontname="china-s",
        )

        eqs = extract_formulas_from_pdf_page(
            page,
            page.get_text("dict"),
            page_num=5,
            table_bboxes=[],
            figure_bboxes=[],
            doc_lang="zh",
            transcribe_vlm=False,
        )
        assert len(eqs) == 1
        eq = eqs[0]
        assert eq.formula_id == "3"
        assert eq.formula_label == "式 (3)"
        assert eq.png_bytes is not None and len(eq.png_bytes) > 200
        assert eq.bbox[1] > 135.0 and eq.bbox[3] < 210.0

    # Verify structured formula child chunk creation & accurate section attribution
    eq_with_latex = ExtractedFormula(
        formula_id="3",
        formula_label="式 (3)",
        page_number=5,
        bbox=(200.0, 160.0, 515.0, 190.0),
        y_pos=160.0,
        latex=r"\max Z = \sum_{i \in I} \omega_i u_{ij} \tag{3}",
        png_bytes=b"pngdata",
    )
    md = (
        "<!-- page: 5 -->\n\n"
        "## 1 问题描述与模型构建\n\n"
        "### 1.3 固定规模两级设施选址模型\n\n"
        "目标函数为：\n\n"
        "<!-- formula: 3 -->\n"
        "$$\n\\max Z = \\sum_{i \\in I} \\omega_i u_{ij} \\tag{3}\n$$\n\n"
        "式中，Z 为综合目标值，c_j 为建设成本代理值。\n"
    )
    chunks = chunk_standard_markdown(md, doc_type="paper", formulas=[eq_with_latex], doc_title="低空选址研究")
    f_chunks = [c for c in chunks if c.chunk_kind == "formula"]
    assert len(f_chunks) == 1
    fc = f_chunks[0]
    assert fc.figure_label == "式 (3)"
    assert fc.section_title == "1 问题描述与模型构建 > 1.3 固定规模两级设施选址模型"
    assert fc.image_bytes == b"pngdata"
    assert r"\max Z = \sum_{i \in I}" in fc.content
    assert "式中，Z 为综合目标值" in fc.content


def test_math_blocks_never_get_sliced_by_overlap_or_glued_across_pages():
    """Systemic invariant: across long multi-page sections with multiple display equations and chunk overlap,
    EVERY emitted chunk (child & parent) must have balanced (even) `$$` delimiters on standalone lines,
    zero glued `$$prose` lines, and zero leaked `<!-- formula: ... -->` comments."""
    long_intro = "。".join(f"候选位置指标计算说明第{i}条满足空间约束与敏感设施距离要求" for i in range(1, 14)) + "。"
    long_mid = "。".join(f"一级枢纽候选位置在空间内按间距生成初始点并统计第{i}项区域指标" for i in range(1, 14)) + "。"
    md = (
        "<!-- page: 6 -->\n\n"
        "## 2 两级候选设施构建与协同选址方法\n\n"
        "### 2.3 两级候选起降设施差异化构建\n\n"
        f"{long_intro}\n\n"
        "<!-- formula: 7 -->\n"
        "$$\n\\phi_j = 0.75 D_{j,\\text{cov}} + 0.25 D_{j,\\text{own}} - 0.35 \\rho_j \\tag{7}\n$$\n\n"
        f"{long_mid}\n\n"
        "<!-- formula: 8 -->\n"
        "$$\n\\eta_k = 0.70 D_{k,\\text{reg}} + 0.30 L_k - 0.30 \\rho_k \\tag{8}\n$$\n\n"
        "<!-- page: 7 -->\n\n"
        "η 为一级枢纽候选位置 k 的排序得分；式中，D_k,reg、L_k 和 ρ_k 分别为 6 km 范围区域需求、可连接数量与敏感惩罚。\n\n"
        f"{long_intro}\n"
    )
    chunks = chunk_standard_markdown(md, doc_type="paper", chunk_size=500, chunk_overlap=140, doc_title="选址研究")
    assert chunks
    for ch in chunks:
        assert "<!-- formula" not in ch.content and "<! -- formula" not in ch.content
        if "$$" in ch.content:
            assert ch.content.count("$$") % 2 == 0, f"Odd $$ count in {ch.chunk_level}/{ch.chunk_kind}: {ch.content}"
            for ln in ch.content.splitlines():
                st = ln.strip()
                if "$$" in st:
                    assert st == "$$", f"Glued $$ line found: {st!r}"


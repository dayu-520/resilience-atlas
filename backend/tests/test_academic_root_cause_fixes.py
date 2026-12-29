from __future__ import annotations

from app.rag.graph import _strip_inline_paper_ref_brackets
from app.rag.query_plan import build_query_plan
from app.services.bibliometrics import _extract_candidate_terms_from_corpus, _scrub_text_for_term_extraction
from app.services.figure_extractor import (
    find_in_text_figure_explanations_detailed,
    parse_figure_caption_line,
)
from app.services.markdown_converter import (
    _is_valid_title_candidate,
    chunk_standard_markdown,
)
from app.services.pdf_tables import (
    _parse_wrapped_three_line_grid,
    _table_looks_like_prose_or_garbled,
)
from app.services.text_cleaner import has_exotic_script_mojibake


def test_multiline_and_spaced_hyphen_figure_labels_preserved() -> None:
    parsed = parse_figure_caption_line("图2 - 51 五一期间城市中心区商业街（天津）")
    assert parsed is not None
    fig_id, label, rest = parsed
    assert fig_id == "2-51"
    assert label == "图 2-51"
    assert "五一期间" in rest

    parsed2 = parse_figure_caption_line("图2- 1 城市中心区概念框架")
    assert parsed2 is not None
    assert parsed2[0] == "2-1"
    assert parsed2[1] == "图 2-1"

    parsed_en = parse_figure_caption_line("Fig. 2.1 Spatial distribution of vertiports")
    assert parsed_en is not None
    assert parsed_en[0] == "2.1"
    assert parsed_en[1] == "Figure 2.1"

    hits = find_in_text_figure_explanations_detailed(
        "2-51",
        [(45, ["第二章"], "第二章", "如图 2 - 51 所示，高密度商业街在节假日存在显著人流聚集风险。")],
    )
    assert len(hits) == 1
    assert hits[0][0] == 45


def test_long_english_title_valid_and_journal_masthead_rejected() -> None:
    long_title = (
        "A GIS-based framework for identifying isolated communities and "
        "population-level accessibility assessment under compound multi-hazard conditions"
    )
    assert len(long_title) > 120
    assert _is_valid_title_candidate(long_title) is True
    assert _is_valid_title_candidate("Transportation Research Part E") is False
    assert _is_valid_title_candidate("Journal of Urban Planning and Development") is False


def test_exotic_script_mojibake_detection_and_prose_pseudo_table_rejection() -> None:
    garbled = "3 ፬Ռ᮳ᬗ ᏹՌ ᰑ ᰑ᭵ ԍ ហጺ᜻ѳ ᯛ ѹ ݀ እᬬ˄ᯨ យӑ"
    assert has_exotic_script_mojibake(garbled) is True
    assert has_exotic_script_mojibake("城市低空垂直起降场规划与多灾种应急响应（2026年）") is False
    assert has_exotic_script_mojibake("Urban Air Mobility vertiport placement with GIS-MCDM.") is False

    # Garbled table rejected
    assert _table_looks_like_prose_or_garbled(
        ("3 ፬Ռ᮳ᬗ ᏹՌ", "ᰑ ᰑ᭵ ԍ", "ហጺ᜻ѳ"),
        (("ᯛ ѹ ݀", "እᬬ˄ᯨ", "យӑ"),),
    ) is True

    # Pseudo-table swallowing figure caption / prose paragraph in header rejected
    prose_header = (
        "自由空域（有人机和无人机融合运行）图17 自由空域结构概念。"
        "城市低空环境复杂性与UAM多机型高密度运行需求推动了空域结构设计向多元化发展。",
        "指标说明",
    )
    assert _table_looks_like_prose_or_garbled(prose_header, (("数据1", "数据2"),)) is True

    # Legitimate academic comparison table passes
    assert _table_looks_like_prose_or_garbled(
        ("设施等级", "服务场景", "规划管控"),
        (("一级枢纽", "城际出行、应急救援", "点位与用地控制"), ("二级起降点", "区域物流、医疗配送", "弹性预留")),
    ) is False


def test_wrapped_three_line_table_recovery() -> None:
    header_bands = [
        [
            ((40.0, 100.0, 95.0, 112.0), "节点类型"),
            ((140.0, 100.0, 220.0, 112.0), "主要功能"),
            ((310.0, 100.0, 390.0, 112.0), "典型选址"),
        ]
    ]
    # Simulate wrapped Chinese prose cells where continuation lines only occupy columns 1 & 2 (len < width)
    body = [
        [
            ((40.0, 120.0, 110.0, 132.0), "综合性交通枢纽"),
            ((135.0, 120.0, 290.0, 132.0), "大型eVTOL起降与客货"),
            ((305.0, 120.0, 440.0, 132.0), "大型机场、高铁站、"),
        ],
        [
            ((135.0, 134.0, 210.0, 146.0), "中转集散"),
            ((305.0, 134.0, 395.0, 146.0), "城市副中心"),
        ],
        [
            ((40.0, 154.0, 105.0, 166.0), "末端起降点"),
            ((135.0, 154.0, 285.0, 166.0), "社区即时配送与医疗应急"),
            ((305.0, 154.0, 430.0, 166.0), "医院屋顶、社区广场"),
        ],
    ]
    tbl = _parse_wrapped_three_line_grid(
        page_number=3,
        bbox=(36.0, 96.0, 460.0, 172.0),
        header_bands=header_bands,
        body=body,
        minimum_rows=2,
        page_dict={"blocks": []},
    )
    assert tbl is not None
    assert tbl.columns == ("节点类型", "主要功能", "典型选址")
    assert len(tbl.rows) == 2
    assert tbl.rows[0][0] == "综合性交通枢纽"
    assert "中转集散" in tbl.rows[0][1]
    assert "城市副中心" in tbl.rows[0][2]


def test_oversized_parent_chapter_splits_into_unique_bounded_parents() -> None:
    blocks = ["<!-- page: 1 -->\n\n## Appendix A\n"]
    for i in range(1, 55):
        blocks.append(f"### A.{i} Experiment Batch {i}\n\n" + ("Vertiport siting evaluation matrix data. " * 25))
    md = "\n\n".join(blocks)
    chunks = chunk_standard_markdown(md, doc_type="paper", doc_title="Test Thesis")
    parents = [c for c in chunks if c.chunk_level == "parent"]
    children = [c for c in chunks if c.chunk_level == "child"]

    assert len(parents) >= 2
    parent_titles = [p.section_title for p in parents]
    assert len(parent_titles) == len(set(parent_titles))  # zero duplicate parent titles
    assert max(len(p.content) for p in parents) <= 32000
    parent_indices = {p.chunk_index for p in parents}
    assert all(ch.parent_chunk_index in parent_indices for ch in children)


def test_bibliometrics_scrubs_rag_templates_and_preposition_fragments() -> None:
    sample_chunks = [
        (
            "c1",
            "d1",
            "### [插图索引] 图1 城市空间框架\n- **所属文献**：《测试》\n- **图表说明**：用于城市低空经济规划。\n"
            "低空空域和垂直起降场规划服务于城市发展与低空经济。",
        ),
        (
            "c2",
            "d2",
            "图表说明：本节讨论用于城市空间布局的低空空域管理与垂直起降场规划。",
        ),
    ]
    scrubbed = _scrub_text_for_term_extraction(sample_chunks[0][2])
    assert "图表说明" not in scrubbed
    assert "插图索引" not in scrubbed

    terms, _ = _extract_candidate_terms_from_corpus(sample_chunks, seed_entities=[], top_n=20, min_freq=1)
    labels = {t["term"] for t in terms}
    assert "图表说明" not in labels
    assert "于城市" not in labels
    assert "插图索引" not in labels


def test_query_plan_splits_pre_subject_cities_and_dual_domain_subjects() -> None:
    q4 = "文献中针对成都市、杭州市或长株潭都市圈的低空起降设施布局规划，提出了哪些分级分类框架、选址评价因子或量化约束条件？"
    p4 = build_query_plan(q4)
    joined_subs4 = " || ".join(p4.subqueries[1:])
    assert "成都市" in joined_subs4 and "低空起降设施布局规划" in joined_subs4
    assert "杭州市" in joined_subs4
    assert "长株潭都市圈" in joined_subs4

    q3 = "面向多灾种或高密度城市中心区的应急救援场景，立体化防灾空间体系和低空应急救援设施是如何实现空地协同或资源配置的？"
    p3 = build_query_plan(q3)
    assert len(p3.subqueries) >= 3
    joined_subs3 = " || ".join(p3.subqueries[1:])
    assert "立体化防灾空间体系" in joined_subs3
    assert "低空应急救援设施" in joined_subs3


def test_strip_inline_paper_ref_brackets_for_small_llm_safety() -> None:
    raw = (
        "Rahman 等[45]与吴志强等人[37]提出选址模型[51－53]，"
        "p中值模型侧重成本最小化[30，28，54]，并参考设计指南[19]。"
        "此外保留合法证据引用[2]与正常数值区间如 $[0, 1]$。"
    )
    cleaned = _strip_inline_paper_ref_brackets(raw, max_evidence_idx=8)
    assert "[45]" not in cleaned
    assert "[37]" not in cleaned
    assert "[51－53]" not in cleaned
    assert "[30，28，54]" not in cleaned
    assert "[19]" not in cleaned
    assert "Rahman 等" in cleaned
    assert "吴志强等人" in cleaned
    assert "$[0, 1]$" in cleaned
    assert "[2]" in cleaned

import uuid

import pytest

from app.llm import ChatCompletionResult, LLMNotConfiguredError
from app.schemas import LiteratureCitation
from app.services import literature as lit_service
from app.services.literature import (
    DEFAULT_CHUNK_MAX_CHARS,
    DEFAULT_CHUNK_OVERLAP_CHARS,
    ParsedSegment,
    answer_literature_question,
    chunk_document_segments,
    cosine_similarity,
    expand_academic_queries,
    extract_deterministic_subqueries,
    format_chunk_context_header,
    parse_document_bytes,
    reciprocal_rank_fusion,
    score_lexical_chunks,
    tokenize_bilingual,
)


def test_parse_markdown_extracts_metadata_sections_and_skips_references() -> None:
    markdown = """# 城市洪涝韧性空间评估框架研究

作者：张三，李四
发表年份：2024

## 摘要
本研究提出基于多源地理空间数据与空间自相关分析的城市内涝韧性评估框架，识别高风险社区并量化恢复能力。

关键词：城市韧性，内涝评估，空间自相关，PostGIS

## 1. 引言
极端降雨事件频发对高密度城市排水系统造成了严峻挑战。传统静态指标难以刻画社区级动态恢复过程。

## 2. 研究方法
采用 Global Moran's I 与 Getis-Ord Gi* 热点分析识别内涝脆弱性集聚区。

| 指标维度 | 具体指标 | 权重 |
| --- | --- | --- |
| 暴露度 | 积水深度与不透水率 | 0.35 |
| 脆弱性 | 老龄人口比例 | 0.30 |
| 恢复力 | 医院与避难所可达性 | 0.35 |

## 3. 结论
高密度老城区排水设施改造可显著提升百年一遇暴雨下的韧性指数。

## 参考文献
[1] Smith J, 2019. Quantum entanglement in marine acoustics.
[2] Doe A, 2020. Unrelated bibliography citation noise entry.
""".encode("utf-8")

    parsed = parse_document_bytes("flood_resilience.md", markdown)

    assert parsed.title == "城市洪涝韧性空间评估框架研究"
    assert parsed.authors == "张三，李四"
    assert parsed.year == 2024
    assert parsed.abstract is not None and "多源地理空间数据" in parsed.abstract
    assert "城市韧性" in parsed.keywords
    assert "PostGIS" in parsed.keywords
    assert parsed.page_count >= 1

    section_titles = [seg.section_title for seg in parsed.segments]
    assert "摘要" in section_titles
    assert "1. 引言" in section_titles
    assert "2. 研究方法" in section_titles
    assert "3. 结论" in section_titles
    assert "参考文献" not in section_titles

    # Trailing bibliography entries must not pollute extracted segments
    all_text = "\n".join(seg.text for seg in parsed.segments)
    assert "Quantum entanglement" not in all_text
    assert "Unrelated bibliography" not in all_text

    # Markdown table segment must be preserved intact with is_table=True
    table_segments = [seg for seg in parsed.segments if seg.is_table]
    assert len(table_segments) == 1
    assert "| 指标维度 | 具体指标 | 权重 |" in table_segments[0].text
    assert "| 恢复力 | 医院与避难所可达性 | 0.35 |" in table_segments[0].text


def test_parse_plain_text_gbk_fallback_academic_headers_and_references_cutoff() -> None:
    text = (
        "Abstract: Urban heat island mitigation relies on green infrastructure connectivity "
        "and cool corridor networks across metropolitan regions in 2023.\n"
        "Keywords: urban heat island, green roof, microclimate\n\n"
        "1. Study Area\n"
        "Field measurements were conducted across downtown Nanjing.\n\n"
        "2. Methodology\n"
        "Surface temperature was retrieved from Landsat 8 thermal bands.\n\n"
        "3. Results\n"
        "Field measurements show a 2.3 C cooling effect near blue-green corridors.\n\n"
        "References\n"
        "[1] Noise Author 2018. Completely unrelated reference entry.\n"
    ).encode("gbk")

    parsed = parse_document_bytes("heat_mitigation_notes.txt", text)
    assert parsed.title == "heat_mitigation_notes"
    assert parsed.year == 2023
    assert parsed.abstract is not None and "green infrastructure" in parsed.abstract
    assert "green roof" in parsed.keywords

    sections = [seg.section_title for seg in parsed.segments]
    assert "1. Study Area" in sections
    assert "2. Methodology" in sections
    assert "3. Results" in sections
    joined = "\n".join(seg.text for seg in parsed.segments)
    assert "Noise Author" not in joined


def test_parse_unsupported_extension_raises() -> None:
    with pytest.raises(ValueError, match="不支持的文献格式"):
        parse_document_bytes("data.csv", b"a,b\n1,2\n")


def test_chunk_document_segments_preserves_overlap_sections_pages_and_tables() -> None:
    assert 480 <= DEFAULT_CHUNK_MAX_CHARS <= 650
    assert 80 <= DEFAULT_CHUNK_OVERLAP_CHARS <= 120

    long_zh = (
        "城市暴雨内涝模拟需要耦合地表径流与管网排水过程。"
        "第一阶段收集高分辨率数字高程模型与不透水面遥感解译结果。"
        "第二阶段构建基于水动力模型的降雨径流耦合情景，评估百年一遇降雨下的积水深度。"
        "第三阶段结合医院、避难所与路网可达性，计算社区综合韧性指数。"
        "第四阶段开展空间热点聚类分析，定位优先改造排水防涝设施的脆弱街区。"
    )
    long_en = (
        "Green infrastructure networks reduce peak stormwater runoff across dense urban catchments. "
        "Bioretention cells and permeable pavements delay hydrograph peaks during intense cloudbursts. "
        "Spatial multi-criteria evaluation integrates elevation, drainage density, and social vulnerability."
    )
    large_table_rows = [
        "| 区域名称 | 韧性指数 | 排水能力 |",
        "| --- | --- | --- |",
        *[f"| 示例片区-{i:02d} | {0.55 + i * 0.02:.2f} | 百年一遇达标片区说明文字 |" for i in range(1, 9)],
    ]
    large_table = "\n".join(large_table_rows)

    segments = [
        ParsedSegment(text=long_zh, page_number=1, section_title="2. 方法论"),
        ParsedSegment(text=large_table, page_number=1, section_title="2. 方法论", is_table=True),
        ParsedSegment(text=long_en, page_number=2, section_title="3. Discussion"),
    ]

    chunks = chunk_document_segments(segments, max_chars=90, overlap_chars=25)

    assert len(chunks) >= 5
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(c.token_count > 0 for c in chunks)

    page1_prose = [c for c in chunks if c.page_number == 1 and not c.content.startswith("|")]
    page1_tables = [c for c in chunks if c.page_number == 1 and c.content.startswith("|")]
    page2_chunks = [c for c in chunks if c.page_number == 2]

    assert len(page1_prose) >= 2
    assert len(page1_tables) >= 2
    assert len(page2_chunks) >= 2
    assert all(c.section_title == "2. 方法论" for c in page1_prose + page1_tables)
    assert all(c.section_title == "3. Discussion" for c in page2_chunks)

    # Overlap preserved in prose
    first_tail = page1_prose[0].content[-12:]
    assert first_tail in page1_prose[1].content

    # Table split repeats header + separator and never breaks mid-row
    for tbl_chunk in page1_tables:
        lines = tbl_chunk.content.splitlines()
        assert lines[0] == "| 区域名称 | 韧性指数 | 排水能力 |"
        assert lines[1] == "| --- | --- | --- |"
        assert all(line.startswith("|") and line.endswith("|") for line in lines)


def test_format_chunk_context_header() -> None:
    assert (
        format_chunk_context_header("城市洪涝韧性评估", 2024, "2. 研究方法", 5)
        == "[《城市洪涝韧性评估》(2024) | 2. 研究方法 | P.5]"
    )
    assert (
        format_chunk_context_header("Urban Heat Review", None, "Results", None)
        == "[《Urban Heat Review》 | Results]"
    )


def test_bilingual_lexical_ranking_accuracy() -> None:
    corpus = [
        {
            "id": "flood_zh",
            "document_title": "珠三角城市内涝韧性评估",
            "section_title": "3.2 空间评估",
            "content": "采用耦合水动力模型与GIS空间分析，定量评估极端暴雨情景下的城市内涝韧性指数与避难所可达性。",
        },
        {
            "id": "heat_en",
            "document_title": "Urban Heat Island Mitigation Review",
            "section_title": "Green Roofs",
            "content": "Extensive green roofs and urban tree canopies lower surface temperatures and mitigate urban heat island intensity.",
        },
        {
            "id": "spatial_mix",
            "document_title": "PostGIS 空间统计实践",
            "section_title": "空间自相关",
            "content": "利用 PostGIS 空间索引与 Moran's I 指数检验城市基础设施脆弱性的空间自相关集聚特征。",
        },
        {
            "id": "seismic_zh",
            "document_title": "地震应急疏散路径优化",
            "section_title": "路网连通性",
            "content": "针对地震灾害后的桥梁损毁场景，研究应急救援车辆的最短路径重规划算法。",
        },
    ]

    assert "内涝" in tokenize_bilingual("城市内涝韧性评估")
    assert "postgis" in tokenize_bilingual("PostGIS 空间自相关")

    zh_ranked = score_lexical_chunks("城市内涝韧性评估", corpus)
    assert zh_ranked
    assert zh_ranked[0][0]["id"] == "flood_zh"

    en_ranked = score_lexical_chunks("urban heat island green roof mitigation", corpus)
    assert en_ranked
    assert en_ranked[0][0]["id"] == "heat_en"

    mix_ranked = score_lexical_chunks("PostGIS 空间自相关 Moran", corpus)
    assert mix_ranked
    assert mix_ranked[0][0]["id"] == "spatial_mix"

    empty_ranked = score_lexical_chunks("quantum cryptography superconductor", corpus)
    assert empty_ranked == []


def test_cosine_similarity_and_rrf_fusion() -> None:
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0

    vector_ranking = [("doc_b", 0.92), ("doc_a", 0.88), ("doc_c", 0.70)]
    lexical_ranking = [("doc_a", 12.4), ("doc_c", 8.1), ("doc_d", 6.5)]

    fused = reciprocal_rank_fusion([vector_ranking, lexical_ranking], k=60)
    ranked_ids = [item_id for item_id, _score in fused]

    assert ranked_ids[0] == "doc_a"
    assert set(ranked_ids) == {"doc_a", "doc_b", "doc_c", "doc_d"}

    semantic_only = reciprocal_rank_fusion([vector_ranking, []], k=60)
    assert [item_id for item_id, _ in semantic_only] == ["doc_b", "doc_a", "doc_c"]


def test_deterministic_subquery_extraction() -> None:
    queries = extract_deterministic_subqueries("请问如何评估城市内涝韧性以及避难所可达性？")
    assert len(queries) >= 2
    assert queries[0].startswith("请问如何")
    assert "请问" not in queries[1]
    assert "城市内涝韧性" in queries[1]


class _FakeUnconfiguredLLM:
    is_configured = False

    async def complete(self, messages, tools=None, temperature=0.2):  # noqa: ANN001, ANN201
        raise LLMNotConfiguredError("LLM_API_KEY missing")


class _FakeConfiguredLLM:
    is_configured = True

    def __init__(self) -> None:
        self.calls = []

    async def complete(self, messages, tools=None, temperature=0.2):  # noqa: ANN001, ANN201
        self.calls.append(messages)
        if "查询扩展" in messages[0]["content"]:
            return ChatCompletionResult(
                content='["城市内涝 韧性评估", "urban flood resilience assessment"]'
            )
        return ChatCompletionResult(
            content="根据工作室文献，城市内涝韧性评估常耦合水动力模型与GIS空间分析 [1]。"
        )


@pytest.mark.asyncio
async def test_expand_academic_queries_and_answer_flows(monkeypatch: pytest.MonkeyPatch) -> None:
    ws_id = uuid.uuid4()

    # Query expansion with configured LLM produces bilingual queries
    llm_for_expand = _FakeConfiguredLLM()
    expanded = await expand_academic_queries("如何评估城市内涝韧性？", llm_client=llm_for_expand)
    assert len(expanded) == 3
    assert "urban flood resilience assessment" in expanded

    # 1. Empty retrieval -> honest message without hallucinating
    async def fake_empty_search(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        return [], "lexical"

    monkeypatch.setattr(lit_service, "search_literature_chunks", fake_empty_search)
    empty_resp = await answer_literature_question(
        None,  # type: ignore[arg-type]
        ws_id,
        "火星地质构造",
        llm_client=_FakeConfiguredLLM(),  # type: ignore[arg-type]
    )
    assert empty_resp.citations == []
    assert empty_resp.retrieval_mode == "lexical"
    assert "尚未检索到" in empty_resp.answer

    # 2. Multi-query RRF merge + unconfigured LLM fallback
    c1 = LiteratureCitation(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_title="珠三角城市内涝韧性评估",
        authors="张三",
        year=2024,
        page_number=3,
        section_title="研究方法",
        snippet="采用耦合水动力模型与GIS空间分析评估城市内涝韧性。",
        score=9.42,
    )
    c2 = LiteratureCitation(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_title="Urban Flood Resilience Metrics",
        authors="Li",
        year=2023,
        page_number=7,
        section_title="Methodology",
        snippet="Stormwater drainage resilience combines hydrological depth with shelter accessibility.",
        score=8.15,
    )

    async def fake_multi_search(_db, _ws, query, **_kwargs):  # noqa: ANN001, ANN003, ANN202
        if "urban flood" in query.lower():
            return [c2, c1], "hybrid"
        return [c1], "lexical"

    monkeypatch.setattr(lit_service, "search_literature_chunks", fake_multi_search)

    fallback_resp = await answer_literature_question(
        None,  # type: ignore[arg-type]
        ws_id,
        "如何评估城市内涝韧性？",
        llm_client=_FakeUnconfiguredLLM(),  # type: ignore[arg-type]
    )
    assert fallback_resp.retrieval_mode == "lexical"
    assert len(fallback_resp.citations) == 1
    assert "LLM_API_KEY" in fallback_resp.answer
    assert "[《珠三角城市内涝韧性评估》(2024) | 研究方法 | P.3]" in fallback_resp.answer

    # 3. Configured LLM -> bilingual query expansion + RRF merge + contextual header in prompt
    fake_llm = _FakeConfiguredLLM()
    grounded_resp = await answer_literature_question(
        None,  # type: ignore[arg-type]
        ws_id,
        "如何评估城市内涝韧性？",
        llm_client=fake_llm,  # type: ignore[arg-type]
    )
    assert grounded_resp.retrieval_mode == "hybrid"
    assert len(grounded_resp.citations) == 2
    assert grounded_resp.citations[0].chunk_id == c1.chunk_id
    assert "[1]" in grounded_resp.answer
    final_user_prompt = fake_llm.calls[-1][1]["content"]
    assert "[《珠三角城市内涝韧性评估》(2024) | 研究方法 | P.3]" in final_user_prompt
    assert "[《Urban Flood Resilience Metrics》(2023) | Methodology | P.7]" in final_user_prompt


def test_two_stage_markdown_converter_and_chunker_report_vs_paper() -> None:
    from app.services.markdown_converter import chunk_standard_markdown, convert_to_standard_markdown

    report_md = """# 2026中国低空经济白皮书

<!-- page: 1 -->
<!-- toc-page -->
目录
01 宏观背景 .......... 4
参考文献 .......... 40

<!-- page: 2 -->
## 第一章 基础设施与起降网络
低空起降设施是低空经济运行的核心物理节点，涵盖枢纽级、区域级、社区级与末端起降点。各省市正加快将起降点纳入国土空间规划“一张图”，形成多层次、分布式、融合化的立体起降网络布局，为物流配送、应急救援与载人出行提供坚实物理底座。

表 1 起降场分级指标

| 等级 | 最小尺寸 | 最大起飞质量 |
| --- | --- | --- |
| 一级起降场 | ≥120m×50m | ≥1.5t |
| 二级起降场 | ≥60m×30m | ≥0.5t |

注：总分高于85分可作为推荐场址。

<!-- page: 3 -->
## 第二章 政策与标准演进
国家与地方持续出台低空空域管理、飞行服务保障及垂直起降场建设技术标准，围绕空域分类划设、适航审定、运行安全监管以及基础设施分级布设等关键环节完善制度体系，推动低空经济在多场景实现规范化与规模化落地应用。
""".encode("utf-8")

    converted = convert_to_standard_markdown("2026中国低空经济白皮书.md", report_md, doc_type="auto")
    assert converted.detected_doc_type == "report"

    chunks = chunk_standard_markdown(converted.markdown, doc_type=converted.detected_doc_type)
    assert len(chunks) >= 3
    joined_content = "\n".join(ch.content for ch in chunks)
    joined_sections = "\n".join(ch.section_title or "" for ch in chunks)
    # TOC page should be skipped while full content, heading breadcrumb, table caption & footnote are preserved
    assert "01 宏观背景" not in joined_content
    assert "≥120m×50m" in joined_content
    assert "表 1 起降场分级指标" in joined_content
    assert "总分高于85分" in joined_content
    assert "国家与地方持续出台低空空域管理" in joined_content
    assert "政策与标准演进" in joined_sections
    assert all(len(ch.content.strip()) >= 30 for ch in chunks)


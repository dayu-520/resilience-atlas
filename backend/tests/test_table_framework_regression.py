"""Systemic regression tests for the RAG table framework (P0, P1, and real-PDF checks)."""

from __future__ import annotations

import uuid
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

from app.rag.chunking import _extract_centered_parent_window, _fetch_adjacent_chunk_windows
from app.rag.evaluation import missing_table_cells
from app.rag.evidence import markdown_table_cells, select_evidence
from app.rag.graph import _build_qa_prompt_messages, _reference_keys
from app.rag.lexical_index import TableIndex, axis_text
from app.rag.query_plan import build_query_plan, extract_exact_refs
from app.rag.table_answer import source_rows, table_lookup_answer
from app.rag.verify_answer import verify_answer_against_evidence
from app.schemas import LiteratureCitation
from app.services.markdown_converter import (
    _enrich_and_split_markdown_table,
    chunk_standard_markdown,
    convert_to_standard_markdown,
)
from app.services.pdf_tables import _GE_TEMPLATE, extract_pdf_tables
from app.services.table_schema import StructuredTable, link_continuation_tables

AUDIT_DIR = Path(__file__).resolve().parents[1] / "data" / "tableaudit"


def _bitmap_from_rows(rows: tuple[str, ...]) -> bytes:
    h, w = len(rows), len(rows[0])
    samples = bytes(v for row in rows for ch in row for v in (0, 0, 0, 255 if ch == "#" else 0))
    return pymupdf.Pixmap(pymupdf.csRGB, w, h, samples, True).tobytes("png")


def _build_three_line_pdf(*, with_page_header_rule: bool = True) -> bytes:
    with pymupdf.open() as doc:
        page = doc.new_page(width=595, height=842)
        if with_page_header_rule:
            page.insert_text((40, 60), "Journal of Applied Research 2026", fontsize=8)
            page.draw_line((100, 70), (500, 70))
        page.insert_text((100, 100), "Table 1. Performance metrics across sites.", fontsize=9)
        page.draw_line((100, 110), (500, 110))
        for x, txt in ((110, "Site"), (230, "Throughput"), (350, "Latency"), (440, "Share")):
            page.insert_text((x, 126), txt, fontsize=9)
        page.draw_line((100, 134), (500, 134))
        rows = [
            ("Alpha", "120", "14ms", "45.2%"),
            ("Beta", "98", "22ms", "31.8%"),
            ("Gamma", "76", "30ms", "23.0%"),
        ]
        for idx, vals in enumerate(rows):
            y = 150 + idx * 16
            for x, val in zip((110, 230, 350, 440), vals):
                page.insert_text((x, y), val, fontsize=9)
        page.draw_line((100, 194), (500, 194))
        page.insert_text((100, 230), "Ordinary prose paragraph after the three-line table explaining results.", fontsize=9)
        return doc.tobytes()


def _build_borderless_pdf() -> bytes:
    with pymupdf.open() as doc:
        page = doc.new_page(width=595, height=842)
        page.insert_text((80, 60), "This introductory paragraph has no table borders at all.", fontsize=9)
        page.insert_text((160, 100), "Table 2. Unruled summary values", fontsize=9)
        for x, txt in ((100, "Region"), (250, "Count"), (370, "Rate")):
            page.insert_text((x, 120), txt, fontsize=9)
        for idx, (r, c, p) in enumerate([("North", "15", "62%"), ("South", "18", "71%"), ("East", "22", "80%")]):
            y = 136 + idx * 14
            page.insert_text((100, y), r, fontsize=9)
            page.insert_text((250, y), c, fontsize=9)
            page.insert_text((370, y), p, fontsize=9)
        page.insert_text((80, 230), "Concluding prose sentence that must never become a table.", fontsize=9)
        return doc.tobytes()


def _build_symbol_marker_header_pdf() -> bytes:
    """Ruled table where leader column spans 2 cols across 2 header rows and row 2 starts with ■ markers."""
    with pymupdf.open() as doc:
        page = doc.new_page(width=595, height=842)
        page.insert_text((180, 95), "Table E.1 Equipment matrix", fontsize=9)
        page.draw_rect(pymupdf.Rect(60, 105, 480, 225))
        for x0, y0, x1, y1 in (
            (220, 130, 420, 130),
            (60, 155, 480, 155),
            (60, 190, 480, 190),
            (140, 155, 140, 225),
            (220, 105, 220, 225),
            (320, 130, 320, 225),
            (420, 105, 420, 225),
        ):
            page.draw_line((x0, y0), (x1, y1))
        for x, y, txt in (
            (120, 135, "Name"),
            (290, 122, "Class"),
            (255, 147, "Level 1"),
            (355, 147, "Level 2"),
            (435, 135, "Note"),
            (75, 176, "Zone"),
            (155, 176, "Pad"),
            (265, 176, "■"),
            (365, 176, "■"),
            (430, 176, "Required"),
            (75, 210, "Zone"),
            (155, 210, "Lights"),
            (265, 210, "●"),
            (365, 210, "○"),
            (430, 210, "Optional"),
        ):
            page.insert_text((x, y), txt, fontsize=8)
        return doc.tobytes()


def test_three_line_table_with_page_header_rule_and_error_isolation(monkeypatch):
    pdf_bytes = _build_three_line_pdf(with_page_header_rule=True)
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
        page = doc[0]
        # Even if ruled find_tables() fails, three-line detector still recovers the table cleanly.
        monkeypatch.setattr(page, "find_tables", lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        tables = extract_pdf_tables(page)
    assert len(tables) == 1
    t = tables[0]
    assert t.method == "three_line"
    assert t.label == "表1"
    assert t.caption == "Table 1. Performance metrics across sites."
    assert t.columns == ("Site", "Throughput", "Latency", "Share")
    assert len(t.rows) == 3
    assert t.rows[0] == ("Alpha", "120", "14ms", "45.2%")
    assert "ambiguous_header" not in t.quality_issues
    # StructuredTable round-trip preserves metadata
    st = t.to_structured_table(source_version="v1")
    restored = StructuredTable.from_dict(st.to_dict())
    assert restored.table_id == st.table_id
    assert restored.method == "three_line"
    assert restored.columns == t.columns


def test_borderless_table_detection_and_prose_negative():
    with pymupdf.open(stream=_build_borderless_pdf(), filetype="pdf") as doc:
        tables = extract_pdf_tables(doc[0])
    assert len(tables) == 1
    t = tables[0]
    assert t.method == "borderless"
    assert t.label == "表2"
    assert t.columns == ("Region", "Count", "Rate")
    assert t.rows[0] == ("North", "15", "62%")
    assert "unruled_geometry" in t.quality_issues

    # Pure prose page with a table mention must NOT produce any false-positive table.
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((60, 80), "Table 2 shows the general policy direction of urban planning.")
        page.insert_text((60, 100), "Details are listed in section 3 without any tabular layout.")
        page.insert_text((60, 120), "Contents .................... 12")
        assert extract_pdf_tables(page) == []


def test_symbol_marker_first_data_row_not_swallowed_into_header():
    with pymupdf.open(stream=_build_symbol_marker_header_pdf(), filetype="pdf") as doc:
        (t,) = extract_pdf_tables(doc[0])
    assert t.label == "表E.1"
    assert t.columns == ("Name", "Class / Level 1", "Class / Level 2", "Note")
    assert all(marker not in " ".join(t.columns) for marker in ("■", "·"))
    assert t.rows[0][0] == "Zone / Pad" and t.rows[0][-1] == "Required"
    assert t.rows[1][0] == "Zone / Lights" and t.rows[1][-1] == "Optional"


def test_bitmap_le_and_unknown_glyph_quality_issue():
    le_template = tuple(row[::-1] for row in _GE_TEMPLATE)
    unknown_template = ("####....", "....####", "####....", "....####", "########")
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((180, 95), "Table 3.1 Bounds", fontsize=9)
        page.draw_rect(pymupdf.Rect(60, 105, 360, 195))
        for x0, y0, x1, y1 in ((60, 135, 360, 135), (60, 165, 360, 165), (210, 105, 210, 195)):
            page.draw_line((x0, y0), (x1, y1))
        for x, y, txt in ((80, 125, "Metric"), (240, 125, "Limit"), (80, 155, "Noise"), (252, 155, "65"), (80, 185, "Height"), (252, 185, "30")):
            page.insert_text((x, y), txt, fontsize=8)
        page.insert_image(pymupdf.Rect(242, 145, 252, 155), stream=_bitmap_from_rows(le_template), keep_proportion=False)
        page.insert_image(pymupdf.Rect(242, 175, 252, 185), stream=_bitmap_from_rows(unknown_template), keep_proportion=False)
        (t,) = extract_pdf_tables(page)
    assert t.rows[0] == ("Noise", "≤65")
    assert t.rows[1] == ("Height", "【符号待核】30")
    assert "unreadable_glyph" in t.quality_issues
    assert "注：表格待核" in t.to_markdown()


def test_per_page_external_gateway_merge_keeps_native_table_page(monkeypatch):
    with pymupdf.open() as doc:
        p1 = doc.new_page()
        p1.insert_text((60, 80), "Page 1 prose only.")
        p2 = doc.new_page()
        p2.insert_text((180, 95), "Table 1.1 Native", fontsize=9)
        p2.draw_rect(pymupdf.Rect(60, 105, 320, 165))
        p2.draw_line((60, 135), (320, 135))
        p2.draw_line((180, 105), (180, 165))
        for x, y, txt in ((80, 125, "Key"), (200, 125, "Val"), (80, 155, "A"), (200, 155, "10")):
            p2.insert_text((x, y), txt, fontsize=8)
        pdf_bytes = doc.tobytes()

    ext_md = "<!-- page: 1 -->\n\nHigh quality external page 1 content with rich formatting.\n\n<!-- page: 2 -->\n\nBroken external table"
    monkeypatch.setattr("app.services.markdown_converter.try_parse_pdf_via_external_gateway", lambda *_: ext_md)
    monkeypatch.setattr("app.services.formula_parser.enhance_pdf_page_formulas", lambda *_: None)

    converted = convert_to_standard_markdown("hybrid.pdf", pdf_bytes, doc_type="standard")
    assert "High quality external page 1 content" in converted.markdown
    assert "| Key | Val |" in converted.markdown
    assert "| A | 10 |" in converted.markdown
    assert "Broken external table" not in converted.markdown
    assert len(converted.tables) == 1


def test_continuation_chunking_oversized_row_and_consecutive_tables():
    huge_val = "超长说明文本" * 600  # > 3600 chars single row
    md = (
        "<!-- page: 1 -->\n\n"
        "## 4 指标要求\n\n"
        "表2 链路指标要求\n"
        "| 序号 | 服务 | 速率 |\n"
        "| --- | --- | --- |\n"
        "| 1 | 视频直播 | 100Mbps |\n"
        "| 2 | 遥测控制 | 10Mbps |\n\n"
        "注：不含备份链路。\n\n"
        "<!-- page: 2 -->\n\n"
        "表2\n"
        "| 序号 | 服务 | 速率 |\n"
        "| --- | --- | --- |\n"
        "| 3 | 语音调度 | 2Mbps |\n\n"
        "表3 超长单行测试\n"
        "| 项目 | 详细规定 |\n"
        "| --- | --- |\n"
        f"| 特殊条款 | {huge_val} |\n"
    )
    chunks = chunk_standard_markdown(md, doc_type="standard")
    table_chunks = [c for c in chunks if c.chunk_level == "child" and c.chunk_kind == "table"]
    assert len(table_chunks) == 3
    # Page 1 table and Page 2 continuation keep real PDF pages, inherit full title & footnote, and track row ranges
    assert table_chunks[0].page_number == 1 and table_chunks[0].figure_label == "表2"
    assert table_chunks[1].page_number == 2 and table_chunks[1].figure_label == "表2"
    assert "表2 链路指标要求（续）" in table_chunks[1].content
    assert "注：不含备份链路。" in table_chunks[1].content
    assert table_chunks[1].table_row_range == (3, 3)
    # Consecutive table stays separate and oversized single row is NOT truncated
    assert table_chunks[2].figure_label == "表3"
    assert huge_val in table_chunks[2].content

    # Non-adjacent or mismatched columns must NOT link
    t1 = StructuredTable(table_id="t1", page_number=1, label="表1", columns=("A", "B"), rows=(("x", "1"),))
    t_gap = StructuredTable(table_id="t2", page_number=3, label="表1", columns=("A", "B"), rows=(("y", "2"),))
    t_diff = StructuredTable(table_id="t3", page_number=2, label="表1", columns=("A", "C"), rows=(("z", "3"),))
    assert not link_continuation_tables([t1, t_gap])[1].is_continuation
    assert not link_continuation_tables([t1, t_diff])[1].is_continuation


@pytest.mark.asyncio
async def test_adjacent_and_parent_windows_never_flatten_tables():
    ws_id, doc_id = uuid.uuid4(), uuid.uuid4()
    tbl = "表1 指标\n| 区域 | 数值 |\n| --- | --- |\n| 北区 | 50 |\n| 南区 | 30 |"
    c0 = SimpleNamespace(
        id=uuid.uuid4(), workspace_id=ws_id, document_id=doc_id, chunk_index=0,
        chunk_level="child", chunk_kind="table", section_title="4.1", page_number=5, content=tbl,
    )
    c1 = SimpleNamespace(
        id=uuid.uuid4(), workspace_id=ws_id, document_id=doc_id, chunk_index=1,
        chunk_level="child", chunk_kind="clause", section_title="4.1", page_number=5, content="第1条 参见表1。",
    )

    class _FakeDB:
        def __init__(self):
            self.calls = 0

        async def scalars(self, _stmt):
            self.calls += 1
            return SimpleNamespace(all=lambda: [c1] if self.calls == 1 else [c0])

    cit = LiteratureCitation(chunk_id=c1.id, document_id=doc_id, document_title="标准", page_number=5, score=1.0, snippet=c1.content)
    windows = await _fetch_adjacent_chunk_windows(_FakeDB(), ws_id, [cit])
    prev_ctx, _ = windows[c1.id]
    assert prev_ctx is not None
    assert "\n| --- | --- |\n" in prev_ctx  # Never flattened to single line

    parent = "## 4.1\n\n" + "前文说明。\n" * 60 + tbl + "\n" + "后文说明。\n" * 60
    win = _extract_centered_parent_window(parent, tbl, max_chars=500)
    assert "| 北区 | 50 |" in win and "| 南区 | 30 |" in win


def test_unified_refs_serial_columns_escapes_and_approximate_guards():
    # Unified reference parsing across query_plan and graph._reference_keys
    sample = "参见表A.1、附表B-1、续表5.3.2、表4.1-1以及表20（不含表2）"
    assert set(extract_exact_refs(sample)) == _reference_keys(sample)
    nums = {num for kind, num in extract_exact_refs(sample) if kind == "表"}
    assert {"A.1", "B-1", "5.3.2", "4.1-1", "20", "2"}.issubset(nums)
    assert ("表", "2") not in extract_exact_refs("表20 概况")

    # Leading serial column & escaped pipe + escaped backslash consistency between TableIndex and markdown_table_cells
    snippet = (
        "表2 业务链路指标\n"
        "| 序号 | 服务 | 上行数据速率 | 下行数据速率 |\n"
        "| --- | --- | --- | --- |\n"
        r"| 1 | 8K \\视频 \| 直播 | 100Mbps | 600Kbps |"
    )
    idx = TableIndex()
    idx.add(0, snippet)
    hits = idx.matches(axis_text("表2中8K\\视频|直播的上行数据速率"), {"2"})
    assert 0 in hits and hits[0] > 100

    cit = LiteratureCitation(chunk_id=uuid.uuid4(), document_id=uuid.uuid4(), document_title="通信标准", page_number=9, snippet=snippet, score=1.0)
    cells = markdown_table_cells(cit)
    assert any(c.row == r"8K \视频 | 直播" and c.column == "上行数据速率" and c.value == "100Mbps" for c in cells)

    # Approximate matcher must reject contradictory qualifiers (大型 vs 小型)
    contra_snip = "表1 规模\n| 指标 | 标准值 |\n| --- | --- |\n| 小型无人机起降数量 | 2 |"
    contra_cit = LiteratureCitation(chunk_id=uuid.uuid4(), document_id=uuid.uuid4(), document_title="规模标准", page_number=3, snippet=contra_snip, score=1.0)
    bundle = select_evidence(build_query_plan("表1中大型无人机起降数量的标准值是多少？"), [contra_cit])
    assert not any(item.row for item in bundle.evidence)


def test_direct_table_lookup_variants_and_counterexamples():
    d1, d2 = uuid.uuid4(), uuid.uuid4()
    c1 = LiteratureCitation(
        chunk_id=uuid.uuid4(), document_id=d1, document_title="广州市低空垂直起降设施场址选择及建设技术指引（试行）",
        page_number=11, chunk_kind="table", score=1.0,
        snippet="表4.1 起降设施基本功能配置\n| 起降设施等级 | 起降点 | 起降场 | 起降基地 |\n| --- | --- | --- | --- |\n| 1.垂直起降场地(起降位数目) | 1 | 1~3 | ≥4 |",
    )
    c2 = LiteratureCitation(
        chunk_id=uuid.uuid4(), document_id=d2, document_title="无人机垂直起降场选址与建设技术标准",
        page_number=7, chunk_kind="table", score=1.0,
        snippet="表4.1-1 起降设施配置要求\n| 起降设施分类 | 起降点 | 起降场站 | 起降基地 |\n| --- | --- | --- | --- |\n| 3.起降场地区 / 垂直起降场地数量 | 1~2 个 | 2~4 个 | ≥4 个 |",
    )

    # 1. Multi-doc direct lookup WITHOUT literal "原文"
    q_paraphrase = "对比《广州市低空垂直起降设施场址选择及建设技术指引（试行）》和《无人机垂直起降场选址与建设技术标准》中起降基地垂直起降位数量的规定"
    b1 = select_evidence(build_query_plan(q_paraphrase), [c1, c2])
    ans1 = table_lookup_answer(q_paraphrase, b1)
    assert ans1 is not None and "≥4" in ans1 and "≥4 个" in ans1 and "未作指标等价折算" in ans1
    assert verify_answer_against_evidence(ans1, b1.citations, bundle=b1).verified

    # 2. Multi-column lookup WITHOUT book title
    q_multi_col = "表4.1中起降点、起降场、起降基地的垂直起降位数量分别是多少？"
    b2 = select_evidence(build_query_plan(q_multi_col), [c1])
    ans2 = table_lookup_answer(q_multi_col, b2)
    assert ans2 is not None and "| 1 |" in ans2 and "| 1~3 |" in ans2 and "| ≥4 |" in ans2
    assert verify_answer_against_evidence(ans2, b2.citations, bundle=b2).verified

    # 3. Reasoning question MUST NOT bypass LLM
    q_reason = "分析《广州市低空垂直起降设施场址选择及建设技术指引（试行）》表4.1中起降基地垂直起降位数量为何规定为≥4？"
    assert table_lookup_answer(q_reason, select_evidence(build_query_plan(q_reason), [c1])) is None

    # 4. Counterexamples MUST FAIL verification / evaluation!
    expected = [{
        "document_title": c1.document_title, "page": 11, "table": "表4.1",
        "row": "1.垂直起降场地(起降位数目)", "column": "起降基地", "quote": "≥4",
    }]
    # 4a. Dropped ≥ operator
    assert not verify_answer_against_evidence("表4.1中起降基地起降位数目为4[1]。", [c1], bundle=select_evidence(build_query_plan("表4.1起降基地起降位数目"), [c1])).verified
    assert missing_table_cells(expected, b1, answer="表4.1起降基地为4[1]。", strict_rows=False)
    # 4b. Wrong page number in expected cell
    assert missing_table_cells([{**expected[0], "page": 12}], b1)
    # 4c. Wrong document citation index ([2] instead of [1] for 广州指引)
    assert not verify_answer_against_evidence("表4.1中起降基地起降位数目为≥4[2]。", b1.citations, bundle=b1).verified
    # 4d. Unsupported "没有表格" claim when table evidence exists
    no_tbl_check = verify_answer_against_evidence("原文中没有表格提及该项规定[1]。", [c1], bundle=b1)
    assert not no_tbl_check.verified and "unsupported_table_absence" in no_tbl_check.issues

    # 5. Appendix table ref in prose answer must NOT trigger false unsupported_number
    appx_cit = LiteratureCitation(
        chunk_id=uuid.uuid4(), document_id=uuid.uuid4(), document_title="附录规范", page_number=2, chunk_kind="table", score=1.0,
        snippet="表A.1 站点距离\n| 区域 | 距离（米） |\n| --- | --- |\n| 北区 | ≥50 |",
    )
    appx_b = select_evidence(build_query_plan("表A.1中北区距离是多少？"), [appx_cit])
    appx_res = verify_answer_against_evidence("表A.1规定北区距离为≥50米[1]。", [appx_cit], bundle=appx_b)
    assert appx_res.verified

    # 6. Legitimate refusal wording on missing column must NOT trigger false uncited_condition_claim
    refusal = "基于当前提供的资料，无法定位或确认起降基地的年度运维费用数据，该问题在现有文献片段中缺乏直接依据。"
    refusal_check = verify_answer_against_evidence(refusal, [c1])
    assert refusal_check.verified and not refusal_check.issues


@pytest.mark.asyncio
async def test_uncertain_table_is_blocked_across_retrieval_prompt_lookup_and_verification():
    cit = LiteratureCitation(
        chunk_id=uuid.uuid4(), document_id=uuid.uuid4(), document_title="待核规范", page_number=8, chunk_kind="table", score=1.0,
        snippet="表4.1 配置\n| 指标 | 起降基地 |\n| --- | --- |\n| 起降位数量 | 【符号待核】4 |\n\n注：表格待核（存在未识别的符号或字符）",
    )
    # 1. TableIndex refuses to index uncertain table as verified exact hit
    idx = TableIndex()
    idx.add(0, cit.snippet)
    assert idx.matches(axis_text("表4.1起降基地起降位数量"), {"4.1"}) == {}
    # 2. Evidence reports page location in missing_slots
    bundle = select_evidence(build_query_plan("表4.1中起降基地起降位数量是多少？"), [cit])
    assert any("第 8 页" in s and "待核" in s for s in bundle.missing_slots)
    assert bundle.coverage_status != "sufficient"
    # 3. Deterministic lookup refuses
    assert table_lookup_answer("表4.1中起降基地起降位数量是多少？", bundle) is None
    # 4. Prompt injects explicit [待核提示] with page number
    msgs = await _build_qa_prompt_messages(None, uuid.uuid4(), "表4.1中起降基地起降位数量是多少？", [cit], {}, bundle=bundle)
    assert "[待核提示]" in msgs[-1]["content"] and "第 8 页" in msgs[-1]["content"]
    # 5. Verification rejects a guessed bound from an uncertain table
    check = verify_answer_against_evidence("表4.1中起降基地起降位数量为≥4[1]。", [cit], bundle=bundle)
    assert not check.verified


@pytest.mark.skipif(not (AUDIT_DIR / "manifest.json").exists(), reason="Local real-PDF audit corpus not present")
def test_real_pdf_corpus_multi_document_regression():
    """Verify real PDFs across three-line, continuation, appendix, symbol-marker, and bitmap-operator tables."""
    # 0.pdf: English three-line tables (p.17, p.20, p.23, p.32)
    with pymupdf.open(AUDIT_DIR / "0.pdf") as doc:
        (t17,) = extract_pdf_tables(doc[16])
        assert t17.method == "three_line" and t17.label == "表1" and t17.columns[0] == "Order Number" and t17.rows[0][1] == "96,180"
        (t20,) = extract_pdf_tables(doc[19])
        assert t20.method == "three_line" and t20.label == "表2" and t20.rows[0][0] == "bed_bath_table"
        (t32,) = extract_pdf_tables(doc[31])
        assert t32.method == "three_line" and t32.label == "表A2" and t32.rows[0][0] == "1%"

    # 8.pdf: split horizontal caption + cross-page continuation table (p.9 -> p.10) + serial column
    with pymupdf.open(AUDIT_DIR / "8.pdf") as doc:
        t9 = extract_pdf_tables(doc[8])
        (t10,) = extract_pdf_tables(doc[9])
        assert len(t9) == 2 and "低空航空器业务链路指标要求" in (t9[1].caption or "")
        assert t10.label == "表2" and "续" in (t10.caption or "")
        linked = link_continuation_tables([t9[0].to_structured_table(), t9[1].to_structured_table(), t10.to_structured_table()])
        assert linked[2].is_continuation and linked[2].continued_from_table_id == linked[1].table_id
        assert linked[2].page_number == 10 and linked[1].page_number == 9

    # 11.pdf: appendix tables B.1..B.4 (p.23-24)
    with pymupdf.open(AUDIT_DIR / "11.pdf") as doc:
        t23 = extract_pdf_tables(doc[22])
        (t24,) = extract_pdf_tables(doc[23])
        assert [t.label for t in t23] == ["表B.1", "表B.2", "表B.3"]
        assert t24.label == "表B.4"

    # 14.pdf: symbol-marker first data row (■) not swallowed into header (p.15)
    with pymupdf.open(AUDIT_DIR / "14.pdf") as doc:
        (t15,) = extract_pdf_tables(doc[14])
        assert t15.label == "表E.1"
        assert all("■" not in col for col in t15.columns)
        assert t15.rows[0][1] == "■"

    # 28.pdf (p.11) + 35.pdf (p.7): end-to-end exact cell recovery, lookup, and verification
    with pymupdf.open(AUDIT_DIR / "28.pdf") as d28, pymupdf.open(AUDIT_DIR / "35.pdf") as d35:
        (gz_tbl,) = extract_pdf_tables(d28[10])
        (uav_tbl,) = extract_pdf_tables(d35[6])
    assert gz_tbl.label == "表4.1" and gz_tbl.rows[0] == ("1.垂直起降场地(起降位数目)", "1", "1~3", "≥4")
    assert uav_tbl.label == "表4.1-1" and any(r[0] == "3.起降场地区 / 垂直起降场地数量" and r[-1] == "≥4 个" for r in uav_tbl.rows)

    gz_cit = LiteratureCitation(
        chunk_id=uuid.uuid4(), document_id=uuid.uuid4(),
        document_title="广州市低空垂直起降设施场址选择及建设技术指引（试行）",
        page_number=11, chunk_kind="table", figure_label=gz_tbl.label, snippet=gz_tbl.to_markdown(), score=1.0,
    )
    uav_cit = LiteratureCitation(
        chunk_id=uuid.uuid4(), document_id=uuid.uuid4(),
        document_title="无人机垂直起降场选址与建设技术标准",
        page_number=7, chunk_kind="table", figure_label=uav_tbl.label, snippet=uav_tbl.to_markdown(), score=1.0,
    )
    q = "对比《广州市低空垂直起降设施场址选择及建设技术指引（试行）》和《无人机垂直起降场选址与建设技术标准》对起降基地垂直起降位数量的规定，请分别给出表号、原文和出处。"
    bundle = select_evidence(build_query_plan(q), [gz_cit, uav_cit])
    answer = table_lookup_answer(q, bundle)
    assert answer is not None
    expected = [
        {"document_title": gz_cit.document_title, "page": 11, "table": "表4.1", "row": "1.垂直起降场地(起降位数目)", "column": "起降基地", "quote": "≥4"},
        {"document_title": uav_cit.document_title, "page": 7, "table": "表4.1-1", "row": "3.起降场地区 / 垂直起降场地数量", "column": "起降基地", "quote": "≥4 个"},
    ]
    assert missing_table_cells(expected, bundle, answer=answer, strict_rows=True) == []
    assert verify_answer_against_evidence(answer, bundle.citations, bundle=bundle).verified

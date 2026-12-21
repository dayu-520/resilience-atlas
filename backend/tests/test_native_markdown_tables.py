from __future__ import annotations

from io import BytesIO

import pytest
from docx import Document
from docx.oxml import OxmlElement

from app.services.markdown_converter import convert_to_standard_markdown
from app.services.markdown_tables import normalize_markdown_tables, split_markdown_table_row


def _convert_docx(doc):
    payload = BytesIO()
    doc.save(payload)
    return convert_to_standard_markdown("sample.docx", payload.getvalue()).markdown


@pytest.mark.parametrize("extension", ["md", "txt"])
def test_native_text_normalizes_tables_with_alignments_and_escapes(extension):
    source = (
        "# 城市交通设施标准\r\n\r\n表2-1 南区站场\r\n"
        "站场 | 指标 | 值  \r\n:--| :---:| --:\r\n"
        "南区 | 西 \\\\区 \\| 近场 | 50  米\r\n"
        "北区 | 远场\r\n\r\n注：统计条件保持原样。\r\n"
    )
    result = convert_to_standard_markdown(f"input.{extension}", source.encode())
    assert result.title == "城市交通设施标准"
    assert result.markdown == (
        "# 城市交通设施标准\n\n表2-1 南区站场\n\n"
        "| 站场 | 指标 | 值 |\n| :--- | :---: | ---: |\n"
        "| 南区 | 西 \\\\区 \\| 近场 | 50  米 |\n"
        "| 北区 | 远场 |  |\n\n注：统计条件保持原样。"
    )
    assert normalize_markdown_tables(result.markdown) == result.markdown


def test_text_preserves_fenced_and_indented_code_and_ordinary_prose():
    backticks = chr(96) * 3
    fenced = f"{backticks}text|code\nA | B\n-- | --\n\n\nC|D\n{backticks}"
    indented = "    A | B\n    -- | --\n    C|D"
    tilted = "~~~txt\nA | B\n-- | --\nC|D\n~~~"
    plain = "普通文本中的 A | B。  \n另一行"
    source = "\n\n".join((indented, tilted, plain, "a|b\n-|- \nc|d\n" + fenced))
    result = normalize_markdown_tables(source)
    assert result.startswith(indented)
    assert tilted in result and plain in result
    assert result.endswith(fenced)
    assert result.count("| --- | --- |") == 1
    assert "| c | d |\n\n" + fenced in result


def test_native_wide_and_single_column_tables_are_kept():
    wide = " | ".join(f"col{i}" for i in range(22))
    dividers = "|".join("--" for _ in range(22))
    data = " | ".join(f"cell{i}" for i in range(22))
    md = normalize_markdown_tables(f"{wide}\n{dividers}\n{data}\n\n| one |\n| - |\n| only |")
    assert split_markdown_table_row(md.splitlines()[2]) == [f"cell{i}" for i in range(22)]
    assert "| one |\n| --- |\n| only |" in md


def test_docx_merged_cells_keep_layout_grid_and_join_marked_headers():
    doc = Document()
    doc.add_heading("站场设施规范", level=1)
    table = doc.add_table(rows=6, cols=4)
    table.cell(0, 0).merge(table.cell(0, 3)).text = "表2-1 站场距离"
    table.cell(1, 0).merge(table.cell(2, 0)).text = "工况"
    table.cell(1, 1).merge(table.cell(1, 2)).text = "距离"
    table.cell(1, 3).merge(table.cell(2, 3)).text = "备注"
    table.cell(2, 1).text = "北向"
    table.cell(2, 2).text = "南向"
    for index in (1, 2):
        table.rows[index]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))

    table.cell(3, 0).merge(table.cell(4, 0)).text = "站场"
    table.cell(3, 1).text = "50 米"
    table.cell(3, 2).text = "80 米"
    table.cell(3, 3).text = "近场|远场"
    table.cell(4, 1).text = "60 米"
    table.cell(4, 2).text = "90 米"
    table.cell(5, 0).text = "专用区"
    table.cell(5, 1).merge(table.cell(5, 2)).text = "100 米"
    table.cell(5, 3).text = "共用值"
    doc.add_paragraph("注：不包含临时停车点。")

    md = _convert_docx(doc)
    assert "表2-1 站场距离\n\n| 工况 | 距离 / 北向 | 距离 / 南向 | 备注 |" in md
    assert "| 站场 | 50 米 | 80 米 | 近场\\|远场 |" in md
    assert "| 站场 | 60 米 | 90 米 |  |" in md
    assert "| 专用区 | 100 米 | 100 米 | 共用值 |" in md
    assert md.endswith("注：不包含临时停车点。")


def test_docx_keeps_empty_positions_wide_tables_and_single_rows():
    doc = Document()
    table = doc.add_table(rows=2, cols=20)
    for i in range(20):
        table.cell(0, i).text = f"字段{i}"
    table.cell(1, 19).text = "末列值"
    cell = table.cell(1, 0)
    row = table.rows[1]._tr
    row.remove(cell._tc)
    before = OxmlElement("w:gridBefore")
    before.set("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}val", "1")
    row.get_or_add_trPr().append(before)

    single = doc.add_table(rows=1, cols=1)
    single.cell(0, 0).text = "仅一个表头"

    md = _convert_docx(doc)
    assert any(split_markdown_table_row(line) == [""] * 19 + ["末列值"] for line in md.splitlines())
    assert md.endswith("| 仅一个表头 |\n| --- |")

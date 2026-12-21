import pymupdf
import pytest

from app.rag.parsing import parse_document_bytes
from app.services.markdown_converter import convert_to_standard_markdown
from app.services.pdf_tables import extract_pdf_tables


def _comparison_bitmap(known: bool) -> bytes:
    rows = [
        "##......",
        "..##....",
        ".....##.",
        ".......#",
        ".....##.",
        "..###...",
        "##......",
        "........",
        "########",
    ]
    if not known:
        rows[-1] = "..###..."
    samples = bytes(
        value for row in rows for point in row for value in (0, 0, 0, 255 if point == "#" else 0)
    )
    return pymupdf.Pixmap(pymupdf.csRGB, 8, 9, samples, True).tobytes("png")


def _fixture_pdf(known: bool = True) -> bytes:
    with pymupdf.open() as document:
        page = document.new_page()
        page.insert_text((60, 60), "Independent standards document with surrounding source text.")
        page.insert_text((60, 88), "Table A.1 applies to other studies.")
        page.insert_text((175, 105), "Table A.1 Facility layout")
        page.draw_rect(pymupdf.Rect(60, 110, 450, 235))
        for x0, y0, x1, y1 in (
            (225, 135, 375, 135),
            (60, 160, 450, 160),
            (145, 185, 450, 185),
            (60, 210, 450, 210),
            (145, 160, 145, 210),
            (225, 110, 225, 210),
            (300, 135, 300, 160),
            (300, 185, 300, 210),
            (375, 110, 375, 210),
        ):
            page.draw_line((x0, y0), (x1, y1))
        for x, y, text in (
            (75, 135, "Facility class"),
            (270, 126, "Point"),
            (393, 136, "Base"),
            (238, 150, "Type I"),
            (312, 150, "Type II"),
            (69, 183, "Operations"),
            (150, 175, "Landing positions"),
            (275, 175, "1"),
            (414, 174, "4"),
            (150, 199, "Area"),
            (247, 199, "80"),
            (321, 199, "120"),
            (410, 199, "200"),
            (70, 226, "Note: data are illustrative."),
        ):
            page.insert_text((x, y), text, fontsize=8)
        page.insert_image(
            pymupdf.Rect(404, 164, 414, 174),
            stream=_comparison_bitmap(known),
            keep_proportion=False,
        )
        page.insert_text((60, 279), "This sentence belongs to the text after the table.")
        return document.tobytes()


def test_pdf_table_keeps_merged_cells_headers_and_rows():
    with pymupdf.open(stream=_fixture_pdf(), filetype="pdf") as document:
        (table,) = extract_pdf_tables(document[0])
    assert (table.label, table.caption, table.page_number) == (
        "表A.1",
        "Table A.1 Facility layout",
        1,
    )
    assert table.columns == ("Facility class", "Point / Type I", "Point / Type II", "Base")
    assert table.rows == (
        ("Operations / Landing positions", "1", "1", "≥4"),
        ("Operations / Area", "80", "120", "200"),
    )
    assert table.notes == ("Note: data are illustrative.",)
    assert any(cell.text == "Operations" and cell.row_span == 2 for cell in table.cells)
    assert any(cell.text == "1" and cell.column_span == 2 for cell in table.cells)
    assert table.to_markdown().splitlines()[0:3] == [
        table.caption,
        "| Facility class | Point / Type I | Point / Type II | Base |",
        "| --- | --- | --- | --- |",
    ]


def test_different_small_bitmap_is_explicitly_uncertain():
    with pymupdf.open(stream=_fixture_pdf(known=False), filetype="pdf") as document:
        (table,) = extract_pdf_tables(document[0])
    assert table.rows[0][-1] == "【符号待核】4"


@pytest.mark.parametrize("legacy", [False, True])
def test_pdf_entry_points_keep_caption_and_table_without_duplicating_prose(monkeypatch, legacy):
    monkeypatch.setattr(
        "app.services.markdown_converter.try_parse_pdf_via_external_gateway", lambda *_: None
    )
    monkeypatch.setattr("app.services.formula_parser.enhance_pdf_page_formulas", lambda *_: None)
    pdf = _fixture_pdf()
    if legacy:
        segments = parse_document_bytes("standard.pdf", pdf).segments
        markdown = "\n\n".join(segment.text for segment in segments)
        assert next(segment.pdf_table for segment in segments if segment.is_table).label == "表A.1"
    else:
        markdown = convert_to_standard_markdown("standard.pdf", pdf, doc_type="standard").markdown
    assert markdown.count("Table A.1 Facility layout") == 1
    assert markdown.count("Landing positions") == 1
    assert "Table A.1 Facility layout\n| Facility class" in markdown
    assert "| Operations / Landing positions | 1 | 1 | ≥4 |" in markdown
    assert "This sentence belongs to the text after the table." in markdown

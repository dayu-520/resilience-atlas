from __future__ import annotations

import pymupdf as fitz
import pytest

from app.config import settings
from app.services import ocr_engine
from app.services.markdown_converter import convert_to_standard_markdown


def _make_image_only_page_png(text: str = "Chapter 1 Urban Resilience Policy 2026") -> bytes:
    """Render a crisp raster PNG with visible text so we can embed it as a scanned PDF page."""
    src = fitz.open()
    page = src.new_page(width=595, height=842)
    page.insert_text((72, 120), text, fontsize=18)
    page.insert_text((72, 160), "Section 1.1 Emergency drainage baseline is 85 mm/h.", fontsize=14)
    pix = page.get_pixmap(dpi=150)
    png_bytes = pix.tobytes("png")
    src.close()
    return png_bytes


def _build_scanned_pdf(page_texts: list[str]) -> bytes:
    doc = fitz.open()
    for text in page_texts:
        png = _make_image_only_page_png(text)
        page = doc.new_page(width=595, height=842)
        page.insert_image(page.rect, stream=png)
    data = doc.tobytes()
    doc.close()
    return data


def _build_hybrid_pdf() -> bytes:
    """Page 1: native selectable text cover; Page 2: image-only scanned content."""
    doc = fitz.open()
    p1 = doc.new_page(width=595, height=842)
    p1.insert_text(
        (72, 120),
        "Urban Resilience Annual Report 2026\n"
        "Executive Summary: This cover page contains selectable native PDF text for hybrid detection testing.",
        fontsize=14,
    )
    p2 = doc.new_page(width=595, height=842)
    p2.insert_image(p2.rect, stream=_make_image_only_page_png("Scanned Page Two Table Summary"))
    data = doc.tobytes()
    doc.close()
    return data


def test_inspect_pdf_ocr_pages_detects_pure_and_hybrid_scans():
    pure_pdf = _build_scanned_pdf(["Scan page 1", "Scan page 2", "Scan page 3"])
    total, scanned = ocr_engine.inspect_pdf_ocr_pages(pure_pdf)
    assert total == 3
    assert scanned == [1, 2, 3]

    hybrid_pdf = _build_hybrid_pdf()
    h_total, h_scanned = ocr_engine.inspect_pdf_ocr_pages(hybrid_pdf)
    assert h_total == 2
    assert h_scanned == [2]


def test_ocr_pdf_pages_falls_back_to_local_rapidocr_when_vlm_403(monkeypatch):
    pdf_bytes = _build_scanned_pdf(["Page one scan", "Page two scan"])
    monkeypatch.setattr(settings, "ocr_engine_mode", "auto")
    monkeypatch.setattr(
        ocr_engine,
        "_resolve_ocr_vlm_config",
        lambda: ("https://api.example.com/v1", "sk-test", ["Qwen/Qwen3-VL-8B-Instruct"]),
    )
    monkeypatch.setattr(
        ocr_engine,
        "_call_ocr_vlm_page",
        lambda *args, **kwargs: (None, False, "Qwen/Qwen3-VL-8B-Instruct 返回 HTTP 403: Model disabled"),
    )
    monkeypatch.setattr(ocr_engine, "_get_rapid_ocr_engine", lambda: object())
    monkeypatch.setattr(
        ocr_engine,
        "run_local_rapidocr_image",
        lambda img_bytes, img_height=None: "第一章 城市韧性评估办法\n\n第一条 本办法适用于城市防洪排涝韧性评估。",
    )

    progress_events: list[tuple[int, int, str]] = []
    res = ocr_engine.ocr_pdf_pages(
        pdf_bytes,
        progress_callback=lambda done, total, eng: progress_events.append((done, total, eng)),
    )

    assert res.engine_used == "local"
    assert res.vlm_pages == 0
    assert res.local_pages == 2
    assert set(res.pages.keys()) == {1, 2}
    assert res.failed_pages == []
    assert any("HTTP 403" in d for d in res.diagnostics)
    assert len(progress_events) == 2
    assert progress_events[-1][0] == 2


def test_ocr_pdf_pages_mixed_fallback_on_single_page_vlm_failure(monkeypatch):
    pdf_bytes = _build_scanned_pdf(["Page one", "Page two"])
    monkeypatch.setattr(settings, "ocr_engine_mode", "auto")
    monkeypatch.setattr(
        ocr_engine,
        "_resolve_ocr_vlm_config",
        lambda: ("https://api.example.com/v1", "sk-test", ["Qwen/Qwen3-VL-8B-Instruct"]),
    )

    def _fake_vlm(base_url, api_key, model, img_bytes, page_num, mime="image/jpeg", retries=2):
        if page_num == 1:
            return "## 第一章 概述\n\n第1页云端识别成功内容。", True, None
        return None, True, "HTTP 429 rate limited"

    monkeypatch.setattr(ocr_engine, "_call_ocr_vlm_page", _fake_vlm)
    monkeypatch.setattr(ocr_engine, "_get_rapid_ocr_engine", lambda: object())
    monkeypatch.setattr(
        ocr_engine,
        "run_local_rapidocr_image",
        lambda img_bytes, img_height=None: "第2页本地 RapidOCR 兜底识别成功内容。",
    )

    res = ocr_engine.ocr_pdf_pages(pdf_bytes)
    assert res.engine_used == "mixed"
    assert res.vlm_pages == 1
    assert res.local_pages == 1
    assert "云端识别成功" in res.pages[1]
    assert "本地 RapidOCR 兜底" in res.pages[2]


def test_convert_hybrid_pdf_merges_native_and_ocr_pages(monkeypatch):
    hybrid_pdf = _build_hybrid_pdf()
    called_pages: list[list[int] | None] = []

    def _fake_ocr(pdf_bytes, *, page_numbers=None, max_pages=None, progress_callback=None):
        called_pages.append(page_numbers)
        return ocr_engine.OcrResult(
            pages={2: "## 第二章 扫描页正文\n\n北区应急排涝标准达到 85 mm/h。"},
            total_pages=2,
            requested_pages=1,
            engine_used="local",
            local_pages=1,
        )

    monkeypatch.setattr(ocr_engine, "ocr_pdf_pages", _fake_ocr)

    converted = convert_to_standard_markdown("hybrid_report.pdf", hybrid_pdf, doc_type="report")
    assert called_pages == [[2]]
    assert "Urban Resilience Annual Report 2026" in converted.markdown
    assert "北区应急排涝标准达到 85 mm/h" in converted.markdown


def test_convert_scanned_pdf_error_reports_diagnostics_without_name_error(monkeypatch):
    pure_pdf = _build_scanned_pdf(["Empty scan"])

    def _boom(*args, **kwargs):
        raise RuntimeError("模拟 OCR 通道中断")

    monkeypatch.setattr(ocr_engine, "ocr_pdf_pages", _boom)

    with pytest.raises(ValueError, match="模拟 OCR 通道中断"):
        convert_to_standard_markdown("broken_scan.pdf", pure_pdf, doc_type="auto")


def test_reconstruct_rapidocr_markdown_clusters_lines_and_paragraphs():
    raw_items = [
        [[[10, 10], [200, 10], [200, 32], [10, 32]], "第一章 总则", 0.99],
        [[[10, 70], [180, 70], [180, 92], [10, 92]], "第一条 为加强城市韧性建设", 0.98],
        [[[185, 71], [320, 71], [320, 92], [185, 92]], "制定本管理办法。", 0.97],
        [[[10, 102], [260, 102], [260, 124], [10, 124]], "第二条 适用于京津冀区域。", 0.96],
    ]
    md = ocr_engine._reconstruct_rapidocr_markdown(raw_items, img_height=842.0)
    assert "第一章 总则" in md
    assert "第一条 为加强城市韧性建设制定本管理办法。" in md
    assert "第二条 适用于京津冀区域。" in md


def test_garbled_pdf_metadata_title_falls_back_to_filename():
    from app.services.markdown_converter import _is_valid_title_candidate, _pick_title

    garbled = "àº~v*zhÞL¡‡La‰_*)*z_-ý?œQ"
    assert _is_valid_title_candidate(garbled) is False
    assert _is_valid_title_candidate("《无人驾驶航空器飞行管理暂行条例》") is True
    assert _is_valid_title_candidate("Urban Resilience Assessment in Coastal Cities") is True
    assert (
        _pick_title("《无人驾驶航空器飞行管理暂行条例》.pdf", garbled, None)
        == "《无人驾驶航空器飞行管理暂行条例》"
    )

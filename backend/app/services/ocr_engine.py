"""
Dual-engine OCR pipeline for scanned / image-only / hybrid PDF pages:
  1. Cloud Vision-Language Model (standard multimodal `/chat/completions` HTTP API, e.g. SiliconFlow Qwen-VL / DeepSeek-OCR)
     with bounded concurrency, permanent vs. transient error classification, and exponential backoff.
  2. Local offline RapidOCR (PP-OCRv4 ONNX via `rapidocr-onnxruntime`, pure CPU, zero API cost)
     used automatically as fallback whenever cloud VLM is unavailable, rate-limited, or fails on
     individual pages (or directly when `OCR_ENGINE_MODE=local`).

Also provides fast per-page scanned-page detection (`inspect_pdf_ocr_pages`) and an in-memory
progress registry so background OCR jobs can stream live page-by-page progress to the UI.
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import logging
import random
import re
import statistics
import threading
import time
import uuid

import httpx

from ..config import settings

logger = logging.getLogger(__name__)

_OCR_SYSTEM_PROMPT = (
    "你是高精度中文与英文扫描文档 OCR 排版转录专家。请完整、忠实地识别图片中的所有文字内容并输出标准 Markdown：\n"
    "1. 保持原有条文、章节标题（如 第X章 / 第X条 / 一、 / 1.1）与段落结构，表格转为 Markdown 表格。\n"
    "2. 忽略页眉、页脚、纯页码与水印，严禁编造或遗漏原文条款与数字。\n"
    "3. 仅输出识别后的正文 Markdown，不要附加额外解释。"
)

_MEANINGFUL_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbfA-Za-z0-9]")
_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
_PAGE_NUM_ONLY_RE = re.compile(r"^[\-\s—–·•第页共/]*\d{1,4}[\-\s—–·•页]*$")
_SECTION_START_RE = re.compile(
    r"^(?:第[一二三四五六七八九十百千0-9]+[章节篇部条]|"
    r"[一二三四五六七八九十]+[、\.．]|"
    r"\d{1,2}(?:\.\d{1,2}){0,3}[\.\s]+[\u4e00-\u9fffA-Za-z]|"
    r"附\s*录\s*[A-Z]|"
    r"[（(][一二三四五六七八九十0-9]+[）)])"
)
_TERMINAL_PUNCT = ("。", "！", "？", ".", "!", "?", "；", ";", "：", ":")

ProgressCallback = Callable[[int, int, str], None]

_RAPID_OCR_LOCK = threading.Lock()
_RAPID_OCR_ENGINE = None
_RAPID_OCR_INIT_ERROR: str | None = None

_PROGRESS_LOCK = threading.Lock()
_DOC_OCR_PROGRESS: dict[str, dict] = {}
_PROGRESS_RETENTION_SECONDS = 600.0


@dataclass
class OcrResult:
    pages: dict[int, str]
    total_pages: int
    requested_pages: int
    engine_used: str  # "vlm" | "local" | "mixed" | "none"
    vlm_model: str | None = None
    vlm_pages: int = 0
    local_pages: int = 0
    failed_pages: list[int] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)

    @property
    def blocks(self) -> list[str]:
        return [
            f"<!-- page: {pnum} -->\n\n{self.pages[pnum]}"
            for pnum in sorted(self.pages.keys())
            if self.pages[pnum].strip()
        ]


def set_document_ocr_progress(
    doc_id: uuid.UUID | str,
    *,
    stage: str,
    done_pages: int = 0,
    total_pages: int = 0,
    engine: str | None = None,
    message: str | None = None,
    done: bool = False,
) -> None:
    key = str(doc_id)
    now = time.monotonic()
    with _PROGRESS_LOCK:
        _prune_progress_locked(now)
        _DOC_OCR_PROGRESS[key] = {
            "stage": stage,
            "done_pages": max(0, int(done_pages)),
            "total_pages": max(0, int(total_pages)),
            "engine": engine,
            "message": message,
            "_done": done,
            "_updated_at": now,
        }


def get_document_ocr_progress(doc_id: uuid.UUID | str) -> dict | None:
    key = str(doc_id)
    now = time.monotonic()
    with _PROGRESS_LOCK:
        _prune_progress_locked(now)
        entry = _DOC_OCR_PROGRESS.get(key)
        if not entry:
            return None
        return {
            "stage": entry["stage"],
            "done_pages": entry["done_pages"],
            "total_pages": entry["total_pages"],
            "engine": entry["engine"],
            "message": entry["message"],
        }


def clear_document_ocr_progress(doc_id: uuid.UUID | str) -> None:
    with _PROGRESS_LOCK:
        _DOC_OCR_PROGRESS.pop(str(doc_id), None)


def _prune_progress_locked(now: float) -> None:
    expired = [
        k
        for k, v in _DOC_OCR_PROGRESS.items()
        if v.get("_done") and (now - float(v.get("_updated_at") or 0.0)) > _PROGRESS_RETENTION_SECONDS
    ]
    for k in expired:
        _DOC_OCR_PROGRESS.pop(k, None)


def _count_meaningful_page_chars(text: str) -> int:
    lines = [ln.strip() for ln in (text or "").splitlines() if ln.strip()]
    body_lines = [ln for ln in lines if not _PAGE_NUM_ONLY_RE.match(ln)]
    return len(_MEANINGFUL_CHAR_RE.findall("".join(body_lines)))


def inspect_pdf_ocr_pages(pdf_bytes: bytes, max_pages: int | None = None) -> tuple[int, list[int]]:
    """Fast per-page inspection returning (total_pages, 1-based scanned page numbers needing OCR)."""
    try:
        import pymupdf as fitz
    except ImportError:  # pragma: no cover
        import fitz  # type: ignore[no-redef]

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        total_pages = len(doc)
        limit = min(total_pages, max_pages or settings.ocr_vlm_max_pages)
        scanned_pages: list[int] = []
        total_chars = 0
        for idx in range(limit):
            page = doc[idx]
            text = page.get_text("text") or ""
            chars = _count_meaningful_page_chars(text)
            total_chars += chars
            has_images = bool(page.get_images(full=False))
            if chars < 25 and (has_images or chars < 8):
                scanned_pages.append(idx + 1)

        # Fallback: if entire PDF has almost no extractable text, schedule all pages up to limit
        if not scanned_pages and limit > 0 and total_chars < max(40, limit * 15):
            scanned_pages = list(range(1, limit + 1))

        return total_pages, scanned_pages
    finally:
        doc.close()


def _resolve_ocr_vlm_config() -> tuple[str, str, list[str]]:
    """Resolve Vision OCR endpoint, API key, and candidate models (reusing LLM key automatically)."""
    base_url = (
        settings.ocr_vlm_base_url.strip()
        or (settings.formula_vlm_base_url.strip() if settings.formula_vlm_api_key.strip() else "")
        or settings.llm_base_url.strip()
    )
    api_key = (
        settings.ocr_vlm_api_key.strip()
        or settings.formula_vlm_api_key.strip()
        or settings.llm_api_key.strip()
    )
    if not base_url or not api_key:
        return "", "", []

    if settings.ocr_vlm_model.strip():
        models = [m.strip() for m in settings.ocr_vlm_model.split(",") if m.strip()]
    elif "siliconflow" in base_url.lower():
        models = [
            "Qwen/Qwen3-VL-8B-Instruct",
            "Qwen/Qwen3-VL-30B-A3B-Instruct",
            "Qwen/Qwen3-VL-32B-Instruct",
            "deepseek-ai/DeepSeek-OCR",
        ]
    elif settings.formula_vlm_api_key.strip() and settings.formula_vlm_model.strip():
        models = [settings.formula_vlm_model.strip()]
    else:
        models = ["gpt-4o-mini", "qwen-vl-max"]
    return base_url.rstrip("/"), api_key, models


def _clean_vlm_markdown(content: str) -> str:
    cleaned = (content or "").strip()
    cleaned = re.sub(r"^```(?:markdown|md)?\s*\n", "", cleaned)
    cleaned = re.sub(r"\n```\s*$", "", cleaned).strip()
    return cleaned


def _parse_retry_after(headers: httpx.Headers, attempt: int) -> float:
    raw = headers.get("retry-after")
    if raw:
        try:
            return min(15.0, max(0.5, float(raw)))
        except ValueError:
            pass
    base = 1.5 * (2**attempt)
    return min(12.0, base + random.uniform(0.1, 0.6))


def _call_ocr_vlm_page(
    base_url: str,
    api_key: str,
    model: str,
    img_bytes: bytes,
    page_num: int,
    mime: str = "image/jpeg",
    retries: int = 2,
) -> tuple[str | None, bool, str | None]:
    """Call Vision OCR on a single rendered PDF page.

    Returns ``(extracted_markdown_or_none, model_is_available, error_reason_or_none)``.
    """
    b64 = base64.b64encode(img_bytes).decode("ascii")
    url = f"{base_url}/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": 2400,
        "messages": [
            {"role": "system", "content": _OCR_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    {
                        "type": "text",
                        "text": (
                            f"请准确识别第 {page_num} 页扫描文档的全部文字内容并输出标准 Markdown。"
                            "若本页为空白页，仅回复空字符串。"
                        ),
                    },
                ],
            },
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    last_error: str | None = None
    for attempt in range(retries + 1):
        try:
            with httpx.Client(timeout=settings.ocr_vlm_timeout_seconds) as client:
                resp = client.post(url, json=payload, headers=headers)
                if resp.status_code in (400, 401, 402, 403, 404):
                    snippet = resp.text[:180].strip()
                    reason = f"{model} 返回 HTTP {resp.status_code}: {snippet}"
                    logger.warning("扫描 PDF OCR 模型不可用 (page=%s): %s", page_num, reason)
                    return None, False, reason
                if resp.status_code == 429 or resp.status_code >= 500 or resp.status_code == 408:
                    snippet = resp.text[:160].strip()
                    last_error = f"{model} 第 {page_num} 页瞬时错误 HTTP {resp.status_code}: {snippet}"
                    logger.warning(
                        "扫描 PDF OCR 瞬时错误 (model=%s, page=%s, status=%s, attempt=%s/%s): %s",
                        model,
                        page_num,
                        resp.status_code,
                        attempt + 1,
                        retries + 1,
                        snippet,
                    )
                    if attempt < retries:
                        time.sleep(_parse_retry_after(resp.headers, attempt))
                        continue
                    return None, True, last_error
                if resp.status_code >= 400:
                    last_error = f"{model} 第 {page_num} 页错误 HTTP {resp.status_code}: {resp.text[:160]}"
                    return None, False, last_error
                data = resp.json()
            content = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
            cleaned = _clean_vlm_markdown(content)
            return (cleaned if len(cleaned) >= 4 else None), True, None
        except Exception as exc:
            last_error = f"{model} 第 {page_num} 页网络/超时异常: {exc}"
            logger.warning(
                "扫描 PDF OCR 异常 (model=%s, page=%s, attempt=%s/%s): %s",
                model,
                page_num,
                attempt + 1,
                retries + 1,
                exc,
            )
            if attempt < retries:
                time.sleep(min(8.0, 1.2 * (2**attempt)))
                continue
            return None, True, last_error
    return None, True, last_error


def _get_rapid_ocr_engine():
    global _RAPID_OCR_ENGINE, _RAPID_OCR_INIT_ERROR
    if _RAPID_OCR_ENGINE is not None:
        return _RAPID_OCR_ENGINE
    with _RAPID_OCR_LOCK:
        if _RAPID_OCR_ENGINE is not None:
            return _RAPID_OCR_ENGINE
        try:
            from rapidocr_onnxruntime import RapidOCR

            _RAPID_OCR_ENGINE = RapidOCR()
            _RAPID_OCR_INIT_ERROR = None
            logger.info("本地 RapidOCR (PP-OCRv4 ONNX) 引擎初始化完成")
            return _RAPID_OCR_ENGINE
        except Exception as exc:
            _RAPID_OCR_INIT_ERROR = str(exc)
            logger.warning("本地 RapidOCR 引擎不可用: %s", exc)
            return None


def is_local_rapidocr_available() -> bool:
    return _get_rapid_ocr_engine() is not None


def _reconstruct_rapidocr_markdown(raw_items: list, img_height: float | None = None) -> str:
    """Group RapidOCR boxes into visual reading lines and merge wrapped body lines into paragraphs."""
    boxes: list[tuple[float, float, float, float, str]] = []
    for item in raw_items or []:
        if not item or len(item) < 2:
            continue
        quad = item[0]
        text = str(item[1] or "").strip()
        score = float(item[2]) if len(item) >= 3 and item[2] is not None else 1.0
        if not text or score < 0.35:
            continue
        try:
            xs = [float(pt[0]) for pt in quad]
            ys = [float(pt[1]) for pt in quad]
        except Exception:
            continue
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        if img_height and _PAGE_NUM_ONLY_RE.match(text) and (y0 < img_height * 0.07 or y1 > img_height * 0.93):
            continue
        boxes.append((x0, y0, x1, y1, text))

    if not boxes:
        return ""

    heights = [max(4.0, b[3] - b[1]) for b in boxes]
    med_h = statistics.median(heights) if heights else 18.0
    y_tol = max(6.0, med_h * 0.6)

    # Sort by vertical center then x0, and cluster into horizontal lines
    boxes.sort(key=lambda b: ((b[1] + b[3]) * 0.5, b[0]))
    rows: list[list[tuple[float, float, float, float, str]]] = []
    row_ycs: list[float] = []
    for box in boxes:
        yc = (box[1] + box[3]) * 0.5
        if not rows or abs(yc - row_ycs[-1]) > y_tol:
            rows.append([box])
            row_ycs.append(yc)
        else:
            rows[-1].append(box)
            row_ycs[-1] = (row_ycs[-1] + yc) * 0.5

    merged_lines: list[tuple[float, float, float, float, str]] = []
    for row in rows:
        row.sort(key=lambda b: b[0])
        parts: list[str] = [row[0][4]]
        for prev_b, cur_b in zip(row, row[1:]):
            prev_t = parts[-1]
            cur_t = cur_b[4]
            x_gap = cur_b[0] - prev_b[2]
            if x_gap > med_h * 2.2:
                parts.append("  ")
            elif _CJK_CHAR_RE.search(prev_t[-1:]) and _CJK_CHAR_RE.search(cur_t[:1]):
                pass
            elif cur_t[:1] in "，。；：！？、）)】》" or prev_t[-1:] in "（(【《“":
                pass
            else:
                parts.append(" ")
            parts.append(cur_t)
        line_text = "".join(parts).strip()
        if not line_text:
            continue
        merged_lines.append(
            (
                min(b[0] for b in row),
                min(b[1] for b in row),
                max(b[2] for b in row),
                max(b[3] for b in row),
                line_text,
            )
        )

    if not merged_lines:
        return ""

    # Merge consecutive visual lines into coherent paragraphs
    paragraphs: list[str] = []
    cur_para = merged_lines[0][4]
    prev_y1 = merged_lines[0][3]
    prev_h = max(4.0, merged_lines[0][3] - merged_lines[0][1])

    for _x0, y0, _x1, y1, text in merged_lines[1:]:
        line_h = max(4.0, y1 - y0)
        gap = y0 - prev_y1
        starts_new_block = (
            gap > max(med_h * 1.15, prev_h * 1.15)
            or bool(_SECTION_START_RE.match(text))
            or bool(_SECTION_START_RE.match(cur_para) and len(cur_para) <= 36)
            or cur_para.endswith(_TERMINAL_PUNCT)
        )
        if starts_new_block:
            paragraphs.append(cur_para)
            cur_para = text
        else:
            joiner = "" if (_CJK_CHAR_RE.search(cur_para[-1:]) and _CJK_CHAR_RE.search(text[:1])) else " "
            cur_para = f"{cur_para}{joiner}{text}"
        prev_y1 = y1
        prev_h = line_h

    if cur_para:
        paragraphs.append(cur_para)
    return "\n\n".join(paragraphs).strip()


def run_local_rapidocr_image(img_bytes: bytes, img_height: float | None = None) -> str | None:
    """Run local CPU RapidOCR on a single rendered page image."""
    engine = _get_rapid_ocr_engine()
    if engine is None:
        return None
    try:
        raw_items, _elapse = engine(img_bytes)
        text = _reconstruct_rapidocr_markdown(raw_items or [], img_height=img_height)
        return text if len(text) >= 4 else None
    except Exception as exc:
        logger.warning("本地 RapidOCR 单页识别失败: %s", exc)
        return None


def _render_pdf_pages(
    pdf_bytes: bytes,
    page_numbers: list[int] | None = None,
    max_pages: int | None = None,
) -> tuple[list[tuple[int, bytes, float]], int]:
    """Render selected 1-based PDF pages to JPEG/PNG bytes for OCR."""
    try:
        import pymupdf as fitz
    except ImportError:  # pragma: no cover
        import fitz  # type: ignore[no-redef]

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        total_pages = len(doc)
        limit = min(total_pages, max_pages or settings.ocr_vlm_max_pages)
        if page_numbers is None:
            target_nums = list(range(1, limit + 1))
        else:
            seen: set[int] = set()
            target_nums = []
            for pnum in page_numbers:
                if 1 <= pnum <= total_pages and pnum not in seen:
                    seen.add(pnum)
                    target_nums.append(pnum)
                    if len(target_nums) >= limit:
                        break

        rendered: list[tuple[int, bytes, float]] = []
        for pnum in target_nums:
            page = doc[pnum - 1]
            rect = page.rect
            max_side = max(float(rect.width), float(rect.height), 1.0)
            zoom = min(2.2, max(1.4, 1500.0 / max_side))
            pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
            try:
                img_bytes = pix.tobytes("jpeg", jpg_quality=85)
            except Exception:
                img_bytes = pix.tobytes("png")
            rendered.append((pnum, img_bytes, float(pix.height)))
        return rendered, total_pages
    finally:
        doc.close()


def ocr_pdf_pages(
    pdf_bytes: bytes,
    *,
    page_numbers: list[int] | None = None,
    max_pages: int | None = None,
    progress_callback: ProgressCallback | None = None,
) -> OcrResult:
    """Run dual-engine OCR on specified PDF pages (or all pages up to max_pages when omitted)."""
    mode = (settings.ocr_engine_mode or "auto").strip().lower()
    if mode == "off":
        return OcrResult(
            pages={},
            total_pages=0,
            requested_pages=0,
            engine_used="none",
            diagnostics=["OCR 已通过 OCR_ENGINE_MODE=off 关闭"],
        )

    page_images, total_pages = _render_pdf_pages(pdf_bytes, page_numbers=page_numbers, max_pages=max_pages)
    requested = len(page_images)
    if not page_images:
        return OcrResult(pages={}, total_pages=total_pages, requested_pages=0, engine_used="none")

    allow_vlm = mode in {"auto", "vlm"}
    allow_local = mode in {"auto", "local"}

    results_by_page: dict[int, str] = {}
    diagnostics: list[str] = []
    vlm_pages = 0
    local_pages = 0
    working_model: str | None = None

    done_lock = threading.Lock()
    done_pages: set[int] = set()

    def _notify_progress(pnum: int, engine_label: str) -> None:
        with done_lock:
            done_pages.add(pnum)
            done_count = len(done_pages)
        if progress_callback:
            try:
                progress_callback(done_count, requested, engine_label)
            except Exception:
                pass

    # Stage 1: Try cloud VLM if enabled & configured
    vlm_failed_items: list[tuple[int, bytes, float]] = []
    if allow_vlm:
        base_url, api_key, candidate_models = _resolve_ocr_vlm_config()
        if base_url and api_key and candidate_models:
            probe_indices = [0] + ([1] if len(page_images) > 1 else [])
            for cand in candidate_models:
                model_ok = False
                for p_idx in probe_indices:
                    pnum, ibytes, _ih = page_images[p_idx]
                    mime = "image/jpeg" if ibytes[:2] == b"\xff\xd8" else "image/png"
                    txt, available, err = _call_ocr_vlm_page(
                        base_url, api_key, cand, ibytes, pnum, mime=mime, retries=1
                    )
                    if err:
                        diagnostics.append(err)
                    if not available:
                        model_ok = False
                        break
                    model_ok = True
                    if txt:
                        results_by_page[pnum] = txt
                        vlm_pages += 1
                        _notify_progress(pnum, f"vlm:{cand}")
                        break
                if model_ok:
                    working_model = cand
                    break

            if working_model:
                remaining = [item for item in page_images if item[0] not in results_by_page]
                if remaining:
                    max_workers = max(1, min(6, int(settings.ocr_vlm_concurrency or 2)))

                    def _vlm_worker(item: tuple[int, bytes, float]) -> tuple[tuple[int, bytes, float], str | None, str | None]:
                        pnum, ibytes, _ih = item
                        mime = "image/jpeg" if ibytes[:2] == b"\xff\xd8" else "image/png"
                        txt, _avail, err = _call_ocr_vlm_page(
                            base_url, api_key, working_model, ibytes, pnum, mime=mime, retries=2
                        )
                        return item, txt, err

                    with ThreadPoolExecutor(max_workers=max_workers) as pool:
                        for item, txt, err in pool.map(_vlm_worker, remaining):
                            pnum = item[0]
                            if err:
                                diagnostics.append(err)
                            if txt:
                                results_by_page[pnum] = txt
                                vlm_pages += 1
                                _notify_progress(pnum, f"vlm:{working_model}")
                            else:
                                vlm_failed_items.append(item)
            else:
                vlm_failed_items = list(page_images)
        else:
            diagnostics.append("未配置云端视觉 OCR API Key/URL")
            vlm_failed_items = list(page_images)
    else:
        vlm_failed_items = list(page_images)

    # Stage 2: Local RapidOCR fallback for any pages not recognized by VLM (or all pages in `local` mode)
    failed_pages: list[int] = []
    if allow_local and vlm_failed_items:
        engine = _get_rapid_ocr_engine()
        if engine is not None:
            for pnum, ibytes, ih in vlm_failed_items:
                txt = run_local_rapidocr_image(ibytes, img_height=ih)
                if txt:
                    results_by_page[pnum] = txt
                    local_pages += 1
                else:
                    failed_pages.append(pnum)
                _notify_progress(pnum, "local:rapidocr")
        else:
            if _RAPID_OCR_INIT_ERROR:
                diagnostics.append(f"本地 RapidOCR 不可用: {_RAPID_OCR_INIT_ERROR}")
            failed_pages.extend(item[0] for item in vlm_failed_items)
    else:
        failed_pages.extend(item[0] for item in vlm_failed_items)

    if vlm_pages > 0 and local_pages > 0:
        engine_used = "mixed"
    elif vlm_pages > 0:
        engine_used = "vlm"
    elif local_pages > 0:
        engine_used = "local"
    else:
        engine_used = "none"

    logger.info(
        "PDF OCR 完成: engine=%s, model=%s, vlm_pages=%s, local_pages=%s, failed=%s/%s",
        engine_used,
        working_model,
        vlm_pages,
        local_pages,
        len(failed_pages),
        requested,
    )

    return OcrResult(
        pages=results_by_page,
        total_pages=total_pages,
        requested_pages=requested,
        engine_used=engine_used,
        vlm_model=working_model,
        vlm_pages=vlm_pages,
        local_pages=local_pages,
        failed_pages=sorted(set(failed_pages)),
        diagnostics=diagnostics[:6],
    )


def ocr_scanned_pdf_bytes(
    pdf_bytes: bytes,
    max_pages: int | None = None,
    page_numbers: list[int] | None = None,
    progress_callback: ProgressCallback | None = None,
) -> tuple[list[str], int]:
    """Compatibility wrapper returning ``(page_markdown_blocks, total_pages)``."""
    result = ocr_pdf_pages(
        pdf_bytes,
        page_numbers=page_numbers,
        max_pages=max_pages,
        progress_callback=progress_callback,
    )
    return result.blocks, result.total_pages

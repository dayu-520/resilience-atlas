"""
Plan A: On-demand Cloud Vision / Formula-to-LaTeX Page Enhancer.

Detects PDF pages that contain dense mathematical formulas (Unicode Private-Use-Area math symbols
from MathType / Founder Apabi, dense operators like ∑ ∫ ≥ ≤ ∈, or numbered equations), renders
ONLY those pages to PNG, and transcribes them via a multimodal VLM `/chat/completions` API
(e.g. Qwen-VL on DashScope or SiliconFlow) into clean Markdown with `$...$` inline and `$$...$$` display LaTeX.

When `FORMULA_VLM_API_KEY` is not configured, this module is a fast zero-cost no-op.
"""

from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import logging
import re

import httpx

from ..config import settings

logger = logging.getLogger(__name__)

# Windows Symbol / MathType Private-Use-Area (U+F020..U+F0FF) -> standard Unicode math/Greek map.
# Decodes inline variables & operators in Chinese/English PDFs (e.g. \uf077->ω, \uf0ce->∈, \uf0e5->∑).
_SYMBOL_PUA_MAP: dict[int, str] = {
    0xF020: " ",
    0xF022: "∀",
    0xF024: "∃",
    0xF025: "%",
    0xF026: "&",
    0xF027: "∋",
    0xF028: "(",
    0xF029: ")",
    0xF02A: "∗",
    0xF02B: "+",
    0xF02C: ",",
    0xF02D: "−",
    0xF02E: ".",
    0xF02F: "/",
    0xF03A: ":",
    0xF03B: ";",
    0xF03C: "<",
    0xF03D: "=",
    0xF03E: ">",
    0xF040: "≅",
    0xF041: "Α",
    0xF042: "Β",
    0xF043: "Χ",
    0xF044: "Δ",
    0xF045: "Ε",
    0xF046: "Φ",
    0xF047: "Γ",
    0xF048: "Η",
    0xF049: "Ι",
    0xF04A: "ϑ",
    0xF04B: "Κ",
    0xF04C: "Λ",
    0xF04D: "Μ",
    0xF04E: "Ν",
    0xF04F: "Ο",
    0xF050: "Π",
    0xF051: "Θ",
    0xF052: "Ρ",
    0xF053: "Σ",
    0xF054: "Τ",
    0xF055: "Υ",
    0xF056: "ς",
    0xF057: "Ω",
    0xF058: "Ξ",
    0xF059: "Ψ",
    0xF05A: "Ζ",
    0xF05B: "[",
    0xF05C: "∴",
    0xF05D: "]",
    0xF05E: "⊥",
    0xF05F: "_",
    0xF061: "α",
    0xF062: "β",
    0xF063: "χ",
    0xF064: "δ",
    0xF065: "ε",
    0xF066: "φ",
    0xF067: "γ",
    0xF068: "η",
    0xF069: "ι",
    0xF06A: "ϕ",
    0xF06B: "κ",
    0xF06C: "λ",
    0xF06D: "μ",
    0xF06E: "ν",
    0xF06F: "ο",
    0xF070: "π",
    0xF071: "θ",
    0xF072: "ρ",
    0xF073: "σ",
    0xF074: "τ",
    0xF075: "υ",
    0xF076: "ϖ",
    0xF077: "ω",
    0xF078: "ξ",
    0xF079: "ψ",
    0xF07A: "ζ",
    0xF07B: "{",
    0xF07C: "|",
    0xF07D: "}",
    0xF07E: "~",
    0xF0A2: "′",
    0xF0A3: "≤",
    0xF0A4: "/",
    0xF0A5: "∞",
    0xF0AB: "↔",
    0xF0AC: "←",
    0xF0AD: "↑",
    0xF0AE: "→",
    0xF0AF: "↓",
    0xF0B0: "°",
    0xF0B1: "±",
    0xF0B2: "″",
    0xF0B3: "≥",
    0xF0B4: "×",
    0xF0B5: "∝",
    0xF0B6: "∂",
    0xF0B7: "•",
    0xF0B8: "÷",
    0xF0B9: "≠",
    0xF0BA: "≡",
    0xF0BB: "≈",
    0xF0BC: "…",
    0xF0C5: "⊕",
    0xF0C6: "∅",
    0xF0C7: "∩",
    0xF0C8: "∪",
    0xF0C9: "⊃",
    0xF0CA: "⊇",
    0xF0CB: "⊄",
    0xF0CC: "⊂",
    0xF0CD: "⊆",
    0xF0CE: "∈",
    0xF0CF: "∉",
    0xF0D0: "∠",
    0xF0D1: "∇",
    0xF0D5: "∏",
    0xF0D6: "√",
    0xF0D7: "·",
    0xF0D8: "¬",
    0xF0D9: "∧",
    0xF0DA: "∨",
    0xF0DB: "⇔",
    0xF0DC: "⇐",
    0xF0DE: "⇒",
    0xF0E5: "∑",
    0xF0F2: "∫",
}
_CMEX_STRIP_RE = re.compile(r"[\uf8e5-\uf8ff\x00-\x08\x0b\x0c\x0e-\x1f]")


def decode_symbol_pua_text(text: str) -> str:
    """Translate Windows Symbol / MathType PUA codepoints into clean Unicode math/Greek characters."""
    if not text:
        return text
    if not any(0xF020 <= ord(ch) <= 0xF8FF or ord(ch) < 0x20 for ch in text):
        return text
    out = text.translate(_SYMBOL_PUA_MAP)
    return _CMEX_STRIP_RE.sub("", out)


@dataclass
class ExtractedFormula:
    formula_id: str  # Normalized ID like `"3"`, `"4.1"`, `"2-1"`
    formula_label: str  # Display label like `"式 (3)"` or `"Eq. (3)"`
    page_number: int
    bbox: tuple[float, float, float, float]
    y_pos: float
    latex: str | None = None
    raw_text: str = ""
    png_bytes: bytes | None = None
    section_heading_hint: str | None = None


_MATH_FONT_RE = re.compile(
    r"(?:symbol|cmmi|cmsy|cmex|cmr\d|pazomath|cambriamath|mt-?extra|euclid|msbm|msam|stix|math|txsy|txmi|pxsy|pxmi)",
    re.IGNORECASE,
)
_EQ_TAG_ONLY_RE = re.compile(r"^[（(]\s*(\d{1,2}(?:[\.\-]\d{1,2})?)\s*[）)]$")
_EQ_TAG_TRAIL_RE = re.compile(r"^(.*?)\s+[（(]\s*(\d{1,2}(?:[\.\-]\d{1,2})?)\s*[）)]$")
_FORMULA_MATH_WORDS = frozenset(
    {"max", "min", "argmax", "argmin", "log", "ln", "exp", "sin", "cos", "tan", "lim", "sum", "sup", "inf", "det", "mod", "s.t", "st", "where", "if", "for", "and", "or", "otherwise"}
)
_FORMULA_CROP_VLM_PROMPT = (
    "你是学术论文数学公式高精度识别专家。请将图片中的数学公式精确转录为标准 LaTeX 代码。\n"
    "要求：\n"
    "1. 只输出纯 LaTeX 公式本体（不要输出 ```latex 代码块、不要输出 $$ 包裹符、不要输出任何中文解释）。\n"
    "2. 严格还原所有上下标、求和号 \\sum、分式 \\frac、希腊字母、不等号 \\le / \\ge、属于 \\in、任意 \\forall、分段函数 \\begin{cases}...\\end{cases} 等。\n"
    "3. 若图片右侧带有公式编号如 (3) 或 (3.1)，请在末尾加上 \\tag{3} 或 \\tag{3.1}。\n"
    "4. 严禁编造或修改原公式中的任何字母、下标、符号和数字。"
)

_OCR_SYSTEM_PROMPT = (
    "你是高精度中文与英文扫描文档 OCR 排版转录专家。请完整、忠实地识别图片中的所有文字内容并输出标准 Markdown：\n"
    "1. 保持原有条文、章节标题（如 第X章 / 第X条 / 一、 / 1.1）与段落结构，表格转为 Markdown 表格。\n"
    "2. 忽略页眉、页脚、纯页码与水印，严禁编造或遗漏原文条款与数字。\n"
    "3. 仅输出识别后的正文 Markdown，不要附加额外解释。"
)

_PUA_CHAR_RE = re.compile(r"[\uf000-\uf8ff]")
_MATH_OP_RE = re.compile(r"[∑∫∏√∞≈≠≤≥∈∉∀∃∂∇λθμσΩαβγδε±×÷]")
_EQ_NUM_RE = re.compile(r"(?:^|\s)[（(]\d{1,2}[）)](?:\s|$)")

_FORMULA_SYSTEM_PROMPT = (
    "你是学术论文高保真排版转录专家。请将图片中的这一页学术论文按正确的阅读顺序（如双栏/三栏先左后右）"
    "完整转录为标准 Markdown：\n"
    "1. 所有行内数学符号与公式必须使用标准 LaTeX 行内格式 `$...$`；所有独立公式块使用 `$$...$$`。\n"
    "2. 保留章节标题层级（`##` / `###` / `####`），完整保留表格为标准 Markdown 表格。\n"
    "3. 去除页眉、页脚与页码，不要编造或遗漏原文任何文字与数值，只输出转录后的 Markdown 正文。"
)


def page_has_dense_formulas(page_dict: dict, page_text: str) -> bool:
    """Heuristically identify pages with mathematical formulas that pure text extraction mangles."""
    raw_spans_text = "".join(
        str(sp.get("text") or "")
        for blk in (page_dict.get("blocks") or [])
        if blk.get("type") == 0
        for ln in (blk.get("lines") or [])
        for sp in (ln.get("spans") or [])
    )
    pua_hits = len(_PUA_CHAR_RE.findall(raw_spans_text))
    if pua_hits >= 3:
        return True
    op_hits = len(_MATH_OP_RE.findall(raw_spans_text + page_text))
    eq_hits = len(_EQ_NUM_RE.findall(page_text))
    if op_hits >= 4 or (op_hits >= 2 and eq_hits >= 2):
        return True
    return False


def transcribe_formula_page_vlm(png_bytes: bytes) -> str | None:
    """Call multimodal Vision API to transcribe a formula-heavy PDF page into LaTeX Markdown."""
    if not settings.formula_parser_configured:
        return None

    b64 = base64.b64encode(png_bytes).decode("ascii")
    url = settings.formula_vlm_base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": settings.formula_vlm_model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": _FORMULA_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "请将该页学术论文完整转录为含标准 LaTeX 公式的 Markdown。"},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                ],
            },
        ],
    }
    headers = {
        "Authorization": f"Bearer {settings.formula_vlm_api_key.strip()}",
        "Content-Type": "application/json",
    }
    try:
        with httpx.Client(timeout=settings.formula_vlm_timeout_seconds) as client:
            resp = client.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
        content = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        cleaned = content.strip()
        # Strip accidental ```markdown ... ``` fence
        cleaned = re.sub(r"^```(?:markdown|md)?\s*\n", "", cleaned)
        cleaned = re.sub(r"\n```\s*$", "", cleaned).strip()
        return cleaned if len(cleaned) >= 40 else None
    except Exception as exc:
        logger.warning("云端公式 VLM 识别失败，自动回退本地文本层解析: %s", exc)
        return None


def enhance_pdf_page_formulas(page, page_dict: dict, fallback_page_md: str) -> str | None:
    """
    If cloud formula VLM is configured and this page has dense formulas, render at 200 DPI
    and return transcribed LaTeX Markdown; otherwise return None to keep fast local extraction.
    """
    if not settings.formula_parser_configured:
        return None
    if not page_has_dense_formulas(page_dict, fallback_page_md):
        return None
    try:
        pix = page.get_pixmap(dpi=200)
        png_bytes = pix.tobytes("png")
    except Exception as exc:
        logger.warning("公式页渲染 PNG 失败: %s", exc)
        return None
    return transcribe_formula_page_vlm(png_bytes)


def _resolve_ocr_vlm_config() -> tuple[str, str, list[str]]:
    """Resolve Vision OCR endpoint, API key, and candidate models (reusing SiliconFlow LLM key automatically)."""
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
        models = [settings.ocr_vlm_model.strip()]
    elif "siliconflow" in base_url.lower():
        # Live-verified active Vision/OCR models on SiliconFlow (Qwen2.5-VL was disabled)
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


def _call_ocr_vlm_page(
    base_url: str,
    api_key: str,
    model: str,
    img_bytes: bytes,
    page_num: int,
    mime: str = "image/jpeg",
    retries: int = 1,
) -> tuple[str | None, bool]:
    """Call Vision OCR on a single rendered PDF page.
    Returns (extracted_markdown_or_none, model_is_available)."""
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
                    {"type": "text", "text": f"请准确识别第 {page_num} 页扫描文档的全部文字内容并输出标准 Markdown。若本页为空白页，仅回复空字符串。"},
                ],
            },
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    for attempt in range(retries + 1):
        try:
            with httpx.Client(timeout=settings.ocr_vlm_timeout_seconds) as client:
                resp = client.post(url, json=payload, headers=headers)
                if resp.status_code in (400, 401, 403, 404):
                    logger.warning(
                        "扫描 PDF OCR 模型不可用 (model=%s, page=%s, status=%s): %s",
                        model,
                        page_num,
                        resp.status_code,
                        resp.text[:220],
                    )
                    return None, False
                if resp.status_code >= 400:
                    logger.warning(
                        "扫描 PDF OCR 瞬时错误 (model=%s, page=%s, status=%s, attempt=%s): %s",
                        model,
                        page_num,
                        resp.status_code,
                        attempt + 1,
                        resp.text[:220],
                    )
                    if attempt < retries:
                        continue
                    return None, True
                data = resp.json()
            content = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
            cleaned = content.strip()
            cleaned = re.sub(r"^```(?:markdown|md)?\s*\n", "", cleaned)
            cleaned = re.sub(r"\n```\s*$", "", cleaned).strip()
            return (cleaned if len(cleaned) >= 4 else None), True
        except Exception as exc:
            logger.warning("扫描 PDF OCR 异常 (model=%s, page=%s, attempt=%s): %s", model, page_num, attempt + 1, exc)
            if attempt < retries:
                continue
            return None, True
    return None, True


def ocr_scanned_pdf_bytes(
    pdf_bytes: bytes,
    max_pages: int | None = None,
    page_numbers: list[int] | None = None,
    progress_callback=None,
) -> tuple[list[str], int]:
    """Delegate scanned PDF OCR to the dual-engine OCR module (VLM + local RapidOCR fallback)."""
    from .ocr_engine import ocr_scanned_pdf_bytes as _ocr_scanned_pdf_bytes

    return _ocr_scanned_pdf_bytes(
        pdf_bytes,
        max_pages=max_pages,
        page_numbers=page_numbers,
        progress_callback=progress_callback,
    )


def _normalize_multiline_latex(latex: str) -> str:
    """Wrap bare multi-line equations containing `\\\\` outside an environment in `\\begin{gathered}...\\end{gathered}`
    so KaTeX renders multi-line constraint systems cleanly with trailing `\\tag{...}` outside."""
    s = latex.strip()
    if "\\\\" not in s or "\\begin{" in s:
        return s
    tag_match = re.search(r"\\tag\{[^}]+\}\s*$", s)
    tag_suffix = ""
    body = s
    if tag_match:
        tag_suffix = " " + tag_match.group(0).strip()
        body = s[: tag_match.start()].strip()
    return f"\\begin{{gathered}}\n{body}\n\\end{{gathered}}{tag_suffix}"


def transcribe_formula_crop_vlm(png_bytes: bytes, *, eq_id: str | None = None) -> str | None:
    """Transcribe a tightly cropped display-equation PNG into clean LaTeX using the configured VLM
    (reusing SiliconFlow Vision models via _resolve_ocr_vlm_config automatically when LLM_API_KEY is set)."""
    if not png_bytes:
        return None
    if settings.formula_parser_configured:
        base_url = settings.formula_vlm_base_url.rstrip("/")
        api_key = settings.formula_vlm_api_key.strip()
        models = [settings.formula_vlm_model.strip()]
    else:
        base_url, api_key, models = _resolve_ocr_vlm_config()
    if not base_url or not api_key or not models:
        return None

    b64 = base64.b64encode(png_bytes).decode("ascii")
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    hint = f"该公式编号可能为 ({eq_id})。" if eq_id else ""
    for model in models[:2]:
        payload = {
            "model": model,
            "temperature": 0.0,
            "max_tokens": 600,
            "messages": [
                {"role": "system", "content": _FORMULA_CROP_VLM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": f"请精确识别图片中的数学公式并仅输出纯 LaTeX 代码。{hint}"},
                    ],
                },
            ],
        }
        try:
            with httpx.Client(timeout=min(30.0, float(settings.formula_vlm_timeout_seconds))) as client:
                resp = client.post(url, json=payload, headers=headers)
                if resp.status_code in (400, 401, 403, 404):
                    continue
                if resp.status_code >= 400:
                    logger.warning("公式 VLM 转录瞬时错误 (model=%s, status=%s)", model, resp.status_code)
                    return None
                data = resp.json()
            content = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
            cleaned = content.strip()
            cleaned = re.sub(r"^```(?:latex|tex|math|markdown)?\s*\n?", "", cleaned, flags=re.IGNORECASE)
            cleaned = re.sub(r"\n?```\s*$", "", cleaned).strip()
            if cleaned.startswith("$$") and cleaned.endswith("$$") and len(cleaned) > 4:
                cleaned = cleaned[2:-2].strip()
            elif cleaned.startswith("\\[") and cleaned.endswith("\\]") and len(cleaned) > 4:
                cleaned = cleaned[2:-2].strip()
            elif cleaned.startswith("$") and cleaned.endswith("$") and cleaned.count("$") == 2:
                cleaned = cleaned[1:-1].strip()
            if cleaned and len(cleaned) >= 3 and not cleaned.startswith("抱歉"):
                return _normalize_multiline_latex(cleaned)
        except Exception as exc:
            logger.warning("公式切片 VLM 转录失败 (model=%s): %s", model, exc)
            return None
    return None


def _bbox_overlaps_any(
    bb: tuple[float, float, float, float],
    boxes: list[tuple[float, float, float, float]],
    pad: float = 3.0,
) -> bool:
    for ox0, oy0, ox1, oy1 in boxes:
        if bb[2] >= ox0 - pad and bb[0] <= ox1 + pad and bb[3] >= oy0 - pad and bb[1] <= oy1 + pad:
            return True
    return False


def _line_math_profile(ln: dict) -> dict:
    spans = ln.get("spans") or []
    raw_txt = "".join(str(s.get("text") or "") for s in spans)
    decoded = decode_symbol_pua_text(raw_txt).strip()
    fonts = [str(s.get("font") or "") for s in spans if str(s.get("text") or "").strip()]
    pua_cnt = len(_PUA_CHAR_RE.findall(raw_txt))
    has_math_font = any(_MATH_FONT_RE.search(f) for f in fonts)
    has_italic_only = bool(fonts) and all("italic" in f.lower() or "ital" in f.lower() or _MATH_FONT_RE.search(f) for f in fonts)
    math_ops = len(re.findall(r"[=≤≥≠≈≡±×÷·∑∏∫√∂∇∞∀∃∈∉⊂⊆∪∩−]", decoded))
    cjk_cnt = len(re.findall(r"[\u4e00-\u9fff]", decoded))
    en_prose_words = [
        w for w in re.findall(r"[A-Za-z]{4,}", decoded)
        if w.lower() not in _FORMULA_MATH_WORDS
    ]
    bb = tuple(float(v) for v in ln.get("bbox", (0.0, 0.0, 0.0, 0.0)))
    return {
        "bbox": bb,
        "raw": raw_txt,
        "text": decoded,
        "pua_cnt": pua_cnt,
        "has_math_font": has_math_font,
        "has_italic_only": has_italic_only,
        "math_ops": math_ops,
        "cjk_cnt": cjk_cnt,
        "en_prose_cnt": len(en_prose_words),
        "char_cnt": len(re.sub(r"\s+", "", decoded)),
    }


def extract_formulas_from_pdf_page(
    page,
    pdict: dict,
    page_num: int,
    table_bboxes: list[tuple[float, float, float, float]],
    figure_bboxes: list[tuple[float, float, float, float]],
    *,
    doc_lang: str = "zh",
    transcribe_vlm: bool = True,
) -> list[ExtractedFormula]:
    """Detect numbered display equations on a PDF page, crop clean high-DPI PNG images,
    and optionally transcribe each cropped formula to standard LaTeX via VLM."""
    try:
        import pymupdf as fitz
    except ImportError:  # pragma: no cover
        import fitz  # type: ignore[no-redef]

    page_rect = page.rect
    page_w, page_h = float(page_rect.width), float(page_rect.height)
    if page_w <= 0 or page_h <= 0:
        return []

    excluded_boxes = [*table_bboxes, *figure_bboxes]
    items: list[dict] = []
    for blk in pdict.get("blocks") or []:
        if blk.get("type") != 0:
            continue
        for ln in blk.get("lines") or []:
            prof = _line_math_profile(ln)
            bb = prof["bbox"]
            if not prof["text"]:
                continue
            if bb[1] < page_h * 0.055 or bb[3] > page_h * 0.945:
                continue
            if _bbox_overlaps_any(bb, excluded_boxes, pad=2.0):
                continue
            items.append(prof)

    if not items:
        return []

    # Estimate body text column span from normal prose lines
    prose_x0s = [it["bbox"][0] for it in items if (it["bbox"][2] - it["bbox"][0]) >= page_w * 0.35]
    prose_x1s = [it["bbox"][2] for it in items if (it["bbox"][2] - it["bbox"][0]) >= page_w * 0.35]
    body_x0 = min(prose_x0s) if prose_x0s else page_w * 0.10
    body_x1 = max(prose_x1s) if prose_x1s else page_w * 0.90
    body_w = max(120.0, body_x1 - body_x0)

    # Identify prose barriers (full sentences, headings, figure/table captions) vs right-aligned eq tags
    heading_or_cap_re = re.compile(
        r"^(?:(?:附|续)?(?:表|图)\s*[A-Za-z]?\d|Fig(?:ure)?\.?\s*\d|Table\s*\d|"
        r"第[一二三四五六七八九十\d]+[章节条款]|\d+(?:\.\d+){1,3}\.?\s+\S|"
        r"[（(]\d{1,2}[）)]\s*[A-Z\u4e00-\u9fff]{3,})",
        re.IGNORECASE,
    )

    prose_barriers: list[tuple[float, float, float, float]] = []
    eq_anchors: list[tuple[str, tuple[float, float, float, float], dict]] = []

    for it in items:
        bb = it["bbox"]
        txt = it["text"]
        w = bb[2] - bb[0]
        no_math_signals = not it["has_math_font"] and it["pua_cnt"] == 0 and it["math_ops"] == 0
        is_prose = (
            it["cjk_cnt"] >= 8
            or (it["en_prose_cnt"] >= 5 and w >= body_w * 0.42)
            or (no_math_signals and it["en_prose_cnt"] >= 2)
            or bool(heading_or_cap_re.match(txt))
        )
        # Check for standalone right-aligned equation tag: `(3)`, `（3）`, `(3.1)`
        m_only = _EQ_TAG_ONLY_RE.match(txt)
        if m_only and w <= 75.0 and bb[0] >= body_x0 + body_w * 0.55 and bb[2] >= body_x1 - 75.0:
            eq_anchors.append((m_only.group(1), bb, it))
            it["is_eq_tag"] = True
            it["is_prose"] = False
            continue
        # Check for math line with trailing right-aligned equation tag (e.g. `xj ≤ H   (3)` in LaTeX PDFs)
        m_trail = _EQ_TAG_TRAIL_RE.match(txt)
        if (
            m_trail
            and not is_prose
            and bb[2] >= body_x1 - 35.0
            and (it["has_math_font"] or it["pua_cnt"] > 0 or it["math_ops"] > 0 or it["has_italic_only"])
        ):
            eq_anchors.append((m_trail.group(2), bb, it))
            it["is_eq_tag"] = True
            it["is_prose"] = False
            continue

        it["is_eq_tag"] = False
        it["is_prose"] = is_prose
        if is_prose:
            prose_barriers.append(bb)

    if not eq_anchors:
        return []

    # Sort equation anchors top-to-bottom and deduplicate near-identical y anchors
    eq_anchors.sort(key=lambda a: (a[1][1], a[1][0]))

    # Collect horizontal fraction/radical drawings on the page (outside tables/figures)
    math_drawings: list[tuple[float, float, float, float]] = []
    try:
        for drw in page.get_drawings() or []:
            r = drw.get("rect")
            if not r:
                continue
            dbb = (float(r.x0), float(r.y0), float(r.x1), float(r.y1))
            dw, dh = dbb[2] - dbb[0], dbb[3] - dbb[1]
            if dbb[1] < page_h * 0.055 or dbb[3] > page_h * 0.945:
                continue
            if dw > page_w * 0.85 or dh > page_h * 0.45:
                continue
            if _bbox_overlaps_any(dbb, excluded_boxes, pad=2.0):
                continue
            math_drawings.append(dbb)
    except Exception:
        pass

    def _is_candidate_math_line(it: dict) -> bool:
        if it["is_prose"]:
            return False
        if it["is_eq_tag"]:
            return True
        if it["pua_cnt"] >= 1 and it["cjk_cnt"] <= 3:
            return True
        if it["has_math_font"] and it["cjk_cnt"] <= 3 and it["en_prose_cnt"] <= 3:
            return True
        if it["math_ops"] >= 1 and it["cjk_cnt"] <= 4 and it["en_prose_cnt"] <= 3:
            return True
        if it["cjk_cnt"] == 0 and it["en_prose_cnt"] == 0 and 1 <= it["char_cnt"] <= 28:
            return True
        return False

    extracted: list[ExtractedFormula] = []
    used_y_ranges: list[tuple[float, float]] = []

    for idx_a, (eq_id, tag_bb, _tag_item) in enumerate(eq_anchors):
        tag_yc = (tag_bb[1] + tag_bb[3]) * 0.5
        if any(yr[0] - 4.0 <= tag_yc <= yr[1] + 4.0 for yr in used_y_ranges):
            continue

        # Vertical search window bounded by nearest prose barriers AND neighboring equation anchors
        upper_lim = page_h * 0.055
        for pb in prose_barriers + excluded_boxes:
            if pb[3] <= tag_bb[1] + 4.0 and pb[3] > upper_lim:
                upper_lim = pb[3]
        if idx_a > 0:
            prev_tag_yc = (eq_anchors[idx_a - 1][1][1] + eq_anchors[idx_a - 1][1][3]) * 0.5
            if prev_tag_yc > upper_lim and tag_yc - prev_tag_yc > 16.0:
                upper_lim = max(upper_lim, (prev_tag_yc + tag_yc) * 0.5)

        lower_lim = page_h * 0.945
        for pb in prose_barriers + excluded_boxes:
            if pb[1] >= tag_bb[3] - 4.0 and pb[1] < lower_lim:
                lower_lim = pb[1]
        if idx_a + 1 < len(eq_anchors):
            next_tag_yc = (eq_anchors[idx_a + 1][1][1] + eq_anchors[idx_a + 1][1][3]) * 0.5
            if next_tag_yc < lower_lim and next_tag_yc - tag_yc > 16.0:
                lower_lim = min(lower_lim, (tag_yc + next_tag_yc) * 0.5)

        # Gather all candidate math lines inside `[upper_lim, lower_lim]`
        band_math = [
            it
            for it in items
            if _is_candidate_math_line(it)
            and it["bbox"][1] >= upper_lim - 4.0
            and it["bbox"][3] <= lower_lim + 4.0
        ]
        if not band_math:
            continue

        # Keep only math lines vertically connected (gap <= 26pt) to tag_bb's band
        band_math.sort(key=lambda it: it["bbox"][1])
        seed_indices = [
            i for i, it in enumerate(band_math)
            if abs(((it["bbox"][1] + it["bbox"][3]) * 0.5) - tag_yc) <= 28.0
        ]
        if not seed_indices:
            continue

        lo_i = min(seed_indices)
        hi_i = max(seed_indices)
        cur_top = min(band_math[i]["bbox"][1] for i in range(lo_i, hi_i + 1))
        cur_bot = max(band_math[i]["bbox"][3] for i in range(lo_i, hi_i + 1))
        while lo_i > 0 and (cur_top - band_math[lo_i - 1]["bbox"][3]) <= 26.0:
            lo_i -= 1
            cur_top = min(cur_top, band_math[lo_i]["bbox"][1])
        while hi_i + 1 < len(band_math) and (band_math[hi_i + 1]["bbox"][1] - cur_bot) <= 26.0:
            hi_i += 1
            cur_bot = max(cur_bot, band_math[hi_i]["bbox"][3])

        cluster = band_math[lo_i : hi_i + 1]
        # Verify genuine math signal (avoid false positives on pure plain-text numbered items)
        has_math_signal = any(
            it["pua_cnt"] > 0 or it["has_math_font"] or it["math_ops"] > 0 or it["has_italic_only"]
            for it in cluster
            if not (it["is_eq_tag"] and _EQ_TAG_ONLY_RE.match(it["text"]))
        )
        if not has_math_signal:
            continue

        boxes = [it["bbox"] for it in cluster] + [tag_bb]
        # Absorb fraction/integral/brace drawings inside the equation's vertical band
        eq_y0 = min(b[1] for b in boxes)
        eq_y1 = max(b[3] for b in boxes)
        for db in math_drawings:
            if db[1] >= eq_y0 - 6.0 and db[3] <= eq_y1 + 6.0 and db[0] >= body_x0 - 8.0 and db[2] <= body_x1 + 8.0:
                boxes.append(db)

        x0 = max(0.0, min(b[0] for b in boxes) - 6.0)
        y0 = max(0.0, min(b[1] for b in boxes) - 5.0)
        x1 = min(page_w, max(b[2] for b in boxes) + 6.0)
        y1 = min(page_h, max(b[3] for b in boxes) + 5.0)
        if (x1 - x0) < 35.0 or (y1 - y0) < 10.0:
            continue

        png_data: bytes | None = None
        try:
            clip = fitz.Rect(x0, y0, x1, y1)
            pix = page.get_pixmap(matrix=fitz.Matrix(2.2, 2.2), clip=clip, alpha=False)
            png_data = pix.tobytes("png")
        except Exception:
            png_data = None

        raw_preview = " ".join(it["text"] for it in cluster if it["text"])
        label = f"式 ({eq_id})" if doc_lang == "zh" else f"Eq. ({eq_id})"
        extracted.append(
            ExtractedFormula(
                formula_id=eq_id,
                formula_label=label,
                page_number=page_num,
                bbox=(x0, y0, x1, y1),
                y_pos=y0,
                latex=None,
                raw_text=raw_preview[:300],
                png_bytes=png_data,
            )
        )
        used_y_ranges.append((y0, y1))

    # Concurrently transcribe cropped equation PNGs to standard LaTeX when VLM is configured
    if transcribe_vlm and extracted:
        can_vlm = settings.formula_parser_configured or bool(_resolve_ocr_vlm_config()[1])
        if can_vlm:
            def _do_vlm(eq_obj: ExtractedFormula) -> None:
                if eq_obj.png_bytes:
                    eq_obj.latex = transcribe_formula_crop_vlm(eq_obj.png_bytes, eq_id=eq_obj.formula_id)

            with ThreadPoolExecutor(max_workers=min(3, len(extracted))) as pool:
                list(pool.map(_do_vlm, extracted))

    return extracted


def find_formula_context_explanations(
    formula_id: str,
    page_number: int,
    prose_blocks: list[tuple[int | None, list[str], str | None, str]],
    *,
    max_excerpts: int = 2,
    max_total_chars: int = 700,
) -> list[tuple[int | None, list[str], str | None, str]]:
    """Find surrounding prose paragraphs that introduce (`目标函数为：` / `Equation (3)`)
    or explain variables (`式中，...` / `where ...`) for a given display formula."""
    escaped = re.escape(formula_id)
    eq_ref_re = re.compile(
        rf"(?:(?:式|公式)\s*[（(]?\s*{escaped}\s*[）)]?(?![0-9\.\-])|"
        rf"\bEq(?:uation)?\.?\s*[（(]?\s*{escaped}\s*[）)]?(?![0-9\.\-]))",
        re.IGNORECASE,
    )
    var_def_re = re.compile(r"(?:^式中[，,：:]|^其中[，,：:]|目标函数为|约束条件为|约束为|^where\b)", re.IGNORECASE)

    scored: list[tuple[int, int, int | None, list[str], str | None, str]] = []
    for idx, (pno, hpath, sec, txt) in enumerate(prose_blocks):
        st = txt.strip()
        if not st or len(st) < 12 or st.startswith("$$"):
            continue
        if pno is not None and abs(pno - page_number) > 1:
            continue
        if eq_ref_re.search(st):
            prio = 3 if pno == page_number else 2
            scored.append((prio, idx, pno, list(hpath), sec, st))
        elif pno == page_number and var_def_re.search(st):
            scored.append((1, idx, pno, list(hpath), sec, st))

    scored.sort(key=lambda item: (-item[0], item[1]))
    picked: list[tuple[int | None, list[str], str | None, str]] = []
    used_chars = 0
    seen: set[str] = set()
    for _prio, _idx, pno, hpath, sec, st in scored:
        key = st[:60]
        if key in seen:
            continue
        seen.add(key)
        excerpt = st if len(st) <= 360 else (st[:355].rstrip() + "…")
        if picked and used_chars + len(excerpt) > max_total_chars:
            break
        picked.append((pno, hpath, sec, excerpt))
        used_chars += len(excerpt)
        if len(picked) >= max_excerpts:
            break
    return picked


def format_formula_chunk_markdown(
    doc_title: str,
    eq: ExtractedFormula,
    section_path: str | None,
    explanations: list[tuple[int | None, str]],
) -> str:
    """Build a structured, searchable Formula Child Chunk (`chunk_kind == 'formula'`) with
    clean LaTeX (when available), exact chapter attribution, and variable definitions."""
    lines = [
        f"### [数学公式] {eq.formula_label}",
        f"- **所属文献**：《{doc_title}》",
        f"- **公式位置**：{eq.formula_label}（第 {eq.page_number} 页"
        + (f" · 章节：{section_path}）" if section_path else "）"),
    ]
    if eq.latex:
        lines.append("")
        lines.append("$$")
        lines.append(eq.latex.strip())
        lines.append("$$")
    else:
        lines.append("- **公式内容**：已提取高分辨率原图，点击引文卡片可放大核对原公式。")
    if explanations:
        lines.append("- **公式说明与变量定义**：")
        for idx, (exp_page, exp_text) in enumerate(explanations, start=1):
            p_tag = f"（P.{exp_page}）" if exp_page else ""
            lines.append(f"  {idx}. {p_tag}{exp_text}")
    return "\n".join(lines)

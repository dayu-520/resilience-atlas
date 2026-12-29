"""
Industrial-grade 8-dimension document cleaning, typography repair, and canonical normalization engine
(synthesizing best practices from MinerU, IBM Docling, RAGFlow DeepDoc, and Dify TextCleaner).

Covers:
  1. Garbled control chars, zero-width chars, PUA bullet mapping & stripping, Latin ligatures & broken accents
  2. Full-width to half-width canonicalization (ASCII digits/letters/math symbols) while preserving CJK punctuation
  3. Fangzheng (方正书版) micro-kerning repair: split decimals (`0. 084 5`), split section numbers (`2. 1`),
     bracket/quote inner spaces (`[ 1 ]`, `“ 空地 ”`), and math variable subscript spaces (`λ 1`, `P[ M( P 1 )= 1]`)
  4. De-hyphenation across English line wraps (`infra-\\nstructure` -> `infrastructure`)
  5. Primary language detection (`zh` vs `en`) & unified semantic token-unit measurement (`CJK char + EN word`)
  6. Bilingual academic noise & duplicate English abstract stripping for Chinese journals + bilingual caption merging
"""

from __future__ import annotations

import re
import unicodedata

_CJK_CHAR = r"\u4e00-\u9fff\u3400-\u4dbf"
_CJK_RUN_RE = re.compile(rf"[{_CJK_CHAR}]+")
_LATIN_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[._\-/][A-Za-z0-9]+)*")

# 1. Control, zero-width & Private Use Area (PUA) characters
_CONTROL_AND_ZW_RE = re.compile(
    r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200f\u202a-\u202e\u2060\ufeff\ufffd]"
)
_LEADING_PUA_BULLET_RE = re.compile(
    r"(?m)^([ \t]*)[■◆▪●]\s*"
)
_PUA_ALL_RE = re.compile(r"[\ue000-\uf8ff\U000f0000-\U000ffffd\U00100000-\U0010fffd]")

# Non-PUA exotic Unicode script ranges that appear when broken PDF custom ToUnicode
# font maps shift CJK/Latin glyphs into unrelated scripts (Ethiopic, Khmer, Balinese,
# Tibetan, Myanmar, Tagalog, Cherokee, Armenian, Syriac, Indic, etc.).
_EXOTIC_MOJIBAKE_RE = re.compile(
    r"[\u0530-\u058f\u0700-\u074f\u0900-\u0dff\u0f00-\u0fff\u1000-\u109f"
    r"\u1200-\u139f\u13a0-\u13ff\u1700-\u17ff\u1800-\u18af\u1900-\u19df"
    r"\u1a00-\u1bff\u1c00-\u1ccf]"
)
_NORMAL_SCRIPT_CHAR_RE = re.compile(rf"[{_CJK_CHAR}A-Za-z0-9]")


def count_exotic_script_mojibake(text: str) -> tuple[int, int]:
    """Return `(exotic_count, normal_char_count)` for detecting broken PDF font encodings."""
    if not text:
        return 0, 0
    exotic = len(_EXOTIC_MOJIBAKE_RE.findall(text))
    normal = len(_NORMAL_SCRIPT_CHAR_RE.findall(text))
    return exotic, normal


def has_exotic_script_mojibake(text: str, *, min_exotic: int = 8, min_ratio: float = 0.08) -> bool:
    """Detect broken ToUnicode font maps that emit gibberish in exotic non-CJK/non-Latin scripts."""
    exotic, normal = count_exotic_script_mojibake(text)
    if exotic < min_exotic:
        return False
    total = exotic + normal
    return total > 0 and (exotic / total) >= min_ratio

_LIGATURE_MAP = str.maketrans(
    {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\ufb05": "ft",
        "\ufb06": "st",
    }
)

# Broken spacing acute/grave accents common in European LaTeX PDFs (e.g. `Matuszela´nski` -> `Matuszelański`)
_BROKEN_ACUTE_MAP = {
    "´a": "á", "´e": "é", "´i": "í", "´o": "ó", "´u": "ú", "´c": "ć", "´n": "ń", "´s": "ś", "´z": "ź",
    "a´": "á", "e´": "é", "i´": "í", "o´": "ó", "u´": "ú", "c´": "ć", "n´": "ń", "s´": "ś", "z´": "ź",
}
_BROKEN_ACUTE_RE = re.compile("|".join(re.escape(k) for k in _BROKEN_ACUTE_MAP))

# Full-width ASCII digits, letters, and basic math operators -> half-width ASCII
_FW_ASCII_TABLE = {
    **{code: code - 0xFEE0 for code in range(0xFF10, 0xFF1A)},  # ０-９
    **{code: code - 0xFEE0 for code in range(0xFF21, 0xFF3B)},  # Ａ-Ｚ
    **{code: code - 0xFEE0 for code in range(0xFF41, 0xFF5B)},  # ａ-ｚ
    ord("％"): ord("%"),
    ord("＝"): ord("="),
    ord("＋"): ord("+"),
    ord("～"): ord("~"),
}

_EXOTIC_SPACE_RE = re.compile(r"[\u3000\xa0\u2000-\u200a]")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")

# Spaced section numbers at line start: `2. 1 标题` -> `2.1 标题` (excludes software versions like `4. 3. 0 软件`)
_SPACED_SEC_HEAD_RE = re.compile(
    rf"^(\d{{1,2}})(?:\.\s*(\d{{1,2}}))(?:\.\s*(\d{{1,2}}))?\s+(?![0-9])(?!软件|版本|版|系统)(?=[{_CJK_CHAR}A-Z“\"])"
)
_LEADING_SEC_NUM_RE = re.compile(r"^(\d{1,2}(?:\.\d{1,2}){0,3})\s+(.+)$")

# Fangzheng kerning repairs (using fixed-width lookbehinds / capture groups for Python `re`)
_SPLIT_DECIMAL_RE = re.compile(r"(?<=\d)\.\s+(?=\d)")
_SPLIT_DECIMAL_TAIL_RE = re.compile(r"(\d\.\d{2,3})\s+(\d\b)")  # `0.084 5` -> `0.0845`
_SPLIT_THOUSAND_DEC_RE = re.compile(r"\b(\d{1,3})\s+(\d{3}\.\d)")  # `5 278.9` -> `5278.9`
_SPLIT_THOUSAND_RE = re.compile(rf"\b(\d{{1,3}})\s+(\d{{3}}(?:[{_CJK_CHAR}%]|$))")
_CJK_INNER_SPACE_RE = re.compile(rf"(?<=[{_CJK_CHAR}，。；：！？、（）《》「」“”])\s+(?=[{_CJK_CHAR}])")
_CJK_NUM_SPACE_RE = re.compile(rf"(?<=[{_CJK_CHAR}])\s+(?=\d)|(?<=\d)\s+(?=[{_CJK_CHAR}])")

# Bracket / quote inner whitespace cleanup
_SQ_BRACKET_SPACE_RE = re.compile(r"\[\s*([^\[\]\n]{1,32}?)\s*\]")
_CITE_RANGE_SPACE_RE = re.compile(r"\[(\d+)\s*[-–—]\s*(\d+)\]")
_PAREN_SPACE_RE = re.compile(r"\(\s*([^\(\)\n]{1,48}?)\s*\)")
_CN_PAREN_SPACE_RE = re.compile(r"（\s*([^（）\n]{1,48}?)\s*）")
_CN_QUOTE_SPACE_RE = re.compile(r"“\s*([^“”\n]{1,64}?)\s*”")

# Math variable subscript spacing in Fangzheng PDFs: `λ 1`, `M 0`, `P 1`, `T 18`
_GREEK_SUB_RE = re.compile(r"([α-ωΑ-ΩλμστθρφψωΔΣΠΩ])\s+(\d{1,2})\b")
_MATH_VAR_SUB_RE = re.compile(
    r"(?<![A-Za-z])([MPTUCWXYZKLNRS])\s+(\d{1,2})(?=\s*(?:[=\+\-−×÷/,\);\]\}≤≥<>]|$|\)))"
)
_NESTED_PROB_SPACE_RE = re.compile(r"([PMU])\[\s*([A-Za-z0-9_\(\)=]+?)\s*\]")

# Decoration & noisy lines
_DECORATIVE_LINE_RE = re.compile(r"^[=\-_~·•\*\.]{5,}\s*$")
_STANDALONE_PAGE_RE = re.compile(
    r"^(?:page\s+\d+(?:\s+of\s+\d+)?|第\s*\d+\s*页(?:\s*共\s*\d+\s*页)?|[\-—–\s]*\d{1,4}[\-—–\s]*)$",
    re.IGNORECASE,
)

# Bold font family detector covering both Western & Chinese typesetting systems
_BOLD_FONT_TOKEN_RE = re.compile(
    r"(?:bold|black|heavy|demi|semibold|medi|fzht|fzdbsj|fzxbsj|heiti|simhei|yahei-bold|e-fz|e-hz|h2gtrm)",
    re.IGNORECASE,
)

# Academic boilerplate & bilingual deduplication patterns
_PAPER_BOILERPLATE_PREFIX_RE = re.compile(
    r"^(?:[\[\【]\s*(?:文章编号|中图分类号|文献标志码|引文格式|引用格式|收稿日期|修回日期|录用日期|基金项目|作者简介|第一作者|通信作者|通讯作者)\s*[\]\】]|"
    r"(?:网络首发时间|网络首发地址|引用格式|引文格式|文章编号|中图分类号|文献标志码|收稿日期|修回日期|录用日期|基金项目|作者简介|第一作者|通信作者|通讯作者|DOI|doi)\s*[:：]|"
    r"(?:Citation|Academic\s+Editor|Received|Revised|Accepted|Published|Copyright|Publisher['’]s\s+Note|Correspondence|"
    r"Author\s+Contributions|Funding|Institutional\s+Review\s+Board\s+Statement|Informed\s+Consent\s+Statement|"
    r"Data\s+Availability\s+Statement|Conflicts?\s+of\s+Interest|Acknowledgments?|Acknowledgements?|Disclaimer)\s*[:：])",
    re.IGNORECASE,
)
_PAPER_TAIL_META_HEADING_RE = re.compile(
    r"^(?:致\s*谢|鸣\s*谢|利益冲突(?:声明)?|作者贡献(?:声明)?|基金资助|数据可用性(?:声明)?|acknowledgments?|acknowledgements?|"
    r"conflicts?\s+of\s+interest|author\s+contributions|funding|data\s+availability(?:\s+statement)?|"
    r"institutional\s+review\s+board\s+statement|informed\s+consent\s+statement|abbreviations)\s*[:：]?$",
    re.IGNORECASE,
)
_DATA_AVAILABILITY_TAIL_RE = re.compile(
    r"(?:Pre-?processed\s+data\s+are\s+available\s+at|data\s+presented\s+in\s+this\s+study\s+are\s+available|"
    r"^//www\.[a-z0-9\.\-/]+.*accessed\s+on\s+\d)",
    re.IGNORECASE,
)
_JOURNAL_MASTHEAD_RE = re.compile(
    r"^(?:(?:20\d{2}\s*年\s*\d{1,2}\s*月|Vol\.?\s*\d+|No\.?\s*\d+|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[\s\.\d,，/:-]*|"
    r"Journal\s+of\s+[^\n]{0,100}|J\.\s+[A-Z][^\n]{0,85}20\d{2}[^\n]{0,25}|"
    r"(?:doi|ISSN|CN)\s*[:：/]?\s*[0-9A-Za-z\.\-/ ]{6,})$|"
    r"(?:doi\s*[:：]\s*10\.\d{4}|Vol\.?\s*\d+\s*No\.?\s*\d+|10\.\d{4}\s*/\s*j\.issn)",
    re.IGNORECASE,
)
_AFFILIATION_HINT_RE = re.compile(
    r"(?:大学|学院|研究院|研究所|实验室|测绘院|规划院|中心|University|Institute|Department|Faculty|College|School|Laboratory|@|\b\d{6}\b)",
    re.IGNORECASE,
)
_EN_ABSTRACT_START_RE = re.compile(r"^(?:\[\s*Abstract\s*\]|Abstract\s*[:：\.])", re.IGNORECASE)
_EN_KEYWORDS_START_RE = re.compile(r"^(?:\[\s*Key\s*words?\s*\]|Key\s*words?\s*[:：])", re.IGNORECASE)
_CN_FIG_CAP_RE = re.compile(r"^图\s*([A-Za-z]?\d+(?:[\.\-]\d+)?)\s*(.*)$")
_EN_FIG_CAP_RE = re.compile(r"^Fig(?:ure)?\.?\s*([A-Za-z]?\d+(?:[\.\-]\d+)?)\s*[\.:：]?\s*(.*)$", re.IGNORECASE)
_CN_TBL_CAP_RE = re.compile(r"^表\s*([A-Za-z]?\d+(?:[\.\-]\d+)?)\s*(.*)$")
_EN_TBL_CAP_RE = re.compile(r"^Table\.?\s*([A-Za-z]?\d+(?:[\.\-]\d+)?)\s*[\.:：]?\s*(.*)$", re.IGNORECASE)


def is_bold_font(font_name: str, flags: int = 0) -> bool:
    """Detect bold styling across both Western PDFs and Chinese Fangzheng/Heiti fonts."""
    if flags & 16:  # PDF font descriptor ForceBold flag (2**4)
        return True
    return bool(_BOLD_FONT_TOKEN_RE.search(font_name or ""))


def sanitize_raw_unicode(text: str) -> str:
    """Stage 1A: Strip control/zero-width/PUA garbage, resolve ligatures & broken accents, normalize full-width ASCII."""
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.translate(_LIGATURE_MAP)
    text = text.translate(_FW_ASCII_TABLE)
    if "´" in text:
        text = _BROKEN_ACUTE_RE.sub(lambda m: _BROKEN_ACUTE_MAP[m.group(0)], text)
    text = _LEADING_PUA_BULLET_RE.sub(r"\1- ", text)
    text = _CONTROL_AND_ZW_RE.sub("", text)
    text = _PUA_ALL_RE.sub("", text)
    return text


def clean_inline_typography(text: str) -> str:
    """
    Stage 1B: Repair PDF typography artifacts (Fangzheng split decimals, spaced section numbers,
    inner bracket/quote spaces, CJK kerning spaces, math subscript spaces) while preserving clean English word spaces.
    """
    text = sanitize_raw_unicode(text)
    text = _EXOTIC_SPACE_RE.sub(" ", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    if not text:
        return ""

    # Normalize spaced leading section numbers: `2. 1 标题` -> `2.1 标题`
    def _fix_sec_head(m: re.Match[str]) -> str:
        parts = [p for p in (m.group(1), m.group(2), m.group(3)) if p is not None]
        return ".".join(parts) + " "

    if len(text) <= 75:
        text = _SPACED_SEC_HEAD_RE.sub(_fix_sec_head, text)

    # Preserve leading section number (`1 范围`, `2.1 模型构建`) before collapsing CJK-number spaces
    lead_prefix = ""
    rest = text
    m_lead = _LEADING_SEC_NUM_RE.match(text)
    if (
        m_lead
        and len(text) <= 75
        and not m_lead.group(2)[:1].isdigit()
        and not re.match(
            r"^(?:年|月|日|天|时|分|秒|万|亿|元|个|项|条|米|吨|%|km|cm|mm|ft|in|m|kg|g|t|h|d|s|hz|db|kw|kv)\b",
            m_lead.group(2),
            re.IGNORECASE,
        )
    ):
        lead_prefix = m_lead.group(1) + " "
        rest = m_lead.group(2)

    rest = _SPLIT_DECIMAL_RE.sub(".", rest)
    rest = _SPLIT_DECIMAL_TAIL_RE.sub(r"\1\2", rest)
    rest = _SPLIT_THOUSAND_DEC_RE.sub(r"\1\2", rest)
    rest = _SPLIT_THOUSAND_RE.sub(r"\1\2", rest)

    # Bracket, parenthesis, citation & Chinese quote inner space cleanup
    rest = _SQ_BRACKET_SPACE_RE.sub(lambda m: f"[{m.group(1).strip()}]", rest)
    rest = _CITE_RANGE_SPACE_RE.sub(r"[\1-\2]", rest)
    rest = _PAREN_SPACE_RE.sub(lambda m: f"({m.group(1).strip()})", rest)
    rest = _CN_PAREN_SPACE_RE.sub(lambda m: f"（{m.group(1).strip()}）", rest)
    rest = _CN_QUOTE_SPACE_RE.sub(lambda m: f"“{m.group(1).strip()}”", rest)

    # Math subscript spacing repair (`λ 1` -> `λ1`, `M 0` -> `M0`, `P[ M(P1)= 1]` -> `P[M(P1)=1]`)
    rest = _GREEK_SUB_RE.sub(r"\1\2", rest)
    rest = _MATH_VAR_SUB_RE.sub(r"\1\2", rest)
    rest = _PAREN_SPACE_RE.sub(lambda m: f"({m.group(1).strip()})", rest)
    rest = _NESTED_PROB_SPACE_RE.sub(lambda m: f"{m.group(1)}[{re.sub(r' +', '', m.group(2))}]", rest)

    # Collapse CJK kerning spaces
    rest = _CJK_INNER_SPACE_RE.sub("", rest)
    rest = _CJK_NUM_SPACE_RE.sub("", rest)
    rest = _MULTI_SPACE_RE.sub(" ", rest).strip()
    return f"{lead_prefix}{rest}".strip()


def dehyphenate_and_join_lines(text: str) -> str:
    """
    Stage 1C: Join soft line wraps cleanly across Chinese & English prose, resolving line-end hyphenation
    while keeping genuine compound hyphens (`low-altitude`, `e-commerce`, `non-contract`, `air-ground`).
    """
    # Known compound prefixes where hyphen MUST be preserved across line wraps
    def _join_hyphen(m: re.Match[str]) -> str:
        left, right = m.group(1), m.group(2)
        if left.lower() in {
            "e", "non", "pre", "post", "multi", "inter", "intra", "sub", "co", "re", "semi",
            "self", "cross", "two", "three", "four", "low", "high", "real", "long", "short", "air", "spatio",
        } or (right and right[0].isupper()):
            return f"{left}-{right}"
        return f"{left}{right}"

    text = re.sub(r"([A-Za-z]{1,18})-\s*\n\s*([A-Za-z]{2,24})", _join_hyphen, text)
    raw_lines = [line for line in text.split("\n") if line.strip()]
    if not raw_lines:
        return ""
    # Structural guard: never collapse or alter HTML markers (`<!-- ... -->`) or `$$` display math blocks
    if any("$$" in ln or "<!--" in ln for ln in raw_lines):
        out_lines: list[str] = []
        in_math = False
        for ln in raw_lines:
            st = ln.strip()
            if st == "$$":
                in_math = not in_math
                out_lines.append("$$")
            elif in_math or st.startswith("<!--") or "$$" in st:
                out_lines.append(st)
            else:
                out_lines.append(clean_inline_typography(st))
        return "\n".join(out_lines)
    lines = [clean_inline_typography(line) for line in raw_lines]
    if not lines:
        return ""
    joined = lines[0]
    for nxt in lines[1:]:
        if not nxt:
            continue
        if joined[-1] in "。！？!?:：；;）)】》”\"":
            joined = f"{joined}{nxt}" if _CJK_RUN_RE.search(nxt[:1]) else f"{joined} {nxt}"
        elif _CJK_RUN_RE.search(joined[-1]) and _CJK_RUN_RE.search(nxt[0]):
            joined = f"{joined}{nxt}"
        elif _CJK_RUN_RE.search(joined[-1]) and nxt[0].isdigit():
            joined = f"{joined}{nxt}"
        elif joined[-1].isdigit() and _CJK_RUN_RE.search(nxt[0]):
            joined = f"{joined}{nxt}"
        elif joined.endswith(("(", "（", "[", "“", "《")) or nxt.startswith((")", "）", "]", "。", "，", "；", "：", "、")):
            joined = f"{joined}{nxt}"
        else:
            joined = f"{joined} {nxt}"
    return clean_inline_typography(joined)


def semantic_unit_count(text: str) -> int:
    """
    Unified multilingual length metric: 1 Chinese character = 1 unit, 1 English word / number = 1 unit.
    Eliminates the ~6x character-density skew between Chinese and English documents.
    """
    if not text:
        return 0
    cjk_chars = sum(len(m.group(0)) for m in _CJK_RUN_RE.finditer(text))
    latin_words = len(_LATIN_TOKEN_RE.findall(text))
    if cjk_chars == 0 and latin_words == 0:
        stripped = text.strip()
        return max(1, len(stripped) // 4) if stripped else 0
    return cjk_chars + latin_words


def detect_document_language(text: str) -> str:
    """Return `'zh'` when CJK characters form a substantive share of content, otherwise `'en'`."""
    sample = text[:25000]
    cjk_chars = sum(len(m.group(0)) for m in _CJK_RUN_RE.finditer(sample))
    latin_words = len(_LATIN_TOKEN_RE.findall(sample))
    total = cjk_chars + latin_words
    if total == 0:
        return "zh"
    return "zh" if (cjk_chars >= 60 and cjk_chars / total >= 0.16) else "en"


def _looks_mostly_english_meta_block(text: str) -> bool:
    """Identify English Title / Author / Affiliation / Abstract blocks embedded inside Chinese journal papers."""
    cjk = sum(len(m.group(0)) for m in _CJK_RUN_RE.finditer(text))
    lat = len(_LATIN_TOKEN_RE.findall(text))
    if cjk > 6 or lat < 4:
        return False
    return True


def clean_markdown_noise_and_bilingual(
    markdown: str,
    *,
    doc_type: str,
    doc_lang: str,
    page_count: int,
    references_re: re.Pattern[str],
) -> str:
    """
    Comprehensive post-layout Markdown denoising:
      - Drops decorative lines & standalone page numbers
      - For `paper`: strips CNKI network-first cover pages, journal mastheads, citations/DOI/funding/author-bio,
        trailing Acknowledgments/Author Contributions/Conflicts/Data-Availability tails
      - For Chinese `paper` (`doc_lang == 'zh'`): strips duplicate English Title/Authors/Abstract/Keywords blocks,
        and merges adjacent bilingual Figure/Table captions into a single canonical line!
    """
    pages = re.split(r"(?=^<!--\s*page:\s*\d+\s*-->$)", markdown, flags=re.MULTILINE)
    cleaned_pages: list[str] = []
    seen_abstract_or_body = False
    tail_meta_cut_page = max(3, int(page_count * 0.72))
    en_block_pages = {1, 2, page_count, max(1, page_count - 1)}

    for page_block in pages:
        if not page_block.strip():
            continue
        pm = re.match(r"^<!--\s*page:\s*(\d+)\s*-->", page_block.strip())
        cur_page = int(pm.group(1)) if pm else 1

        # 1. Drop CNKI Network-First declaration cover page
        if (
            doc_type == "paper"
            and cur_page <= 2
            and "网络首发" in page_block
            and ("录用定稿网络首发声明" in page_block or "学术不端" in page_block or "知网" in page_block)
        ):
            continue

        paras = page_block.split("\n\n")
        kept: list[str] = []
        skip_tail_meta = False
        skip_zh_paper_en_abstract = False

        for para in paras:
            st = para.strip()
            if not st:
                continue
            if st.startswith("<!--"):
                kept.append(st)
                continue
            if _DECORATIVE_LINE_RE.match(st) or _STANDALONE_PAGE_RE.match(st):
                continue

            # Keep Markdown tables untouched
            if st.startswith("|"):
                skip_tail_meta = False
                skip_zh_paper_en_abstract = False
                kept.append(st)
                continue

            hm = re.match(r"^(#{1,6})\s+(.+?)\s*$", st)
            h_plain = hm.group(2).strip() if hm else st

            # Never strip References heading here (handled by trailing references cutoff)
            if references_re.match(h_plain):
                skip_tail_meta = False
                skip_zh_paper_en_abstract = False
                kept.append(st)
                continue

            if doc_type != "paper":
                kept.append(st)
                continue

            # Chinese journal duplicate English Title / Authors / Abstract / Keywords block removal
            if doc_lang == "zh" and cur_page in en_block_pages:
                if _EN_ABSTRACT_START_RE.match(h_plain) or _EN_KEYWORDS_START_RE.match(h_plain):
                    skip_zh_paper_en_abstract = True
                    continue
                if skip_zh_paper_en_abstract:
                    if _looks_mostly_english_meta_block(st):
                        continue
                    skip_zh_paper_en_abstract = False
                # Standalone English title / English author-affiliation lines on page 1-2 or last page of a Chinese paper
                if not hm and _looks_mostly_english_meta_block(st):
                    if not re.match(r"^(?:Fig(?:ure)?\.?\s*\d|Table\.?\s*\d)", st, re.IGNORECASE):
                        continue
                # Heading on final page that is actually part of an English title translation (`### Infrastructure Systems`)
                if hm and cur_page >= max(3, page_count - 1) and _looks_mostly_english_meta_block(h_plain):
                    continue

            # Detect Chinese/English Abstract or Keywords start (for primary language)
            if re.search(r"(?:^|[\[\【\s）\)])(?:摘\s*要|关键词|abstract|keywords)\s*[\]\】]?\s*[:：]?", st, re.IGNORECASE):
                seen_abstract_or_body = True
                if cur_page <= 2:
                    m_lead_abs = re.search(
                        r"((?:[\[\【]?\s*摘\s*要\s*[\]\】]?|Abstract)\s*[:：]?.*)",
                        st,
                        re.IGNORECASE | re.DOTALL,
                    )
                    if m_lead_abs and m_lead_abs.start() > 0:
                        prefix = st[: m_lead_abs.start()]
                        if _AFFILIATION_HINT_RE.search(prefix) or len(prefix) <= 85:
                            st = m_lead_abs.group(1).strip()
                st = re.sub(
                    r"\s*[\[\【]\s*(?:文章编号|中图分类号|文献标志码|引文格式|引用格式)\s*[\]\】].*$",
                    "",
                    st,
                    flags=re.DOTALL,
                ).strip()
                if not st:
                    continue
            elif hm and not _PAPER_TAIL_META_HEADING_RE.match(h_plain):
                if cur_page >= 2 or re.match(r"^(?:0|1[\.\s]|引\s*言|绪\s*论|introduction)", h_plain, re.IGNORECASE):
                    seen_abstract_or_body = True

            # Tail metadata sections (Acknowledgments, Author Contributions, Funding, Conflicts, Data Availability)
            if cur_page >= tail_meta_cut_page and _PAPER_TAIL_META_HEADING_RE.match(h_plain):
                skip_tail_meta = True
                continue
            if skip_tail_meta:
                if hm:
                    skip_tail_meta = False
                else:
                    continue
            if cur_page >= tail_meta_cut_page and _DATA_AVAILABILITY_TAIL_RE.search(st) and len(st) <= 360:
                continue

            # Explicit metadata / publisher / citation / funding / author-bio paragraphs
            if _PAPER_BOILERPLATE_PREFIX_RE.match(st):
                m_abs = re.search(
                    r"((?:[\[\【]?\s*摘\s*要\s*[\]\】]?|Abstract)\s*[:：]?.+)",
                    st,
                    re.IGNORECASE | re.DOTALL,
                )
                if m_abs and not (doc_lang == "zh" and m_abs.group(1).lower().startswith("abstract")):
                    seen_abstract_or_body = True
                    kept.append(m_abs.group(1).strip())
                continue

            if len(st) <= 140 and _JOURNAL_MASTHEAD_RE.search(st) and not re.search(r"本文|研究|模型|方法|提出", st):
                continue

            if cur_page <= 2 and "[J]." in st and ("doi:" in st.lower() or "10." in st):
                continue

            # Pure author/affiliation paragraphs on page 1-2 BEFORE Abstract/Body
            if cur_page <= 2 and not seen_abstract_or_body and not hm and len(st) <= 280:
                if _AFFILIATION_HINT_RE.search(st) and not re.search(
                    r"(?:本文|研究|提出|构建|分析|基于|针对|this\s+study|we\s+propose)", st, re.IGNORECASE
                ):
                    m_abs = re.search(
                        r"((?:[\[\【]?\s*摘\s*要\s*[\]\】]?|Abstract|要[:：])\s*[:：]?.+)",
                        st,
                        re.IGNORECASE | re.DOTALL,
                    )
                    if m_abs:
                        salvaged = m_abs.group(1).strip()
                        if salvaged.startswith(("要:", "要：")):
                            salvaged = "摘" + salvaged
                        if not (doc_lang == "zh" and salvaged.lower().startswith("abstract")):
                            seen_abstract_or_body = True
                            kept.append(salvaged)
                    continue
                if len(st) <= 65 and (
                    re.match(
                        r"^(?:[\u4e00-\u9fff]{2,4}[¹²³⁴⁵⁶⁷⁸⁹\*∗†\d]*\s*[,，、]\s*){1,8}[\u4e00-\u9fff]{2,4}[¹²³⁴⁵⁶⁷⁸⁹\*∗†\d]*$",
                        st,
                    )
                    or re.match(r"^[\d\*∗†,\s]+[\u4e00-\u9fff]{1,4}[\d\*∗†,\s]*$", st)
                    or st in {"∗", "*", "†"}
                ):
                    continue

            kept.append(st)

        # Merge adjacent bilingual Figure/Table captions on the same page for Chinese papers
        if doc_lang == "zh" and len(kept) >= 2:
            merged_kept: list[str] = []
            i = 0
            while i < len(kept):
                cur_p = kept[i]
                nxt_p = kept[i + 1] if i + 1 < len(kept) else ""
                m_cf = _CN_FIG_CAP_RE.match(cur_p)
                m_ef = _EN_FIG_CAP_RE.match(nxt_p) if nxt_p else None
                if m_cf and m_ef and m_cf.group(1) == m_ef.group(1) and len(cur_p) <= 120 and len(nxt_p) <= 180:
                    en_tail = m_ef.group(2).strip()
                    merged_kept.append(f"{cur_p}（Fig. {m_ef.group(1)} {en_tail}）" if en_tail else cur_p)
                    i += 2
                    continue
                m_ct = _CN_TBL_CAP_RE.match(cur_p)
                m_et = _EN_TBL_CAP_RE.match(nxt_p) if nxt_p else None
                if m_ct and m_et and len(cur_p) <= 120 and len(nxt_p) <= 180:
                    # Keep concise Chinese table caption without noisy duplicate English caption line
                    merged_kept.append(cur_p)
                    i += 2
                    continue
                if _EN_TBL_CAP_RE.match(cur_p) and len(cur_p) <= 140 and i + 1 < len(kept) and kept[i + 1].startswith("|"):
                    # Replace standalone English `Table 5 Busy probability...` with `表5 ...` if Chinese `表5` was merged or lost
                    num_t = _EN_TBL_CAP_RE.match(cur_p)
                    if num_t and num_t.group(1):
                        merged_kept.append(f"表{num_t.group(1)} {num_t.group(2).strip()}")
                        i += 1
                        continue
                merged_kept.append(cur_p)
                i += 1
            kept = merged_kept

        if len(kept) > 1 or (len(kept) == 1 and not kept[0].startswith("<!--")):
            cleaned_pages.append("\n\n".join(kept))

    out = "\n\n".join(cleaned_pages)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()

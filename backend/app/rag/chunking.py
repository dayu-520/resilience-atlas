from __future__ import annotations

import re
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..models import DocumentChunk
from ..schemas import LiteratureCitation
from ..services.markdown_tables import is_markdown_table_separator
from .parsing import _MD_TABLE_SEP_RE, ParsedSegment, _clean_text

DEFAULT_CHUNK_MAX_CHARS = 580
DEFAULT_CHUNK_OVERLAP_CHARS = 100

_SENTENCE_SPLIT_RE = re.compile(
    r"(?<=[。！？!?])(?![\"'”’）\)])|"
    r"(?<=[。！？!?][\"'”’）\)])|"
    r"(?<=\.)(?!\d|[A-Za-z\"'”’）\)])|"
    r"(?<=\.[\"'”’）\)])(?!\d|[A-Za-z])|"
    r"\n+"
)
_CLAUSE_SPLIT_RE = re.compile(r"(?<=[；;，,、])\s*")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_LATIN_WORD_RE = re.compile(r"[a-z0-9][a-z0-9_\-]*")


@dataclass
class ChunkData:
    chunk_index: int
    content: str
    page_number: int | None = None
    section_title: str | None = None
    token_count: int = 0


def format_chunk_context_header(
    title: str,
    year: int | None = None,
    section_title: str | None = None,
    page_number: int | None = None,
) -> str:
    """Format a contextual academic header: [《{title}》({year}) | {section} | P.{page}]."""
    title_part = f"《{title}》"
    if year is not None:
        title_part = f"{title_part}({year})"
    parts = [title_part]
    if section_title and section_title.strip():
        parts.append(section_title.strip())
    if page_number is not None:
        parts.append(f"P.{page_number}")
    return f"[{' | '.join(parts)}]"


def estimate_token_count(text: str) -> int:
    """Approximate bilingual token count (CJK characters + Latin/numeric words)."""
    cjk_chars = sum(len(m.group(0)) for m in _CJK_RUN_RE.finditer(text))
    latin_words = len(_LATIN_WORD_RE.findall(text.lower()))
    if cjk_chars == 0 and latin_words == 0:
        return max(1, len(text.strip()) // 4) if text.strip() else 0
    return cjk_chars + latin_words


def _split_markdown_table_chunks(table_text: str, max_chars: int) -> list[str]:
    """
    Keep Markdown tables intact whenever possible (up to 1.6x max_chars);
    for very large tables, split strictly on row boundaries and repeat any preceding
    table caption + header + separator on every piece so table IDs are never lost.
    """
    table_limit = max(max_chars, int(max_chars * 1.6))
    cleaned = table_text.strip()
    if len(cleaned) <= table_limit:
        return [cleaned]

    lines = [line.strip() for line in cleaned.split("\n") if line.strip()]
    sep_idx = next((i for i, ln in enumerate(lines) if i >= 1 and _MD_TABLE_SEP_RE.match(ln)), -1)
    if sep_idx < 1 or sep_idx + 1 >= len(lines):
        return [cleaned]

    header_block = "\n".join(lines[: sep_idx + 1])
    body_rows = lines[sep_idx + 1 :]
    pieces: list[str] = []
    current_rows: list[str] = [header_block]
    current_len = len(header_block)

    for row in body_rows:
        if len(current_rows) > 1 and current_len + 1 + len(row) > table_limit:
            pieces.append("\n".join(current_rows))
            current_rows = [header_block, row]
            current_len = len(header_block) + 1 + len(row)
        else:
            current_rows.append(row)
            current_len += 1 + len(row)

    if len(current_rows) > 1 or not pieces:
        pieces.append("\n".join(current_rows))
    return pieces


def _split_long_text_units(text: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Split a text block into sentence-aware units each <= max_chars."""
    raw_sentences = [part.strip() for part in _SENTENCE_SPLIT_RE.split(text) if part and part.strip()]
    units: list[str] = []
    stride = max(1, max_chars - overlap_chars)

    for sentence in raw_sentences:
        if len(sentence) <= max_chars:
            units.append(sentence)
            continue
        clauses = [c.strip() for c in _CLAUSE_SPLIT_RE.split(sentence) if c and c.strip()]
        if len(clauses) > 1 and all(len(c) <= max_chars for c in clauses):
            units.extend(clauses)
            continue
        start = 0
        while start < len(sentence):
            piece = sentence[start : start + max_chars].strip()
            if piece:
                units.append(piece)
            if start + max_chars >= len(sentence):
                break
            start += stride
    return units


def _extract_overlap_tail(text: str, overlap_chars: int) -> str:
    if overlap_chars <= 0 or not text:
        return ""
    if len(text) <= overlap_chars:
        return text
    tail = text[-overlap_chars:]
    if tail[0].isascii() and tail[0].isalnum():
        space_idx = tail.find(" ")
        if 0 < space_idx < len(tail) // 2:
            tail = tail[space_idx + 1 :]
    return tail.strip()


def _merge_adjacent_segments(segments: Sequence[ParsedSegment]) -> list[ParsedSegment]:
    merged: list[ParsedSegment] = []
    for seg in segments:
        cleaned = _clean_text(seg.text)
        if not cleaned:
            continue
        # Never merge table segments into prose segments so tables stay intact
        if (
            merged
            and not seg.is_table
            and not merged[-1].is_table
            and merged[-1].page_number == seg.page_number
            and merged[-1].section_title == seg.section_title
        ):
            merged[-1] = ParsedSegment(
                text=f"{merged[-1].text}\n\n{cleaned}",
                page_number=merged[-1].page_number,
                section_title=merged[-1].section_title,
                is_table=False,
            )
        else:
            merged.append(
                ParsedSegment(
                    text=cleaned,
                    page_number=seg.page_number,
                    section_title=seg.section_title[:240] if seg.section_title else None,
                    is_table=seg.is_table,
                )
            )
    return merged


def chunk_document_segments(
    segments: Sequence[ParsedSegment],
    max_chars: int = DEFAULT_CHUNK_MAX_CHARS,
    overlap_chars: int = DEFAULT_CHUNK_OVERLAP_CHARS,
) -> list[ChunkData]:
    """
    Split parsed segments into high-precision overlapping bilingual academic chunks
    (~480-650 chars default, ~100 char overlap), preserving Markdown tables intact,
    page_number, section_title, sequential chunk_index, and approximate token_count.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    effective_overlap = max(0, min(overlap_chars, max_chars // 2))

    merged_segments = _merge_adjacent_segments(segments)
    chunks: list[ChunkData] = []

    for seg in merged_segments:
        if seg.is_table:
            for table_piece in _split_markdown_table_chunks(seg.text, max_chars=max_chars):
                chunks.append(
                    ChunkData(
                        chunk_index=len(chunks),
                        content=table_piece,
                        page_number=seg.page_number,
                        section_title=seg.section_title,
                        token_count=estimate_token_count(table_piece),
                    )
                )
            continue

        units = _split_long_text_units(seg.text, max_chars=max_chars, overlap_chars=effective_overlap)
        if not units:
            continue

        current_parts: list[str] = []
        current_len = 0

        def emit_chunk(
            parts: list[str],
            page_num: int | None = seg.page_number,
            sec_title: str | None = seg.section_title,
        ) -> str:
            content = "\n".join(parts).strip()
            if content:
                chunks.append(
                    ChunkData(
                        chunk_index=len(chunks),
                        content=content,
                        page_number=page_num,
                        section_title=sec_title,
                        token_count=estimate_token_count(content),
                    )
                )
            return content

        for unit in units:
            separator_len = 1 if current_parts else 0
            if current_parts and current_len + separator_len + len(unit) > max_chars:
                emitted = emit_chunk(current_parts)
                overlap = _extract_overlap_tail(emitted, effective_overlap)
                if overlap and len(overlap) + 1 + len(unit) <= max_chars:
                    current_parts = [overlap, unit]
                    current_len = len(overlap) + 1 + len(unit)
                else:
                    current_parts = [unit]
                    current_len = len(unit)
            else:
                current_parts.append(unit)
                current_len += separator_len + len(unit)

        if current_parts:
            emit_chunk(current_parts)

    return chunks


def _extract_centered_parent_window(parent_text: str, child_text: str, max_chars: int = 2400) -> str:
    """
    Center the Parent context window around the matched Child chunk instead of blindly slicing `[:2600]`,
    preserving the top chapter heading while keeping ~1000 chars before and after the hit.
    """
    p_clean = (parent_text or "").strip()
    if not p_clean or len(p_clean) <= max_chars:
        return p_clean

    lines = p_clean.split("\n", 1)
    top_header = lines[0].strip() if lines[0].strip().startswith("#") else ""
    c_body = re.sub(r"^#{1,4}\s+[^\n]+\n+", "", (child_text or "").strip())
    anchor = c_body[:80].strip()
    pos = p_clean.find(anchor) if anchor else -1
    if pos < 0:
        end_fb = max_chars
        nl_fb = p_clean.rfind("\n", 0, end_fb)
        if nl_fb > 0 and "|" in p_clean[nl_fb:end_fb]:
            end_fb = nl_fb
        return p_clean[:end_fb].rstrip() + "\n…"

    half = max(400, (max_chars - len(top_header) - 20) // 2)
    start = max(0, pos - half)
    end = min(len(p_clean), pos + len(c_body) + half)
    if start > 0:
        nl = p_clean.find("\n", start)
        prev_nl = p_clean.rfind("\n", 0, start)
        in_table_row = nl > start and "|" in p_clean[prev_nl + 1 : nl]
        if nl > start and (in_table_row or (nl - start < 240)):
            start = nl + 1
    if end < len(p_clean):
        nl_end = p_clean.rfind("\n", start, end)
        # Never slice a Markdown table row mid-line.
        if nl_end > start and "|" in p_clean[nl_end:end]:
            end = nl_end
    window = p_clean[start:end].strip()
    if start > 0:
        window = "…\n" + window
    if end < len(p_clean):
        window = window + "\n…"
    if top_header and not window.startswith(top_header):
        window = f"{top_header}\n\n{window}"
    return window


_CONTINUATION_TAIL_RE = re.compile(
    r"(?:[:：]\s*$|(?:如下|下列|包括|满足下列|符合下列|规定如下|具体如下|要求如下|见下表|详见表)[^\n。]{0,24}$|"
    r"(?:^|\n)\s*(?:\d+[.、）\)]|[（(][一二三四五六七八九十\d]+[）)]|\d+\.\d+(?:\.\d+)?)\s+\S+)",
    re.MULTILINE,
)
_SECTION_PREFIX_RE = re.compile(r"^(?:第\s*[一二三四五六七八九十百\d]+\s*[章节篇]|(\d+(?:\.\d+)?))")


def _has_continuation_signal(text: str) -> bool:
    """Detect whether a chunk ends with or contains an ongoing numbered clause / enumeration."""
    tail = (text or "").strip()[-260:]
    if not tail:
        return False
    return bool(_CONTINUATION_TAIL_RE.search(tail))


def _are_chunks_continuous(base_ch: DocumentChunk, neighbor_ch: DocumentChunk) -> bool:
    """Allow context stitching across same section, sub-sections under same parent chapter, or same/adjacent page."""
    s1 = (base_ch.section_title or "").strip()
    s2 = (neighbor_ch.section_title or "").strip()
    if not s1 or not s2 or s1 == s2:
        return True
    m1 = _SECTION_PREFIX_RE.match(s1)
    m2 = _SECTION_PREFIX_RE.match(s2)
    if m1 and m2:
        # Same major section number (e.g. 4.2.1 -> 4.2.2 or 4.1 -> 4.2)
        p1 = (m1.group(1) or m1.group(0)).split(".")[0]
        p2 = (m2.group(1) or m2.group(0)).split(".")[0]
        if p1 and p1 == p2:
            return True
    if base_ch.page_number is not None and neighbor_ch.page_number is not None:
        if abs(int(base_ch.page_number) - int(neighbor_ch.page_number)) <= 1:
            return True
    return False


async def _fetch_adjacent_chunk_windows(
    db: AsyncSession | None,
    workspace_id: uuid.UUID,
    citations: Sequence[LiteratureCitation],
) -> dict[uuid.UUID, tuple[str | None, str | None]]:
    """
    Fetch enriched (prev_context, next_context) contiguous windows for retrieved chunks:
      1. Always fetches full immediate neighbors (chunk_index - 1, chunk_index + 1) up to 550/1100 chars.
      2. Enumeration / clause continuation detection: when a chunk ends with an ongoing list/clause,
         also pulls chunk_index + 2 so multi-clause standards are never cut off mid-list.
      3. Contiguous-span gap-filling ("补洞"): when two hits in the same document are separated by
         1 or 2 missed chunks (e.g. #12 and #14), automatically fetches the sandwiched bridge chunks (#13).
    """
    if db is None or not citations:
        return {}

    chunk_ids = [c.chunk_id for c in citations]
    try:
        matched_rows = (
            await db.scalars(
                select(DocumentChunk).where(
                    DocumentChunk.workspace_id == workspace_id,
                    DocumentChunk.id.in_(chunk_ids),
                )
            )
        ).all()
    except Exception:
        return {}

    if not matched_rows:
        return {}

    matched_by_id: dict[uuid.UUID, DocumentChunk] = {ch.id: ch for ch in matched_rows}
    matched_doc_indices: dict[uuid.UUID, set[int]] = {}
    for ch in matched_rows:
        matched_doc_indices.setdefault(ch.document_id, set()).add(ch.chunk_index)

    # Compute requested neighbor + continuation + gap-fill indices per document
    requested_by_doc: dict[uuid.UUID, set[int]] = {}
    forward_targets: dict[uuid.UUID, list[int]] = {}

    for doc_id, idx_set in matched_doc_indices.items():
        sorted_indices = sorted(idx_set)
        doc_req = requested_by_doc.setdefault(doc_id, set())

        # Gap-fill: bridge 1-to-2 chunk gaps between hits in the same document
        gap_bridges: dict[int, list[int]] = {}
        for i in range(len(sorted_indices) - 1):
            a_idx = sorted_indices[i]
            b_idx = sorted_indices[i + 1]
            if 1 < (b_idx - a_idx) <= 3:
                bridges = list(range(a_idx + 1, b_idx))
                gap_bridges[a_idx] = bridges
                doc_req.update(bridges)

        for ch in matched_rows:
            if ch.document_id != doc_id:
                continue
            if ch.chunk_index - 1 >= 0:
                doc_req.add(ch.chunk_index - 1)
            fwd: list[int] = [ch.chunk_index + 1]
            if _has_continuation_signal(ch.content):
                fwd.append(ch.chunk_index + 2)
            for b_idx in gap_bridges.get(ch.chunk_index, []):
                if b_idx not in fwd:
                    fwd.append(b_idx)
            fwd.sort()
            forward_targets[ch.id] = fwd
            doc_req.update(fwd)

    neighbor_filters = [
        and_(
            DocumentChunk.document_id == doc_id,
            DocumentChunk.chunk_index.in_(sorted(indices)),
        )
        for doc_id, indices in requested_by_doc.items()
        if indices
    ]
    if not neighbor_filters:
        return {}

    try:
        neighbor_rows = (
            await db.scalars(
                select(DocumentChunk).where(
                    DocumentChunk.workspace_id == workspace_id,
                    or_(*neighbor_filters),
                )
            )
        ).all()
    except Exception:
        return {}

    # Prefer sibling chunk_level when indexing neighbors
    neighbor_map: dict[tuple[uuid.UUID, int, str], DocumentChunk] = {}
    neighbor_fallback: dict[tuple[uuid.UUID, int], DocumentChunk] = {}
    for ch in neighbor_rows:
        lvl = (ch.chunk_level or "child").strip()
        neighbor_map[(ch.document_id, ch.chunk_index, lvl)] = ch
        neighbor_fallback.setdefault((ch.document_id, ch.chunk_index), ch)

    def _get_neighbor(base: DocumentChunk, target_idx: int) -> DocumentChunk | None:
        lvl = (base.chunk_level or "child").strip()
        return neighbor_map.get((base.document_id, target_idx, lvl)) or neighbor_fallback.get(
            (base.document_id, target_idx)
        )

    def _is_table_chunk(chunk_obj: DocumentChunk) -> bool:
        if getattr(chunk_obj, "chunk_kind", None) == "table":
            return True
        text = getattr(chunk_obj, "content", None) or ""
        return "|" in text and any(is_markdown_table_separator(ln) for ln in text.splitlines())

    def _format_neighbor_text(chunk_obj: DocumentChunk, budget: int, *, from_tail: bool) -> str:
        raw = (chunk_obj.content or "").strip()
        if not raw:
            return ""
        if _is_table_chunk(chunk_obj):
            # Never flatten a Markdown table onto one line or slice mid-row.
            if len(raw) <= budget:
                return raw
            lines = raw.splitlines()
            sep_idx = next((i for i, ln in enumerate(lines) if is_markdown_table_separator(ln)), -1)
            if sep_idx >= 1:
                header_lines = lines[: sep_idx + 1]
                body_lines = lines[sep_idx + 1 :]
                header_str = "\n".join(header_lines)
                if len(header_str) >= budget:
                    return ""
                chosen: list[str] = []
                used = len(header_str)
                seq = reversed(body_lines) if from_tail else body_lines
                for ln in seq:
                    if used + 1 + len(ln) > budget:
                        break
                    chosen.append(ln)
                    used += 1 + len(ln)
                if not chosen:
                    return ""
                if from_tail:
                    chosen.reverse()
                return "\n".join([*header_lines, *chosen])
            return ""
        compact = re.sub(r"\s+", " ", raw).strip()
        if len(compact) <= budget:
            return compact
        return ("…" + compact[-budget:]) if from_tail else (compact[:budget].rstrip() + "…")

    windows: dict[uuid.UUID, tuple[str | None, str | None]] = {}
    for chunk_id, ch in matched_by_id.items():
        same_doc_hits = matched_doc_indices.get(ch.document_id, set())

        prev_snippet: str | None = None
        if (ch.chunk_index - 1) not in same_doc_hits:
            prev_ch = _get_neighbor(ch, ch.chunk_index - 1)
            if prev_ch is not None and _are_chunks_continuous(ch, prev_ch):
                # Do not inject an adjacent table chunk as prose context when pages differ.
                if not (_is_table_chunk(prev_ch) and prev_ch.page_number != ch.page_number):
                    formatted_prev = _format_neighbor_text(prev_ch, 550, from_tail=True)
                    if formatted_prev:
                        prev_snippet = formatted_prev

        next_parts: list[str] = []
        total_next_len = 0
        for nxt_idx in forward_targets.get(chunk_id, [ch.chunk_index + 1]):
            if nxt_idx in same_doc_hits:
                # Stop before duplicating a chunk that is already explicitly cited
                break
            nxt_ch = _get_neighbor(ch, nxt_idx)
            if nxt_ch is None or not _are_chunks_continuous(ch, nxt_ch):
                break
            if _is_table_chunk(nxt_ch) and nxt_ch.page_number != ch.page_number:
                continue
            remaining = 1100 - total_next_len
            if remaining <= 60:
                break
            formatted_next = _format_neighbor_text(nxt_ch, remaining, from_tail=False)
            if not formatted_next:
                continue
            next_parts.append(formatted_next)
            total_next_len += len(formatted_next) + 1
            if total_next_len >= 1100:
                break

        next_snippet = "\n".join(next_parts) if next_parts else None
        if prev_snippet or next_snippet:
            windows[chunk_id] = (prev_snippet, next_snippet)

    return windows

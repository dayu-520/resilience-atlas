"""Process-local, versioned BM25 shards. Scoring statistics belong to the visible corpus."""

from __future__ import annotations

import heapq
import re
import sys
import unicodedata
import uuid
from array import array
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Hashable
from threading import Lock
from typing import NamedTuple

from ..services.markdown_tables import (
    is_markdown_table_separator,
    split_markdown_table_row,
    table_label_columns,
    unescape_markdown_table_cell,
)
from .lexical import (
    _QUANTITATIVE_QUERY_RE,
    _extract_query_phrases,
    _fold_latin_diacritics,
    _phrase_boost,
    _quant_factor,
    _term_weight,
    tokenize_bilingual,
)
from .query_plan import extract_exact_refs

TABLE_SEPARATOR = re.compile(r"(?m)^[ \t]*\|(?:[ \t]*:?-{2,}:?[ \t]*\|){2,}")
_APPROX_METRIC_RE = re.compile(r"([\u4e00-\u9fff]{4,})(数量|面积|长度|高度|宽度|容量|比例|距离|覆盖率)")
_TABLE_CONTRADICTORY_QUALIFIER_RE = re.compile(
    r"东西南北上下内外大小轻重高低一二三四甲乙丙丁主辅|室内|室外|工作日|周末|夜间|白天|高架|表面|地上|地下|男|女"
)
_TABLE_SINGLE_QUALIFIERS = frozenset("东西南北上下内外大小轻重高低一二三四甲乙丙丁主辅")


def _table_has_contradictory_qualifier(a: str, b: str) -> bool:
    for token in (a, b):
        if any(ch in _TABLE_SINGLE_QUALIFIERS for ch in token):
            return True
        if _TABLE_CONTRADICTORY_QUALIFIER_RE.search(token):
            return True
    return False


def axis_text(text: str) -> str:
    """Normalize labels only for candidate search. Never change source text."""
    text = unicodedata.normalize("NFKC", text).casefold().replace("数目", "数量")
    return re.sub(r"\s+", "", text).strip("*\x60")


def _labels(cell: str) -> tuple[str, ...]:
    """Extract normalized search aliases from a full or hierarchical ('A / B') label."""
    candidates: set[str] = set()
    normalized = unicodedata.normalize("NFKC", cell)
    segments = [normalized]
    if " / " in normalized or "＞" in normalized or " > " in normalized:
        segments.extend(re.split(r"\s+[/＞>]\s+", normalized))
    for seg in segments:
        key = re.sub(r"^\d+[.、](?!\d)", "", axis_text(seg))
        base = re.sub(r"\([^()]*\)$", "", key)
        candidates.update((key, base, *re.findall(r"\(([^()]{2,})\)", key)))
    return tuple(label for label in candidates if 2 <= len(label) <= 80)


class _Table(NamedTuple):
    ordinal: int
    refs: frozenset[str]
    headers: tuple[tuple[str, ...], ...]


class _Row(NamedTuple):
    table: _Table
    label: str
    populated: int


class TableIndex:
    """Sparse row-prefix postings. Each hit points to columns on the same physical row."""

    def __init__(self):
        self.rows: dict[str, list[_Row]] = defaultdict(list)
        self.references: dict[str, set[int]] = defaultdict(set)
        self.size = 512

    def add(self, ordinal: int, text: str) -> None:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if any(line.startswith("注：表格待核") for line in lines):
            return
        table = None
        label_cols: list[int] = [0]
        data_start = 1
        for i, line in enumerate(lines):
            if not line.startswith("|"):
                table = None
                continue
            if i and is_markdown_table_separator(line) and lines[i - 1].startswith("|"):
                caption_parts = []
                for lookback in (i - 2, i - 3):
                    if lookback >= 0 and not lines[lookback].startswith("|"):
                        caption_parts.append(lines[lookback])
                refs = frozenset(
                    num for part in caption_parts for kind, num in extract_exact_refs(part) if kind == "表"
                )
                for ref in refs:
                    self.references[ref].add(ordinal)
                raw_headers = split_markdown_table_row(lines[i - 1])
                if not raw_headers:
                    table = None
                    continue
                headers = [unescape_markdown_table_cell(h) for h in raw_headers]
                label_cols, data_start = table_label_columns(headers)
                table = _Table(ordinal, refs, tuple(_labels(h) for h in headers))
                self.size += 512 + sum(64 + sum(map(sys.getsizeof, h)) for h in table.headers)
            elif table:
                raw_cells = split_markdown_table_row(line)
                if not raw_cells or len(raw_cells) != len(table.headers):
                    continue
                cells = [unescape_markdown_table_cell(c) for c in raw_cells]
                # Never index cells containing unresolved symbol/glyph markers as verified exact hits.
                mask = sum(
                    1 << j
                    for j, cell in enumerate(cells)
                    if j >= data_start and cell.strip() and "待核" not in cell
                )
                if mask:
                    label_parts = [cells[j] for j in label_cols if j < len(cells) and cells[j].strip()]
                    if not label_parts or any("待核" in p for p in label_parts):
                        continue
                    combined_row = " / ".join(dict.fromkeys(label_parts))
                    row_aliases: set[str] = set(_labels(combined_row))
                    for part in label_parts:
                        row_aliases.update(_labels(part))
                    for label in row_aliases:
                        self.rows[label[:2]].append(_Row(table, label, mask))
                        self.size += 300 + sys.getsizeof(label) + sys.getsizeof(mask)

    def matches(self, topic: str, refs: set[str]) -> dict[int, int]:
        scores: dict[int, int] = {}
        for ref in refs:
            for ordinal in self.references.get(ref, ()):
                scores[ordinal] = 1
        for prefix in {topic[i:i + 2] for i in range(len(topic) - 1)}:
            for table, row, mask in self.rows.get(prefix, ()):
                if refs and table.refs.isdisjoint(refs):
                    continue
                is_exact_row = True
                matched_row_len = len(row)
                if row in topic:
                    if row.isascii() and not re.search(r"(?<![a-z0-9])" + re.escape(row) + r"(?![a-z0-9])", topic):
                        continue
                else:
                    # Conservative shared-prefix + measure fallback (e.g. '垂直起降场地数量' <-> '垂直起降位数量'),
                    # rejecting contradictory qualifiers (大型/小型, 高架/表面, etc.).
                    metric = _APPROX_METRIC_RE.fullmatch(row)
                    if not metric:
                        continue
                    subject, measure = metric.groups()
                    approx_hit = False
                    for n in range(len(subject), max(4, len(subject) - 2) - 1, -1):
                        m = re.search(re.escape(subject[:n]) + r"([\u4e00-\u9fff]{0,2})" + measure, topic)
                        if m and not _table_has_contradictory_qualifier(subject[n:], m.group(1)):
                            approx_hit = True
                            matched_row_len = n + len(measure)
                            break
                    if not approx_hit:
                        continue
                    is_exact_row = False
                column = max((
                    len(label) for j, aliases in enumerate(table.headers) if mask & (1 << j)
                    for label in aliases if label in topic and label not in row
                ), default=0)
                if column or refs:
                    bonus = (100 if is_exact_row else 80) if column else 0
                    score = matched_row_len + column + bonus
                    scores[table.ordinal] = max(scores.get(table.ordinal, 0), score)
        return scores


class LexicalShard:
    """One document. Build privately, then publish read-only. Never cache ORM instances."""

    def __init__(self) -> None:
        self.postings: dict[str, array] = defaultdict(lambda: array("H"))
        self.ids: list[uuid.UUID] = []
        self.lengths: list[int] = []
        self.texts: list[str] = []
        self.quant: list[float] = []
        self.tables: TableIndex | None = None

    def add(self, chunk_id: uuid.UUID, text: str) -> None:
        ordinal = len(self.ids)
        tokens = tokenize_bilingual(text)
        self.ids.append(chunk_id)
        self.lengths.append(len(tokens))
        lower = _fold_latin_diacritics(text).lower()
        self.texts.append(lower)
        self.quant.append(_quant_factor(lower))
        if "|" in text and TABLE_SEPARATOR.search(text):
            if self.tables is None:
                self.tables = TableIndex()
            self.tables.add(ordinal, text)
        for token, freq in Counter(tokens).items():
            posting = self.postings[token]
            if (ordinal > 65535 or freq > 65535) and posting.typecode == "H":
                posting = self.postings[token] = array("I", posting)
            posting.append(ordinal)
            posting.append(freq)

    def estimated_bytes(self) -> int:
        # Include packed array allocations, strings, UUIDs, lists and approximate cache overhead.
        return (
            1024
            + 192 * len(self.ids)
            + sum(map(sys.getsizeof, self.texts))
            + sys.getsizeof(self.postings)
            + sum(sys.getsizeof(k) + sys.getsizeof(v) for k, v in self.postings.items())
            + (self.tables.size if self.tables else 0)
        )


class ShardCache:
    def __init__(self, max_bytes: int = 384 * 1024**2) -> None:
        self.entries: OrderedDict[Hashable, tuple[LexicalShard, int]] = OrderedDict()
        self.max_bytes = max_bytes
        self.size = 0
        self.lock = Lock()

    def get(self, key: Hashable) -> LexicalShard | None:
        with self.lock:
            if key in self.entries:
                self.entries.move_to_end(key)
                return self.entries[key][0]
            return None

    def put(self, key: Hashable, shard: LexicalShard) -> None:
        size = shard.estimated_bytes()
        if size > self.max_bytes:
            return
        with self.lock:
            if key in self.entries:
                self.size -= self.entries.pop(key)[1]
            while self.size + size > self.max_bytes:
                self.size -= self.entries.popitem(last=False)[1][1]
            self.entries[key] = (shard, size)
            self.size += size


class _Matches(NamedTuple):
    order: int
    ids: list[uuid.UUID]
    lengths: list[int]
    postings: dict[str, array]
    bonuses: dict[int, tuple[float, float, float]]


class LexicalQuery:
    """Collect only matching postings and compact per-hit metadata from authorized shards.

    Unrelated documents still affect IDF and average length. Never retain an unbounded
    second copy of the index if the query spans more data than fits in the LRU.
    """

    def __init__(self, query: str) -> None:
        self.terms = Counter(tokenize_bilingual(query, for_query=True))
        self.phrases = _extract_query_phrases(query)
        self.quantitative = bool(_QUANTITATIVE_QUERY_RE.search(query))
        self.n = 0
        self.length = 0
        self.parts: list[_Matches] = []
        self.df: Counter[str] = Counter()

    def consume(self, order: int, shard: LexicalShard) -> None:
        self.n += len(shard.ids)
        self.length += sum(shard.lengths)
        postings = {}
        hits: set[int] = set()
        for term in self.terms:
            posting = shard.postings.get(term)
            if posting:
                self.df[term] += len(posting) // 2
                postings[term] = posting
                hits.update(posting[::2])
        if hits:
            bonuses = {
                idx: (
                    _phrase_boost(shard.texts[idx], self.phrases),
                    0.72 if len(shard.texts[idx]) < 220 else 1.0,
                    shard.quant[idx] if self.quantitative else 1.0,
                )
                for idx in hits
            }
            self.parts.append(_Matches(order, shard.ids, shard.lengths, postings, bonuses))

    def rank(self, limit: int) -> list[tuple[uuid.UUID, float]]:
        if not self.length or limit <= 0:
            return []
        avgdl = self.length / self.n
        weights = {
            term: _term_weight(term, self.terms[term], self.n, df) for term, df in self.df.items()
        }

        def scored():
            for order, ids, lengths, postings, bonuses in self.parts:
                scores = [0.0] * len(ids)
                for term, posting in postings.items():
                    weight = weights[term]
                    pairs = iter(posting)
                    for idx, freq in zip(pairs, pairs):
                        denom = freq + 1.4 * (0.65 + 0.35 * (lengths[idx] / avgdl))
                        scores[idx] += weight * (freq * 2.4) / denom
                for idx, (phrase, short, quant) in bonuses.items():
                    score = scores[idx] + phrase
                    if self.n >= 10:
                        score = score * short * quant
                    # Stable ties regardless of cache hit/miss order.
                    yield score, -order, -idx, ids[idx]

        return [(cid, score) for score, _, _, cid in heapq.nlargest(limit, scored())]

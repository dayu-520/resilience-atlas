from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from app.rag.chunking import (
    _are_chunks_continuous,
    _fetch_adjacent_chunk_windows,
    _has_continuation_signal,
)
from app.schemas import LiteratureCitation


class _FakeScalars:
    def __init__(self, items):
        self._items = items

    def all(self):
        return self._items


class _FakeDB:
    def __init__(self, all_chunks):
        self._all_chunks = all_chunks
        self._calls = 0

    async def scalars(self, _stmt):
        self._calls += 1
        if self._calls == 1:
            # Return matched citations (chunk_index 10 and 12)
            return _FakeScalars([c for c in self._all_chunks if c.chunk_index in (10, 12)])
        # Return all neighbor / gap-fill / continuation chunks (9, 11, 13, 14)
        return _FakeScalars([c for c in self._all_chunks if c.chunk_index in (9, 11, 13, 14)])


def test_continuation_and_section_continuity_helpers():
    assert _has_continuation_signal("垂直起降场选址应符合下列规定：") is True
    assert _has_continuation_signal("1. 避开禁飞区；\n2. 远离雷达站") is True
    assert _has_continuation_signal("本条适用于新建及改建高架起降场。") is False

    a = SimpleNamespace(section_title="4.2.1 选址要求", page_number=10)
    b = SimpleNamespace(section_title="4.2.2 净空要求", page_number=10)
    c = SimpleNamespace(section_title="8.1 施工验收", page_number=42)
    assert _are_chunks_continuous(a, b) is True
    assert _are_chunks_continuous(a, c) is False


@pytest.mark.asyncio
async def test_fetch_adjacent_chunk_windows_fills_gap_and_continues_list():
    ws_id = uuid.uuid4()
    doc_id = uuid.uuid4()

    chunks = [
        SimpleNamespace(id=uuid.uuid4(), workspace_id=ws_id, document_id=doc_id, chunk_index=9, chunk_level="child", section_title="4.2 选址", page_number=10, content="第9段：前期勘察背景。"),
        SimpleNamespace(id=uuid.uuid4(), workspace_id=ws_id, document_id=doc_id, chunk_index=10, chunk_level="child", section_title="4.2 选址", page_number=10, content="第10段：起降场选址应符合下列规定：1. 结构安全评估"),
        SimpleNamespace(id=uuid.uuid4(), workspace_id=ws_id, document_id=doc_id, chunk_index=11, chunk_level="child", section_title="4.2 选址", page_number=10, content="第11段（夹心补洞）：2. 荷载设计不低于3.5kN/m2"),
        SimpleNamespace(id=uuid.uuid4(), workspace_id=ws_id, document_id=doc_id, chunk_index=12, chunk_level="child", section_title="4.2 选址", page_number=11, content="第12段：3. 障碍物限制要求如下："),
        SimpleNamespace(id=uuid.uuid4(), workspace_id=ws_id, document_id=doc_id, chunk_index=13, chunk_level="child", section_title="4.2 选址", page_number=11, content="第13段（续接+1）：（1）避开雷达站"),
        SimpleNamespace(id=uuid.uuid4(), workspace_id=ws_id, document_id=doc_id, chunk_index=14, chunk_level="child", section_title="4.2 选址", page_number=11, content="第14段（续接+2）：（2）满足OFV无障碍空间"),
    ]
    c10, c12 = chunks[1], chunks[3]
    citations = [
        LiteratureCitation(chunk_id=c10.id, document_id=doc_id, document_title="低空选址标准", score=0.95, snippet=c10.content),
        LiteratureCitation(chunk_id=c12.id, document_id=doc_id, document_title="低空选址标准", score=0.92, snippet=c12.content),
    ]

    windows = await _fetch_adjacent_chunk_windows(_FakeDB(chunks), ws_id, citations)

    # Chunk 10 gets prev=chunk 9 and gap-filled next=chunk 11 (without duplicating chunk 12!)
    prev_10, next_10 = windows[c10.id]
    assert prev_10 and "第9段" in prev_10
    assert next_10 and "第11段（夹心补洞）" in next_10
    assert "第12段" not in next_10

    # Chunk 12 ends with "如下：" -> automatically expands both chunk 13 (+1) and chunk 14 (+2)!
    prev_12, next_12 = windows[c12.id]
    assert prev_12 and "第11段（夹心补洞）" in prev_12
    assert next_12 and "第13段（续接+1）" in next_12 and "第14段（续接+2）" in next_12

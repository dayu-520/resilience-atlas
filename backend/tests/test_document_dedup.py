from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from app.rag.ingestion import (
    DuplicateDocumentError,
    compute_content_sha256,
    find_duplicate_document,
    format_duplicate_document_message,
)


class _FakeScalarsResult:
    def __init__(self, items):
        self._items = items

    def all(self):
        return list(self._items)


class _FakeAsyncSession:
    def __init__(self, *, direct=None, legacy=None):
        self._direct = direct
        self._legacy = legacy or []
        self.flushed = False

    async def scalar(self, _stmt):
        return self._direct

    async def scalars(self, _stmt):
        return _FakeScalarsResult(self._legacy)

    async def flush(self):
        self.flushed = True


class _FakeStorage:
    def __init__(self, blobs: dict[str, bytes]):
        self._blobs = blobs

    def get_bytes(self, key: str) -> bytes:
        return self._blobs[key]


@pytest.mark.asyncio
async def test_find_duplicate_by_indexed_sha256_even_with_renamed_file():
    ws_id = uuid.uuid4()
    payload = b"%PDF-1.4 same binary content"
    sha = compute_content_sha256(payload)
    existing = SimpleNamespace(
        id=uuid.uuid4(),
        title="城市韧性评估报告",
        content_sha256=sha,
        project=SimpleNamespace(name="低空经济"),
    )
    db = _FakeAsyncSession(direct=existing)
    found = await find_duplicate_document(
        db,
        _FakeStorage({}),
        workspace_id=ws_id,
        content_sha256=sha,
        size_bytes=len(payload),
    )
    assert found is existing
    msg = format_duplicate_document_message(found)
    assert "城市韧性评估报告" in msg
    assert "低空经济" in msg
    assert "已自动去重" in msg


@pytest.mark.asyncio
async def test_find_duplicate_backfills_legacy_document_without_sha256():
    ws_id = uuid.uuid4()
    payload = b"legacy pdf content bytes"
    sha = compute_content_sha256(payload)
    legacy_doc = SimpleNamespace(
        id=uuid.uuid4(),
        title="历史政策文件",
        source_key="ws/docs/old/source.pdf",
        content_sha256=None,
        size_bytes=len(payload),
        project=None,
    )
    db = _FakeAsyncSession(direct=None, legacy=[legacy_doc])
    storage = _FakeStorage({"ws/docs/old/source.pdf": payload})

    found = await find_duplicate_document(
        db,
        storage,
        workspace_id=ws_id,
        content_sha256=sha,
        size_bytes=len(payload),
    )
    assert found is legacy_doc
    assert legacy_doc.content_sha256 == sha
    assert db.flushed is True
    assert "未分组" in format_duplicate_document_message(found)


@pytest.mark.asyncio
async def test_different_content_same_size_is_not_flagged_as_duplicate():
    ws_id = uuid.uuid4()
    payload_a = b"aaaa-1234"
    payload_b = b"bbbb-1234"
    legacy_doc = SimpleNamespace(
        id=uuid.uuid4(),
        title="文件A",
        source_key="ws/docs/a/source.pdf",
        content_sha256=None,
        size_bytes=len(payload_a),
        project=None,
    )
    db = _FakeAsyncSession(direct=None, legacy=[legacy_doc])
    storage = _FakeStorage({"ws/docs/a/source.pdf": payload_a})

    found = await find_duplicate_document(
        db,
        storage,
        workspace_id=ws_id,
        content_sha256=compute_content_sha256(payload_b),
        size_bytes=len(payload_b),
    )
    assert found is None
    assert legacy_doc.content_sha256 == compute_content_sha256(payload_a)
    assert issubclass(DuplicateDocumentError, ValueError)

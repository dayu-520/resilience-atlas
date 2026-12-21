"""Tests for R1: unified research scope, history authorization, and offline RAG evaluation."""
from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest

from app.rag.scope import (
    GENERIC_SCOPE_UNAVAILABLE_MSG,
    ScopeConflictError,
    ScopeUnavailableError,
    filter_authorized_history,
    mask_unauthorized_citations,
    normalize_requested_scope,
    resolve_literature_scope,
)
from scripts.evaluate_rag import DOC_META, evaluate_cases


class _FakeScalarsResult:
    def __init__(self, items):
        self._items = list(items)

    def all(self):
        return self._items


class _FakeDB:
    def __init__(self, docs):
        self._docs = docs

    async def scalars(self, _stmt):
        return _FakeScalarsResult(self._docs)


def test_normalize_requested_scope_compat_and_errors():
    mode, ids = normalize_requested_scope(scope_mode=None, payload_doc_ids=[], session_doc_ids=[])
    assert mode == "all"
    assert ids == []

    doc_a = uuid.uuid4()
    mode, ids = normalize_requested_scope(scope_mode="all", payload_doc_ids=[doc_a], session_doc_ids=[str(doc_a)])
    assert mode == "all"
    assert ids == []

    with pytest.raises(ScopeConflictError, match="请至少选择一篇文献"):
        normalize_requested_scope(scope_mode="selected", payload_doc_ids=[], session_doc_ids=[])

    mode, ids = normalize_requested_scope(scope_mode="selected", payload_doc_ids=[doc_a, doc_a])
    assert mode == "selected"
    assert ids == [doc_a]


@pytest.mark.asyncio
async def test_resolve_literature_scope_hides_unauthorized_doc_titles():
    ws_id = uuid.uuid4()
    doc_a = SimpleNamespace(
        id=uuid.uuid4(),
        title="公开论文A",
        chunk_count=5,
        doc_type="academic",
        source_key="s3/a.pdf",
        markdown_key="s3/a.md",
    )
    secret_doc_id = uuid.uuid4()
    db = _FakeDB([doc_a])

    # Selecting only visible doc succeeds
    resolved = await resolve_literature_scope(
        db,  # type: ignore[arg-type]
        ws_id,
        scope_mode="selected",
        requested_doc_ids=[doc_a.id],
    )
    assert resolved.effective_doc_ids == [doc_a.id]
    assert str(doc_a.id) in resolved.doc_versions
    assert resolved.to_snapshot()["scope_mode"] == "selected"

    # Selecting an unauthorized/missing doc raises generic error without leaking any title
    with pytest.raises(ScopeUnavailableError) as exc_info:
        await resolve_literature_scope(
            db,  # type: ignore[arg-type]
            ws_id,
            scope_mode="selected",
            requested_doc_ids=[doc_a.id, secret_doc_id],
        )
    assert str(exc_info.value) == GENERIC_SCOPE_UNAVAILABLE_MSG
    assert "公开论文A" not in str(exc_info.value)


def test_filter_authorized_history_stops_at_scope_change_and_revoked_docs():
    doc_a = str(uuid.uuid4())
    doc_b = str(uuid.uuid4())
    snap_a = {"project_id": None, "scope_mode": "selected", "effective_doc_ids": [doc_a]}
    snap_b = {"project_id": None, "scope_mode": "selected", "effective_doc_ids": [doc_b]}

    history = [
        {"role": "user", "content": "问题1（在A范围）", "scope_snapshot": snap_a},
        {
            "role": "assistant",
            "content": "回答1（来自A）",
            "scope_snapshot": snap_a,
            "citations": [{"document_id": doc_a}],
        },
        {"role": "user", "content": "问题2（在B范围）", "scope_snapshot": snap_b},
        {
            "role": "assistant",
            "content": "回答2（来自B）",
            "scope_snapshot": snap_b,
            "citations": [{"document_id": doc_b}],
        },
    ]

    # When current scope is B, history from A must not be inherited
    filtered = filter_authorized_history(
        history,
        current_scope_snapshot=snap_b,
        visible_doc_ids=[doc_a, doc_b],
    )
    assert [m["content"] for m in filtered] == ["问题2（在B范围）", "回答2（来自B）"]

    # If doc_b is revoked, assistant answer citing doc_b is dropped
    filtered_revoked = filter_authorized_history(
        history,
        current_scope_snapshot=snap_b,
        visible_doc_ids=[doc_a],
    )
    assert [m["content"] for m in filtered_revoked] == ["问题2（在B范围）"]


def test_mask_unauthorized_citations():
    doc_a = str(uuid.uuid4())
    doc_b = str(uuid.uuid4())
    cits = [
        {"chunk_id": "c1", "document_id": doc_a, "document_title": "A", "snippet": "原文A"},
        {"chunk_id": "c2", "document_id": doc_b, "document_title": "机密B", "snippet": "机密内容"},
    ]
    sanitized, any_masked = mask_unauthorized_citations(cits, visible_doc_ids=[doc_a])
    assert any_masked is True
    assert sanitized[0]["snippet"] == "原文A"
    assert sanitized[1]["unavailable"] is True
    assert "机密" not in sanitized[1]["document_title"]
    assert "机密" not in sanitized[1]["snippet"]


@pytest.mark.asyncio
async def test_r1_offline_evaluation_r05_r08_r10():
    report = await evaluate_cases(mode="lexical_expand")
    summary = report["summary"]
    by_id = {c["case_id"]: c for c in report["cases"]}

    assert summary["scope_violations"] == 0
    assert summary["total_model_calls"] == 0
    assert summary["total_cases"] == 10

    # R05: scope is only A; must have zero citations from B
    r05 = by_id["R05"]
    assert r05["scope_violation"] is False
    assert all(c["document_id"] == str(DOC_META["A"]["doc_id"]) for c in r05["cited_spans"])

    # R08: follow-up after R01 ("那南区呢？") resolves offline and retrieves 70%
    r08 = by_id["R08"]
    assert "南区" in r08["rewritten_query"]
    assert "表2" in r08["rewritten_query"] or "覆盖率" in r08["rewritten_query"]
    assert r08["recall_at_10"] == 1.0

    # R10: cross-language case is tracked separately
    r10 = by_id["R10"]
    assert r10["is_cross_language"] is True
    assert summary["recall_at_10_cross_language"] is not None

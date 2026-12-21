"""Opt-in integration test. Run only against an empty disposable atlas_rag_test database."""

import asyncio
import json
import os
import uuid
from datetime import UTC, datetime

import pytest
from fastapi import HTTPException
from sqlalchemy import select

from app.config import settings
from app.database import SessionLocal, engine
from app.main import _ensure_extensions_and_columns
from app.models import (
    Document,
    DocumentChunk,
    LiteratureSession,
    Membership,
    User,
    Workspace,
    WorkspaceRole,
)
from app.rag.fusion import _search_literature_chunks_internal
from app.rag.ingestion import enqueue_document
from app.routers.literature import (
    ask_literature_session_stream,
    get_knowledge_graph,
    get_literature_cooccurrence_network,
    get_literature_session,
    get_literature_topic_chord_diagram,
    stream_literature_active_run,
)
from app.schemas import LiteratureSessionAskRequest
from app.services.ingest_queue import process_next
from app.telemetry import metrics_snapshot

pytestmark = pytest.mark.skipif(
    os.getenv("ATLAS_TEST_POSTGRES") != "1", reason="requires disposable local Postgres"
)


class Storage:
    def __init__(self):
        self.files = {"source.txt": ("北区最小距离为500米。南区最小距离为300米。" * 10).encode()}

    def get_bytes(self, key):
        return self.files[key]

    def put_bytes(self, key, data, _media_type):
        self.files[key] = data


@pytest.mark.asyncio
async def test_queue_retrieval_stream_and_revocation(monkeypatch):
    assert engine.url.host == "127.0.0.1" and engine.url.database == "atlas_rag_test"
    assert not any(
        (settings.llm_configured, settings.embedding_configured, settings.rerank_configured)
    )
    await _ensure_extensions_and_columns()
    await _ensure_extensions_and_columns()
    storage = Storage()
    uid, owner, wid, did, sid = [uuid.uuid4() for _ in range(5)]
    async with SessionLocal() as db:
        for user_id in (uid, owner):
            db.add(
                User(
                    id=user_id, username=str(user_id), display_name="测试", password_hash="disabled"
                )
            )
        await db.flush()
        db.add(Workspace(id=wid, name="测试", name_key=str(wid), slug=str(wid), created_by=owner))
        await db.flush()
        db.add(Membership(workspace_id=wid, user_id=uid, role=WorkspaceRole.viewer))
        db.add(LiteratureSession(id=sid, workspace_id=wid, user_id=uid))
        doc = Document(
            id=did,
            workspace_id=wid,
            owner_id=owner,
            title="模拟甲",
            source_filename="source.txt",
            source_key="missing.txt",
            media_type="text/plain",
            size_bytes=100,
            review_status="approved",
        )
        enqueue_document(doc, doc_type="general", chunk_size=560, chunk_overlap=70)
        db.add(doc)
        await db.commit()

    # A locked row is skipped. Rollback models the connection disappearing mid-job.
    async with SessionLocal() as one, SessionLocal() as two:
        await one.scalar(select(Document).where(Document.id == did).with_for_update())
        assert not await process_next(two, storage)
        await one.rollback()
        assert await process_next(two, storage)
        assert not await process_next(two, storage)
    async with SessionLocal() as db:
        doc = await db.get(Document, did)
        assert doc.ingest_job["failures"] == 1 and doc.ingest_job["chunk_size"] == 560
        doc.source_key = "source.txt"
        doc.retry_at = datetime.now(UTC)
        await db.commit()
    async with SessionLocal() as db:
        assert await process_next(db, storage)
        assert not await process_next(db, storage)
        doc = await db.get(Document, did)
        assert doc.status == "ready" and doc.ingest_job is None and doc.index_revision == 2
        question = "北区最小距离是多少？"
        for _ in range(2):
            cits, mode, _ = await _search_literature_chunks_internal(
                db, wid, question, viewer_user_id=uid
            )
            assert mode == "lexical" and cits and cits[0].document_version

        class Encoder:
            model = "test-vector"
            is_configured = True

            async def embed_texts(self, texts):
                return [[1.0] + [0.0] * 1023 for _ in texts]

        doc.embedding_model = Encoder.model
        chunk = await db.get(DocumentChunk, cits[0].chunk_id)
        chunk.embedding = [1.0] + [0.0] * 1023
        await db.commit()
        hybrid, mode, _ = await _search_literature_chunks_internal(
            db,
            wid,
            question,
            viewer_user_id=uid,
            embedding_client=Encoder(),
        )
        assert mode == "hybrid" and hybrid[0].chunk_id == chunk.id
        user = await db.get(User, uid)
        response = await ask_literature_session_stream(
            sid,
            LiteratureSessionAskRequest(
                question=question, scope_mode="selected", scope_doc_ids=[did]
            ),
            user,
            db,
        )
        frames = [frame async for frame in response.body_iterator]
        assert frames[-1].startswith("event: done"), frames
        done = json.loads(frames[-1].split("data: ", 1)[1])
        assert done["answer_status"] == "extracts_only"
        assert done["evidence"][0]["document_version"] == cits[0].document_version
        assert metrics_snapshot()["channels"]["stream"]["elapsed_ms"]["first_delta"]["n"] >= 1
    async with SessionLocal() as db:
        user = await db.get(User, uid)
        history = await get_literature_session(sid, user, db)
        answer = next(m for m in history.messages if m.role == "assistant")
        assert answer.evidence and "500" in answer.content

        class BadGenerator:
            is_configured = True

            async def stream_chat(self, **kwargs):
                yield "delta", "北区最小距离为500千米[1]。"

        monkeypatch.setattr("app.routers.literature.get_llm_client", BadGenerator)
        sid2 = uuid.uuid4()
        db.add(LiteratureSession(id=sid2, user_id=uid, workspace_id=wid))
        await db.commit()
        response = await ask_literature_session_stream(
            sid2, LiteratureSessionAskRequest(question=question), user, db
        )
        frames = [frame async for frame in response.body_iterator]
        final = json.loads(frames[-1].split("data: ", 1)[1])
        assert final["citation_issues"] and final["answer_status"] == "partial"
        saved_answer = next(m for m in (await get_literature_session(sid2, user, db)).messages
                            if m.role == "assistant")
        assert saved_answer.citation_issues == final["citation_issues"]
        assert saved_answer.evidence == final["evidence"]

        async def refresh_graph():
            async with SessionLocal() as other:
                member = await other.get(User, uid)
                return await get_knowledge_graph(wid, user=member, db=other, refresh=True)

        await asyncio.gather(refresh_graph(), refresh_graph())
        for fetch in (
            get_knowledge_graph,
            get_literature_cooccurrence_network,
            get_literature_topic_chord_diagram,
        ):
            result = await fetch(wid, user=user, db=db, use_saved=True)
            saved = await fetch(wid, user=user, db=db, use_saved=True)
            assert result.snapshot.current_doc_count == 1
            assert saved.snapshot.from_snapshot
        doc = await db.get(Document, did)
        doc.review_status = "pending_review"
        await db.commit()
    async with SessionLocal() as db:
        user = await db.get(User, uid)
        history = await get_literature_session(sid, user, db)
        answer = next(m for m in history.messages if m.role == "assistant")
        assert not answer.citations and not answer.evidence and "500" not in answer.content
        with pytest.raises(HTTPException) as error:
            await stream_literature_active_run(sid, 0, user, db)
        assert error.value.status_code == 409
        cits, _, _ = await _search_literature_chunks_internal(db, wid, question, viewer_user_id=uid)
        assert not cits
        for fetch in (
            get_knowledge_graph,
            get_literature_cooccurrence_network,
            get_literature_topic_chord_diagram,
        ):
            result = await fetch(wid, user=user, db=db, use_saved=True)
            assert result.snapshot.current_doc_count == 0 and not result.snapshot.from_snapshot
    # Persistent errors are capped, and the failed job is never taken again.
    async with SessionLocal() as db:
        doc = await db.get(Document, did)
        doc.source_key = "no-file"
        enqueue_document(doc, doc_type="general")
        await db.commit()
    for attempt in (1, 2, 3):
        async with SessionLocal() as db:
            assert await process_next(db, storage)
            doc = await db.get(Document, did)
            assert doc.ingest_job["failures"] == attempt
            doc.retry_at = None
            await db.commit()
    async with SessionLocal() as db:
        assert not await process_next(db, storage)
        assert (await db.get(Document, did)).status == "failed"
    await engine.dispose()

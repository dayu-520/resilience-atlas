from __future__ import annotations

import asyncio
import json
import uuid
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.models import Document, DocumentChunk, KGEntity, KGRelation, ResearchProject, WorkspaceRole
from app.routers import literature
from app.schemas import CooccurrenceMetaOut, CooccurrenceNetworkOut
from app.services import knowledge_graph
from app.services.analysis_snapshots import (
    document_analysis_signature,
    load_analysis_documents,
    make_scope_key,
)


class _LocalSession:
    def __init__(self, session: Session):
        self.session = session

    async def execute(self, statement):
        return self.session.execute(statement)

    async def scalars(self, statement):
        return self.session.scalars(statement)


@pytest.fixture
def corpus():
    engine = create_engine("sqlite://")
    with Session(engine) as session:
        connection = session.connection()
        # The authorization/provenance reads are portable. PostgreSQL-only storage and migrations
        # are deliberately outside this fixture, which has no access to the configured database.
        for model in (ResearchProject, Document, DocumentChunk, KGEntity, KGRelation):
            table = model.__table__
            cols = ", ".join(f'"{column.name}"' for column in table.columns)
            connection.exec_driver_sql(f"CREATE TABLE {table.name} ({cols})")

        def insert(model, **data):
            values = []
            for value in data.values():
                if isinstance(value, uuid.UUID):
                    value = value.hex
                elif isinstance(value, list):
                    value = json.dumps(value)
                values.append(value)
            names = ", ".join(data)
            binds = ", ".join("?" for _ in data)
            connection.exec_driver_sql(
                f"INSERT INTO {model.__table__.name} ({names}) VALUES ({binds})", tuple(values)
            )

        ids = SimpleNamespace(**{
            name: uuid.uuid4() for name in (
                "workspace", "other_workspace", "viewer", "other_user", "project", "other_project",
                "dataset_project", "approved", "own_unapproved", "hidden", "cross_workspace",
                "cross_project", "dataset_doc", "unready", "approved_chunk", "hidden_chunk", "cross_project_chunk",
            )
        })
        for project_id, workspace_id, scope in (
            (ids.project, ids.workspace, "literature"),
            (ids.other_project, ids.workspace, "literature"),
            (ids.dataset_project, ids.workspace, "dataset"),
        ):
            insert(ResearchProject, id=project_id, workspace_id=workspace_id, scope=scope)
        for doc_id, workspace_id, owner_id, project_id, review_status, status in (
            (ids.approved, ids.workspace, ids.other_user, ids.project, "approved", "ready"),
            (ids.own_unapproved, ids.workspace, ids.viewer, ids.project, "pending", "ready"),
            (ids.hidden, ids.workspace, ids.other_user, ids.project, "pending", "ready"),
            (ids.cross_workspace, ids.other_workspace, ids.other_user, None, "approved", "ready"),
            (ids.cross_project, ids.workspace, ids.other_user, ids.other_project, "approved", "ready"),
            (ids.dataset_doc, ids.workspace, ids.other_user, ids.dataset_project, "approved", "ready"),
            (ids.unready, ids.workspace, ids.viewer, ids.project, "approved", "processing"),
        ):
            insert(
                Document, id=doc_id, workspace_id=workspace_id, owner_id=owner_id, project_id=project_id,
                review_status=review_status, status=status, index_revision=1, chunk_count=1,
            )
        for doc_id, chunk_id in (
            (ids.approved, ids.approved_chunk),
            (ids.hidden, ids.hidden_chunk),
            (ids.cross_project, ids.cross_project_chunk),
        ):
            insert(DocumentChunk, id=chunk_id, document_id=doc_id)
        yield _LocalSession(session), connection, ids, insert
    engine.dispose()


def test_analysis_document_query_respects_membership_role_and_project(corpus):
    db, _, ids, _ = corpus

    async def visible(**filters):
        docs = await load_analysis_documents(db, ids.workspace, viewer_user_id=ids.viewer, **filters)
        return {doc.id for doc in docs}

    assert asyncio.run(visible()) == {ids.approved, ids.own_unapproved, ids.cross_project}
    assert asyncio.run(visible(project_id=ids.project)) == {ids.approved, ids.own_unapproved}
    assert asyncio.run(visible(project_id=ids.project, include_unapproved=True)) == {
        ids.approved, ids.own_unapproved, ids.hidden,
    }
    assert asyncio.run(visible(project_id=ids.project, exclude_doc_ids={str(ids.approved)})) == {
        ids.own_unapproved
    }
    assert asyncio.run(visible(scope_doc_ids=[])) == set()


def test_graph_and_qa_omit_mixed_and_obsolete_provenance(corpus):
    db, connection, ids, insert = corpus
    ent_ids = {name: uuid.uuid4() for name in ("alpha common", "beta common", "mixed secret", "legacy secret")}
    for name, docs, chunks in (
        ("alpha common", [ids.approved], [ids.approved_chunk]),
        ("beta common", [ids.approved], [ids.approved_chunk]),
        ("mixed secret", [ids.approved, ids.hidden], [ids.approved_chunk, ids.hidden_chunk]),
        ("legacy secret", [ids.approved, ids.cross_project], [ids.approved_chunk]),
    ):
        insert(
            KGEntity, id=ent_ids[name], workspace_id=ids.workspace, name=name, mention_count=1,
            entity_type="research", description=name, source_doc_ids=list(map(str, docs)),
            source_chunk_ids=list(map(str, chunks)),
        )
    insert(
        KGRelation, id=uuid.uuid4(), workspace_id=ids.workspace, source_entity_id=ent_ids["alpha common"],
        target_entity_id=ent_ids["beta common"], relation_type="hidden relation", weight=100.0,
        description="hidden relation secret", source_doc_ids=[str(ids.hidden)],
        source_chunk_ids=[str(ids.hidden_chunk)],
    )

    async def graph(**options):
        return await knowledge_graph.get_workspace_knowledge_graph(
            db, ids.workspace, viewer_user_id=ids.viewer, include_noise=True, **options,
        )

    visible = asyncio.run(graph())
    assert {node.name for node in visible.nodes} == {"alpha common", "beta common"}
    assert "hidden relation" not in visible.model_dump_json()
    assert "mixed secret" in asyncio.run(graph(include_unapproved=True)).model_dump_json()
    assert "mixed secret" not in asyncio.run(graph(include_unapproved=True, project_id=ids.other_project)).model_dump_json()
    assert "legacy secret" not in asyncio.run(graph(include_unapproved=True)).model_dump_json()

    async def qa(scope_ids):
        return await knowledge_graph.query_knowledge_graph_context(
            db, ids.workspace, "common secret", top_k=8, viewer_user_id=ids.viewer, scope_doc_ids=scope_ids,
            embedding_client=SimpleNamespace(is_configured=False),
        )

    assert "alpha common" in asyncio.run(qa([ids.approved]))["summary_text"]
    assert "secret" not in asyncio.run(qa([ids.approved]))["summary_text"]
    assert not asyncio.run(qa([]))["summary_text"]
    connection.exec_driver_sql("DELETE FROM document_chunks WHERE id = ?", (ids.approved_chunk.hex,))
    assert not asyncio.run(graph()).nodes
    assert not asyncio.run(qa([ids.approved]))["summary_text"]


def test_kg_seed_loading_enforces_viewer_authorization_and_provenance(corpus):
    from app.services.bibliometrics import load_authorized_kg_seeds

    db, connection, ids, insert = corpus
    for name, docs, chunks in (
        ("alpha common", [ids.approved], [ids.approved_chunk]),
        ("shared visible", [ids.approved, ids.cross_project], [ids.approved_chunk, ids.cross_project_chunk]),
        ("mixed secret", [ids.approved, ids.hidden], [ids.approved_chunk, ids.hidden_chunk]),
        ("legacy secret", [ids.approved, ids.cross_project], [ids.approved_chunk]),
    ):
        insert(
            KGEntity, id=uuid.uuid4(), workspace_id=ids.workspace, name=name, mention_count=5,
            entity_type="research", description=name, source_doc_ids=list(map(str, docs)),
            source_chunk_ids=list(map(str, chunks)),
        )

    # Scoped to ids.approved for non-owner viewer:
    # - "alpha common" and "shared visible" (viewer can see both approved & cross_project, live provenance) are allowed
    # - "mixed secret" (touches hidden unapproved doc) and "legacy secret" (missing chunk provenance) are strictly blocked!
    seeds, _, _ = asyncio.run(
        load_authorized_kg_seeds(
            db,
            ids.workspace,
            scoped_doc_ids={str(ids.approved)},
            viewer_user_id=ids.viewer,
            include_unapproved=False,
            include_embeddings=False,
        )
    )
    assert set(seeds) == {"alpha common", "shared visible"}
    assert "mixed secret" not in seeds
    assert "legacy secret" not in seeds

    # Deleting approved_chunk immediately invalidates provenance for both remaining seeds
    connection.exec_driver_sql("DELETE FROM document_chunks WHERE id = ?", (ids.approved_chunk.hex,))
    after_delete, _, _ = asyncio.run(
        load_authorized_kg_seeds(
            db,
            ids.workspace,
            scoped_doc_ids={str(ids.approved)},
            viewer_user_id=ids.viewer,
            include_unapproved=False,
            include_embeddings=False,
        )
    )
    assert after_delete == []


def test_snapshot_key_partitions_viewers_projects_and_exact_document_sets(corpus):
    _, _, ids, _ = corpus
    base = dict(viewer_user_id=ids.viewer, visible_doc_ids=[ids.approved])
    key = make_scope_key(ids.project, None, **base)
    assert key != make_scope_key(ids.other_project, None, **base)
    assert key != make_scope_key(ids.project, None, viewer_user_id=ids.other_user, visible_doc_ids=[ids.approved])
    assert key != make_scope_key(ids.project, None, **(base | {"visible_doc_ids": []}))
    assert key != make_scope_key(ids.project, [str(ids.hidden)], **base)
    assert key != make_scope_key(ids.project, None)


@pytest.mark.parametrize("change", ["review", "revision", "delete"])
def test_snapshot_never_restores_stale_payload(corpus, monkeypatch, change):
    db, connection, ids, _ = corpus
    membership = SimpleNamespace(role=WorkspaceRole.editor)
    monkeypatch.setattr(literature, "require_membership", AsyncMock(return_value=membership))
    monkeypatch.setattr(literature, "validate_project_in_workspace", AsyncMock())
    saved = {}

    async def load(_db, _workspace_id, view_type, scope_key, **kwargs):
        return saved.get((view_type, scope_key))

    async def save(_db, _workspace_id, view_type, scope_key, *, params, corpus_fingerprint, doc_count, payload):
        saved[(view_type, scope_key)] = snapshot = SimpleNamespace(
            params_json=params, corpus_fingerprint=corpus_fingerprint, doc_count=doc_count,
            payload_json=payload, updated_at=datetime.now(UTC),
        )
        return snapshot

    async def build(_db, workspace_id, **kwargs):
        docs = await load_analysis_documents(_db, workspace_id, **{
            key: value for key, value in kwargs.items() if key != "top_n"
        })
        summary = "current result " + str(document_analysis_signature(docs))
        return CooccurrenceNetworkOut(meta=CooccurrenceMetaOut(algorithm_summary=summary))

    monkeypatch.setattr(literature, "get_snapshot_by_scope", load)
    monkeypatch.setattr(literature, "save_snapshot", save)

    async def run():
        return await literature._run_scoped_analysis(
            db, ids.workspace, SimpleNamespace(id=ids.viewer), ids.project, None, "cooccurrence",
            {"top_n": 56}, build, CooccurrenceNetworkOut, use_saved=True, refresh=False,
        )

    original = asyncio.run(run())
    assert not original.snapshot.from_snapshot
    assert asyncio.run(run()).snapshot.from_snapshot
    if change == "review":
        connection.exec_driver_sql("UPDATE documents SET review_status = 'pending' WHERE id = ?", (ids.approved.hex,))
    elif change == "revision":
        connection.exec_driver_sql("UPDATE documents SET index_revision = 2 WHERE id = ?", (ids.approved.hex,))
    else:
        connection.exec_driver_sql("DELETE FROM documents WHERE id = ?", (ids.approved.hex,))
    after = asyncio.run(run())
    assert not after.snapshot.from_snapshot
    assert not after.snapshot.is_stale
    assert after.meta.algorithm_summary != original.meta.algorithm_summary

def test_topic_polish_requires_current_scoped_keywords(corpus, monkeypatch):
    db, connection, ids, _ = corpus
    user = SimpleNamespace(id=ids.viewer)
    monkeypatch.setattr(
        literature, "require_membership", AsyncMock(return_value=SimpleNamespace(role=WorkspaceRole.editor))
    )
    monkeypatch.setattr(literature, "validate_project_in_workspace", AsyncMock())
    _, key, fingerprint, _ = asyncio.run(literature._analysis_state(db, ids.workspace, user, ids.project, set()))
    snapshot = SimpleNamespace(
        corpus_fingerprint=fingerprint,
        payload_json={"topics": [{"topic_id": 1, "code": "(a)", "label": "public", "top_keywords": ["public"]}], "meta": {}},
        updated_at=datetime.now(UTC),
    )

    async def load(_db, _workspace, _view, candidate_key, **kwargs):
        return snapshot if candidate_key == key else None

    polish = AsyncMock(return_value={1: "polished"})
    monkeypatch.setattr(literature, "get_snapshot_by_scope", load)
    monkeypatch.setattr(literature, "refine_topic_titles_with_llm", polish)
    db.commit = AsyncMock()

    async def run(project_id, keyword):
        request = literature.TopicChordPolishRequest(
            project_id=project_id, topics=[{"topic_id": 1, "keywords": [keyword]}],
        )
        return await literature.polish_topic_chord_titles(ids.workspace, request, user, db)

    assert not asyncio.run(run(ids.other_project, "public")).titles
    assert not asyncio.run(run(ids.project, "made up keywords")).titles
    polish.assert_not_awaited()
    assert asyncio.run(run(ids.project, "public")).titles == {"1": "polished"}
    polish.assert_awaited_once_with([(1, ["public"])])
    connection.exec_driver_sql("UPDATE documents SET review_status = 'pending' WHERE id = ?", (ids.approved.hex,))
    assert not asyncio.run(run(ids.project, "public")).titles
    assert polish.await_count == 1

from __future__ import annotations

import uuid
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from sqlalchemy import create_engine, delete, insert, update
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session

from app.models import Document, DocumentChunk
from app.rag import fusion, retrieve_node
from app.rag.lexical import score_lexical_chunks
from app.rag.lexical_index import LexicalQuery, LexicalShard, ShardCache
from app.telemetry import measure


@pytest.mark.parametrize("query", ["距离 500米", "表2 指标", "North Rate", "GB/T 3100", "无关", ""])
def test_visible_scoring_matches_scan_in_reverse_cache_order(query):
    texts = [
        "距离 500米",
        "另一区域 50米",
        "表2 指标 300 m",
        "North Rate 62%",
        "GB/T 3100",
        "表2 指标达标率 15% 样本 30个",
        "距离 500米",
        "表2 指标" * 100,
        "",
        "混合 5.2%",
    ]
    request = LexicalQuery(query)
    for start in (5, 0):
        shard = LexicalShard()
        for idx in range(start, start + 5):
            shard.add(uuid.UUID(int=idx), texts[idx])
        request.consume(start, shard)
    expected = score_lexical_chunks(query, range(len(texts)), text_getter=texts.__getitem__)
    assert [(cid.int, score) for cid, score in request.rank(30)] == expected


def test_lru_budget_and_high_frequency():
    shard = LexicalShard()
    shard.add(uuid.uuid4(), "abc " * 65536)
    assert shard.postings["abc"][1] == 65536
    cache = ShardCache(shard.estimated_bytes())
    cache.put("a", shard)
    cache.put("b", shard)
    assert cache.get("a") is None and cache.get("b") is shard
    assert cache.size <= cache.max_bytes


class LocalSession:
    """Run actual SQLAlchemy visibility, hydration and fallback vector queries against SQLite."""

    def __init__(self, session):
        self.session = session

    def get_bind(self):
        return self.session.get_bind()

    async def execute(self, stmt):
        return self.session.execute(stmt)

    async def scalars(self, stmt):
        return self.session.scalars(stmt)

    async def stream(self, stmt):
        result = self.session.execute(stmt)

        async def partitions(size):
            for rows in result.partitions(min(size, 7)):
                yield rows

        return SimpleNamespace(partitions=partitions, close=AsyncMock(side_effect=result.close))


@pytest.fixture
def corpus(monkeypatch):
    monkeypatch.setattr(fusion, "_INDEX", ShardCache())
    monkeypatch.setattr(fusion, "settings", SimpleNamespace(rerank_configured=False))
    engine = create_engine("sqlite://")
    ws = uuid.uuid4()
    project = uuid.uuid4()
    with Session(engine) as session:
        for model in (Document, DocumentChunk):
            table = model.__table__
            names = ", ".join(f'"{col.name}"' for col in table.columns)
            session.connection().exec_driver_sql(f"CREATE TABLE {table.name} ({names})")

        def add(
            title,
            text,
            *,
            n=1,
            review="approved",
            workspace=ws,
            group=project,
            model=None,
            vec=None,
        ):
            doc_id = uuid.uuid4()
            session.execute(
                insert(Document).values(
                    id=doc_id,
                    workspace_id=workspace,
                    project_id=group,
                    owner_id=uuid.uuid4(),
                    title=title,
                    status="ready",
                    review_status=review,
                    embedding_model=model,
                    chunk_count=n,
                )
            )
            session.execute(
                insert(DocumentChunk),
                [
                    {
                        "workspace_id": workspace,
                        "document_id": doc_id,
                        "chunk_index": i,
                        "content": f"{text} {i}",
                        "embedding": vec,
                    }
                    for i in range(n)
                ],
            )
            return doc_id

        yield LocalSession(session), ws, project, add
    engine.dispose()


async def test_cold_hot_partial_rebuild_permissions_and_version(corpus):
    db, ws, project, add = corpus
    first = add("公开", "alpha", n=50)
    second = add("另一个", "alpha")
    hidden = add("审核中", "alpha", review="pending")
    add("其他工作室", "alpha", workspace=uuid.uuid4())
    add("其他项目", "alpha", group=uuid.uuid4())

    async def search(query, **kwargs):
        with measure("indexed_test") as trace:
            rows, _ = await fusion.search_literature_chunks(
                db,
                ws,
                query,
                project_id=project,
                embedding_client=SimpleNamespace(is_configured=False),
                **kwargs,
            )
        return rows, trace.counts

    _, counts = await search("alpha", include_unapproved=True)
    assert counts["lexical_index_rows"] == 52 and counts["retrieval_candidate_rows"] == 30
    rows, counts = await search("alpha")
    assert counts["lexical_index_hits"] == 2 and counts["lexical_index_rows"] == 0
    assert counts["retrieval_candidate_rows"] == 30
    assert {r.document_id for r in rows} <= {first, second}
    version = next(r.document_version for r in rows if r.document_id == first)
    assert version
    assert (await search("alpha", scope_doc_ids=[hidden]))[0] == []
    assert (await search("alpha", scope_doc_ids=[]))[0] == []

    db.session.execute(update(Document).where(Document.id == first).values(index_revision=2))
    db.session.execute(
        update(DocumentChunk).where(DocumentChunk.document_id == first).values(content="beta")
    )
    rows, counts = await search("beta")
    assert counts["lexical_index_hits"] == 1 and counts["lexical_index_rows"] == 50
    assert rows and all(r.document_version != version for r in rows)
    assert not (await search("alpha", scope_doc_ids=[first]))[0]
    db.session.execute(update(Document).where(Document.id == first).values(review_status="pending"))
    assert not (await search("beta"))[0]
    db.session.execute(delete(Document).where(Document.id == second))
    assert not (await search("alpha"))[0]


@pytest.mark.parametrize("fail", [False, True])
async def test_model_isolation_batch_and_rerank_failure(corpus, monkeypatch, fail):
    db, ws, _, add = corpus
    good = add("可用", "alpha beta", model="current", vec=[0.8, 0.2])
    old = add("旧模型", "gamma", model="old", vec=[1.0, 0.0])
    add("异维度", "delta", model="current", vec=[1.0])
    embed = AsyncMock(
        return_value=[[1.0, 0.0], [1.0, 0.0]], side_effect=TimeoutError if fail else None
    )
    client = SimpleNamespace(is_configured=True, model="current", embed_texts=embed)
    monkeypatch.setattr(
        fusion,
        "settings",
        SimpleNamespace(
            rerank_configured=True,
            rerank_api_key="test",
            rerank_model="test",
            rerank_timeout_seconds=5,
            rerank_base_url="https://invalid.test",
        ),
    )
    post = AsyncMock(side_effect=httpx.ReadTimeout("simulated"))
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    with measure("indexed_test") as trace:
        result = await retrieve_node(
            {"question": "alpha beta", "queries": ["alpha", " ALPHA ", "beta"]},
            {"configurable": {"db": db, "workspace_id": ws, "embedding_client": client}},
        )
    assert [c.document_id for c in result["citations"]] == [good]
    assert result["retrieval_mode"] == ("lexical" if fail else "hybrid")
    embed.assert_awaited_once_with(["alpha", "beta"])
    assert trace.counts["calls_rerank"] == 1
    assert post.await_count == 1 and len(post.await_args.kwargs["json"]["documents"]) == 1
    rows, mode = await fusion.search_literature_chunks(
        db,
        ws,
        "gamma",
        scope_doc_ids=[old],
        embedding_client=client,
    )
    assert rows and mode == "lexical"
    assert embed.await_count == 1


async def test_pgvector_query_constrains_scope_model_and_dimensions():
    ws = uuid.uuid4()
    execute = AsyncMock(return_value=SimpleNamespace(all=list))
    db = SimpleNamespace(
        get_bind=lambda: SimpleNamespace(dialect=postgresql.dialect()),
        execute=execute,
        begin_nested=nullcontext,
    )
    await fusion._vector_rankings(
        db,
        [Document.workspace_id == ws],
        "current",
        [[0.1] * 1024, [0.5] * 12],
        30,
    )
    for call, dim in zip(execute.await_args_list, (1024, 12), strict=True):
        compiled = call.args[0].compile(dialect=postgresql.dialect())
        sql = str(compiled)
        assert "documents.embedding_model =" in sql and "current" in compiled.params.values()
        assert "vector_dims(document_chunks.embedding) =" in sql and dim in compiled.params.values()
        assert ws in compiled.params.values() and "document_chunks.content" not in sql
        assert "LIMIT" in sql and ("VECTOR(1024)" in sql) == (dim == 1024)

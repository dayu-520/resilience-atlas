"""Production lexical retrieval benchmark. Only for a disposable local test database."""

import asyncio
import json
import math
import statistics
import uuid
from time import perf_counter

from sqlalchemy import text

from app.config import settings
from app.database import SessionLocal, engine
from app.main import _ensure_extensions_and_columns
from app.models import Document, User, Workspace
from app.rag.fusion import _search_literature_chunks_internal
from app.telemetry import measure


async def main() -> None:
    if (
        engine.url.host != "127.0.0.1"
        or engine.url.database != "atlas_rag_test"
        or settings.llm_configured
        or settings.embedding_configured
        or settings.rerank_configured
    ):
        raise RuntimeError(
            "Only local atlas_rag_test with all model endpoints disabled is permitted"
        )
    await _ensure_extensions_and_columns()
    uid, wid, did = (uuid.uuid4() for _ in range(3))
    async with SessionLocal() as db:
        db.add(User(id=uid, username=str(uid), display_name="合成压测", password_hash="disabled"))
        await db.flush()
        db.add(Workspace(id=wid, name="合成语料", name_key=str(wid), slug=str(wid), created_by=uid))
        await db.flush()
        doc = Document(
            id=did,
            workspace_id=wid,
            owner_id=uid,
            title="设施清单",
            status="ready",
            chunk_count=10000,
            source_filename="qa.txt",
            media_type="text/plain",
            size_bytes=0,
        )
        db.add(doc)
        await db.flush()
        await db.execute(
            text("""
            INSERT INTO document_chunks
              (id, document_id, workspace_id, chunk_index, content, token_count, chunk_level, chunk_kind)
            SELECT gen_random_uuid(), :did, :wid, i,
              left('设施编号 AT' || (100000 + i) || ' 巡检周期 ' || (i % 30 + 1) ||
                   ' 天。' || repeat('云湾设施定期巡检，运行状态正常。', 25), 350), 350, 'child', 'section'
            FROM generate_series(1, 10000) AS i
        """),
            {"wid": wid, "did": did},
        )
        await db.commit()

    async def request(i):
        code = "AT" + str(100001 + (i * 317) % 10000)
        start = perf_counter()
        with measure("pg_benchmark") as trace:
            async with SessionLocal() as db:
                hits, _, _ = await _search_literature_chunks_internal(
                    db,
                    wid,
                    f"设施编号 {code} 的巡检周期是多少天？",
                    viewer_user_id=uid,
                )
            trace.status = "complete"
            return (
                (perf_counter() - start) * 1000,
                any(code in c.snippet for c in hits),
                trace.counts,
            )

    cold, found, counts = await request(0)
    print(json.dumps({"cold_ms": round(cold, 2), "hit": found, "counts": counts}), flush=True)
    for n in (1, 4):
        results = []
        for offset in range(0, 20, n):
            results.extend(await asyncio.gather(*(request(i) for i in range(offset, offset + n))))
        elapsed = sorted(r[0] for r in results)
        print(
            json.dumps(
                {
                    "parallel": n,
                    "n": len(results),
                    "hit10": sum(r[1] for r in results),
                    "median_ms": round(statistics.median(elapsed), 2),
                    "p95_ms": round(elapsed[math.ceil(0.95 * len(elapsed)) - 1], 2),
                    "rebuilt_chunks": sum(r[2]["lexical_index_rows"] for r in results),
                    "max_candidate_rows": max(r[2]["retrieval_candidate_rows"] for r in results),
                }
            ),
            flush=True,
        )
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())

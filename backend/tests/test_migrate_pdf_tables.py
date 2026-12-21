"""Isolated DB + isolated object-storage prefix tests for safe batch PDF table migration."""

from __future__ import annotations

import hashlib
import json
import uuid
from types import SimpleNamespace

import pymupdf
import pytest
from sqlalchemy import select

from app.models import Document, DocumentChunk, KGEntity, KGRelation, Workspace, WorkspaceRole
from app.rag.fusion import search_literature_chunks
from app.services.markdown_converter import chunk_standard_markdown
from app.services.pdf_tables import _GE_TEMPLATE
from scripts.migrate_pdf_tables import migrate_workspace_tables, rollback_from_manifest

pytest_plugins = ["tests.test_indexed_retrieval"]


class _MemoryStorage:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def put_bytes(self, key: str, data: bytes, _content_type: str = "") -> None:
        self.objects[key] = bytes(data)

    def get_bytes(self, key: str) -> bytes:
        return self.objects[key]


class _WritableSession:
    """Thin async adapter over test_indexed_retrieval's LocalSession supporting add() and flush()."""

    def __init__(self, base) -> None:
        self._base = base
        self.session = base.session

    def __getattr__(self, name: str):
        return getattr(self._base, name)

    def add(self, obj) -> None:
        self._base.session.add(obj)

    async def flush(self) -> None:
        self._base.session.flush()


class _CountingEmbedder:
    is_configured = True

    def __init__(self, model: str = "test-emb-v1", dim: int = 4) -> None:
        self.model = model
        self.dim = dim
        self.calls: list[list[str]] = []

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[0.25] * self.dim for _ in texts]


def _bitmap_ge() -> bytes:
    samples = bytes(v for row in _GE_TEMPLATE for ch in row for v in (0, 0, 0, 255 if ch == "#" else 0))
    return pymupdf.Pixmap(pymupdf.csRGB, 8, 9, samples, True).tobytes("png")


def _multi_page_pdf() -> bytes:
    """3-page PDF:
    - Page 1: 2 tables (Table 1.1 with bitmap ≥4, Table 1.2 plain ruled)
    - Page 2: 1 table (Table 2.1 with multi-level header)
    - Page 3: 1 table with unknown small raster (must be queued for manual review, never overwritten)
    """
    unknown = ("####....", "....####", "####....", "....####", "########")
    unknown_png = pymupdf.Pixmap(
        pymupdf.csRGB, 8, 5, bytes(v for r in unknown for c in r for v in (0, 0, 0, 255 if c == "#" else 0)), True
    ).tobytes("png")
    with pymupdf.open() as doc:
        # Page 1: two tables on the same page
        p1 = doc.new_page()
        p1.insert_text((180, 75), "表1.1 起降配置", fontsize=9, fontname="china-s")
        p1.draw_rect(pymupdf.Rect(60, 85, 360, 145))
        p1.draw_line((60, 115), (360, 115))
        p1.draw_line((210, 85), (210, 145))
        for x, y, txt in ((80, 105, "Item"), (240, 105, "Base"), (80, 135, "Pads"), (254, 135, "4")):
            p1.insert_text((x, y), txt, fontsize=8)
        p1.insert_image(pymupdf.Rect(244, 125, 254, 135), stream=_bitmap_ge(), keep_proportion=False)

        p1.insert_text((180, 215), "表1.2 辅助参数", fontsize=9, fontname="china-s")
        p1.draw_rect(pymupdf.Rect(60, 225, 360, 285))
        p1.draw_line((60, 255), (360, 255))
        p1.draw_line((210, 225), (210, 285))
        for x, y, txt in ((80, 245, "Metric"), (240, 245, "Value"), (80, 275, "Width"), (240, 275, "25m")):
            p1.insert_text((x, y), txt, fontsize=8)

        # Page 2: multi-level header table
        p2 = doc.new_page()
        p2.insert_text((180, 75), "表2.1 分级尺寸", fontsize=9, fontname="china-s")
        p2.draw_rect(pymupdf.Rect(60, 85, 420, 175))
        for x0, y0, x1, y1 in (
            (180, 115, 420, 115),
            (60, 145, 420, 145),
            (180, 85, 180, 175),
            (300, 115, 300, 175),
        ):
            p2.draw_line((x0, y0), (x1, y1))
        for x, y, txt in (
            (90, 115, "Type"), (260, 105, "Span"), (210, 135, "Min"), (330, 135, "Max"),
            (90, 165, "Alpha"), (210, 165, "10"), (330, 165, "30"),
        ):
            p2.insert_text((x, y), txt, fontsize=8)

        # Page 3: table with unknown raster symbol -> must go to review_queue
        p3 = doc.new_page()
        p3.insert_text((180, 75), "表3.1 待核表", fontsize=9, fontname="china-s")
        p3.draw_rect(pymupdf.Rect(60, 85, 360, 145))
        p3.draw_line((60, 115), (360, 115))
        p3.draw_line((210, 85), (210, 145))
        for x, y, txt in ((80, 105, "Noise"), (240, 105, "Limit"), (80, 135, "Night"), (254, 135, "55")):
            p3.insert_text((x, y), txt, fontsize=8)
        p3.insert_image(pymupdf.Rect(244, 125, 254, 135), stream=unknown_png, keep_proportion=False)

        return doc.tobytes()


@pytest.mark.asyncio
async def test_batch_migration_dry_run_apply_idempotent_cache_invalidation_and_rollback(corpus):
    raw_db, ws_id, user_id, _add = corpus
    db = _WritableSession(raw_db)
    KGEntity.__table__.create(db.session.bind, checkfirst=True)
    KGRelation.__table__.create(db.session.bind, checkfirst=True)
    storage = _MemoryStorage()
    pdf_bytes = _multi_page_pdf()
    sha = hashlib.sha256(pdf_bytes).hexdigest()

    # Legacy Markdown: page 1 missing ≥ (reads '4'), page 2 flattened poorly (second header row as data), page 3 raw '55'
    old_md = (
        "<!-- page: 1 -->\n\n## 1 基本规定\n\n正文保持不变。\n\n"
        "表1.1 起降配置\n| Item | Base |\n| --- | --- |\n| Pads | 4 |\n\n"
        "表1.2 辅助参数\n| Metric | Value |\n| --- | --- |\n| Width | 25m |\n\n"
        "<!-- page: 2 -->\n\n## 2 分级尺寸\n\n"
        "表2.1 分级尺寸\n| Type | Span | Span |\n| --- | --- | --- |\n|  | Min | Max |\n| Alpha | 10 | 30 |\n\n"
        "<!-- page: 3 -->\n\n## 3 噪声\n\n"
        "表3.1 待核表\n| Noise | Limit |\n| --- | --- |\n| Night | 55 |\n"
    )
    doc_id = uuid.uuid4()
    src_key = f"{ws_id}/documents/{doc_id}/source.pdf"
    old_md_key = f"{ws_id}/documents/{doc_id}/normalized.md"
    storage.put_bytes(src_key, pdf_bytes)
    storage.put_bytes(old_md_key, old_md.encode("utf-8"))

    doc = Document(
        id=doc_id, workspace_id=ws_id, owner_id=user_id, title="综合低空测试标准",
        doc_type="standard", source_filename="sample.pdf", content_sha256=sha,
        source_key=src_key, markdown_key=old_md_key, page_count=3,
        embedding_model="test-emb-v1", status="ready", review_status="approved", index_revision=1,
    )
    db.session.add(doc)
    old_chunks = chunk_standard_markdown(old_md, doc_type="standard", doc_title=doc.title)
    old_table_p1_id = None
    old_parent_p1_id = None
    for ch in old_chunks:
        cid = uuid.uuid4()
        if ch.chunk_level == "child" and ch.chunk_kind == "table" and ch.page_number == 1 and "Pads" in ch.content:
            old_table_p1_id = cid
        if ch.chunk_level == "parent" and old_parent_p1_id is None:
            old_parent_p1_id = cid
        db.session.add(
            DocumentChunk(
                id=cid, document_id=doc_id, workspace_id=ws_id,
                chunk_index=ch.chunk_index, page_number=ch.page_number, page_end=ch.page_end,
                section_title=ch.section_title, content=ch.content, token_count=ch.token_count,
                chunk_level=ch.chunk_level, parent_chunk_index=ch.parent_chunk_index,
                chunk_kind=ch.chunk_kind, heading_path=list(ch.heading_path or []),
                figure_label=ch.figure_label,
                embedding=[0.1, 0.2, 0.3, 0.4] if ch.chunk_level == "child" else None,
            )
        )
    assert old_table_p1_id is not None and old_parent_p1_id is not None
    # Add KG entity pointing to BOTH a changed page-1 table child chunk AND a parent chunk
    kg = KGEntity(
        workspace_id=ws_id, name="起降基地", entity_type="concept",
        source_doc_ids=[str(doc_id)], source_chunk_ids=[str(old_table_p1_id), str(old_parent_p1_id)],
    )
    db.session.add(kg)
    db.session.flush()

    # Warm lexical cache BEFORE migration (verify old value '4' without '≥')
    before_cits, _ = await search_literature_chunks(db, ws_id, "表1.1 Pads Base", embedding_client=SimpleNamespace(is_configured=False))
    assert any("| Pads | 4 |" in c.snippet for c in before_cits)

    # 1. Dry run: zero writes, zero embedding calls, page 1 & 2 planned, page 3 queued for review!
    embedder = _CountingEmbedder(model="test-emb-v1", dim=4)
    dry = await migrate_workspace_tables(
        db, storage, workspace_id=ws_id, apply=False, storage_prefix="isolated-test", embedder=embedder,
    )
    assert dry["applied_documents"] == 0 and dry["reembedded_chunks"] == 0 and len(embedder.calls) == 0
    plan_summary = dry["plans"][0]
    assert plan_summary["changed_pages"] == [1, 2]
    assert len(plan_summary["review_queue"]) == 1 and plan_summary["review_queue"][0]["page"] == 3
    assert "uncertain_cells" in plan_summary["review_queue"][0]["issues"]

    # 2. Apply under isolated storage prefix: updates pages 1 & 2, keeps page 3 untouched, selectively re-embeds!
    applied = await migrate_workspace_tables(
        db, storage, workspace_id=ws_id, apply=True, storage_prefix="isolated-test", embedder=embedder,
    )
    assert applied["applied_documents"] == 1
    # Only the changed child chunks (table 1.1 and table 2.1) were re-embedded; unchanged prose & table 1.2 & table 3.1 reused!
    assert 1 <= applied["reembedded_chunks"] <= 2
    assert len(embedder.calls) == 1
    assert doc.index_revision == 2
    assert doc.markdown_key.startswith("isolated-test/")
    # Original PDF and old Markdown still intact in storage for rollback
    assert storage.get_bytes(src_key) == pdf_bytes
    assert storage.get_bytes(old_md_key).decode("utf-8") == old_md
    # StructuredTable JSON persisted under isolated prefix
    rec = applied["rollback_records"][0]
    tables_json = json.loads(storage.get_bytes(rec["new_tables_key"]).decode("utf-8"))
    assert tables_json["schema_version"] == 1 and len(tables_json["tables"]) == 4

    # Verify lexical cache invalidated automatically (new revision serves '≥4' and 'Span / Min')!
    after_cits, _ = await search_literature_chunks(db, ws_id, "表1.1 Pads Base", embedding_client=SimpleNamespace(is_configured=False))
    assert any("| Pads | ≥4 |" in c.snippet for c in after_cits)
    after_p2, _ = await search_literature_chunks(db, ws_id, "表2.1 Alpha Span Min", embedding_client=SimpleNamespace(is_configured=False))
    assert any("Span / Min" in c.snippet for c in after_p2)

    # Verify KG entity chunk references (both remapped changed parent and table chunks) are live
    live_ids = {
        str(cid)
        for cid in (await db.scalars(select(DocumentChunk.id).where(DocumentChunk.document_id == doc_id))).all()
    }
    assert kg.source_chunk_ids and all(cid in live_ids for cid in kg.source_chunk_ids)

    # 3. Idempotency: second run writes NOTHING, calls embedder 0 times, revision stays 2!
    embedder.calls.clear()
    second = await migrate_workspace_tables(
        db, storage, workspace_id=ws_id, apply=True, storage_prefix="isolated-test", embedder=embedder,
    )
    assert second["applied_documents"] == 0 and second["reembedded_chunks"] == 0 and len(embedder.calls) == 0
    assert doc.index_revision == 2

    # 4. Rollback verification in isolated DB
    reverted = await rollback_from_manifest(db, manifest=applied)
    assert reverted == 1
    assert doc.markdown_key == old_md_key
    assert doc.index_revision == 3
    rolled_cits, _ = await search_literature_chunks(db, ws_id, "表1.1 Pads Base", embedding_client=SimpleNamespace(is_configured=False))
    assert any("| Pads | 4 |" in c.snippet for c in rolled_cits)

    # 5. Embedding dimension mismatch must fail closed without changing revision or chunks
    bad_dim_emb = _CountingEmbedder(model="test-emb-v1", dim=8)
    bad_dim = await migrate_workspace_tables(
        db, storage, workspace_id=ws_id, apply=True, storage_prefix="isolated-test", embedder=bad_dim_emb,
    )
    assert bad_dim["applied_documents"] == 0
    assert any((p.get("error") or "").startswith("embedding_dim_mismatch") for p in bad_dim["plans"])
    assert doc.index_revision == 3

    # 6. Model mismatch must fail closed
    bad_model_emb = _CountingEmbedder(model="different-model", dim=4)
    bad_model = await migrate_workspace_tables(
        db, storage, workspace_id=ws_id, apply=True, storage_prefix="isolated-test", embedder=bad_model_emb,
    )
    assert bad_model["applied_documents"] == 0
    assert any((p.get("error") or "").startswith("embedding_model_mismatch") for p in bad_model["plans"])
    assert doc.index_revision == 3

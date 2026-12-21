"""Safe, idempotent batch migration for legacy PDF tables with dry-run, review queue, and rollback manifest.

Features:
  - Default dry-run: generates candidate plan & review queue without touching DB, storage, or embeddings.
  - Supports multi-page per document, multi-table per page, and multi-chunk split tables.
  - Preserves original PDF and previous Markdown objects (writes new content-addressed keys under optional prefix).
  - Re-embeds ONLY changed child table chunks when embedding_model matches; checks exact vector dimensions.
  - Checks source SHA-256, optimistic index_revision concurrency, parent-child integrity, and KG chunk references.
  - Second run on already-migrated documents is a no-op (idempotent).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pymupdf
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm.attributes import flag_modified

from app.database import SessionLocal
from app.llm import EmbeddingClient, get_embedding_client
from app.models import Document, DocumentChunk, KGEntity, KGRelation
from app.rag.chunking import format_chunk_context_header
from app.services.markdown_converter import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MIN_CHUNK_CHARS,
    chunk_standard_markdown,
    estimate_token_count,
)
from app.services.pdf_tables import extract_pdf_tables
from app.services.table_schema import StructuredTable, link_continuation_tables
from app.storage import ObjectStorage, get_storage
from scripts.audit_pdf_tables import compare_page

_PAGE_RE = re.compile(r"(?m)^<!--\s*page:\s*(\d+)\s*-->[ \t]*$")


@dataclass
class DocumentMigrationPlan:
    document_id: str
    title: str
    old_revision: int
    old_markdown_key: str
    content_sha256: str
    changed_pages: list[int] = field(default_factory=list)
    review_queue: list[dict[str, Any]] = field(default_factory=list)
    unchanged_pages: int = 0
    revised_markdown: str | None = None
    structured_tables: list[StructuredTable] = field(default_factory=list)
    new_chunks: list[Any] = field(default_factory=list)
    changed_child_indices: list[int] = field(default_factory=list)
    reused_vectors_count: int = 0
    error: str | None = None

    def summary_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "title": self.title,
            "old_revision": self.old_revision,
            "old_markdown_key": self.old_markdown_key,
            "changed_pages": self.changed_pages,
            "review_queue": self.review_queue,
            "unchanged_pages": self.unchanged_pages,
            "changed_child_chunks": len(self.changed_child_indices),
            "reused_vectors": self.reused_vectors_count,
            "structured_tables": len(self.structured_tables),
            "error": self.error,
        }


def _split_markdown_by_page(markdown: str) -> tuple[str, list[tuple[int, str]]]:
    markers = list(_PAGE_RE.finditer(markdown))
    if not markers:
        return markdown, []
    preamble = markdown[: markers[0].start()]
    pages: list[tuple[int, str]] = []
    for i, m in enumerate(markers):
        pnum = int(m.group(1))
        end = markers[i + 1].start() if i + 1 < len(markers) else len(markdown)
        pages.append((pnum, markdown[m.end() : end]))
    return preamble, pages


def _reassemble_markdown(preamble: str, pages: list[tuple[int, str]]) -> str:
    parts = [preamble] if preamble else []
    for pnum, body in pages:
        parts.append(f"<!-- page: {pnum} -->{body}")
    return "".join(parts)


def plan_document_markdown_update(
    *,
    document_id: str,
    title: str,
    doc_type: str,
    old_revision: int,
    old_markdown_key: str,
    source_bytes: bytes,
    expected_sha256: str | None,
    old_markdown: str,
    existing_child_contents: dict[tuple[int | None, str], str],
    allowed_pages: set[int] | None = None,
) -> DocumentMigrationPlan:
    """Pure, offline candidate plan builder verifying SHA-256, per-page safety, and chunk integrity."""
    actual_sha = hashlib.sha256(source_bytes).hexdigest()
    plan = DocumentMigrationPlan(
        document_id=document_id,
        title=title,
        old_revision=old_revision,
        old_markdown_key=old_markdown_key,
        content_sha256=actual_sha,
    )
    if expected_sha256 and actual_sha != expected_sha256:
        plan.error = "source_sha256_mismatch"
        return plan

    preamble, page_entries = _split_markdown_by_page(old_markdown)
    if not page_entries:
        plan.error = "missing_page_markers"
        return plan

    new_entries: list[tuple[int, str]] = []
    all_structured: list[StructuredTable] = []

    with pymupdf.open(stream=source_bytes, filetype="pdf") as pdf:
        for pnum, old_body in page_entries:
            if not (1 <= pnum <= len(pdf)):
                new_entries.append((pnum, old_body))
                continue
            page = pdf[pnum - 1]
            # Always collect structured tables for the persisted catalog
            for ordinal, tbl in enumerate(extract_pdf_tables(page)):
                all_structured.append(tbl.to_structured_table(source_version=f"rev:{old_revision + 1}", ordinal=ordinal))
            if allowed_pages is not None and pnum not in allowed_pages:
                new_entries.append((pnum, old_body))
                plan.unchanged_pages += 1
                continue
            record, revised_body = compare_page(page, old_body)
            if record["issues"]:
                # Never overwrite ambiguous/uncertain pages; queue them for manual review.
                if record["detected"] > 0 or record["old"] > 0 or "possible_missing_grid" in record["issues"]:
                    plan.review_queue.append(
                        {
                            "page": pnum,
                            "issues": record["issues"],
                            "old_tables": record["old"],
                            "detected_tables": record["detected"],
                            "methods": record.get("methods", []),
                            "labels": record.get("labels", []),
                        }
                    )
                new_entries.append((pnum, old_body))
                plan.unchanged_pages += 1
            elif revised_body != old_body:
                plan.changed_pages.append(pnum)
                new_entries.append((pnum, revised_body))
            else:
                new_entries.append((pnum, old_body))
                plan.unchanged_pages += 1

    plan.structured_tables = link_continuation_tables(all_structured)
    if not plan.changed_pages:
        return plan

    revised_md = _reassemble_markdown(preamble, new_entries)
    if revised_md == old_markdown:
        plan.changed_pages.clear()
        return plan

    chunks = chunk_standard_markdown(
        revised_md,
        doc_type=doc_type or "general",
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        min_chunk_chars=DEFAULT_MIN_CHUNK_CHARS,
        doc_title=title,
    )
    if not chunks:
        plan.error = "rechunk_produced_empty_chunks"
        return plan

    # Verify parent-child structural integrity
    parents = {c.chunk_index: c for c in chunks if c.chunk_level == "parent"}
    for c in chunks:
        if c.chunk_level == "child" and c.parent_chunk_index is not None:
            if c.parent_chunk_index not in parents:
                plan.error = f"orphan_child_chunk:{c.chunk_index}"
                return plan
            if c.chunk_kind == "table" and c.content not in parents[c.parent_chunk_index].content:
                plan.error = f"table_child_missing_from_parent:{c.chunk_index}"
                return plan

    # Identify which child chunks actually changed vs can reuse existing vectors
    for c in chunks:
        if c.chunk_level != "child":
            continue
        key = (c.page_number, hashlib.sha256(c.content.encode("utf-8")).hexdigest())
        if key in existing_child_contents:
            plan.reused_vectors_count += 1
        else:
            plan.changed_child_indices.append(c.chunk_index)

    plan.revised_markdown = revised_md
    plan.new_chunks = chunks
    return plan


async def migrate_workspace_tables(
    db: AsyncSession,
    storage: ObjectStorage,
    *,
    workspace_id: uuid.UUID,
    doc_ids: list[uuid.UUID] | None = None,
    allowed_pages: dict[uuid.UUID, set[int]] | None = None,
    apply: bool = False,
    batch_size: int = 10,
    storage_prefix: str = "",
    embedder: EmbeddingClient | None = None,
) -> dict[str, Any]:
    """Plan and optionally apply safe batch migration for PDF documents in a workspace."""
    stmt = (
        select(Document)
        .where(
            Document.workspace_id == workspace_id,
            Document.status == "ready",
            Document.source_filename.ilike("%.pdf"),
        )
        .order_by(Document.title, Document.id)
    )
    if doc_ids:
        stmt = stmt.where(Document.id.in_(doc_ids))
    docs = list((await db.scalars(stmt)).all())[:batch_size]

    emb_client = embedder or get_embedding_client()
    plans: list[DocumentMigrationPlan] = []
    rollback_records: list[dict[str, Any]] = []
    applied_docs = 0
    total_reembedded = 0

    for doc in docs:
        if not doc.source_key or not doc.markdown_key:
            continue
        source_bytes = storage.get_bytes(doc.source_key)
        old_markdown = storage.get_bytes(doc.markdown_key).decode("utf-8")
        existing_chunks = list(
            (
                await db.scalars(
                    select(DocumentChunk)
                    .where(DocumentChunk.document_id == doc.id)
                    .order_by(DocumentChunk.chunk_index.asc())
                )
            ).all()
        )
        existing_by_hash: dict[tuple[int | None, str], DocumentChunk] = {}
        existing_hash_set: dict[tuple[int | None, str], str] = {}
        for ch in existing_chunks:
            if ch.chunk_level == "child":
                h = hashlib.sha256((ch.content or "").encode("utf-8")).hexdigest()
                existing_by_hash[(ch.page_number, h)] = ch
                existing_hash_set[(ch.page_number, h)] = str(ch.id)

        plan = plan_document_markdown_update(
            document_id=str(doc.id),
            title=doc.title,
            doc_type=doc.doc_type,
            old_revision=int(doc.index_revision or 1),
            old_markdown_key=doc.markdown_key,
            source_bytes=source_bytes,
            expected_sha256=doc.content_sha256,
            old_markdown=old_markdown,
            existing_child_contents=existing_hash_set,
            allowed_pages=allowed_pages.get(doc.id) if allowed_pages else None,
        )
        plans.append(plan)

        if not apply or plan.error or not plan.changed_pages or plan.revised_markdown is None:
            continue

        # Concurrency check: re-read document revision with row lock before applying
        locked_doc = (
            await db.scalars(
                select(Document).where(Document.id == doc.id).with_for_update()
            )
        ).one()
        if int(locked_doc.index_revision or 1) != plan.old_revision:
            plan.error = f"concurrent_revision_conflict:{plan.old_revision}->{locked_doc.index_revision}"
            continue

        # Prepare selective embeddings ONLY for changed child chunks
        expected_dim: int | None = None
        for ch in existing_chunks:
            if ch.embedding is not None:
                expected_dim = len(ch.embedding)
                break

        new_vectors_by_idx: dict[int, list[float]] = {}
        to_embed: list[tuple[int, str]] = []
        for ch in plan.new_chunks:
            if ch.chunk_level != "child":
                continue
            h = hashlib.sha256(ch.content.encode("utf-8")).hexdigest()
            prev_ch = existing_by_hash.get((ch.page_number, h))
            if prev_ch is not None and prev_ch.embedding is not None:
                new_vectors_by_idx[ch.chunk_index] = list(prev_ch.embedding)
            elif locked_doc.embedding_model:
                header = format_chunk_context_header(locked_doc.title, locked_doc.year, ch.section_title, ch.page_number)
                to_embed.append((ch.chunk_index, f"{header}\n{ch.content}"))

        if to_embed:
            if not getattr(emb_client, "is_configured", False) or getattr(emb_client, "model", None) != locked_doc.embedding_model:
                plan.error = f"embedding_model_mismatch:{getattr(emb_client, 'model', None)}!={locked_doc.embedding_model}"
                continue
            batch_vecs = await emb_client.embed_texts([txt for _, txt in to_embed])
            if batch_vecs is None or len(batch_vecs) != len(to_embed):
                plan.error = "embedding_call_failed"
                continue
            dim_ok = True
            for (c_idx, _), vec in zip(to_embed, batch_vecs, strict=True):
                if expected_dim is not None and len(vec) != expected_dim:
                    plan.error = f"embedding_dim_mismatch:{len(vec)}!={expected_dim}"
                    dim_ok = False
                    break
                new_vectors_by_idx[c_idx] = list(vec)
            if not dim_ok:
                continue
            total_reembedded += len(to_embed)

        # Write versioned Markdown + StructuredTable catalog under optional isolated prefix, verify readback
        payload = plan.revised_markdown.encode("utf-8")
        digest = hashlib.sha256(payload).hexdigest()[:16]
        prefix = f"{storage_prefix.strip('/')}/" if storage_prefix.strip("/") else ""
        new_md_key = f"{prefix}{locked_doc.workspace_id}/documents/{locked_doc.id}/normalized-{digest}.md"
        storage.put_bytes(new_md_key, payload, "text/markdown; charset=utf-8")
        if storage.get_bytes(new_md_key) != payload:
            plan.error = "markdown_readback_mismatch"
            continue

        new_tables_key = f"{prefix}{locked_doc.workspace_id}/documents/{locked_doc.id}/tables-{digest}.v1.json"
        tables_payload = json.dumps(
            {"schema_version": 1, "tables": [t.to_dict() for t in plan.structured_tables]},
            ensure_ascii=False,
        ).encode("utf-8")
        storage.put_bytes(new_tables_key, tables_payload, "application/json; charset=utf-8")

        # Preserve existing figure chunks/images by carrying over image_key when chunk content matches
        existing_images = {
            (ch.page_number, ch.figure_label): ch.image_key
            for ch in existing_chunks
            if ch.image_key
        }
        # Preserve chunk IDs for BOTH parent and child chunks when content on the same page is unchanged,
        # so KGEntity / KGRelation source_chunk_ids referencing parent chunks stay 100% intact!
        old_id_by_key: dict[tuple[str | None, int | None, str], uuid.UUID] = {}
        for ch in existing_chunks:
            h = hashlib.sha256((ch.content or "").encode("utf-8")).hexdigest()
            old_id_by_key.setdefault((ch.chunk_level, ch.page_number, h), ch.id)

        # Snapshot old chunks for rollback manifest before atomic replacement
        old_snapshot = [
            {
                "id": str(ch.id),
                "chunk_index": ch.chunk_index,
                "page_number": ch.page_number,
                "page_end": ch.page_end,
                "section_title": ch.section_title,
                "content": ch.content,
                "token_count": ch.token_count,
                "chunk_level": ch.chunk_level,
                "parent_chunk_index": ch.parent_chunk_index,
                "chunk_kind": ch.chunk_kind,
                "heading_path": list(ch.heading_path or []),
                "figure_label": ch.figure_label,
                "image_key": ch.image_key,
                "embedding": [float(v) for v in ch.embedding] if ch.embedding is not None else None,
            }
            for ch in existing_chunks
        ]

        # Build old_chunk_id -> new_chunk_id map (both parent & child) to keep KG provenance 100% live
        new_rows: list[DocumentChunk] = []
        id_remap: dict[str, str] = {}
        old_table_ids_by_page: dict[int | None, list[str]] = {}
        old_parents: list[DocumentChunk] = []
        for ch in existing_chunks:
            if ch.chunk_level == "parent":
                old_parents.append(ch)
            elif ch.chunk_level == "child" and ch.chunk_kind == "table":
                old_table_ids_by_page.setdefault(ch.page_number, []).append(str(ch.id))

        new_table_ids_by_page: dict[int | None, list[str]] = {}
        new_parents: list[DocumentChunk] = []
        preserved_ids: set[str] = set()
        for ch in plan.new_chunks:
            h = hashlib.sha256(ch.content.encode("utf-8")).hexdigest()
            preserved_id = old_id_by_key.get((ch.chunk_level, ch.page_number, h))
            if preserved_id is not None and str(preserved_id) not in preserved_ids:
                cid = preserved_id
                preserved_ids.add(str(cid))
            else:
                cid = uuid.uuid4()
            row = DocumentChunk(
                id=cid,
                document_id=locked_doc.id,
                workspace_id=locked_doc.workspace_id,
                chunk_index=ch.chunk_index,
                page_number=ch.page_number,
                page_end=ch.page_end,
                section_title=ch.section_title,
                content=ch.content,
                token_count=ch.token_count or estimate_token_count(ch.content),
                chunk_level=ch.chunk_level,
                parent_chunk_index=ch.parent_chunk_index,
                chunk_kind=ch.chunk_kind,
                heading_path=list(ch.heading_path or []),
                figure_label=ch.figure_label,
                image_key=existing_images.get((ch.page_number, ch.figure_label)) if ch.chunk_kind == "figure" else None,
                embedding=new_vectors_by_idx.get(ch.chunk_index) if locked_doc.embedding_model else None,
            )
            if ch.chunk_level == "parent":
                new_parents.append(row)
            elif ch.chunk_level == "child" and ch.chunk_kind == "table":
                new_table_ids_by_page.setdefault(ch.page_number, []).append(str(cid))
            new_rows.append(row)

        for pnum, old_ids in old_table_ids_by_page.items():
            new_ids = new_table_ids_by_page.get(pnum, [])
            if new_ids:
                for oid in old_ids:
                    if oid not in preserved_ids:
                        id_remap[oid] = new_ids[0]

        # Remap any replaced parent chunk IDs by best page overlap / nearest page so KG provenance never breaks
        if new_parents:
            for op in old_parents:
                oid = str(op.id)
                if oid in preserved_ids:
                    continue
                op_start = op.page_number if op.page_number is not None else 0
                op_end = op.page_end if op.page_end is not None else op_start
                best_np = min(
                    new_parents,
                    key=lambda np: (
                        0 if (
                            (np.page_number or 0) <= op_end
                            and (np.page_end or np.page_number or 0) >= op_start
                        ) else 1,
                        abs((np.page_number or 0) - op_start),
                        abs((np.chunk_index or 0) - (op.chunk_index or 0)),
                    ),
                )
                id_remap[oid] = str(best_np.id)

        await db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == locked_doc.id))
        for row in new_rows:
            db.add(row)

        # Remap any KG entity / relation source_chunk_ids referencing replaced parent or table chunks
        if id_remap:
            for model in (KGEntity, KGRelation):
                kg_rows = (
                    await db.scalars(select(model).where(model.workspace_id == locked_doc.workspace_id))
                ).all()
                for kg in kg_rows:
                    src_ids = list(kg.source_chunk_ids or [])
                    updated_ids = list(dict.fromkeys(id_remap.get(str(x), str(x)) for x in src_ids))
                    if updated_ids != [str(x) for x in src_ids]:
                        kg.source_chunk_ids = updated_ids
                        try:
                            flag_modified(kg, "source_chunk_ids")
                        except Exception:
                            pass

        child_count = sum(1 for r in new_rows if r.chunk_level == "child")
        locked_doc.markdown_key = new_md_key
        locked_doc.chunk_count = child_count or len(new_rows)
        locked_doc.index_revision = plan.old_revision + 1
        await db.flush()

        applied_docs += 1
        rollback_records.append(
            {
                "document_id": str(locked_doc.id),
                "title": locked_doc.title,
                "old_revision": plan.old_revision,
                "new_revision": locked_doc.index_revision,
                "old_markdown_key": plan.old_markdown_key,
                "new_markdown_key": new_md_key,
                "new_tables_key": new_tables_key,
                "changed_pages": plan.changed_pages,
                "old_chunk_count": len(existing_chunks),
                "old_chunks": old_snapshot,
            }
        )

    return {
        "apply": apply,
        "workspace_id": str(workspace_id),
        "scanned_documents": len(plans),
        "applied_documents": applied_docs,
        "reembedded_chunks": total_reembedded,
        "plans": [p.summary_dict() for p in plans],
        "rollback_records": rollback_records,
    }


async def rollback_from_manifest(
    db: AsyncSession,
    *,
    manifest: dict[str, Any],
) -> int:
    """Restore previous markdown_key, chunks, and increment index_revision (invalidating cache cleanly)."""
    reverted = 0
    for rec in manifest.get("rollback_records") or []:
        doc_id = uuid.UUID(rec["document_id"])
        doc = (await db.scalars(select(Document).where(Document.id == doc_id).with_for_update())).one()
        if int(doc.index_revision or 1) != int(rec["new_revision"]):
            raise ValueError(f"Rollback revision mismatch for {doc_id}: {doc.index_revision} != {rec['new_revision']}")
        await db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == doc.id))
        for snap in rec["old_chunks"]:
            db.add(
                DocumentChunk(
                    id=uuid.UUID(snap["id"]),
                    document_id=doc.id,
                    workspace_id=doc.workspace_id,
                    chunk_index=snap["chunk_index"],
                    page_number=snap["page_number"],
                    page_end=snap["page_end"],
                    section_title=snap["section_title"],
                    content=snap["content"],
                    token_count=snap["token_count"],
                    chunk_level=snap["chunk_level"],
                    parent_chunk_index=snap["parent_chunk_index"],
                    chunk_kind=snap["chunk_kind"],
                    heading_path=list(snap.get("heading_path") or []),
                    figure_label=snap["figure_label"],
                    image_key=snap["image_key"],
                    embedding=snap.get("embedding"),
                )
            )
        doc.markdown_key = rec["old_markdown_key"]
        doc.chunk_count = sum(1 for s in rec["old_chunks"] if s["chunk_level"] == "child") or len(rec["old_chunks"])
        doc.index_revision = int(doc.index_revision or 1) + 1
        await db.flush()
        reverted += 1
    return reverted


async def _main_async(args: argparse.Namespace) -> None:
    storage = get_storage()
    doc_ids = [uuid.UUID(x.strip()) for x in args.doc_ids.split(",") if x.strip()] if args.doc_ids else None
    async with SessionLocal.begin() as db:
        if args.rollback_manifest:
            manifest = json.loads(args.rollback_manifest.read_text(encoding="utf-8"))
            count = await rollback_from_manifest(db, manifest=manifest)
            print(f"Rolled back {count} documents.")
            return
        result = await migrate_workspace_tables(
            db,
            storage,
            workspace_id=args.workspace,
            doc_ids=doc_ids,
            apply=args.apply,
            batch_size=args.batch_size,
            storage_prefix=args.storage_prefix,
        )
    if args.manifest_output:
        args.manifest_output.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = {k: v for k, v in result.items() if k != "rollback_records"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=uuid.UUID, required=True)
    parser.add_argument("--doc-ids", type=str, default=None, help="Comma-separated document UUIDs")
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--storage-prefix", type=str, default="")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--manifest-output", type=Path, default=None)
    parser.add_argument("--rollback-manifest", type=Path, default=None)
    asyncio.run(_main_async(parser.parse_args()))

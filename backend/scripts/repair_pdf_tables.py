"""Refresh one verified table per PDF in place. Dry-run unless --apply is set.

Run from backend: python -m scripts.repair_pdf_tables UUID:PAGE [UUID:PAGE ...]
Existing Markdown objects and original PDFs are left in storage. The database
pointer, parent, child and embedding change together in a single transaction.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import re
import uuid

import pymupdf
from sqlalchemy import select

from app.database import SessionLocal
from app.llm import get_embedding_client
from app.models import Document, DocumentChunk
from app.rag.chunking import format_chunk_context_header
from app.services.markdown_converter import chunk_standard_markdown, estimate_token_count
from app.services.pdf_tables import extract_pdf_tables
from app.storage import get_storage

_PAGE = re.compile(r"(?m)^<!--\s*page:\s*(\d+)\s*-->[ \t]*$")
_TABLE = re.compile(r"(?m)^(?P<caption>(?:表|Table)[^\n]+)\n(?:[ \t]*\n)*(?:^\|[^\n]+(?:\n|$)){3,}", re.I)


def replace_one(markdown: str, source: bytes, page: int) -> str:
    """Fail closed on missing or ambiguous layouts. Never replace prose or other pages."""
    pages = list(_PAGE.finditer(markdown))
    (pos,) = [i for i, match in enumerate(pages) if int(match[1]) == page]
    start = pages[pos].end()
    end = pages[pos + 1].start() if pos + 1 < len(pages) else len(markdown)
    (match,) = list(_TABLE.finditer(markdown, start, end))
    with pymupdf.open(stream=source, filetype="pdf") as pdf:
        if not 1 <= page <= len(pdf):
            raise ValueError("Invalid PDF page")
        (table,) = extract_pdf_tables(pdf[page - 1])
    if not table.caption or "".join(table.caption.split()) != "".join(match["caption"].split()):
        raise ValueError("PDF and Markdown captions disagree")
    updated = table.to_markdown()
    if "符号待核" in updated:
        raise ValueError("Inspect unresolved symbols before applying")
    if markdown.startswith(updated, match.start()):
        return markdown
    if len(table.rows) < len(match[0].strip().splitlines()) - 4 - len(table.notes) - (len(table.header_rows) - 1):
        raise ValueError("Unexpected loss of rows, inspect manually")
    return markdown[:match.start()] + updated + "\n" + markdown[match.end():]


async def repair(targets: list[str], apply: bool) -> None:
    storage = get_storage()
    embedder = get_embedding_client()
    pending = []
    vectors = []
    seen = set()
    async with SessionLocal.begin() as db:
        for target in sorted(targets):
            raw_id, raw_page = target.split(":")
            doc_id, page = uuid.UUID(raw_id), int(raw_page)
            if doc_id in seen:
                raise ValueError("One page per document per run")
            seen.add(doc_id)
            doc = (await db.scalars(select(Document).where(
                Document.id == doc_id, Document.status == "ready"
            ).with_for_update())).one()
            if not doc.source_key or not doc.markdown_key or not doc.source_filename.lower().endswith(".pdf"):
                raise ValueError("Requires an indexed PDF with Markdown")
            source = storage.get_bytes(doc.source_key)
            if doc.content_sha256 and hashlib.sha256(source).hexdigest() != doc.content_sha256:
                raise ValueError("Original PDF hash changed")
            md = storage.get_bytes(doc.markdown_key).decode("utf-8")
            revised = replace_one(md, source, page)
            if revised == md:
                print(target, "already current")
                continue
            (fresh,) = [c for c in chunk_standard_markdown(revised, doc_type=doc.doc_type)
                        if c.page_number == page and c.chunk_kind == "table" and c.chunk_level == "child"]
            child = (await db.scalars(select(DocumentChunk).where(
                DocumentChunk.document_id == doc.id, DocumentChunk.page_number == page,
                DocumentChunk.chunk_level == "child", DocumentChunk.chunk_kind == "table",
            ).with_for_update())).one()
            parent = (await db.scalars(select(DocumentChunk).where(
                DocumentChunk.document_id == doc.id, DocumentChunk.chunk_index == child.parent_chunk_index,
                DocumentChunk.chunk_level == "parent",
            ).with_for_update())).one()
            if parent.content.count(child.content) != 1:
                raise ValueError("Table must occur once in its parent")
            print(target, "revision", doc.index_revision, "chunk", child.chunk_index, "chars",
                  len(child.content), "->", len(fresh.content), fresh.content[:105])
            if child.embedding is not None:
                if not embedder.is_configured or embedder.model != doc.embedding_model:
                    raise ValueError("Existing vector model unavailable, no change")
                header = format_chunk_context_header(doc.title, doc.year, child.section_title, page)
                vectors.append((child, header + "\n" + fresh.content))
            pending.append((doc, child, parent, fresh, revised.encode("utf-8")))
        if not apply:
            print("Dry run. No database, storage or embedding writes.")
            return
        if vectors:
            batch = await embedder.embed_texts([query for _, query in vectors])
            if batch is None or len(batch) != len(vectors):
                raise ValueError("Embedding refresh failed")
            for (child, _), vector in zip(vectors, batch, strict=True):
                if len(vector) != len(child.embedding):
                    raise ValueError("Embedding dimension mismatch")
                child.embedding = vector
        for doc, child, parent, fresh, payload in pending:
            digest = hashlib.sha256(payload).hexdigest()
            key = f"{doc.workspace_id}/documents/{doc.id}/normalized-{digest}.md"
            storage.put_bytes(key, payload, "text/markdown; charset=utf-8")
            if storage.get_bytes(key) != payload:
                raise ValueError("Markdown readback failed")
            parent.content = parent.content.replace(child.content, fresh.content, 1)
            parent.token_count = estimate_token_count(parent.content)
            child.content, child.token_count = fresh.content, fresh.token_count
            doc.markdown_key = key
            doc.index_revision += 1
    print("Committed documents:", len(pending))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("targets", nargs="+")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    asyncio.run(repair(args.targets, args.apply))

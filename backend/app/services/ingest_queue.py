"""Durable document queue. The PostgreSQL row lock is released on worker loss."""

import asyncio
import logging
from datetime import UTC, datetime, timedelta

from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..database import SessionLocal
from ..models import Document
from ..rag.ingestion import rechunk_document
from ..storage import ObjectStorage, get_storage
from .markdown_converter import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from .ocr_engine import set_document_ocr_progress

logger = logging.getLogger(__name__)
MAX_ATTEMPTS = 3


async def process_next(db: AsyncSession, storage: ObjectStorage) -> bool:
    """One transaction owns a single job. Other processes skip locked rows."""
    async with db.begin():
        doc = await db.scalar(
            select(Document)
            .where(
                Document.status == "processing",
                or_(Document.retry_at.is_(None), Document.retry_at <= func.now()),
            )
            .order_by(Document.created_at, Document.id)
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        if doc is None:
            return False
        doc_id = doc.id
        job = dict(doc.ingest_job or {})
        total = job.get("scanned_pages", 0)
        set_document_ocr_progress(
            doc_id, stage="parsing", total_pages=total, message="正在解析文献"
        )
        try:
            async with db.begin_nested():
                await rechunk_document(
                    db,
                    storage,
                    doc,
                    doc_type=job.get("doc_type", doc.doc_type),
                    chunk_size=job.get("chunk_size", DEFAULT_CHUNK_SIZE),
                    chunk_overlap=job.get("chunk_overlap", DEFAULT_CHUNK_OVERLAP),
                    commit=False,
                )
        except Exception as exc:  # noqa: BLE001 - isolate failed document jobs
            # After a savepoint rollback SQLAlchemy may have expired the document.
            await db.refresh(doc)
            attempt = job.get("failures", 0) + 1
            job["failures"] = attempt
            doc.ingest_job = job
            exhausted = attempt >= MAX_ATTEMPTS or isinstance(exc, ValueError)
            doc.status = "failed" if exhausted else "processing"
            doc.retry_at = (
                None
                if exhausted
                else (datetime.now(UTC) + timedelta(seconds=5 * 2 ** (attempt - 1)))
            )
            message = (
                "解析失败，请检查原件后重新切片" if exhausted else "暂时无法处理，等待自动重试"
            )
            doc.error_message = f"{message}（第 {attempt} 次，{type(exc).__name__}）"
            logger.warning(
                "Document job failed id=%s attempt=%d type=%s", doc_id, attempt, type(exc).__name__
            )
            stage = "failed" if exhausted else "queued"
        else:
            total = doc.page_count
            message, stage = "文档解析与索引构建完成", "ready"

    set_document_ocr_progress(
        doc_id,
        stage=stage,
        total_pages=total,
        done_pages=total if stage == "ready" else 0,
        message=message,
        done=stage != "queued",
    )
    return True


async def run_worker() -> None:
    while True:
        try:
            async with SessionLocal() as db:
                if await process_next(db, get_storage()):
                    continue
        except Exception as exc:  # noqa: BLE001 - worker must survive transient DB outages
            logger.error("Ingest worker will retry after %s", type(exc).__name__)
        await asyncio.sleep(2)

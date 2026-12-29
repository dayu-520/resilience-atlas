from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid
from pathlib import Path

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload
from sqlalchemy.orm.attributes import flag_modified

from ..config import settings
from ..deps import normalize_tags, validate_project_in_workspace
from ..llm import EmbeddingClient, get_embedding_client
from ..models import Document, DocumentChunk, KGEntity, KGRelation, User
from ..services.markdown_converter import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MIN_CHUNK_CHARS,
    chunk_standard_markdown,
    convert_to_standard_markdown,
)
from ..services.ocr_engine import (
    inspect_pdf_ocr_pages,
    set_document_ocr_progress,
)
from ..storage import ObjectStorage
from .chunking import format_chunk_context_header
from .parsing import (
    DOCUMENT_MEDIA_TYPES,
    SUPPORTED_DOCUMENT_EXTENSIONS,
    DocumentTooLargeError,
)

logger = logging.getLogger(__name__)

class DuplicateDocumentError(ValueError):
    """Raised when an uploaded document has identical content (SHA-256) to an existing workspace document."""

    def __init__(self, message: str, existing_document: Document | None = None) -> None:
        super().__init__(message)
        self.existing_document = existing_document


def compute_content_sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


async def find_duplicate_document(
    db: AsyncSession,
    storage: ObjectStorage,
    *,
    workspace_id: uuid.UUID,
    content_sha256: str,
    size_bytes: int,
    exclude_document_id: uuid.UUID | None = None,
) -> Document | None:
    """Find an existing non-failed document in the same workspace with identical file content.

    Checks indexed `content_sha256` first, then lazily computes & backfills SHA-256 for
    legacy documents sharing the exact same `size_bytes`.
    """
    base_filters = [
        Document.workspace_id == workspace_id,
        Document.status != "failed",
    ]
    if exclude_document_id is not None:
        base_filters.append(Document.id != exclude_document_id)

    direct = await db.scalar(
        select(Document)
        .options(selectinload(Document.project))
        .where(*base_filters, Document.content_sha256 == content_sha256)
        .limit(1)
    )
    if direct is not None:
        return direct

    # Lazy check & backfill for historical documents uploaded before content_sha256 existed
    legacy_candidates = (
        await db.scalars(
            select(Document)
            .options(selectinload(Document.project))
            .where(
                *base_filters,
                Document.content_sha256.is_(None),
                Document.size_bytes == size_bytes,
                Document.source_key.is_not(None),
            )
            .limit(10)
        )
    ).all()
    for cand in legacy_candidates:
        if not cand.source_key:
            continue
        try:
            raw = storage.get_bytes(cand.source_key)
        except Exception:
            continue
        cand_hash = compute_content_sha256(raw)
        cand.content_sha256 = cand_hash
        if cand_hash == content_sha256:
            await db.flush()
            return cand
    return None


def format_duplicate_document_message(existing: Document) -> str:
    project = existing.__dict__.get("project")
    group_name = project.name if project is not None else "未分组"
    return (
        f"文献已存在，已自动去重跳过：库中已有相同文件「{existing.title}」"
        f"（当前所属分组：{group_name}，可在文献卡片上直接切换分组）"
    )


def _format_engine_label(engine_code: str | None) -> str:
    if not engine_code:
        return "双引擎 OCR"
    if engine_code.startswith("vlm:"):
        model_name = engine_code.split(":", 1)[1].split("/")[-1]
        return f"云端 VLM ({model_name})"
    if engine_code.startswith("local"):
        return "本地 RapidOCR"
    return engine_code


def _build_ocr_progress_callback(document_id: uuid.UUID):
    def _on_progress(done_pages: int, total_pages: int, engine_code: str) -> None:
        label = _format_engine_label(engine_code)
        set_document_ocr_progress(
            document_id,
            stage="ocr",
            done_pages=done_pages,
            total_pages=total_pages,
            engine=label,
            message=f"正在 OCR 识别第 {done_pages}/{total_pages} 页 · {label}",
        )

    return _on_progress


def enqueue_document(
    document: Document, *, doc_type: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    scanned_page_count: int = 0,
) -> None:
    """The caller commits the job and the processing document atomically."""
    document.status = "processing"
    document.error_message = None
    document.retry_at = None
    document.ingest_job = {
        "doc_type": doc_type, "chunk_size": chunk_size, "chunk_overlap": chunk_overlap,
        "scanned_pages": scanned_page_count, "failures": 0,
    }
    set_document_ocr_progress(
        document.id, stage="queued", total_pages=scanned_page_count,
        message="已进入后台文档解析队列",
    )


async def ingest_document(
    db: AsyncSession,
    storage: ObjectStorage,
    *,
    workspace_id: uuid.UUID,
    owner: User,
    filename: str,
    content: bytes,
    title: str | None = None,
    authors: str | None = None,
    year: int | None = None,
    abstract: str | None = None,
    keywords: list[str] | str | None = None,
    project_id: uuid.UUID | None = None,
    tags: list[str] | str | None = None,
    doc_type: str = "auto",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    review_status: str = "approved",
    embedding_client: EmbeddingClient | None = None,
    commit: bool = True,
    background_ocr_threshold: int | None = None,
    async_ingest: bool = False,
) -> Document:
    """
    Two-stage document ingestion:
      Stage 1: Convert PDF/DOCX/MD/TXT -> standardized, lossless Markdown (`normalized.md` stored in MinIO)
      Stage 2: Structure-aware chunking from `normalized.md` + optional vector embeddings
    """
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_DOCUMENT_EXTENSIONS:
        raise ValueError("不支持的文献格式，目前支持 PDF (.pdf)、Word (.docx)、Markdown (.md) 和纯文本 (.txt)")

    max_bytes = settings.max_document_mb * 1024 * 1024
    if len(content) > max_bytes:
        raise DocumentTooLargeError(f"文献文件不能超过 {settings.max_document_mb} MB")

    content_hash = compute_content_sha256(content)
    duplicate = await find_duplicate_document(
        db,
        storage,
        workspace_id=workspace_id,
        content_sha256=content_hash,
        size_bytes=len(content),
    )
    if duplicate is not None:
        if commit:
            try:
                await db.commit()
            except Exception:
                await db.rollback()
        raise DuplicateDocumentError(format_duplicate_document_message(duplicate), duplicate)

    project = await validate_project_in_workspace(
        db, workspace_id, project_id, expected_scope="literature"
    )
    media_type = DOCUMENT_MEDIA_TYPES[suffix]
    normalized_tags = normalize_tags(tags)

    document = Document(
        workspace_id=workspace_id,
        project_id=project.id if project else None,
        owner_id=owner.id,
        owner=owner,
        project=project,
        title=((title or "").strip() or Path(filename).stem or filename or "未命名文献")[:240],
        authors=(authors or "").strip()[:300] or None,
        year=year,
        abstract=(abstract or "").strip() or None,
        keywords=normalize_tags(keywords) if keywords is not None else [],
        tags=normalized_tags,
        doc_type=doc_type if doc_type in {"auto", "report", "paper", "policy", "standard", "general"} else "auto",
        source_filename=filename,
        content_sha256=content_hash,
        media_type=media_type,
        size_bytes=len(content),
        status="processing",
        review_status=review_status,
    )
    db.add(document)
    await db.flush()

    source_key = f"{workspace_id}/documents/{document.id}/source{suffix}"
    markdown_key = f"{workspace_id}/documents/{document.id}/normalized.md"
    uploaded_keys: list[str] = []
    source_saved = False

    def cleanup_objects(keep_source: bool = False) -> None:
        keys = [k for k in uploaded_keys if not (keep_source and k == source_key)]
        if keys:
            try:
                storage.delete_many(keys)
            except Exception:
                pass

    try:
        await asyncio.to_thread(storage.put_bytes, source_key, content, media_type)
        uploaded_keys.append(source_key)
        source_saved = True
        document.source_key = source_key

        if commit and ((async_ingest and suffix in {".pdf", ".docx"})
                       or (suffix == ".pdf" and background_ocr_threshold is not None)):
            scanned_cnt = 0
            if suffix == ".pdf":
                document.page_count, scanned_pages = await asyncio.to_thread(inspect_pdf_ocr_pages, content)
                scanned_cnt = len(scanned_pages)
            if async_ingest or (background_ocr_threshold is not None and scanned_cnt > background_ocr_threshold):
                enqueue_document(
                    document, doc_type=document.doc_type, chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap, scanned_page_count=scanned_cnt,
                )
                await db.commit()
                await db.refresh(document)
                document.owner = owner
                document.project = project
                return document

        # Stage 1: Standardize into information-rich Markdown (+ cropped figures + automatic dual-engine OCR)
        converted = await asyncio.to_thread(
            convert_to_standard_markdown,
            filename,
            content,
            doc_type=document.doc_type,
            ocr_progress_callback=_build_ocr_progress_callback(document.id),
        )
        storage.put_bytes(
            markdown_key,
            converted.markdown.encode("utf-8"),
            "text/markdown; charset=utf-8",
        )
        uploaded_keys.append(markdown_key)
        if getattr(converted, "tables", None):
            tables_key = f"{workspace_id}/documents/{document.id}/tables.v1.json"
            tables_payload = json.dumps(
                {"schema_version": 1, "tables": [t.to_dict() for t in converted.tables]},
                ensure_ascii=False,
            ).encode("utf-8")
            storage.put_bytes(tables_key, tables_payload, "application/json; charset=utf-8")
            uploaded_keys.append(tables_key)

        document.source_key = source_key
        document.markdown_key = markdown_key
        document.doc_type = converted.detected_doc_type
        document.title = ((title or "").strip() or converted.title)[:240]
        document.authors = ((authors or "").strip() or converted.authors or "")[:300] or None
        document.year = year if year is not None else converted.year
        document.abstract = (abstract or "").strip() or converted.abstract
        document.keywords = (
            normalize_tags(keywords) if keywords is not None else normalize_tags(converted.keywords)
        )
        document.page_count = converted.page_count

        # Stage 2: Structure-aware chunking from normalized Markdown + Figure linking
        chunks = chunk_standard_markdown(
            converted.markdown,
            doc_type=converted.detected_doc_type,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            min_chunk_chars=DEFAULT_MIN_CHUNK_CHARS,
            figures=converted.figures,
            formulas=converted.formulas,
            doc_title=document.title,
        )
        if not chunks:
            raise ValueError("文档未能切分出有效文本片段")

        child_chunks = [c for c in chunks if c.chunk_level == "child"]
        document.chunk_count = len(child_chunks) or len(chunks)

        # Upload cropped figure & formula PNGs to object storage
        chunk_image_keys: dict[int, str] = {}
        for ch in chunks:
            if ch.image_bytes:
                subdir = "formulas" if ch.chunk_kind == "formula" else "figures"
                prefix = "eq" if ch.chunk_kind == "formula" else "fig"
                img_key = f"{workspace_id}/documents/{document.id}/{subdir}/{prefix}_{ch.chunk_index}.png"
                storage.put_bytes(img_key, ch.image_bytes, "image/png")
                uploaded_keys.append(img_key)
                chunk_image_keys[ch.chunk_index] = img_key

        # Optional vector embeddings on child retrieval chunks only; graceful fallback when unset
        emb_client = embedding_client or get_embedding_client()
        child_vectors: dict[int, list[float]] = {}
        embedding_model_used: str | None = None
        if emb_client.is_configured and child_chunks:
            try:
                embed_inputs = [
                    f"{format_chunk_context_header(document.title, document.year, chunk.section_title, chunk.page_number)}\n{chunk.content}"
                    for chunk in child_chunks
                ]
                vectors = await emb_client.embed_texts(embed_inputs)
                if vectors is not None and len(vectors) == len(child_chunks):
                    embedding_model_used = emb_client.model
                    child_vectors = {ch.chunk_index: vec for ch, vec in zip(child_chunks, vectors)}
            except Exception as exc:
                logger.warning("文献向量化失败，已自动降级为词法检索模式: %s", exc)
                child_vectors = {}
                embedding_model_used = None

        document.embedding_model = embedding_model_used
        for chunk in chunks:
            db.add(
                DocumentChunk(
                    document_id=document.id,
                    workspace_id=workspace_id,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    page_end=chunk.page_end,
                    section_title=chunk.section_title,
                    content=chunk.content,
                    token_count=chunk.token_count,
                    chunk_level=chunk.chunk_level,
                    parent_chunk_index=chunk.parent_chunk_index,
                    chunk_kind=chunk.chunk_kind,
                    heading_path=list(chunk.heading_path or []),
                    figure_label=chunk.figure_label,
                    image_key=chunk_image_keys.get(chunk.chunk_index),
                    embedding=child_vectors.get(chunk.chunk_index) if embedding_model_used else None,
                )
            )
        document.status = "ready"
        document.error_message = None
    except Exception as exc:
        # Preserve source PDF in object storage so failed docs can be retried with 1-click OCR without re-uploading
        cleanup_objects(keep_source=source_saved)
        document.source_key = source_key if source_saved else None
        document.markdown_key = None
        document.status = "failed"
        document.error_message = str(exc)[:4000]
        if commit:
            try:
                await db.commit()
            except Exception:
                await db.rollback()
        raise ValueError(f"文献解析失败：{exc}") from exc

    if commit:
        try:
            await db.commit()
        except Exception as exc:
            await db.rollback()
            cleanup_objects()
            raise RuntimeError("文献已解析，但入库保存失败；临时文件已自动清理") from exc
        await db.refresh(document)
        document.owner = owner
        document.project = project

    return document


async def ensure_document_markdown(
    db: AsyncSession,
    storage: ObjectStorage,
    document: Document,
    *,
    force_reconvert: bool = False,
    doc_type: str | None = None,
) -> tuple[str, str]:
    """Return (markdown_text, resolved_doc_type), converting & caching normalized.md if absent."""
    if not force_reconvert and document.markdown_key:
        try:
            md_text = storage.get_bytes(document.markdown_key).decode("utf-8", errors="replace")
            if md_text.strip():
                return (
                    md_text,
                    doc_type
                    if doc_type in {"report", "paper", "policy", "standard", "general"}
                    else (document.doc_type or "general"),
                )
        except Exception:
            pass

    if not document.source_key:
        raise ValueError("文献源文件不存在，无法转换为 Markdown")

    raw = storage.get_bytes(document.source_key)
    target_type = doc_type or document.doc_type or "auto"
    converted = convert_to_standard_markdown(document.source_filename, raw, doc_type=target_type)
    markdown_key = f"{document.workspace_id}/documents/{document.id}/normalized.md"
    storage.put_bytes(markdown_key, converted.markdown.encode("utf-8"), "text/markdown; charset=utf-8")
    document.markdown_key = markdown_key
    document.doc_type = converted.detected_doc_type
    document.page_count = converted.page_count
    from ..services.markdown_converter import _is_valid_title_candidate

    if not _is_valid_title_candidate(document.title) and _is_valid_title_candidate(converted.title):
        document.title = converted.title[:240]
    if not document.abstract and converted.abstract:
        document.abstract = converted.abstract
    await db.flush()
    return converted.markdown, converted.detected_doc_type


async def rechunk_document(
    db: AsyncSession,
    storage: ObjectStorage,
    document: Document,
    *,
    doc_type: str = "auto",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embedding_client: EmbeddingClient | None = None,
    commit: bool = True,
) -> Document:
    """Re-convert source -> standardized Markdown (+ cropped figures) and re-chunk with V3.5 strategy."""
    if not document.source_key:
        raise ValueError("该历史失败记录未保留原件，请点击「补传原件并 OCR」重新上传 PDF，或删除后重新上传")

    raw = await asyncio.to_thread(storage.get_bytes, document.source_key)
    target_type = doc_type or document.doc_type or "auto"
    converted = await asyncio.to_thread(
        convert_to_standard_markdown,
        document.source_filename,
        raw,
        doc_type=target_type,
        ocr_progress_callback=_build_ocr_progress_callback(document.id),
    )
    set_document_ocr_progress(
        document.id,
        stage="chunking",
        done_pages=converted.page_count,
        total_pages=converted.page_count,
        message="解析完成，正在结构化切片...",
    )
    markdown_key = document.markdown_key or f"{document.workspace_id}/documents/{document.id}/normalized.md"
    await asyncio.to_thread(
        storage.put_bytes,
        markdown_key,
        converted.markdown.encode("utf-8"),
        "text/markdown; charset=utf-8",
    )
    if getattr(converted, "tables", None):
        tables_key = f"{document.workspace_id}/documents/{document.id}/tables.v1.json"
        tables_payload = json.dumps(
            {"schema_version": 1, "tables": [t.to_dict() for t in converted.tables]},
            ensure_ascii=False,
        ).encode("utf-8")
        await asyncio.to_thread(
            storage.put_bytes,
            tables_key,
            tables_payload,
            "application/json; charset=utf-8",
        )
    document.markdown_key = markdown_key
    document.doc_type = converted.detected_doc_type
    document.page_count = converted.page_count
    from ..services.markdown_converter import _is_valid_title_candidate

    if not _is_valid_title_candidate(document.title) and _is_valid_title_candidate(converted.title):
        document.title = converted.title[:240]
    if converted.abstract:
        document.abstract = converted.abstract
    if converted.keywords:
        document.keywords = normalize_tags(converted.keywords)

    chunks = await asyncio.to_thread(
        chunk_standard_markdown,
        converted.markdown,
        doc_type=converted.detected_doc_type,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        min_chunk_chars=DEFAULT_MIN_CHUNK_CHARS,
        figures=converted.figures,
        formulas=converted.formulas,
        doc_title=document.title,
    )
    if not chunks:
        raise ValueError("重新切片未能生成有效片段")

    old_chunks = list(
        (
            await db.scalars(
                select(DocumentChunk)
                .where(DocumentChunk.document_id == document.id)
                .order_by(DocumentChunk.chunk_index.asc())
            )
        ).all()
    )
    old_img_keys = [c.image_key for c in old_chunks if c.image_key]
    if old_img_keys:
        try:
            storage.delete_many(old_img_keys)
        except Exception:
            pass

    await db.execute(delete(DocumentChunk).where(DocumentChunk.document_id == document.id))

    chunk_image_keys: dict[int, str] = {}
    img_uploads: list[tuple[int, str, bytes]] = []
    for ch in chunks:
        if ch.image_bytes:
            subdir = "formulas" if ch.chunk_kind == "formula" else "figures"
            prefix = "eq" if ch.chunk_kind == "formula" else "fig"
            img_key = f"{document.workspace_id}/documents/{document.id}/{subdir}/{prefix}_{ch.chunk_index}.png"
            img_uploads.append((ch.chunk_index, img_key, ch.image_bytes))
    if img_uploads:
        await asyncio.gather(
            *(
                asyncio.to_thread(storage.put_bytes, key, data, "image/png")
                for _, key, data in img_uploads
            )
        )
        for c_idx, key, _ in img_uploads:
            chunk_image_keys[c_idx] = key

    child_chunks = [c for c in chunks if c.chunk_level == "child"]
    emb_client = embedding_client or get_embedding_client()
    child_vectors: dict[int, list[float]] = {}
    embedding_model_used: str | None = None
    if emb_client.is_configured and child_chunks:
        set_document_ocr_progress(
            document.id,
            stage="embedding",
            done_pages=converted.page_count,
            total_pages=converted.page_count,
            message=f"正在为 {len(child_chunks)} 个检索片段生成向量索引...",
        )
        try:
            embed_inputs = [
                f"{format_chunk_context_header(document.title, document.year, ch.section_title, ch.page_number)}\n{ch.content}"
                for ch in child_chunks
            ]
            vectors = await emb_client.embed_texts(embed_inputs)
            if vectors is not None and len(vectors) == len(child_chunks):
                embedding_model_used = emb_client.model
                child_vectors = {ch.chunk_index: vec for ch, vec in zip(child_chunks, vectors)}
        except Exception as exc:
            logger.warning("重新切片向量化失败，降级为词法检索: %s", exc)
            child_vectors = {}

    document.doc_type = converted.detected_doc_type
    document.chunk_count = len(child_chunks) or len(chunks)
    document.embedding_model = embedding_model_used
    document.index_revision = (document.index_revision or 1) + 1
    document.ingest_job = None
    document.retry_at = None
    document.status = "ready"
    document.error_message = None

    new_chunk_rows: list[DocumentChunk] = []
    for ch in chunks:
        row = DocumentChunk(
            id=uuid.uuid4(),
            document_id=document.id,
            workspace_id=document.workspace_id,
            chunk_index=ch.chunk_index,
            page_number=ch.page_number,
            page_end=ch.page_end,
            section_title=ch.section_title,
            content=ch.content,
            token_count=ch.token_count,
            chunk_level=ch.chunk_level,
            parent_chunk_index=ch.parent_chunk_index,
            chunk_kind=ch.chunk_kind,
            heading_path=list(ch.heading_path or []),
            figure_label=ch.figure_label,
            image_key=chunk_image_keys.get(ch.chunk_index),
            embedding=child_vectors.get(ch.chunk_index) if embedding_model_used else None,
        )
        new_chunk_rows.append(row)
        db.add(row)

    # Remap KGEntity / KGRelation source_chunk_ids referencing replaced chunks so KG provenance stays live!
    new_parents = [r for r in new_chunk_rows if r.chunk_level == "parent"] or new_chunk_rows
    if old_chunks and new_parents:
        id_remap: dict[str, str] = {}
        for old_ch in old_chunks:
            op_start = old_ch.page_number if old_ch.page_number is not None else 0
            op_end = old_ch.page_end if old_ch.page_end is not None else op_start
            best_new = min(
                new_parents,
                key=lambda np: (
                    0
                    if ((np.page_number or 0) <= op_end and (np.page_end or np.page_number or 0) >= op_start)
                    else 1,
                    abs((np.page_number or 0) - op_start),
                    abs((np.chunk_index or 0) - (old_ch.chunk_index or 0)),
                ),
            )
            id_remap[str(old_ch.id)] = str(best_new.id)
        if id_remap:
            for model in (KGEntity, KGRelation):
                kg_rows = (
                    await db.scalars(select(model).where(model.workspace_id == document.workspace_id))
                ).all()
                for kg in kg_rows:
                    src_ids = [str(x) for x in (kg.source_chunk_ids or [])]
                    updated_ids = list(dict.fromkeys(id_remap.get(x, x) for x in src_ids))
                    if updated_ids != src_ids:
                        kg.source_chunk_ids = updated_ids
                        try:
                            flag_modified(kg, "source_chunk_ids")
                        except Exception:
                            pass

    if commit:
        await db.commit()
        await db.refresh(document)
    return document

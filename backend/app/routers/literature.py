import asyncio
import json
import logging
import uuid
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote

from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from ..config import settings
from ..database import SessionLocal, get_db
from ..deps import (
    can_modify_asset,
    can_view_asset,
    document_out,
    initial_review_status_for_role,
    normalize_tags,
    require_editable_membership,
    require_membership,
    validate_project_in_workspace,
)
from ..llm import LLMNotConfiguredError, get_llm_client
from ..models import (
    Document,
    DocumentChunk,
    LiteratureMessage,
    LiteratureSession,
    User,
    WorkspaceRole,
)
from ..rag.ingestion import (
    DuplicateDocumentError,
    compute_content_sha256,
    enqueue_document,
    find_duplicate_document,
    format_duplicate_document_message,
)
from ..rag.parsing import DOCUMENT_MEDIA_TYPES, SUPPORTED_DOCUMENT_EXTENSIONS
from ..rag.scope import (
    ScopeConflictError,
    ScopeUnavailableError,
    filter_authorized_history,
    history_payload,
    resolve_literature_scope,
    snapshot_still_visible,
)
from ..schemas import (
    AnalysisSnapshotMetaOut,
    CooccurrenceNetworkOut,
    DocumentChunkOut,
    DocumentMarkdownOut,
    DocumentOut,
    DocumentPatch,
    DocumentRechunkRequest,
    GraphInsightOut,
    GraphInsightRequest,
    KGBuildRequest,
    KGBuildStatusOut,
    KGRefineRequest,
    KGRefineResultOut,
    KnowledgeGraphOut,
    LiteratureAskRequest,
    LiteratureAskResponse,
    LiteratureCitation,
    LiteratureMessageOut,
    LiteratureSearchRequest,
    LiteratureSessionAskRequest,
    LiteratureSessionCreate,
    LiteratureSessionDetailOut,
    LiteratureSessionOut,
    LiteratureSessionPatch,
    TopicChordDiagramOut,
    TopicChordPolishRequest,
    TopicChordPolishResponse,
)
from ..security import get_current_user
from ..services.analysis_snapshots import (
    compute_corpus_fingerprint,
    get_snapshot_by_scope,
    load_analysis_documents,
    make_scope_key,
    save_snapshot,
)
from ..services.background_runs import get_background_run, start_background_sse, subscribe_sse
from ..services.bibliometrics import build_workspace_cooccurrence_network
from ..services.knowledge_graph import (
    get_kg_build_status,
    get_workspace_knowledge_graph,
    start_kg_build_task,
)
from ..services.literature import (
    DocumentTooLargeError,
    _build_unconfigured_llm_fallback,
    answer_literature_question,
    citation_check_node,
    ensure_document_markdown,
    ingest_document,
    prepare_literature_qa,
    rechunk_document,
    search_literature_chunks,
)
from ..services.ocr_engine import inspect_pdf_ocr_pages
from ..services.topic_chord import (
    build_workspace_topic_chord_diagram,
    refine_topic_titles_with_llm,
)
from ..storage import ObjectStorage, get_storage
from ..telemetry import measure

logger = logging.getLogger(__name__)
router = APIRouter()


def _parse_optional_year(raw: str | None) -> int | None:
    if raw is None or not raw.strip():
        return None
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail="年份必须是 1900 到 2100 之间的整数") from exc
    if not (1900 <= value <= 2100):
        raise HTTPException(status_code=422, detail="年份必须是 1900 到 2100 之间的整数")
    return value


def _parse_optional_uuid(raw: str | None, field_name: str) -> uuid.UUID | None:
    if raw is None or not raw.strip():
        return None
    try:
        return uuid.UUID(raw.strip())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"{field_name} 不是有效的 UUID") from exc


@router.get("/workspaces/{workspace_id}/documents", response_model=list[DocumentOut])
async def list_documents(
    workspace_id: uuid.UUID,
    query: str | None = None,
    project_id: uuid.UUID | None = None,
    review_status: str | None = None,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[DocumentOut]:
    membership = await require_membership(db, workspace_id, user.id)
    statement = (
        select(Document)
        .options(selectinload(Document.owner), selectinload(Document.project))
        .where(Document.workspace_id == workspace_id)
        .order_by(Document.created_at.desc())
    )
    if membership.role != WorkspaceRole.owner:
        statement = statement.where(
            or_(Document.review_status == "approved", Document.owner_id == user.id)
        )
    if review_status:
        statement = statement.where(Document.review_status == review_status)
    if project_id is not None:
        statement = statement.where(Document.project_id == project_id)
    if query and query.strip():
        pattern = f"%{query.strip()}%"
        statement = statement.where(
            or_(
                Document.title.ilike(pattern),
                Document.authors.ilike(pattern),
                Document.abstract.ilike(pattern),
                Document.source_filename.ilike(pattern),
            )
        )
    documents = (await db.scalars(statement)).all()
    return [document_out(doc) for doc in documents]


@router.post("/workspaces/{workspace_id}/documents", response_model=DocumentOut, status_code=201)
async def upload_document(
    workspace_id: uuid.UUID,
    file: UploadFile = File(...),
    title: str | None = Form(None),
    authors: str | None = Form(None),
    year: str | None = Form(None),
    project_id: str | None = Form(None),
    tags: str = Form(""),
    doc_type: str = Form("auto"),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    storage: ObjectStorage = Depends(get_storage),
) -> DocumentOut:
    membership = await require_editable_membership(db, workspace_id, user.id)
    parsed_year = _parse_optional_year(year)
    parsed_project_id = _parse_optional_uuid(project_id, "project_id")

    content = await file.read()
    if len(content) > settings.max_document_mb * 1024 * 1024:
        raise HTTPException(
            status_code=413, detail=f"文献文件不能超过 {settings.max_document_mb} MB"
        )

    filename = file.filename or "document.txt"
    try:
        document = await ingest_document(
            db,
            storage,
            workspace_id=workspace_id,
            owner=user,
            filename=filename,
            content=content,
            title=title,
            authors=authors,
            year=parsed_year,
            project_id=parsed_project_id,
            tags=normalize_tags(tags),
            doc_type=doc_type,
            review_status=initial_review_status_for_role(membership.role),
            background_ocr_threshold=2,
            async_ingest=True,
        )
    except DocumentTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except DuplicateDocumentError as exc:
        existing = exc.existing_document
        if existing is not None and not can_view_asset(membership, existing.owner_id, existing.review_status):
            raise HTTPException(status_code=409, detail="该文件暂无法入库，请联系管理员") from exc
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return document_out(document)


@router.get("/documents/{document_id}", response_model=DocumentOut)
async def get_document_detail(
    document_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> DocumentOut:
    document = await db.scalar(
        select(Document)
        .options(selectinload(Document.owner), selectinload(Document.project))
        .where(Document.id == document_id)
    )
    if not document:
        raise HTTPException(status_code=404, detail="文献不存在")
    membership = await require_membership(db, document.workspace_id, user.id)
    if not can_view_asset(membership, document.owner_id, document.review_status):
        raise HTTPException(status_code=403, detail="该文献尚未通过管理员审核")
    return document_out(document)


@router.patch("/documents/{document_id}", response_model=DocumentOut)
async def patch_document(
    payload: DocumentPatch,
    document_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> DocumentOut:
    document = await db.scalar(
        select(Document)
        .options(selectinload(Document.owner), selectinload(Document.project))
        .where(Document.id == document_id)
    )
    if not document:
        raise HTTPException(status_code=404, detail="文献不存在")
    membership = await require_editable_membership(db, document.workspace_id, user.id)
    if not can_modify_asset(membership, document.owner_id):
        raise HTTPException(status_code=403, detail="只能修改自己上传的文献，或由工作室管理员修改")

    updates = payload.model_dump(exclude_unset=True)
    if "project_id" in updates:
        project = await validate_project_in_workspace(
            db, document.workspace_id, updates["project_id"], expected_scope="literature"
        )
        document.project = project
    if "tags" in updates and updates["tags"] is not None:
        updates["tags"] = normalize_tags(updates["tags"])
    if "keywords" in updates and updates["keywords"] is not None:
        updates["keywords"] = normalize_tags(updates["keywords"])
    for key, value in updates.items():
        setattr(document, key, value)

    await db.commit()
    document = await db.scalar(
        select(Document)
        .options(selectinload(Document.owner), selectinload(Document.project))
        .where(Document.id == document_id)
    )
    assert document is not None
    return document_out(document)


@router.delete("/documents/{document_id}", status_code=204)
async def delete_document(
    document_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    storage: ObjectStorage = Depends(get_storage),
) -> None:
    document = await db.scalar(select(Document).where(Document.id == document_id).with_for_update())
    if not document:
        raise HTTPException(status_code=404, detail="文献不存在")
    membership = await require_editable_membership(db, document.workspace_id, user.id)
    if not can_modify_asset(membership, document.owner_id):
        raise HTTPException(status_code=403, detail="只能删除自己上传的文献，或由工作室管理员删除")
    figure_keys = (
        await db.scalars(
            select(DocumentChunk.image_key).where(
                DocumentChunk.document_id == document.id,
                DocumentChunk.image_key.is_not(None),
            )
        )
    ).all()
    storage.delete_many([document.source_key or "", document.markdown_key or "", *[k for k in figure_keys if k]])
    await db.delete(document)
    await db.commit()


@router.get("/documents/{document_id}/download")
async def download_document(
    document_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    storage: ObjectStorage = Depends(get_storage),
) -> StreamingResponse:
    document = await db.scalar(select(Document).where(Document.id == document_id))
    if not document or not document.source_key:
        raise HTTPException(status_code=404, detail="文献源文件不存在")
    membership = await require_membership(db, document.workspace_id, user.id)
    if not can_view_asset(membership, document.owner_id, document.review_status):
        raise HTTPException(status_code=403, detail="该文献尚未通过管理员审核")
    headers = {
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(document.source_filename)}"
    }
    return StreamingResponse(
        storage.stream(document.source_key),
        media_type=document.media_type or "application/octet-stream",
        headers=headers,
    )


@router.get("/documents/{document_id}/preview")
async def preview_document(
    document_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    storage: ObjectStorage = Depends(get_storage),
) -> StreamingResponse:
    document = await db.scalar(select(Document).where(Document.id == document_id))
    if not document or not document.source_key:
        raise HTTPException(status_code=404, detail="文献源文件不存在")
    membership = await require_membership(db, document.workspace_id, user.id)
    if not can_view_asset(membership, document.owner_id, document.review_status):
        raise HTTPException(status_code=403, detail="该文献尚未通过管理员审核")
    headers = {
        "Content-Disposition": f"inline; filename*=UTF-8''{quote(document.source_filename)}",
        "Cache-Control": "private, max-age=3600",
    }
    return StreamingResponse(
        storage.stream(document.source_key),
        media_type=document.media_type or "application/octet-stream",
        headers=headers,
    )


@router.get("/documents/{document_id}/markdown", response_model=DocumentMarkdownOut)
async def get_document_markdown(
    document_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    storage: ObjectStorage = Depends(get_storage),
) -> DocumentMarkdownOut:
    document = await db.scalar(select(Document).where(Document.id == document_id))
    if not document:
        raise HTTPException(status_code=404, detail="文献不存在")
    membership = await require_membership(db, document.workspace_id, user.id)
    if not can_view_asset(membership, document.owner_id, document.review_status):
        raise HTTPException(status_code=403, detail="该文献尚未通过管理员审核")
    if document.status != "ready":
        raise HTTPException(status_code=409, detail="文献尚未就绪")
    try:
        markdown_text, resolved_type = await ensure_document_markdown(db, storage, document)
        await db.commit()
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return DocumentMarkdownOut(
        document_id=document.id,
        title=document.title,
        doc_type=resolved_type,
        page_count=document.page_count,
        chunk_count=document.chunk_count,
        markdown=markdown_text,
    )


@router.get("/documents/{document_id}/chunks", response_model=list[DocumentChunkOut])
async def list_document_chunks(
    document_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[DocumentChunkOut]:
    document = await db.scalar(select(Document).where(Document.id == document_id))
    if not document:
        raise HTTPException(status_code=404, detail="文献不存在")
    membership = await require_membership(db, document.workspace_id, user.id)
    if not can_view_asset(membership, document.owner_id, document.review_status):
        raise HTTPException(status_code=403, detail="该文献尚未通过管理员审核")
    if document.status != "ready":
        raise HTTPException(status_code=409, detail="文献尚未就绪")
    chunks = (
        await db.scalars(
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document.id)
            .order_by(DocumentChunk.chunk_index.asc())
        )
    ).all()
    return [
        DocumentChunkOut(
            id=ch.id,
            chunk_index=ch.chunk_index,
            page_number=ch.page_number,
            section_title=ch.section_title,
            token_count=ch.token_count,
            char_count=len(ch.content or ""),
            content=ch.content,
            chunk_level=ch.chunk_level or "child",
            parent_chunk_index=ch.parent_chunk_index,
            chunk_kind=ch.chunk_kind or "section",
            heading_path=list(ch.heading_path or []),
            page_end=ch.page_end,
            figure_label=ch.figure_label,
            has_figure_image=bool(ch.image_key),
        )
        for ch in chunks
    ]


@router.get("/documents/{document_id}/figures/{chunk_id}")
async def get_document_figure_image(
    document_id: uuid.UUID,
    chunk_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    storage: ObjectStorage = Depends(get_storage),
) -> StreamingResponse:
    document = await db.scalar(select(Document).where(Document.id == document_id))
    if not document:
        raise HTTPException(status_code=404, detail="文献不存在")
    membership = await require_membership(db, document.workspace_id, user.id)
    if not can_view_asset(membership, document.owner_id, document.review_status):
        raise HTTPException(status_code=403, detail="该文献尚未通过管理员审核")
    if document.status != "ready":
        raise HTTPException(status_code=409, detail="文献尚未就绪")
    chunk = await db.scalar(
        select(DocumentChunk).where(
            DocumentChunk.id == chunk_id,
            DocumentChunk.document_id == document.id,
        )
    )
    if not chunk or not chunk.image_key:
        raise HTTPException(status_code=404, detail="插图不存在")
    return StreamingResponse(
        storage.stream(chunk.image_key),
        media_type="image/png",
        headers={"Cache-Control": "private, no-store"},
    )


@router.post("/documents/{document_id}/rechunk", response_model=DocumentOut)
async def rechunk_document_route(
    document_id: uuid.UUID,
    payload: DocumentRechunkRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    storage: ObjectStorage = Depends(get_storage),
) -> DocumentOut:
    document = await db.scalar(
        select(Document)
        .options(selectinload(Document.owner), selectinload(Document.project))
        .where(Document.id == document_id)
        .with_for_update()
    )
    if not document:
        raise HTTPException(status_code=404, detail="文献不存在")
    membership = await require_editable_membership(db, document.workspace_id, user.id)
    if not can_modify_asset(membership, document.owner_id):
        raise HTTPException(status_code=403, detail="只能重新切片自己上传的文献，或由工作室管理员操作")
    if document.status == "processing":
        raise HTTPException(status_code=409, detail="文献正在解析，请等待处理完成")
    if not document.source_key:
        raise HTTPException(
            status_code=422,
            detail="该历史失败记录未保留原件，请点击「补传原件并 OCR」重新上传 PDF，或删除后重新上传",
        )

    suffix = Path(document.source_filename or "").suffix.lower()
    if suffix == ".pdf":
        try:
            raw = storage.get_bytes(document.source_key)
            total_pages, scanned_pages = await asyncio.to_thread(inspect_pdf_ocr_pages, raw)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"读取原 PDF 失败：{exc}") from exc
        if len(scanned_pages) > 2 or (document.status == "failed" and len(scanned_pages) >= 1):
            document.page_count = total_pages
            document.status = "processing"
            document.error_message = None
            enqueue_document(
                document,
                doc_type=payload.doc_type,
                chunk_size=payload.chunk_size,
                chunk_overlap=payload.chunk_overlap,
                scanned_page_count=len(scanned_pages),
            )
            await db.commit()
            document = await db.scalar(
                select(Document)
                .options(selectinload(Document.owner), selectinload(Document.project))
                .where(Document.id == document_id)
            )
            assert document is not None
            return document_out(document)

    try:
        await rechunk_document(
            db,
            storage,
            document,
            doc_type=payload.doc_type,
            chunk_size=payload.chunk_size,
            chunk_overlap=payload.chunk_overlap,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    document = await db.scalar(
        select(Document)
        .options(selectinload(Document.owner), selectinload(Document.project))
        .where(Document.id == document_id)
    )
    assert document is not None
    return document_out(document)


@router.post("/documents/{document_id}/replace-source", response_model=DocumentOut)
async def replace_document_source(
    document_id: uuid.UUID,
    file: UploadFile = File(...),
    doc_type: str = Form("auto"),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    storage: ObjectStorage = Depends(get_storage),
) -> DocumentOut:
    document = await db.scalar(
        select(Document)
        .options(selectinload(Document.owner), selectinload(Document.project))
        .where(Document.id == document_id)
        .with_for_update()
    )
    if not document:
        raise HTTPException(status_code=404, detail="文献不存在")
    membership = await require_editable_membership(db, document.workspace_id, user.id)
    if not can_modify_asset(membership, document.owner_id):
        raise HTTPException(status_code=403, detail="只能替换自己上传的文献原件，或由工作室管理员操作")
    if document.status == "processing":
        raise HTTPException(status_code=409, detail="文献正在解析，请等待处理完成")

    content = await file.read()
    if len(content) > settings.max_document_mb * 1024 * 1024:
        raise HTTPException(
            status_code=413, detail=f"文献文件不能超过 {settings.max_document_mb} MB"
        )
    filename = file.filename or document.source_filename or "document.pdf"
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_DOCUMENT_EXTENSIONS:
        raise HTTPException(
            status_code=422,
            detail="不支持的文献格式，目前支持 PDF (.pdf)、Word (.docx)、Markdown (.md) 和纯文本 (.txt)",
        )

    content_hash = compute_content_sha256(content)
    duplicate = await find_duplicate_document(
        db,
        storage,
        workspace_id=document.workspace_id,
        content_sha256=content_hash,
        size_bytes=len(content),
        exclude_document_id=document.id,
    )
    if duplicate is not None:
        await db.commit()
        if not can_view_asset(membership, duplicate.owner_id, duplicate.review_status):
            raise HTTPException(status_code=409, detail="该文件暂无法入库，请联系管理员")
        raise HTTPException(status_code=409, detail=format_duplicate_document_message(duplicate))

    resolved_type = doc_type if doc_type in {"auto", "report", "paper", "policy", "standard", "general"} else "auto"
    if suffix == ".pdf":
        try:
            total_pages, scanned_pages = await asyncio.to_thread(inspect_pdf_ocr_pages, content)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"PDF 文件损坏或无法打开：{exc}") from exc
    source_key = f"{document.workspace_id}/documents/{document.id}/source{suffix}"
    media_type = DOCUMENT_MEDIA_TYPES[suffix]
    await asyncio.to_thread(storage.put_bytes, source_key, content, media_type)
    document.source_key = source_key
    document.source_filename = filename
    document.content_sha256 = content_hash
    if document.review_status != "approved" or document.reviewed_by is not None:
        # Do not silently reinstate rejected content or transfer a manual approval
        # to a different source file. Keep the existing immediate-share policy otherwise.
        document.review_status = "pending_review"
        document.reviewed_at = None
        document.reviewed_by = None
        document.review_note = None
    document.media_type = media_type
    document.size_bytes = len(content)
    document.status = "processing"
    document.error_message = None

    if suffix == ".pdf":
        if len(scanned_pages) >= 1:
            document.page_count = total_pages
            enqueue_document(
                document,
                doc_type=resolved_type,
                scanned_page_count=len(scanned_pages),
            )
            await db.commit()
            document = await db.scalar(
                select(Document)
                .options(selectinload(Document.owner), selectinload(Document.project))
                .where(Document.id == document_id)
            )
            assert document is not None
            return document_out(document)

    await db.flush()
    try:
        await rechunk_document(db, storage, document, doc_type=resolved_type)
    except ValueError as exc:
        document.status = "failed"
        document.error_message = str(exc)[:4000]
        await db.commit()
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    document = await db.scalar(
        select(Document)
        .options(selectinload(Document.owner), selectinload(Document.project))
        .where(Document.id == document_id)
    )
    assert document is not None
    return document_out(document)


@router.post(
    "/workspaces/{workspace_id}/literature/search",
    response_model=list[LiteratureCitation],
)
async def search_literature(
    workspace_id: uuid.UUID,
    payload: LiteratureSearchRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[LiteratureCitation]:
    membership = await require_membership(db, workspace_id, user.id)
    if payload.project_id is not None:
        await validate_project_in_workspace(
            db, workspace_id, payload.project_id, expected_scope="literature"
        )
    resolved_scope_ids = payload.scope_doc_ids
    if payload.scope_doc_ids:
        try:
            resolved = await resolve_literature_scope(
                db,
                workspace_id,
                viewer_user_id=user.id,
                include_unapproved=membership.role == WorkspaceRole.owner,
                project_id=payload.project_id,
                scope_mode="selected",
                requested_doc_ids=payload.scope_doc_ids,
            )
            resolved_scope_ids = resolved.effective_doc_ids
        except (ScopeUnavailableError, ScopeConflictError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    citations, _mode = await search_literature_chunks(
        db,
        workspace_id,
        payload.query,
        project_id=payload.project_id,
        scope_doc_ids=resolved_scope_ids,
        top_k=payload.top_k,
        viewer_user_id=user.id,
        include_unapproved=membership.role == WorkspaceRole.owner,
    )
    return citations


@router.post(
    "/workspaces/{workspace_id}/literature/ask",
    response_model=LiteratureAskResponse,
)
async def ask_literature(
    workspace_id: uuid.UUID,
    payload: LiteratureAskRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> LiteratureAskResponse:
    membership = await require_membership(db, workspace_id, user.id)
    if payload.project_id is not None:
        await validate_project_in_workspace(
            db, workspace_id, payload.project_id, expected_scope="literature"
        )
    resolved_scope_ids = payload.scope_doc_ids
    if payload.scope_doc_ids:
        try:
            resolved = await resolve_literature_scope(
                db,
                workspace_id,
                viewer_user_id=user.id,
                include_unapproved=membership.role == WorkspaceRole.owner,
                project_id=payload.project_id,
                scope_mode="selected",
                requested_doc_ids=payload.scope_doc_ids,
            )
            resolved_scope_ids = resolved.effective_doc_ids
        except (ScopeUnavailableError, ScopeConflictError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    with measure("ask") as trace:
        result = await answer_literature_question(
            db,
            workspace_id,
            payload.question,
            project_id=payload.project_id,
            scope_doc_ids=resolved_scope_ids,
            top_k=payload.top_k,
            viewer_user_id=user.id,
            include_unapproved=membership.role == WorkspaceRole.owner,
            use_agentic_rag=True,
        )
        trace.status = result.answer_status or "unknown"
        return result


def _format_sse(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False, default=str)}\n\n"


def _session_out(session: LiteratureSession, message_count: int = 0) -> LiteratureSessionOut:
    return LiteratureSessionOut(
        id=session.id,
        workspace_id=session.workspace_id,
        user_id=session.user_id,
        title=session.title,
        scope_doc_ids=[str(x) for x in (session.scope_doc_ids or [])],
        created_at=session.created_at,
        updated_at=session.updated_at,
        message_count=message_count,
    )


@router.get(
    "/workspaces/{workspace_id}/literature/sessions",
    response_model=list[LiteratureSessionOut],
)
async def list_literature_sessions(
    workspace_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[LiteratureSessionOut]:
    await require_membership(db, workspace_id, user.id)
    sessions = (
        await db.scalars(
            select(LiteratureSession)
            .where(
                LiteratureSession.workspace_id == workspace_id,
                LiteratureSession.user_id == user.id,
            )
            .order_by(LiteratureSession.updated_at.desc())
        )
    ).all()
    if not sessions:
        return []
    session_ids = [s.id for s in sessions]
    count_rows = (
        await db.execute(
            select(LiteratureMessage.session_id, func.count(LiteratureMessage.id))
            .where(LiteratureMessage.session_id.in_(session_ids))
            .group_by(LiteratureMessage.session_id)
        )
    ).all()
    counts = {sid: int(cnt) for sid, cnt in count_rows}
    return [_session_out(s, counts.get(s.id, 0)) for s in sessions]


@router.post(
    "/workspaces/{workspace_id}/literature/sessions",
    response_model=LiteratureSessionOut,
    status_code=201,
)
async def create_literature_session(
    workspace_id: uuid.UUID,
    payload: LiteratureSessionCreate = Body(default_factory=LiteratureSessionCreate),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> LiteratureSessionOut:
    await require_membership(db, workspace_id, user.id)
    session = LiteratureSession(
        workspace_id=workspace_id,
        user_id=user.id,
        title=(payload.title or "").strip() or "新的文献问答",
        scope_doc_ids=[str(d) for d in (payload.scope_doc_ids or [])],
    )
    db.add(session)
    await db.commit()
    await db.refresh(session)
    return _session_out(session, 0)


@router.get(
    "/literature/sessions/{session_id}",
    response_model=LiteratureSessionDetailOut,
)
async def get_literature_session(
    session_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> LiteratureSessionDetailOut:
    session = await db.scalar(
        select(LiteratureSession)
        .options(selectinload(LiteratureSession.messages))
        .where(LiteratureSession.id == session_id)
    )
    if not session or session.user_id != user.id:
        raise HTTPException(status_code=404, detail="文献问答会话不存在")
    membership = await require_membership(db, session.workspace_id, user.id)
    current = await resolve_literature_scope(
        db, session.workspace_id, viewer_user_id=user.id,
        include_unapproved=membership.role == WorkspaceRole.owner,
    )
    legacy_ids = set()
    for m in session.messages:
        if m.verification is not None:
            continue
        for item in [*(m.citations or []), *(m.evidence or [])]:
            if isinstance(item, dict) and str(item.get("document_id")) in current.doc_versions:
                try:
                    legacy_ids.add(uuid.UUID(str(item.get("chunk_id"))))
                except ValueError:
                    continue
    live_chunks: set[tuple[str, str]] = set()
    if legacy_ids:
        rows = (await db.execute(
            select(DocumentChunk.document_id, DocumentChunk.id).where(
                DocumentChunk.workspace_id == session.workspace_id, DocumentChunk.id.in_(legacy_ids)
            )
        )).all()
        live_chunks = {(str(d), str(c)) for d, c in rows}
    messages = [
        LiteratureMessageOut(
            id=m.id, session_id=m.session_id, role=m.role, created_at=m.created_at,
            **history_payload(m, current, live_chunks),
        ) for m in session.messages
    ]
    return LiteratureSessionDetailOut(
        id=session.id,
        workspace_id=session.workspace_id,
        user_id=session.user_id,
        title=session.title,
        scope_doc_ids=[str(x) for x in (session.scope_doc_ids or [])],
        created_at=session.created_at,
        updated_at=session.updated_at,
        message_count=len(messages),
        messages=messages,
    )


@router.patch(
    "/literature/sessions/{session_id}",
    response_model=LiteratureSessionOut,
)
async def patch_literature_session(
    session_id: uuid.UUID,
    payload: LiteratureSessionPatch,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> LiteratureSessionOut:
    session = await db.scalar(select(LiteratureSession).where(LiteratureSession.id == session_id))
    if not session or session.user_id != user.id:
        raise HTTPException(status_code=404, detail="文献问答会话不存在")
    await require_membership(db, session.workspace_id, user.id)
    if payload.title is not None:
        session.title = payload.title.strip() or session.title
    if payload.scope_doc_ids is not None:
        session.scope_doc_ids = [str(d) for d in payload.scope_doc_ids]
    session.updated_at = datetime.now(UTC)
    await db.commit()
    await db.refresh(session)
    msg_count = int(
        await db.scalar(
            select(func.count(LiteratureMessage.id)).where(LiteratureMessage.session_id == session.id)
        )
        or 0
    )
    return _session_out(session, msg_count)


@router.delete("/literature/sessions/{session_id}", status_code=204)
async def delete_literature_session(
    session_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    session = await db.scalar(select(LiteratureSession).where(LiteratureSession.id == session_id))
    if not session or session.user_id != user.id:
        raise HTTPException(status_code=404, detail="文献问答会话不存在")
    await require_membership(db, session.workspace_id, user.id)
    await db.delete(session)
    await db.commit()


@router.post("/literature/sessions/{session_id}/ask/stream")
async def ask_literature_session_stream(
    session_id: uuid.UUID,
    payload: LiteratureSessionAskRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    session = await db.scalar(
        select(LiteratureSession)
        .options(selectinload(LiteratureSession.messages))
        .where(LiteratureSession.id == session_id)
    )
    if not session or session.user_id != user.id:
        raise HTTPException(status_code=404, detail="文献问答会话不存在")
    membership = await require_membership(db, session.workspace_id, user.id)
    if payload.project_id is not None:
        await validate_project_in_workspace(
            db, session.workspace_id, payload.project_id, expected_scope="literature"
        )

    try:
        resolved_scope = await resolve_literature_scope(
            db,
            session.workspace_id,
            viewer_user_id=user.id,
            include_unapproved=membership.role == WorkspaceRole.owner,
            project_id=payload.project_id,
            scope_mode=payload.scope_mode,
            requested_doc_ids=payload.scope_doc_ids,
            session_doc_ids=session.scope_doc_ids,
        )
    except (ScopeUnavailableError, ScopeConflictError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    effective_scope: list[uuid.UUID] | None = (
        resolved_scope.effective_doc_ids if resolved_scope.scope_mode == "selected" else None
    )
    scope_snapshot = resolved_scope.to_snapshot()
    if payload.scope_doc_ids is not None:
        session.scope_doc_ids = [str(d) for d in resolved_scope.requested_doc_ids]
    elif payload.scope_mode == "all":
        session.scope_doc_ids = []

    raw_history = [
        {
            "role": m.role,
            "content": (m.rewritten_query if m.role == "user" and m.scope_snapshot else None) or m.content,
            "citations": list(m.citations or []),
            "scope_snapshot": m.scope_snapshot,
        }
        for m in session.messages
        if m.role in {"user", "assistant"} and m.content
    ]
    history = filter_authorized_history(
        raw_history,
        current_scope_snapshot=scope_snapshot,
        visible_doc_ids=resolved_scope.effective_doc_ids,
    )

    async def event_stream():
        async with SessionLocal() as bg_db:
            bg_session = await bg_db.scalar(
                select(LiteratureSession).where(LiteratureSession.id == session_id)
            )
            if not bg_session:
                yield _format_sse("error", {"message": "问答会话已不存在"})
                return
            current_member = await require_membership(bg_db, bg_session.workspace_id, user.id)
            current_scope = await resolve_literature_scope(
                bg_db, bg_session.workspace_id, viewer_user_id=user.id,
                include_unapproved=current_member.role == WorkspaceRole.owner,
                project_id=payload.project_id,
            )
            if not snapshot_still_visible(scope_snapshot, current_scope):
                yield _format_sse("error", {"message": "文献范围已变更，请重新提问"})
                return
            bg_session.scope_doc_ids = [str(d) for d in (effective_scope or [])]

            client = get_llm_client()
            prepared = await prepare_literature_qa(
                db=bg_db,
                workspace_id=bg_session.workspace_id,
                question=payload.question,
                history_messages=history,
                project_id=payload.project_id,
                scope_doc_ids=effective_scope,
                top_k=payload.top_k,
                llm_client=client,
                viewer_user_id=user.id,
                include_unapproved=current_member.role == WorkspaceRole.owner,
            )

            if any(c.document_version != current_scope.doc_versions.get(str(c.document_id))
                   for c in prepared.citations):
                yield _format_sse("error", {"message": "证据版本已变更，请重新提问"})
                return
            serialized_citations = [c.model_dump(mode="json") for c in prepared.citations]
            yield _format_sse(
                "retrieval",
                {
                    "citations": serialized_citations,
                    "graph_context": prepared.graph_context,
                    "rewritten_query": prepared.rewritten_query,
                    "retrieval_mode": prepared.retrieval_mode,
                },
            )

            answer_parts: list[str] = []
            if prepared.fallback_answer is not None:
                answer_parts.append(prepared.fallback_answer)
                yield _format_sse("delta", {"delta": prepared.fallback_answer})
            else:
                try:
                    async for ev_type, ev_val in client.stream_chat(
                        messages=prepared.messages,
                        temperature=0.1,
                    ):
                        if ev_type == "delta" and isinstance(ev_val, str):
                            answer_parts.append(ev_val)
                            yield _format_sse("delta", {"delta": ev_val})
                except LLMNotConfiguredError:
                    fallback = _build_unconfigured_llm_fallback(
                        prepared.citations, prepared.retrieval_mode
                    )
                    prepared.answer_status = "extracts_only"
                    answer_parts = [fallback.answer]
                    yield _format_sse("delta", {"delta": fallback.answer})
                except Exception:
                    yield _format_sse("error", {"message": "回答生成中断，请稍后重试。"})
                    return

            final_answer = "".join(answer_parts).strip()
            if not final_answer:
                yield _format_sse("error", {"message": "模型没有返回回答，请稍后重试。"})
                return
            check_out = citation_check_node({
                "answer": final_answer,
                "citations": prepared.citations,
                "evidence_bundle": prepared.evidence_bundle,
                "answer_status": prepared.answer_status or "answer",
            })
            issues = check_out["citation_issues"]
            answer_status = check_out.get("answer_status") or prepared.answer_status or "answer"
            claims = check_out.get("claims") or []
            evidence = check_out.get("evidence") or []
            missing_slots = check_out.get("missing_slots") or list(prepared.missing_slots or [])

            yield _format_sse(
                "verification",
                {
                    "answer_status": answer_status,
                    "claims": claims,
                    "evidence": evidence,
                    "missing_slots": missing_slots,
                    "citation_issues": issues,
                },
            )

            member = await require_membership(bg_db, bg_session.workspace_id, user.id)
            final_scope = await resolve_literature_scope(
                bg_db, bg_session.workspace_id, project_id=payload.project_id,
                viewer_user_id=user.id, include_unapproved=member.role == WorkspaceRole.owner,
            )
            if not snapshot_still_visible(scope_snapshot, final_scope):
                yield _format_sse("error", {"message": "证据已变更，本次回答未保存"})
                return
            user_msg = LiteratureMessage(
                session_id=bg_session.id,
                role="user",
                content=payload.question.strip(),
                rewritten_query=prepared.rewritten_query,
                scope_snapshot=scope_snapshot,
            )
            assistant_msg = LiteratureMessage(
                session_id=bg_session.id,
                role="assistant",
                content=final_answer,
                rewritten_query=prepared.rewritten_query,
                citations=serialized_citations,
                graph_context=prepared.graph_context,
                scope_snapshot=scope_snapshot,
                answer_status=answer_status,
                evidence=evidence,
                verification={"citation_issues": issues, "missing_slots": missing_slots},
            )
            bg_db.add(user_msg)
            bg_db.add(assistant_msg)

            if bg_session.title in {"新的文献问答", "", "未命名对话"}:
                clean_title = " ".join(payload.question.strip().split())
                bg_session.title = (clean_title[:34] + "…") if len(clean_title) > 35 else clean_title
            bg_session.updated_at = datetime.now(UTC)
            await bg_db.commit()
            await bg_db.refresh(assistant_msg)

            yield _format_sse(
                "done",
                {
                    "message_id": str(assistant_msg.id),
                    "citation_issues": issues,
                    "answer_status": answer_status,
                    "claims": claims,
                    "evidence": evidence,
                    "missing_slots": missing_slots,
                    "session_id": str(bg_session.id),
                    "session_title": bg_session.title,
                    "rewritten_query": prepared.rewritten_query,
                    "retrieval_mode": prepared.retrieval_mode,
                },
            )

    async def measured_stream():
        with measure("stream") as trace:
            try:
                async for frame in event_stream():
                    if frame.startswith("event: delta"):
                        trace.mark("first_delta")
                    elif frame.startswith("event: done"):
                        trace.status = json.loads(frame.split("data: ", 1)[1])["answer_status"]
                    yield frame
            except Exception as exc:
                logger.error("Literature stream failed: %s", type(exc).__name__)
                yield _format_sse("error", {"message": "回答未完成，请稍后重试"})

    existing = get_background_run(f"lit:{session_id}")
    if existing and not existing.done:
        raise HTTPException(status_code=409, detail="本会话正在生成回答，请稍后再试")
    run = start_background_sse(f"lit:{session_id}", measured_stream, scope_snapshot=scope_snapshot)
    return StreamingResponse(
        subscribe_sse(run),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/literature/sessions/{session_id}/active-run")
async def get_literature_active_run(
    session_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict[str, object]:
    session = await db.scalar(select(LiteratureSession).where(LiteratureSession.id == session_id))
    if not session or session.user_id != user.id:
        raise HTTPException(status_code=404, detail="文献问答会话不存在")
    await require_membership(db, session.workspace_id, user.id)
    run = get_background_run(f"lit:{session_id}")
    return {
        "session_id": str(session_id),
        "running": bool(run and not run.done),
        "done": bool(run.done) if run else True,
        "event_count": len(run.frames) if run else 0,
    }


@router.get("/literature/sessions/{session_id}/active-run/stream")
async def stream_literature_active_run(
    session_id: uuid.UUID,
    from_index: int = 0,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> StreamingResponse:
    session = await db.scalar(select(LiteratureSession).where(LiteratureSession.id == session_id))
    if not session or session.user_id != user.id:
        raise HTTPException(status_code=404, detail="文献问答会话不存在")
    member = await require_membership(db, session.workspace_id, user.id)
    run = get_background_run(f"lit:{session_id}")
    if not run:
        raise HTTPException(status_code=404, detail="当前文献会话没有运行中的后台任务")
    current = await resolve_literature_scope(
        db, session.workspace_id, viewer_user_id=user.id,
        include_unapproved=member.role == WorkspaceRole.owner,
    )
    if not snapshot_still_visible(run.scope_snapshot, current):
        raise HTTPException(status_code=409, detail="文献范围已变更，请重新提问")
    return StreamingResponse(
        subscribe_sse(run, from_index=from_index),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def _parse_id_csv(raw: str | None) -> set[str] | None:
    if not raw or not raw.strip():
        return None
    items = {part.strip() for part in raw.split(",") if part.strip()}
    return items or None


async def _analysis_state(db, workspace_id, user, project_id, excluded, *, include_kg=False):
    membership = await require_membership(db, workspace_id, user.id)
    await validate_project_in_workspace(db, workspace_id, project_id, expected_scope="literature")
    visibility = {
        "viewer_user_id": user.id,
        "include_unapproved": membership.role == WorkspaceRole.owner,
        "project_id": project_id,
        "exclude_doc_ids": excluded,
    }
    documents = await load_analysis_documents(db, workspace_id, **visibility)
    doc_ids = [doc.id for doc in documents]
    scope_key = make_scope_key(project_id, excluded, viewer_user_id=user.id, visible_doc_ids=doc_ids)
    fingerprint = await compute_corpus_fingerprint(db, workspace_id, documents, include_kg_sig=include_kg)
    return visibility | {"scope_doc_ids": doc_ids}, scope_key, fingerprint, len(doc_ids)


def _snapshot_meta(snapshot, doc_count: int, *, restored: bool) -> AnalysisSnapshotMetaOut:
    return AnalysisSnapshotMetaOut(
        from_snapshot=restored,
        is_stale=False,
        snapshot_updated_at=snapshot.updated_at,
        snapshot_doc_count=snapshot.doc_count,
        current_doc_count=doc_count,
        saved_params=snapshot.params_json,
    )


_INFLIGHT_SCOPED_ANALYSES: dict[tuple[str, ...], asyncio.Future] = {}


async def _run_scoped_analysis(
    db, workspace_id, user, project_id, excluded, view_type, params,
    build, response_model, *, use_saved, refresh, filters=None,
):
    kg = view_type == "kg"
    visibility, scope_key, fingerprint, doc_count = await _analysis_state(
        db, workspace_id, user, project_id, excluded, include_kg=kg
    )
    snapshot_params = params | {
        "project_id": str(project_id) if project_id else None,
        "exclude_doc_ids": sorted(excluded or ()),
    }
    if use_saved and not refresh and not filters:
        snapshot = await get_snapshot_by_scope(db, workspace_id, view_type, scope_key)
        if (
            snapshot and snapshot.payload_json and snapshot.params_json == snapshot_params
            and snapshot.corpus_fingerprint == fingerprint
        ):
            _, current_key, current_fingerprint, _ = await _analysis_state(
                db, workspace_id, user, project_id, excluded, include_kg=kg
            )
            if (current_key, current_fingerprint) == (scope_key, fingerprint):
                response = response_model.model_validate(snapshot.payload_json)
                response.snapshot = _snapshot_meta(snapshot, doc_count, restored=True)
                return response
            raise HTTPException(status_code=409, detail="分析期间文献范围已变化，请重试")

    # Singleflight coalescing for identical concurrent scoped requests (prevents 2-3x CPU/LLM storms
    # when the UI mounts or regains focus while a computation is already running).
    inflight_key: tuple[str, ...] | None = None
    if not filters:
        inflight_key = (
            str(workspace_id),
            str(view_type),
            str(scope_key),
            str(fingerprint),
            json.dumps(snapshot_params, sort_keys=True, ensure_ascii=False),
        )
        existing_fut = _INFLIGHT_SCOPED_ANALYSES.get(inflight_key)
        if existing_fut is not None and not existing_fut.done():
            cached_payload, snap_meta = await asyncio.shield(existing_fut)
            response = response_model.model_validate(cached_payload)
            if snap_meta is not None:
                response.snapshot = snap_meta
            return response

    leader_fut: asyncio.Future | None = None
    if inflight_key is not None:
        leader_fut = asyncio.get_running_loop().create_future()
        _INFLIGHT_SCOPED_ANALYSES[inflight_key] = leader_fut

    try:
        response = await build(db, workspace_id, **params, **(filters or {}), **visibility)
        _, current_key, current_fingerprint, _ = await _analysis_state(
            db, workspace_id, user, project_id, excluded, include_kg=kg
        )
        if (current_key, current_fingerprint) != (scope_key, fingerprint):
            raise HTTPException(status_code=409, detail="分析期间文献范围已变化，请重试")
        payload_dict = response.model_dump(mode="json", exclude={"snapshot"})
        snap_meta = None
        if not filters:
            snapshot = await save_snapshot(
                db, workspace_id, view_type, scope_key,
                params=snapshot_params, corpus_fingerprint=fingerprint, doc_count=doc_count,
                payload=payload_dict,
            )
            snap_meta = _snapshot_meta(snapshot, doc_count, restored=False)
            response.snapshot = snap_meta
        if leader_fut is not None and not leader_fut.done():
            leader_fut.set_result((payload_dict, snap_meta))
        return response
    except BaseException as exc:
        if leader_fut is not None and not leader_fut.done():
            leader_fut.set_exception(exc)
            # Mark exception retrieved if no waiters joined so asyncio doesn't warn on GC
            leader_fut.add_done_callback(lambda f: f.exception() if not f.cancelled() else None)
        raise
    finally:
        if inflight_key is not None and _INFLIGHT_SCOPED_ANALYSES.get(inflight_key) is leader_fut:
            _INFLIGHT_SCOPED_ANALYSES.pop(inflight_key, None)


def _visible_build_status(status: KGBuildStatusOut, owner: bool) -> KGBuildStatusOut:
    if owner:
        return status
    return KGBuildStatusOut(
        workspace_id=status.workspace_id,
        status=status.status,
        progress=100.0 if status.status == "completed" else 0.0,
    )


@router.get(
    "/workspaces/{workspace_id}/knowledge-graph",
    response_model=KnowledgeGraphOut,
)
async def get_knowledge_graph(
    workspace_id: uuid.UUID,
    entity_type: str | None = None,
    q: str | None = None,
    max_nodes: int = 120,
    include_noise: bool = False,
    project_id: uuid.UUID | None = None,
    exclude_doc_ids: str | None = None,
    use_saved: bool = False,
    refresh: bool = False,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> KnowledgeGraphOut:
    filters = {key: value for key, value in {"q": q, "entity_type": entity_type}.items() if value and value.strip()}
    return await _run_scoped_analysis(
        db, workspace_id, user, project_id, _parse_id_csv(exclude_doc_ids), "kg",
        {"max_nodes": max_nodes, "include_noise": include_noise},
        get_workspace_knowledge_graph, KnowledgeGraphOut,
        use_saved=use_saved, refresh=refresh, filters=filters,
    )


@router.post(
    "/workspaces/{workspace_id}/knowledge-graph/build",
    response_model=KGBuildStatusOut,
)
async def trigger_knowledge_graph_build(
    workspace_id: uuid.UUID,
    payload: KGBuildRequest = Body(default_factory=KGBuildRequest),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> KGBuildStatusOut:
    membership = await require_editable_membership(db, workspace_id, user.id)
    owner = membership.role == WorkspaceRole.owner
    if payload.project_id is not None:
        await validate_project_in_workspace(db, workspace_id, payload.project_id, expected_scope="literature")
    if payload.doc_id is not None:
        docs = await load_analysis_documents(
            db, workspace_id, viewer_user_id=user.id, include_unapproved=owner, scope_doc_ids=[payload.doc_id],
        )
        if not docs:
            raise HTTPException(status_code=404, detail="所选文献不可用")
    status = start_kg_build_task(
        workspace_id,
        doc_id=payload.doc_id,
        project_id=payload.project_id,
        force=payload.force,
        auto_refine=payload.auto_refine,
        viewer_user_id=user.id,
    )
    return _visible_build_status(status, owner)


@router.post(
    "/workspaces/{workspace_id}/knowledge-graph/refine",
    response_model=KGRefineResultOut,
)
async def refine_knowledge_graph(
    workspace_id: uuid.UUID,
    payload: KGRefineRequest = Body(default_factory=KGRefineRequest),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> KGRefineResultOut:
    membership = await require_editable_membership(db, workspace_id, user.id)
    owner = membership.role == WorkspaceRole.owner
    if payload.project_id is not None:
        await validate_project_in_workspace(db, workspace_id, payload.project_id, expected_scope="literature")
    from ..services.graph_ai import refine_knowledge_graph_with_ai

    return await refine_knowledge_graph_with_ai(
        db,
        workspace_id,
        project_id=payload.project_id,
        use_llm=payload.use_llm,
        similarity_threshold=payload.similarity_threshold,
        viewer_user_id=user.id,
        include_unapproved=owner,
    )


@router.get(
    "/workspaces/{workspace_id}/knowledge-graph/status",
    response_model=KGBuildStatusOut,
)
async def get_knowledge_graph_build_status(
    workspace_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> KGBuildStatusOut:
    membership = await require_membership(db, workspace_id, user.id)
    return _visible_build_status(get_kg_build_status(workspace_id), membership.role == WorkspaceRole.owner)


@router.get(
    "/workspaces/{workspace_id}/literature/cooccurrence",
    response_model=CooccurrenceNetworkOut,
)
async def get_literature_cooccurrence_network(
    workspace_id: uuid.UUID,
    top_n: int = 56,
    min_freq: int = 2,
    min_cooccurrence: int = 1,
    use_ai_refine: bool = True,
    project_id: uuid.UUID | None = None,
    exclude_doc_ids: str | None = None,
    use_saved: bool = False,
    refresh: bool = False,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> CooccurrenceNetworkOut:
    return await _run_scoped_analysis(
        db, workspace_id, user, project_id, _parse_id_csv(exclude_doc_ids), "cooccurrence",
        {
            "top_n": top_n,
            "min_freq": min_freq,
            "min_cooccurrence": min_cooccurrence,
            "use_ai_refine": use_ai_refine,
        },
        build_workspace_cooccurrence_network, CooccurrenceNetworkOut,
        use_saved=use_saved, refresh=refresh,
    )


@router.get(
    "/workspaces/{workspace_id}/literature/topic-chord",
    response_model=TopicChordDiagramOut,
)
async def get_literature_topic_chord_diagram(
    workspace_id: uuid.UUID,
    method: str = "lda",
    num_topics: int = 3,
    terms_per_topic: int = 14,
    min_freq: int = 2,
    min_cooccurrence: int = 1,
    lambda_relevance: float = 0.6,
    use_llm_naming: bool = False,
    project_id: uuid.UUID | None = None,
    exclude_doc_ids: str | None = None,
    use_saved: bool = False,
    refresh: bool = False,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> TopicChordDiagramOut:
    return await _run_scoped_analysis(
        db, workspace_id, user, project_id, _parse_id_csv(exclude_doc_ids), "topic_chord",
        {
            "method": method,
            "num_topics": num_topics,
            "terms_per_topic": terms_per_topic,
            "min_freq": min_freq,
            "min_cooccurrence": min_cooccurrence,
            "lambda_relevance": lambda_relevance,
            "use_llm_naming": use_llm_naming,
        },
        build_workspace_topic_chord_diagram, TopicChordDiagramOut,
        use_saved=use_saved, refresh=refresh,
    )


@router.post(
    "/workspaces/{workspace_id}/literature/topic-chord/polish-titles",
    response_model=TopicChordPolishResponse,
)
async def polish_topic_chord_titles(
    workspace_id: uuid.UUID,
    payload: TopicChordPolishRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> TopicChordPolishResponse:
    excluded = set(payload.exclude_doc_ids or ())
    _, scope_key, fingerprint, _ = await _analysis_state(db, workspace_id, user, payload.project_id, excluded)
    snapshot = await get_snapshot_by_scope(db, workspace_id, "topic_chord", scope_key)
    if not snapshot or snapshot.corpus_fingerprint != fingerprint:
        return TopicChordPolishResponse()

    original = TopicChordDiagramOut.model_validate(snapshot.payload_json)
    requested = {item.topic_id: item.keywords for item in payload.topics if item.keywords}
    pairs = []
    for topic in original.topics:
        current_keywords = topic.top_keywords or [term.term for term in topic.terms[:8]]
        if current_keywords and requested.get(topic.topic_id) == current_keywords:
            pairs.append((topic.topic_id, current_keywords))
    if not pairs:
        return TopicChordPolishResponse()

    original_updated_at = snapshot.updated_at
    polished = await refine_topic_titles_with_llm(pairs)
    if not polished:
        return TopicChordPolishResponse()

    _, current_key, current_fingerprint, _ = await _analysis_state(db, workspace_id, user, payload.project_id, excluded)
    if (current_key, current_fingerprint) != (scope_key, fingerprint):
        raise HTTPException(status_code=409, detail="分析期间文献范围已变化，请重试")
    snapshot = await get_snapshot_by_scope(db, workspace_id, "topic_chord", scope_key, for_update=True)
    if (
        not snapshot or snapshot.corpus_fingerprint != fingerprint
        or snapshot.updated_at != original_updated_at
    ):
        raise HTTPException(status_code=409, detail="主题快照已变化，请重试")

    for topic in original.topics:
        if topic.topic_id in polished:
            topic.label = polished[topic.topic_id]
    snapshot.payload_json = original.model_dump(mode="json", exclude={"snapshot"})
    snapshot.updated_at = datetime.now(UTC)
    await db.commit()
    return TopicChordPolishResponse(
        titles={str(tid): title for tid, title in polished.items()},
        snapshot_updated_at=snapshot.updated_at,
    )


@router.post(
    "/workspaces/{workspace_id}/literature/graph-insight",
    response_model=GraphInsightOut,
)
async def get_literature_graph_ai_insight(
    workspace_id: uuid.UUID,
    payload: GraphInsightRequest = Body(default_factory=GraphInsightRequest),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> GraphInsightOut:
    """Generate topology-grounded AI scientific insights (community profiles, betweenness bridge
    concepts, and inter-community structural-hole research gaps) for KG / Co-occurrence / Topic Chord."""
    excluded = set(payload.exclude_doc_ids or ())
    visibility, scope_key, fingerprint, doc_count = await _analysis_state(
        db, workspace_id, user, payload.project_id, excluded, include_kg=(payload.view_type == "kg")
    )
    owner = bool(visibility.get("include_unapproved"))
    snap_view = f"insight_{payload.view_type}"
    if not payload.refresh:
        snap = await get_snapshot_by_scope(db, workspace_id, snap_view, scope_key)
        if snap and snap.corpus_fingerprint == fingerprint and snap.payload_json:
            try:
                return GraphInsightOut.model_validate(snap.payload_json)
            except Exception:
                pass

    from ..services.graph_ai import generate_graph_ai_insight

    communities_data: list[dict] = []
    bridges_data: list[dict] = []
    gaps_data: list[dict] = []
    node_count = 0
    edge_count = 0

    # Reuse the underlying view's valid cached snapshot whenever available (cuts 30s -> 5ms!)
    base_snap = await get_snapshot_by_scope(db, workspace_id, payload.view_type, scope_key)
    base_snap_valid = bool(base_snap and base_snap.corpus_fingerprint == fingerprint and base_snap.payload_json)

    if payload.view_type == "kg":
        kg = None
        if base_snap_valid and base_snap is not None:
            try:
                kg = KnowledgeGraphOut.model_validate(base_snap.payload_json)
            except Exception:
                kg = None
        if kg is None:
            kg = await get_workspace_knowledge_graph(
                db, workspace_id, max_nodes=120,
                project_id=payload.project_id, exclude_doc_ids=excluded,
                viewer_user_id=user.id, include_unapproved=owner,
            )
        node_count = len(kg.nodes)
        edge_count = len(kg.edges)
        comm_label = {c.id: c.label for c in kg.communities}
        comm_nodes: dict[int, list] = {}
        node_comm: dict[str, int] = {}
        for nd in kg.nodes:
            cid = int(nd.community_id or 0)
            comm_nodes.setdefault(cid, []).append(nd)
            node_comm[nd.id] = cid
        for c in kg.communities:
            members = comm_nodes.get(c.id, [])
            doc_set = {d for m in members for d in (m.source_doc_ids or [])}
            kws = [t.term for t in (c.top_llr_terms or [])[:6]] or [m.name for m in members[:6]]
            communities_data.append({
                "id": c.id,
                "label": c.label,
                "keywords": kws,
                "doc_count": len(doc_set),
                "node_count": len(members),
            })
        cross_counts: dict[tuple[int, int], int] = {}
        node_adj_comms: dict[str, set[str]] = {}
        for ed in kg.edges:
            ca = node_comm.get(ed.source_entity_id)
            cb = node_comm.get(ed.target_entity_id)
            if ca is not None and cb is not None and ca != cb:
                pair = (min(ca, cb), max(ca, cb))
                cross_counts[pair] = cross_counts.get(pair, 0) + 1
                node_adj_comms.setdefault(ed.source_entity_id, set()).add(comm_label.get(cb, str(cb)))
                node_adj_comms.setdefault(ed.target_entity_id, set()).add(comm_label.get(ca, str(ca)))
        ranked_bridges = sorted(kg.nodes, key=lambda n: (n.betweenness, n.degree), reverse=True)[:6]
        for nd in ranked_bridges:
            connected = sorted(
                {comm_label.get(int(nd.community_id or 0), ""), *node_adj_comms.get(nd.id, set())} - {""}
            )
            bridges_data.append({
                "name": nd.name,
                "betweenness": float(nd.betweenness or 0.0),
                "connected_communities": connected,
            })
        major_comms = sorted(communities_data, key=lambda x: x["node_count"], reverse=True)[:5]
        for i_a in range(len(major_comms)):
            for i_b in range(i_a + 1, len(major_comms)):
                ca, cb = major_comms[i_a], major_comms[i_b]
                ce = cross_counts.get((min(ca["id"], cb["id"]), max(ca["id"], cb["id"])), 0)
                gaps_data.append({
                    "community_a": ca["label"],
                    "community_b": cb["label"],
                    "cross_edges": ce,
                    "keywords_a": ca["keywords"],
                    "keywords_b": cb["keywords"],
                })
        gaps_data.sort(key=lambda g: g["cross_edges"])

    elif payload.view_type == "cooccurrence":
        co = None
        if base_snap_valid and base_snap is not None:
            try:
                co = CooccurrenceNetworkOut.model_validate(base_snap.payload_json)
            except Exception:
                co = None
        if co is None:
            co = await build_workspace_cooccurrence_network(
                db, workspace_id, top_n=60, min_freq=2, min_cooccurrence=1,
                use_ai_refine=True, project_id=payload.project_id,
                exclude_doc_ids=excluded, viewer_user_id=user.id, include_unapproved=owner,
            )
        node_count = len(co.nodes)
        edge_count = len(co.edges)
        comm_label = {c.id: c.label for c in co.communities}
        comm_nodes_co: dict[int, list] = {}
        node_comm_co: dict[str, int] = {}
        for nd in co.nodes:
            cid = int(nd.community_id or 0)
            comm_nodes_co.setdefault(cid, []).append(nd)
            node_comm_co[nd.id] = cid
        for c in co.communities:
            members = comm_nodes_co.get(c.id, [])
            doc_set = {d for m in members for d in (m.sample_doc_ids or [])}
            kws = [t.term for t in (c.top_llr_terms or [])[:6]] or [m.term for m in members[:6]]
            communities_data.append({
                "id": c.id,
                "label": c.label,
                "keywords": kws,
                "doc_count": len(doc_set),
                "node_count": len(members),
            })
        cross_counts_co: dict[tuple[int, int], int] = {}
        node_adj_co: dict[str, set[str]] = {}
        for ed in co.edges:
            ca = node_comm_co.get(ed.source)
            cb = node_comm_co.get(ed.target)
            if ca is not None and cb is not None and ca != cb:
                pair = (min(ca, cb), max(ca, cb))
                cross_counts_co[pair] = cross_counts_co.get(pair, 0) + 1
                node_adj_co.setdefault(ed.source, set()).add(comm_label.get(cb, str(cb)))
                node_adj_co.setdefault(ed.target, set()).add(comm_label.get(ca, str(ca)))
        for nd in sorted(co.nodes, key=lambda n: (n.betweenness, n.weighted_degree), reverse=True)[:6]:
            connected = sorted(
                {comm_label.get(int(nd.community_id or 0), ""), *node_adj_co.get(nd.id, set())} - {""}
            )
            bridges_data.append({
                "name": nd.term,
                "betweenness": float(nd.betweenness or 0.0),
                "connected_communities": connected,
            })
        major_comms = sorted(communities_data, key=lambda x: x["node_count"], reverse=True)[:5]
        for i_a in range(len(major_comms)):
            for i_b in range(i_a + 1, len(major_comms)):
                ca, cb = major_comms[i_a], major_comms[i_b]
                ce = cross_counts_co.get((min(ca["id"], cb["id"]), max(ca["id"], cb["id"])), 0)
                gaps_data.append({
                    "community_a": ca["label"],
                    "community_b": cb["label"],
                    "cross_edges": ce,
                    "keywords_a": ca["keywords"],
                    "keywords_b": cb["keywords"],
                })
        gaps_data.sort(key=lambda g: g["cross_edges"])

    else:
        tc = None
        if base_snap_valid and base_snap is not None:
            try:
                sp = base_snap.params_json or {}
                if sp.get("method") == payload.method and int(sp.get("num_topics") or 0) == int(payload.num_topics):
                    tc = TopicChordDiagramOut.model_validate(base_snap.payload_json)
            except Exception:
                tc = None
        if tc is None:
            tc = await build_workspace_topic_chord_diagram(
                db, workspace_id, method=payload.method, num_topics=payload.num_topics,
                use_llm_naming=True, project_id=payload.project_id,
                exclude_doc_ids=excluded, viewer_user_id=user.id, include_unapproved=owner,
            )
        node_count = sum(len(t.terms) for t in tc.topics)
        edge_count = sum(len(t.links) for t in tc.topics)
        term_topics: dict[str, list[str]] = {}
        topic_doc_sets: dict[int, set[str]] = {}
        for t in tc.topics:
            communities_data.append({
                "id": t.topic_id,
                "label": t.label,
                "keywords": t.top_keywords[:8],
                "doc_count": t.doc_count,
                "node_count": len(t.terms),
            })
            topic_doc_sets[t.topic_id] = set(t.sample_doc_ids or [])
            for tr in t.terms:
                term_topics.setdefault(tr.term, []).append(t.label)
        shared_terms = sorted(
            ((term, sorted(set(tlabels))) for term, tlabels in term_topics.items() if len(set(tlabels)) >= 2),
            key=lambda x: len(x[1]),
            reverse=True,
        )[:6]
        for term, tlabels in shared_terms:
            bridges_data.append({
                "name": term,
                "betweenness": round(len(tlabels) / max(1, len(tc.topics)), 3),
                "connected_communities": tlabels,
            })
        for i_a in range(len(communities_data)):
            for i_b in range(i_a + 1, len(communities_data)):
                ca, cb = communities_data[i_a], communities_data[i_b]
                shared_d = len(topic_doc_sets.get(ca["id"], set()) & topic_doc_sets.get(cb["id"], set()))
                gaps_data.append({
                    "community_a": ca["label"],
                    "community_b": cb["label"],
                    "cross_edges": shared_d,
                    "keywords_a": ca["keywords"],
                    "keywords_b": cb["keywords"],
                })
        gaps_data.sort(key=lambda g: g["cross_edges"])

    insight = await generate_graph_ai_insight(
        view_type=payload.view_type,
        communities=communities_data,
        bridges=bridges_data,
        gaps=gaps_data[:4],
        total_docs=doc_count,
        node_count=node_count,
        edge_count=edge_count,
    )
    await save_snapshot(
        db,
        workspace_id=workspace_id,
        view_type=snap_view,
        scope_key=scope_key,
        params={"view_type": payload.view_type, "method": payload.method, "num_topics": payload.num_topics},
        corpus_fingerprint=fingerprint,
        doc_count=doc_count,
        payload=insight.model_dump(mode="json"),
    )
    return insight

import re
import unicodedata
import uuid
from pathlib import Path

from fastapi import HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from .config import settings
from .ingestion import ingest_file
from .models import (
    Dataset,
    DatasetStatus,
    DatasetType,
    Document,
    Membership,
    ResearchProject,
    User,
    WorkspaceRole,
)
from .schemas import DatasetOut, DocumentOut, UserOut
from .storage import ObjectStorage


def slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or f"workspace-{uuid.uuid4().hex[:8]}"


def workspace_key(value: str) -> str:
    normalized = unicodedata.normalize("NFKC", value).strip().casefold()
    return re.sub(r"\s+", " ", normalized)


def is_platform_admin(user: User) -> bool:
    admin_username = settings.platform_admin_username.strip().casefold()
    return bool(admin_username and user.username.casefold() == admin_username)


def user_out(user: User) -> UserOut:
    return UserOut(
        id=user.id,
        username=user.username,
        display_name=user.display_name,
        is_admin=is_platform_admin(user),
    )


def require_platform_admin(user: User) -> None:
    if not is_platform_admin(user):
        raise HTTPException(status_code=403, detail="只有平台管理员可以管理全部账号")


async def require_membership(db: AsyncSession, workspace_id: uuid.UUID, user_id: uuid.UUID) -> Membership:
    membership = await db.scalar(
        select(Membership)
        .where(Membership.workspace_id == workspace_id, Membership.user_id == user_id)
        .execution_options(populate_existing=True)
    )
    if not membership:
        raise HTTPException(status_code=403, detail="你无权访问这个工作空间")
    return membership


async def require_editable_membership(db: AsyncSession, workspace_id: uuid.UUID, user_id: uuid.UUID) -> Membership:
    # All workspace members can upload and contribute data/documents; admins manage all content in the Management panel.
    return await require_membership(db, workspace_id, user_id)


async def require_owner_membership(db: AsyncSession, workspace_id: uuid.UUID, user_id: uuid.UUID) -> Membership:
    membership = await require_membership(db, workspace_id, user_id)
    if membership.role != WorkspaceRole.owner:
        raise HTTPException(status_code=403, detail="只有工作室管理员可以执行审核和管理操作")
    return membership


def initial_review_status_for_role(role: WorkspaceRole) -> str:
    # Uploads take effect immediately without pre-approval; admins manage/delete content in the Management panel.
    return "approved"


def can_view_asset(membership: Membership, owner_id: uuid.UUID, review_status: str) -> bool:
    return (
        membership.role == WorkspaceRole.owner
        or review_status == "approved"
        or owner_id == membership.user_id
    )


def can_modify_asset(membership: Membership, owner_id: uuid.UUID) -> bool:
    if membership.role == WorkspaceRole.owner:
        return True
    return membership.role == WorkspaceRole.editor and owner_id == membership.user_id


async def validate_project_in_workspace(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    project_id: uuid.UUID | None,
    *,
    expected_scope: str | None = None,
) -> ResearchProject | None:
    if project_id is None:
        return None
    project = await db.scalar(
        select(ResearchProject).where(
            ResearchProject.id == project_id,
            ResearchProject.workspace_id == workspace_id,
        )
    )
    if not project:
        raise HTTPException(status_code=404, detail="目标分组不存在或不属于当前工作空间")
    if expected_scope is not None and (project.scope or "dataset") != expected_scope:
        if expected_scope == "dataset":
            raise HTTPException(status_code=400, detail="所选分组属于文献库，不能用于空间数据")
        raise HTTPException(status_code=400, detail="所选分组属于空间数据库，不能用于文献库")
    return project


def normalize_tags(raw: list[str] | str | None) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        items = re.split(r"[,，;；\n]+", raw)
    else:
        items = raw
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        text = str(item).strip()
        if not text:
            continue
        key = text.casefold()
        if key not in seen:
            seen.add(key)
            cleaned.append(text[:48])
    return cleaned[:20]


def dataset_out(dataset: Dataset) -> DatasetOut:
    output = DatasetOut.model_validate(dataset)
    owner = dataset.__dict__.get("owner")
    if owner is not None:
        output.owner_name = owner.display_name
    project = dataset.__dict__.get("project")
    if project is not None:
        output.project_name = project.name
    return output


def document_out(document: Document) -> DocumentOut:
    from .schemas import DocumentOcrProgressOut
    from .services.ocr_engine import get_document_ocr_progress

    output = DocumentOut.model_validate(document)
    output.has_markdown = bool(document.markdown_key)
    output.has_source = bool(document.source_key)
    if document.status == "processing":
        prog = get_document_ocr_progress(document.id)
        if prog:
            output.ocr_progress = DocumentOcrProgressOut(**prog)
    owner = document.__dict__.get("owner")
    if owner is not None:
        output.owner_name = owner.display_name
    project = document.__dict__.get("project")
    if project is not None:
        output.project_name = project.name
    return output


async def persist_ingested_dataset(
    db: AsyncSession,
    storage: ObjectStorage,
    *,
    workspace_id: uuid.UUID,
    owner: User,
    filename: str,
    content: bytes,
    name: str,
    description: str = "",
    epsg: int | None = None,
    project_id: uuid.UUID | None = None,
    tags: list[str] | None = None,
    source_kind: str = "upload",
    review_status: str = "approved",
    lineage: dict | None = None,
    commit: bool = True,
) -> Dataset:
    project = await validate_project_in_workspace(
        db, workspace_id, project_id, expected_scope="dataset"
    )
    suffix = Path(filename).suffix.lower()
    dataset = Dataset(
        workspace_id=workspace_id,
        project_id=project.id if project else None,
        owner_id=owner.id,
        owner=owner,
        project=project,
        name=name.strip() or filename or "未命名数据",
        description=description.strip() or None,
        type=DatasetType.vector,
        status=DatasetStatus.processing,
        source_kind=source_kind,
        review_status=review_status,
        tags=normalize_tags(tags),
        lineage=lineage or {},
        source_filename=filename,
        size_bytes=len(content),
        fields=[],
        statistics={},
        style={},
    )
    db.add(dataset)
    await db.flush()
    base_key = f"{workspace_id}/{dataset.id}"
    source_key = f"{base_key}/source{suffix or '.geojson'}"
    preview_key = f"{base_key}/preview.tif" if suffix in {".tif", ".tiff"} else f"{base_key}/preview.geojson"
    upload_keys = [source_key, preview_key]

    def cleanup_upload_objects() -> None:
        try:
            storage.delete_many(upload_keys)
        except Exception:
            pass

    try:
        result = ingest_file(filename, content, dataset.id, workspace_id, epsg, storage)
        dataset.type = result.type
        dataset.status = DatasetStatus.ready
        dataset.geometry_type = result.geometry_type
        dataset.source_crs = result.source_crs
        dataset.bounds = result.bounds
        dataset.footprint = func.ST_GeomFromText(result.footprint_wkt, 4326)
        dataset.fields = result.fields
        dataset.statistics = result.statistics
        dataset.preview_key = result.preview_key
        dataset.source_key = result.source_key
        dataset.feature_count = result.feature_count
        dataset.media_type = result.media_type
    except Exception as exc:
        cleanup_upload_objects()
        dataset.status = DatasetStatus.failed
        dataset.error_message = str(exc)[:4000]
        if commit:
            try:
                await db.commit()
            except Exception:
                await db.rollback()
        raise ValueError(f"文件解析失败：{exc}") from exc

    if commit:
        try:
            await db.commit()
        except Exception as exc:
            await db.rollback()
            cleanup_upload_objects()
            raise RuntimeError("数据已解析，但元数据保存失败；临时文件已自动清理") from exc
        await db.refresh(dataset)
        dataset.owner = owner
        dataset.project = project
    return dataset

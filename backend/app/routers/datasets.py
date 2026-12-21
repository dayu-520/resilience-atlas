import io
import json
import uuid
from urllib.parse import quote

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from ..config import settings
from ..database import get_db
from ..deps import (
    can_modify_asset,
    can_view_asset,
    dataset_out,
    initial_review_status_for_role,
    normalize_tags,
    persist_ingested_dataset,
    require_editable_membership,
    require_membership,
    validate_project_in_workspace,
)
from ..models import AdminRegion, Dataset, DatasetStatus, User, WorkspaceRole
from ..schemas import DatasetOut, DatasetPatch
from ..security import get_current_user
from ..storage import ObjectStorage, get_storage

router = APIRouter()


@router.get("/workspaces/{workspace_id}/datasets", response_model=list[DatasetOut])
async def list_datasets(
    workspace_id: uuid.UUID,
    bbox: str | None = Query(default=None, description="west,south,east,north"),
    query: str | None = None,
    project_id: uuid.UUID | None = None,
    source_kind: str | None = None,
    review_status: str | None = None,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[DatasetOut]:
    membership = await require_membership(db, workspace_id, user.id)
    statement = (
        select(Dataset)
        .options(selectinload(Dataset.owner), selectinload(Dataset.project))
        .where(Dataset.workspace_id == workspace_id)
        .order_by(Dataset.created_at.desc())
    )
    if membership.role != WorkspaceRole.owner:
        statement = statement.where(
            or_(Dataset.review_status == "approved", Dataset.owner_id == user.id)
        )
    if review_status:
        statement = statement.where(Dataset.review_status == review_status)
    if query:
        statement = statement.where(Dataset.name.ilike(f"%{query.strip()}%"))
    if project_id:
        statement = statement.where(Dataset.project_id == project_id)
    if source_kind:
        statement = statement.where(Dataset.source_kind == source_kind)
    if bbox:
        try:
            west, south, east, north = [float(value) for value in bbox.split(",")]
        except ValueError as exc:
            raise HTTPException(status_code=422, detail="bbox 格式应为 west,south,east,north") from exc
        statement = statement.where(
            func.ST_Intersects(
                Dataset.footprint, func.ST_MakeEnvelope(west, south, east, north, 4326)
            )
        )
    datasets = (await db.scalars(statement)).all()
    return [dataset_out(dataset) for dataset in datasets]


@router.post("/workspaces/{workspace_id}/datasets", response_model=DatasetOut, status_code=201)
async def upload_dataset(
    workspace_id: uuid.UUID,
    file: UploadFile = File(...),
    name: str = Form(...),
    description: str = Form(""),
    epsg: int | None = Form(None),
    project_id: uuid.UUID | None = Form(None),
    tags: str = Form(""),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    storage: ObjectStorage = Depends(get_storage),
) -> DatasetOut:
    membership = await require_editable_membership(db, workspace_id, user.id)
    content = await file.read()
    if len(content) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"文件不能超过 {settings.max_upload_mb} MB")

    filename = file.filename or "dataset"
    try:
        dataset = await persist_ingested_dataset(
            db,
            storage,
            workspace_id=workspace_id,
            owner=user,
            filename=filename,
            content=content,
            name=name,
            description=description,
            epsg=epsg,
            project_id=project_id,
            tags=normalize_tags(tags),
            source_kind="upload",
            review_status=initial_review_status_for_role(membership.role),
            lineage={"origin": "user_upload", "filename": filename},
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return dataset_out(dataset)


@router.patch("/datasets/{dataset_id}", response_model=DatasetOut)
async def patch_dataset(
    payload: DatasetPatch,
    dataset_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> DatasetOut:
    dataset = await db.scalar(
        select(Dataset)
        .options(selectinload(Dataset.owner), selectinload(Dataset.project))
        .where(Dataset.id == dataset_id)
    )
    if not dataset:
        raise HTTPException(status_code=404, detail="数据集不存在")
    membership = await require_editable_membership(db, dataset.workspace_id, user.id)
    updates = payload.model_dump(exclude_unset=True)
    # Editors may adjust shared styling, while metadata changes require ownership or admin role.
    if set(updates.keys()) - {"style"} and not can_modify_asset(membership, dataset.owner_id):
        raise HTTPException(status_code=403, detail="只能修改自己上传的数据元信息，或由工作室管理员修改")
    if "project_id" in updates:
        project = await validate_project_in_workspace(
            db, dataset.workspace_id, updates["project_id"], expected_scope="dataset"
        )
        dataset.project = project
    if "tags" in updates and updates["tags"] is not None:
        updates["tags"] = normalize_tags(updates["tags"])
    for key, value in updates.items():
        setattr(dataset, key, value)
    await db.commit()
    dataset = await db.scalar(
        select(Dataset)
        .options(selectinload(Dataset.owner), selectinload(Dataset.project))
        .where(Dataset.id == dataset_id)
    )
    assert dataset is not None
    return dataset_out(dataset)


@router.delete("/datasets/{dataset_id}", status_code=204)
async def delete_dataset(
    dataset_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    storage: ObjectStorage = Depends(get_storage),
) -> None:
    dataset = await db.scalar(select(Dataset).where(Dataset.id == dataset_id))
    if not dataset:
        raise HTTPException(status_code=404, detail="数据集不存在")
    membership = await require_editable_membership(db, dataset.workspace_id, user.id)
    if not can_modify_asset(membership, dataset.owner_id):
        raise HTTPException(status_code=403, detail="只能删除自己上传的数据，或由工作室管理员删除")
    storage.delete_many([dataset.source_key or "", dataset.preview_key or ""])
    await db.delete(dataset)
    await db.commit()


@router.get("/datasets/{dataset_id}/preview")
async def dataset_preview(
    dataset_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    storage: ObjectStorage = Depends(get_storage),
) -> StreamingResponse:
    dataset = await db.scalar(select(Dataset).where(Dataset.id == dataset_id))
    if not dataset or not dataset.preview_key:
        raise HTTPException(status_code=404, detail="预览数据不存在")
    membership = await require_membership(db, dataset.workspace_id, user.id)
    if not can_view_asset(membership, dataset.owner_id, dataset.review_status):
        raise HTTPException(status_code=403, detail="该数据尚未通过管理员审核")
    headers = {
        "Cache-Control": "private, max-age=86400",
        "Content-Length": str(storage.object_size(dataset.preview_key)),
    }
    return StreamingResponse(
        storage.stream(dataset.preview_key),
        media_type="application/geo+json" if dataset.type.value == "vector" else "image/tiff",
        headers=headers,
    )


@router.get("/datasets/{dataset_id}/download")
async def dataset_download(
    dataset_id: uuid.UUID,
    format: str | None = Query(default=None, description="可选导出格式：geojson | gpkg | shp | csv"),
    crs: str = Query(default="wgs84", description="导出坐标系：默认 wgs84，可选 gcj02"),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
    storage: ObjectStorage = Depends(get_storage),
) -> StreamingResponse:
    dataset = await db.scalar(select(Dataset).where(Dataset.id == dataset_id))
    if not dataset or not (dataset.source_key or dataset.preview_key):
        raise HTTPException(status_code=404, detail="源文件不存在")
    membership = await require_membership(db, dataset.workspace_id, user.id)
    if not can_view_asset(membership, dataset.owner_id, dataset.review_status):
        raise HTTPException(status_code=403, detail="该数据尚未通过管理员审核")

    # Default vector export uses standardized strict WGS-84 (or requested format/crs)
    if format or crs.lower() == "gcj02" or dataset.type.value == "vector":
        import asyncio
        from ..services.dataset_export import export_dataset_bytes

        fmt = (format or ("tif" if dataset.type.value == "raster" else "geojson")).lower()
        if fmt not in {"geojson", "gpkg", "shp", "csv", "tif"}:
            raise HTTPException(status_code=400, detail=f"不支持的导出格式：{fmt}")
        crs_norm = "gcj02" if crs.lower() == "gcj02" else "wgs84"
        try:
            raw_bytes, media_type, out_filename = await asyncio.to_thread(
                export_dataset_bytes,
                storage,
                dataset,
                fmt=fmt,  # type: ignore[arg-type]
                crs=crs_norm,  # type: ignore[arg-type]
            )
            headers = {"Content-Disposition": f"attachment; filename*=UTF-8''{quote(out_filename)}"}
            return StreamingResponse(io.BytesIO(raw_bytes), media_type=media_type, headers=headers)
        except Exception as exc:
            if format:
                raise HTTPException(status_code=400, detail=f"导出失败：{exc}") from exc

    assert dataset.source_key is not None
    headers = {"Content-Disposition": f"attachment; filename*=UTF-8''{quote(dataset.source_filename)}"}
    return StreamingResponse(
        storage.stream(dataset.source_key),
        media_type=dataset.media_type or "application/octet-stream",
        headers=headers,
    )


@router.get("/workspaces/{workspace_id}/identify")
async def identify(
    workspace_id: uuid.UUID,
    lng: float = Query(ge=-180, le=180),
    lat: float = Query(ge=-90, le=90),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    membership = await require_membership(db, workspace_id, user.id)
    point = func.ST_SetSRID(func.ST_Point(lng, lat), 4326)
    regions = (
        await db.execute(
            select(AdminRegion, func.ST_AsGeoJSON(AdminRegion.geom))
            .where(func.ST_Intersects(AdminRegion.geom, point))
            .order_by(func.ST_Area(AdminRegion.geom))
            .limit(2)
        )
    ).all()
    region = None
    selection_geom = point
    if regions:
        leaf, geojson = regions[0]
        parent = regions[1][0] if len(regions) > 1 else None
        region = {
            "adcode": leaf.adcode,
            "name": leaf.name,
            "level": leaf.level,
            "parent": parent.name if parent else None,
            "geometry": json.loads(geojson),
        }
        selection_geom = leaf.geom
    stmt = (
        select(Dataset)
        .options(selectinload(Dataset.owner), selectinload(Dataset.project))
        .where(
            Dataset.workspace_id == workspace_id,
            Dataset.status == DatasetStatus.ready,
            func.ST_Intersects(Dataset.footprint, selection_geom),
        )
        .order_by(Dataset.created_at.desc())
    )
    if membership.role != WorkspaceRole.owner:
        stmt = stmt.where(or_(Dataset.review_status == "approved", Dataset.owner_id == user.id))
    datasets = (await db.scalars(stmt)).all()
    return {
        "region": region,
        "datasets": [dataset_out(dataset).model_dump(mode="json") for dataset in datasets],
        "point": {"lat": lat, "lng": lng},
    }

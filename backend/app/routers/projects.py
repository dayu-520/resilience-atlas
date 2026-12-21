import uuid
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..database import get_db
from ..deps import require_editable_membership, require_membership
from ..models import Dataset, Document, ResearchProject, User
from ..schemas import ProjectScope, ResearchProjectCreate, ResearchProjectOut, ResearchProjectPatch
from ..security import get_current_user

router = APIRouter()


def _normalize_scope(raw: str | None) -> ProjectScope:
    return "literature" if raw == "literature" else "dataset"


@router.get("/workspaces/{workspace_id}/projects", response_model=list[ResearchProjectOut])
async def list_projects(
    workspace_id: uuid.UUID,
    scope: Literal["dataset", "literature"] | None = None,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[ResearchProjectOut]:
    await require_membership(db, workspace_id, user.id)
    dataset_count = (
        select(func.count(Dataset.id))
        .where(Dataset.project_id == ResearchProject.id)
        .correlate(ResearchProject)
        .scalar_subquery()
    )
    document_count = (
        select(func.count(Document.id))
        .where(Document.project_id == ResearchProject.id)
        .correlate(ResearchProject)
        .scalar_subquery()
    )
    statement = (
        select(ResearchProject, dataset_count, document_count)
        .where(ResearchProject.workspace_id == workspace_id)
        .order_by(ResearchProject.created_at.desc())
    )
    if scope is not None:
        statement = statement.where(ResearchProject.scope == scope)
    rows = (await db.execute(statement)).all()
    return [
        ResearchProjectOut(
            id=project.id,
            workspace_id=project.workspace_id,
            scope=_normalize_scope(project.scope),
            name=project.name,
            description=project.description,
            color=project.color,
            dataset_count=int(ds_cnt or 0),
            document_count=int(doc_cnt or 0),
            created_at=project.created_at,
            updated_at=project.updated_at,
        )
        for project, ds_cnt, doc_cnt in rows
    ]


@router.post("/workspaces/{workspace_id}/projects", response_model=ResearchProjectOut, status_code=201)
async def create_project(
    workspace_id: uuid.UUID,
    payload: ResearchProjectCreate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> ResearchProjectOut:
    await require_editable_membership(db, workspace_id, user.id)
    name = payload.name.strip()
    scope: ProjectScope = _normalize_scope(payload.scope)
    exists = await db.scalar(
        select(ResearchProject.id).where(
            ResearchProject.workspace_id == workspace_id,
            ResearchProject.scope == scope,
            func.lower(ResearchProject.name) == name.casefold(),
        )
    )
    if exists:
        raise HTTPException(
            status_code=409,
            detail="同名文献库已存在" if scope == "literature" else "同名数据分组已存在",
        )
    project = ResearchProject(
        workspace_id=workspace_id,
        scope=scope,
        name=name,
        description=(payload.description or "").strip() or None,
        color=payload.color.strip() or "#3b82f6",
        created_by=user.id,
    )
    db.add(project)
    await db.commit()
    await db.refresh(project)
    return ResearchProjectOut(
        id=project.id,
        workspace_id=project.workspace_id,
        scope=_normalize_scope(project.scope),
        name=project.name,
        description=project.description,
        color=project.color,
        dataset_count=0,
        document_count=0,
        created_at=project.created_at,
        updated_at=project.updated_at,
    )


@router.patch("/projects/{project_id}", response_model=ResearchProjectOut)
async def patch_project(
    project_id: uuid.UUID,
    payload: ResearchProjectPatch,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> ResearchProjectOut:
    project = await db.get(ResearchProject, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="分组不存在")
    await require_editable_membership(db, project.workspace_id, user.id)
    updates = payload.model_dump(exclude_unset=True)
    if "name" in updates and updates["name"] is not None:
        new_name = updates["name"].strip()
        dup = await db.scalar(
            select(ResearchProject.id).where(
                ResearchProject.workspace_id == project.workspace_id,
                ResearchProject.scope == project.scope,
                ResearchProject.id != project.id,
                func.lower(ResearchProject.name) == new_name.casefold(),
            )
        )
        if dup:
            raise HTTPException(
                status_code=409,
                detail="同名文献库已存在" if project.scope == "literature" else "同名数据分组已存在",
            )
        updates["name"] = new_name
    if "description" in updates and updates["description"] is not None:
        updates["description"] = updates["description"].strip() or None
    for key, value in updates.items():
        setattr(project, key, value)
    await db.commit()
    await db.refresh(project)
    ds_cnt = int(await db.scalar(select(func.count(Dataset.id)).where(Dataset.project_id == project.id)) or 0)
    doc_cnt = int(await db.scalar(select(func.count(Document.id)).where(Document.project_id == project.id)) or 0)
    return ResearchProjectOut(
        id=project.id,
        workspace_id=project.workspace_id,
        scope=_normalize_scope(project.scope),
        name=project.name,
        description=project.description,
        color=project.color,
        dataset_count=ds_cnt,
        document_count=doc_cnt,
        created_at=project.created_at,
        updated_at=project.updated_at,
    )


@router.delete("/projects/{project_id}", status_code=204)
async def delete_project(
    project_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    project = await db.get(ResearchProject, project_id)
    if not project:
        raise HTTPException(status_code=404, detail="分组不存在")
    await require_editable_membership(db, project.workspace_id, user.id)
    await db.delete(project)
    await db.commit()

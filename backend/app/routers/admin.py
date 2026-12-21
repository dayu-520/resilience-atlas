import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from ..database import get_db
from ..deps import is_platform_admin, require_platform_admin
from ..models import (
    BlockedUser,
    Dataset,
    Document,
    Membership,
    ResearchProject,
    User,
    Workspace,
    WorkspaceRole,
)
from ..schemas import (
    AdminDatasetOut,
    AdminOverviewOut,
    AdminTransferOwner,
    AdminUserOut,
    AdminUserPatch,
    AdminWorkspaceOut,
    MemberOut,
)
from ..security import get_current_user
from ..telemetry import metrics_snapshot

router = APIRouter()


@router.get("/admin/rag/metrics")
async def rag_metrics(
    user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)
) -> dict:
    require_platform_admin(user)
    result = metrics_snapshot()
    rows = (await db.execute(
        select(Document.status, func.count(Document.id))
        .where(Document.status.in_(("processing", "failed")))
        .group_by(Document.status)
    )).all()
    result["document_queue"] = {status: count for status, count in rows}
    return result


@router.get("/admin/users", response_model=list[AdminUserOut])
async def list_platform_users(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[AdminUserOut]:
    require_platform_admin(user)
    rows = (
        await db.execute(
            select(
                User,
                func.count(Membership.workspace_id).label("workspace_count"),
                BlockedUser.user_id.is_not(None).label("is_blocked"),
            )
            .outerjoin(Membership, Membership.user_id == User.id)
            .outerjoin(BlockedUser, BlockedUser.user_id == User.id)
            .group_by(User.id, BlockedUser.user_id)
            .order_by(User.created_at.desc())
        )
    ).all()
    return [
        AdminUserOut(
            id=account.id,
            username=account.username,
            display_name=account.display_name,
            created_at=account.created_at,
            workspace_count=workspace_count,
            is_blocked=is_blocked,
            is_admin=is_platform_admin(account),
        )
        for account, workspace_count, is_blocked in rows
    ]


@router.patch("/admin/users/{account_id}", response_model=AdminUserOut)
async def patch_platform_user(
    account_id: uuid.UUID,
    payload: AdminUserPatch,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> AdminUserOut:
    require_platform_admin(user)
    account = await db.get(User, account_id)
    if not account:
        raise HTTPException(status_code=404, detail="账号不存在")
    if account.id == user.id or is_platform_admin(account):
        raise HTTPException(status_code=409, detail="不能停用平台管理员账号")
    blocked = await db.get(BlockedUser, account.id)
    if payload.blocked and not blocked:
        db.add(BlockedUser(user_id=account.id, blocked_by=user.id))
    elif not payload.blocked and blocked:
        await db.delete(blocked)
    await db.commit()
    workspace_count = await db.scalar(
        select(func.count(Membership.workspace_id)).where(Membership.user_id == account.id)
    )
    return AdminUserOut(
        id=account.id,
        username=account.username,
        display_name=account.display_name,
        created_at=account.created_at,
        workspace_count=workspace_count or 0,
        is_blocked=payload.blocked,
        is_admin=is_platform_admin(account),
    )


@router.delete("/admin/users/{account_id}", status_code=204)
async def delete_platform_user(
    account_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    require_platform_admin(user)
    account = await db.get(User, account_id)
    if not account:
        raise HTTPException(status_code=404, detail="账号不存在")
    if account.id == user.id or is_platform_admin(account):
        raise HTTPException(status_code=409, detail="不能删除平台管理员账号")
    owned = (
        await db.scalars(
            select(Workspace.name)
            .join(Membership, Membership.workspace_id == Workspace.id)
            .where(Membership.user_id == account.id, Membership.role == WorkspaceRole.owner)
        )
    ).all()
    if owned:
        raise HTTPException(status_code=409, detail=f"请先转移这些工作室的管理员权限：{'、'.join(owned)}")

    async def workspace_owner_id(ws_id: uuid.UUID) -> uuid.UUID:
        replacement = await db.scalar(
            select(Membership.user_id).where(
                Membership.workspace_id == ws_id,
                Membership.role == WorkspaceRole.owner,
            )
        )
        if not replacement:
            raise HTTPException(status_code=409, detail="数据所在工作室缺少管理员，暂不能删除账号")
        return replacement

    for dataset in (await db.scalars(select(Dataset).where(Dataset.owner_id == account.id))).all():
        dataset.owner_id = await workspace_owner_id(dataset.workspace_id)
    for document in (await db.scalars(select(Document).where(Document.owner_id == account.id))).all():
        document.owner_id = await workspace_owner_id(document.workspace_id)
    for project in (await db.scalars(select(ResearchProject).where(ResearchProject.created_by == account.id))).all():
        project.created_by = await workspace_owner_id(project.workspace_id)
    for workspace in (await db.scalars(select(Workspace).where(Workspace.created_by == account.id))).all():
        workspace.created_by = await workspace_owner_id(workspace.id)

    await db.delete(account)
    await db.commit()


@router.get("/admin/overview", response_model=AdminOverviewOut)
async def platform_overview(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> AdminOverviewOut:
    require_platform_admin(user)
    user_count = int(await db.scalar(select(func.count(User.id))) or 0)
    blocked_count = int(await db.scalar(select(func.count(BlockedUser.user_id))) or 0)
    dataset_bytes = int(await db.scalar(select(func.coalesce(func.sum(Dataset.size_bytes), 0))) or 0)
    document_bytes = int(await db.scalar(select(func.coalesce(func.sum(Document.size_bytes), 0))) or 0)
    return AdminOverviewOut(
        user_count=user_count,
        active_user_count=max(0, user_count - blocked_count),
        blocked_user_count=blocked_count,
        workspace_count=int(await db.scalar(select(func.count(Workspace.id))) or 0),
        dataset_count=int(await db.scalar(select(func.count(Dataset.id))) or 0),
        storage_bytes=dataset_bytes + document_bytes,
    )


@router.get("/admin/workspaces", response_model=list[AdminWorkspaceOut])
async def list_platform_workspaces(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[AdminWorkspaceOut]:
    require_platform_admin(user)
    member_count = select(func.count(Membership.id)).where(Membership.workspace_id == Workspace.id).correlate(Workspace).scalar_subquery()
    dataset_count = select(func.count(Dataset.id)).where(Dataset.workspace_id == Workspace.id).correlate(Workspace).scalar_subquery()
    storage_bytes = select(func.coalesce(func.sum(Dataset.size_bytes), 0)).where(Dataset.workspace_id == Workspace.id).correlate(Workspace).scalar_subquery()
    rows = (
        await db.execute(
            select(Workspace, User, member_count, dataset_count, storage_bytes)
            .join(Membership, Membership.workspace_id == Workspace.id)
            .join(User, User.id == Membership.user_id)
            .where(Membership.role == WorkspaceRole.owner)
            .order_by(Workspace.created_at.desc())
        )
    ).all()
    return [
        AdminWorkspaceOut(
            id=workspace.id,
            name=workspace.name,
            slug=workspace.slug,
            owner_id=owner.id,
            owner_name=owner.display_name,
            owner_username=owner.username,
            member_count=int(members or 0),
            dataset_count=int(datasets or 0),
            storage_bytes=int(size or 0),
            created_at=workspace.created_at,
        )
        for workspace, owner, members, datasets, size in rows
    ]


@router.get("/admin/workspaces/{workspace_id}/members", response_model=list[MemberOut])
async def list_platform_workspace_members(
    workspace_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[MemberOut]:
    require_platform_admin(user)
    if not await db.get(Workspace, workspace_id):
        raise HTTPException(status_code=404, detail="工作室不存在")
    rows = (
        await db.execute(
            select(User, Membership.role)
            .join(Membership, Membership.user_id == User.id)
            .where(Membership.workspace_id == workspace_id)
            .order_by(Membership.role, User.display_name)
        )
    ).all()
    return [MemberOut(id=member.id, username=member.username, display_name=member.display_name, role=role) for member, role in rows]


@router.delete("/admin/workspaces/{workspace_id}/members/{account_id}", status_code=204)
async def remove_platform_workspace_member(
    workspace_id: uuid.UUID,
    account_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> None:
    require_platform_admin(user)
    membership = await db.scalar(select(Membership).where(Membership.workspace_id == workspace_id, Membership.user_id == account_id))
    if not membership:
        raise HTTPException(status_code=404, detail="工作室成员不存在")
    if membership.role == WorkspaceRole.owner:
        raise HTTPException(status_code=409, detail="请先转移工作室管理员权限")
    await db.delete(membership)
    await db.commit()


@router.post("/admin/workspaces/{workspace_id}/transfer-owner", response_model=list[MemberOut])
async def transfer_platform_workspace_owner(
    workspace_id: uuid.UUID,
    payload: AdminTransferOwner,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[MemberOut]:
    require_platform_admin(user)
    target = await db.scalar(select(Membership).where(Membership.workspace_id == workspace_id, Membership.user_id == payload.user_id))
    if not target:
        raise HTTPException(status_code=404, detail="目标账号不是该工作室成员")
    await db.execute(
        update(Membership)
        .where(Membership.workspace_id == workspace_id, Membership.role == WorkspaceRole.owner)
        .values(role=WorkspaceRole.editor)
    )
    target.role = WorkspaceRole.owner
    workspace = await db.get(Workspace, workspace_id)
    if workspace:
        workspace.created_by = target.user_id
    await db.commit()
    return await list_platform_workspace_members(workspace_id, user, db)


@router.get("/admin/datasets", response_model=list[AdminDatasetOut])
async def list_platform_datasets(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[AdminDatasetOut]:
    require_platform_admin(user)
    rows = (
        await db.execute(
            select(Dataset, Workspace, User)
            .join(Workspace, Workspace.id == Dataset.workspace_id)
            .join(User, User.id == Dataset.owner_id)
            .order_by(Dataset.created_at.desc())
        )
    ).all()
    return [
        AdminDatasetOut(
            id=dataset.id,
            name=dataset.name,
            workspace_id=workspace.id,
            workspace_name=workspace.name,
            owner_id=owner.id,
            owner_name=owner.display_name,
            type=dataset.type,
            status=dataset.status,
            source_filename=dataset.source_filename,
            size_bytes=dataset.size_bytes,
            created_at=dataset.created_at,
        )
        for dataset, workspace, owner in rows
    ]

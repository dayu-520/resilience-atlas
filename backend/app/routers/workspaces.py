import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..database import get_db
from ..deps import require_membership
from ..models import (
    Membership,
    User,
    Workspace,
    WorkspaceApplication,
    WorkspaceApplicationStatus,
    WorkspaceRole,
)
from ..schemas import (
    MemberInvite,
    MemberOut,
    WorkspaceApplicationOut,
    WorkspaceApplicationPatch,
    WorkspaceOut,
)
from ..security import get_current_user

router = APIRouter()


@router.get("/workspaces", response_model=list[WorkspaceOut])
async def list_workspaces(user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)) -> list[WorkspaceOut]:
    rows = (
        await db.execute(
            select(Workspace, Membership.role)
            .join(Membership, Membership.workspace_id == Workspace.id)
            .where(Membership.user_id == user.id)
            .order_by(Workspace.created_at)
        )
    ).all()
    return [WorkspaceOut(id=item.id, name=item.name, slug=item.slug, role=role) for item, role in rows]


@router.get("/workspaces/{workspace_id}/members", response_model=list[MemberOut])
async def list_members(workspace_id: uuid.UUID, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)) -> list[MemberOut]:
    await require_membership(db, workspace_id, user.id)
    rows = (
        await db.execute(
            select(User, Membership.role).join(Membership).where(Membership.workspace_id == workspace_id)
        )
    ).all()
    return [MemberOut(id=member.id, username=member.username, display_name=member.display_name, role=role) for member, role in rows]


@router.post("/workspaces/{workspace_id}/members", response_model=MemberOut)
async def invite_member(payload: MemberInvite, workspace_id: uuid.UUID, user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)) -> MemberOut:
    membership = await require_membership(db, workspace_id, user.id)
    if membership.role != WorkspaceRole.owner:
        raise HTTPException(status_code=403, detail="只有工作空间所有者可以添加成员")
    member = await db.scalar(select(User).where(func.lower(User.username) == payload.username.strip().casefold()))
    if not member:
        raise HTTPException(status_code=404, detail="该用户名尚未注册")
    existing = await db.scalar(select(Membership).where(Membership.workspace_id == workspace_id, Membership.user_id == member.id))
    if existing:
        existing.role = payload.role
    else:
        db.add(Membership(workspace_id=workspace_id, user_id=member.id, role=payload.role))
    application = await db.scalar(
        select(WorkspaceApplication).where(
            WorkspaceApplication.workspace_id == workspace_id,
            WorkspaceApplication.user_id == member.id,
        )
    )
    if application:
        application.status = WorkspaceApplicationStatus.approved
        application.requested_role = payload.role
        application.reviewed_by = user.id
        application.reviewed_at = datetime.now(UTC)
    await db.commit()
    return MemberOut(id=member.id, username=member.username, display_name=member.display_name, role=payload.role)


@router.get("/workspaces/{workspace_id}/applications", response_model=list[WorkspaceApplicationOut])
async def list_workspace_applications(
    workspace_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> list[WorkspaceApplicationOut]:
    membership = await require_membership(db, workspace_id, user.id)
    if membership.role != WorkspaceRole.owner:
        raise HTTPException(status_code=403, detail="只有工作室所有者可以查看加入申请")
    rows = (
        await db.execute(
            select(WorkspaceApplication, User)
            .join(User, User.id == WorkspaceApplication.user_id)
            .where(
                WorkspaceApplication.workspace_id == workspace_id,
                WorkspaceApplication.status == WorkspaceApplicationStatus.pending,
            )
            .order_by(WorkspaceApplication.created_at)
        )
    ).all()
    return [
        WorkspaceApplicationOut(
            id=application.id,
            user_id=applicant.id,
            username=applicant.username,
            display_name=applicant.display_name,
            status=application.status,
            requested_role=application.requested_role,
            created_at=application.created_at,
        )
        for application, applicant in rows
    ]


@router.patch("/workspaces/{workspace_id}/applications/{application_id}", response_model=WorkspaceApplicationOut)
async def review_workspace_application(
    workspace_id: uuid.UUID,
    application_id: uuid.UUID,
    payload: WorkspaceApplicationPatch,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> WorkspaceApplicationOut:
    membership = await require_membership(db, workspace_id, user.id)
    if membership.role != WorkspaceRole.owner:
        raise HTTPException(status_code=403, detail="只有工作室所有者可以审批加入申请")
    if payload.role == WorkspaceRole.owner:
        raise HTTPException(status_code=422, detail="申请人不能直接设为工作室所有者")
    application = await db.scalar(
        select(WorkspaceApplication).where(
            WorkspaceApplication.id == application_id,
            WorkspaceApplication.workspace_id == workspace_id,
        )
    )
    if not application:
        raise HTTPException(status_code=404, detail="加入申请不存在")
    applicant = await db.get(User, application.user_id)
    if not applicant:
        raise HTTPException(status_code=404, detail="申请账号不存在")

    application.status = WorkspaceApplicationStatus(payload.status)
    application.reviewed_by = user.id
    application.reviewed_at = datetime.now(UTC)
    application.requested_role = payload.role
    if application.status == WorkspaceApplicationStatus.approved:
        existing = await db.scalar(
            select(Membership).where(
                Membership.workspace_id == workspace_id,
                Membership.user_id == applicant.id,
            )
        )
        if existing:
            existing.role = payload.role
        else:
            db.add(Membership(workspace_id=workspace_id, user_id=applicant.id, role=payload.role))
    await db.commit()
    return WorkspaceApplicationOut(
        id=application.id,
        user_id=applicant.id,
        username=applicant.username,
        display_name=applicant.display_name,
        status=application.status,
        requested_role=application.requested_role,
        created_at=application.created_at,
    )

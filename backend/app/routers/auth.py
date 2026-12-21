import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..database import get_db
from ..deps import is_platform_admin, slugify, user_out, workspace_key
from ..models import (
    BlockedUser,
    Membership,
    User,
    Workspace,
    WorkspaceApplication,
    WorkspaceApplicationStatus,
    WorkspaceRole,
)
from ..schemas import LoginRequest, RegistrationResponse, TokenResponse, UserCreate, UserOut
from ..security import create_access_token, get_current_user, hash_password, verify_password

router = APIRouter()


@router.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@router.post("/auth/register", response_model=RegistrationResponse, status_code=201)
async def register(
    payload: UserCreate,
    db: AsyncSession = Depends(get_db),
) -> RegistrationResponse:
    username = payload.username.strip().casefold()
    if await db.scalar(select(User.id).where(func.lower(User.username) == username)):
        raise HTTPException(status_code=409, detail="用户名已被注册")

    workspace_name = payload.workspace_name.strip()
    workspace = await db.scalar(
        select(Workspace).where(Workspace.name_key == workspace_key(workspace_name))
    )
    user = User(
        username=username,
        display_name=payload.display_name.strip(),
        password_hash=hash_password(payload.password),
    )
    db.add(user)
    await db.flush()

    if workspace:
        db.add(
            WorkspaceApplication(
                workspace_id=workspace.id,
                user_id=user.id,
                status=WorkspaceApplicationStatus.pending,
                requested_role=WorkspaceRole.editor,
            )
        )
        await db.commit()
        return RegistrationResponse(
            status="pending",
            message=f"已向“{workspace.name}”管理员提交加入申请，请等待审批后登录",
            user=user_out(user),
        )

    base_slug = slugify(workspace_name)
    slug = base_slug
    if await db.scalar(select(Workspace.id).where(Workspace.slug == slug)):
        slug = f"{base_slug}-{uuid.uuid4().hex[:6]}"
    workspace = Workspace(
        name=workspace_name,
        name_key=workspace_key(workspace_name),
        slug=slug,
        created_by=user.id,
    )
    db.add(workspace)
    await db.flush()
    db.add(Membership(workspace_id=workspace.id, user_id=user.id, role=WorkspaceRole.owner))
    await db.commit()
    return RegistrationResponse(
        status="active",
        message="工作室创建成功",
        access_token=create_access_token(user.id),
        user=user_out(user),
    )


@router.post("/auth/login", response_model=TokenResponse)
async def login(payload: LoginRequest, db: AsyncSession = Depends(get_db)) -> TokenResponse:
    username = payload.username.strip().casefold()
    user = await db.scalar(select(User).where(func.lower(User.username) == username))
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    if await db.scalar(select(BlockedUser.user_id).where(BlockedUser.user_id == user.id)):
        raise HTTPException(status_code=403, detail="账号已被平台管理员停用")
    if not is_platform_admin(user) and not await db.scalar(
        select(Membership.id).where(Membership.user_id == user.id)
    ):
        application = await db.scalar(
            select(WorkspaceApplication)
            .where(WorkspaceApplication.user_id == user.id)
            .order_by(WorkspaceApplication.created_at.desc())
        )
        if application and application.status == WorkspaceApplicationStatus.pending:
            raise HTTPException(status_code=403, detail="加入申请正在等待工作室管理员审批")
        if application and application.status == WorkspaceApplicationStatus.rejected:
            raise HTTPException(status_code=403, detail="加入申请未通过，请联系工作室管理员")
        raise HTTPException(status_code=403, detail="账号尚未加入任何工作室")
    return TokenResponse(access_token=create_access_token(user.id), user=user_out(user))


@router.get("/auth/me", response_model=UserOut)
async def me(user: User = Depends(get_current_user)) -> UserOut:
    return user_out(user)

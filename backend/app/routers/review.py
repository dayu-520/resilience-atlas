import uuid
from datetime import UTC, datetime

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from ..database import get_db
from ..deps import dataset_out, document_out, require_owner_membership
from ..models import (
    Dataset,
    Document,
    Membership,
    User,
    WorkspaceApplication,
    WorkspaceApplicationStatus,
)
from ..schemas import (
    AssetReviewDecision,
    DatasetOut,
    DocumentOut,
    WorkspaceApplicationOut,
    WorkspaceReviewQueueOut,
    WorkspaceReviewStats,
)
from ..security import get_current_user

router = APIRouter()


@router.get("/workspaces/{workspace_id}/review/queue", response_model=WorkspaceReviewQueueOut)
async def get_review_queue(
    workspace_id: uuid.UUID,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> WorkspaceReviewQueueOut:
    await require_owner_membership(db, workspace_id, user.id)

    pending_datasets = (
        await db.scalars(
            select(Dataset)
            .options(selectinload(Dataset.owner), selectinload(Dataset.project))
            .where(Dataset.workspace_id == workspace_id, Dataset.review_status == "pending_review")
            .order_by(Dataset.created_at.desc())
        )
    ).all()

    pending_documents = (
        await db.scalars(
            select(Document)
            .options(selectinload(Document.owner), selectinload(Document.project))
            .where(Document.workspace_id == workspace_id, Document.review_status == "pending_review")
            .order_by(Document.created_at.desc())
        )
    ).all()

    app_rows = (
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

    async def _count(model, status_val: str) -> int:
        return int(
            await db.scalar(
                select(func.count(model.id)).where(
                    model.workspace_id == workspace_id, model.review_status == status_val
                )
            )
            or 0
        )

    member_count = int(
        await db.scalar(select(func.count(Membership.id)).where(Membership.workspace_id == workspace_id))
        or 0
    )

    stats = WorkspaceReviewStats(
        approved_datasets=await _count(Dataset, "approved"),
        pending_datasets=len(pending_datasets),
        rejected_datasets=await _count(Dataset, "rejected"),
        approved_documents=await _count(Document, "approved"),
        pending_documents=len(pending_documents),
        rejected_documents=await _count(Document, "rejected"),
        pending_applications=len(app_rows),
        member_count=member_count,
    )

    return WorkspaceReviewQueueOut(
        pending_datasets=[dataset_out(d) for d in pending_datasets],
        pending_documents=[document_out(doc) for doc in pending_documents],
        pending_applications=[
            WorkspaceApplicationOut(
                id=application.id,
                user_id=applicant.id,
                username=applicant.username,
                display_name=applicant.display_name,
                status=application.status,
                requested_role=application.requested_role,
                created_at=application.created_at,
            )
            for application, applicant in app_rows
        ],
        stats=stats,
    )


@router.patch(
    "/workspaces/{workspace_id}/review/datasets/{dataset_id}",
    response_model=DatasetOut,
)
async def review_dataset(
    workspace_id: uuid.UUID,
    dataset_id: uuid.UUID,
    payload: AssetReviewDecision,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> DatasetOut:
    await require_owner_membership(db, workspace_id, user.id)
    dataset = await db.scalar(
        select(Dataset)
        .options(selectinload(Dataset.owner), selectinload(Dataset.project))
        .where(Dataset.id == dataset_id, Dataset.workspace_id == workspace_id)
    )
    if not dataset:
        raise HTTPException(status_code=404, detail="待审核数据集不存在")
    dataset.review_status = payload.status
    dataset.reviewed_by = user.id
    dataset.reviewed_at = datetime.now(UTC)
    dataset.review_note = (payload.note or "").strip() or None
    await db.commit()
    dataset = await db.scalar(
        select(Dataset)
        .options(selectinload(Dataset.owner), selectinload(Dataset.project))
        .where(Dataset.id == dataset_id)
    )
    assert dataset is not None
    return dataset_out(dataset)


@router.patch(
    "/workspaces/{workspace_id}/review/documents/{document_id}",
    response_model=DocumentOut,
)
async def review_document(
    workspace_id: uuid.UUID,
    document_id: uuid.UUID,
    payload: AssetReviewDecision,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> DocumentOut:
    await require_owner_membership(db, workspace_id, user.id)
    document = await db.scalar(
        select(Document)
        .options(selectinload(Document.owner), selectinload(Document.project))
        .where(Document.id == document_id, Document.workspace_id == workspace_id)
    )
    if not document:
        raise HTTPException(status_code=404, detail="待审核文献不存在")
    document.review_status = payload.status
    document.reviewed_by = user.id
    document.reviewed_at = datetime.now(UTC)
    document.review_note = (payload.note or "").strip() or None
    await db.commit()
    document = await db.scalar(
        select(Document)
        .options(selectinload(Document.owner), selectinload(Document.project))
        .where(Document.id == document_id)
    )
    assert document is not None
    return document_out(document)

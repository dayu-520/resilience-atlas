from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import literal_column, or_, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from ..models import AnalysisSnapshot, Document, KGEntity, KGRelation, ResearchProject
from ..rag.scope import build_document_visibility_conditions, compute_document_version_tag


def make_scope_key(
    project_id: uuid.UUID | None = None,
    exclude_doc_ids: set[str] | list[str] | None = None,
    *,
    viewer_user_id: uuid.UUID | None = None,
    visible_doc_ids: Sequence[uuid.UUID] | None = None,
) -> str:
    base = f"p:{project_id}" if project_id is not None else "p:all"
    exclusions = sorted({str(item).strip() for item in (exclude_doc_ids or []) if str(item).strip()})
    if visible_doc_ids is not None:
        return "acl-v1:" + _fingerprint(
            [base, exclusions, str(viewer_user_id), sorted(map(str, visible_doc_ids))]
        )
    if exclusions:
        digest = hashlib.sha256(",".join(exclusions).encode("utf-8")).hexdigest()[:16]
        return f"{base}|ex:{len(exclusions)}:{digest}"
    return base


def _fingerprint(parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


async def load_analysis_documents(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    *,
    project_id: uuid.UUID | None = None,
    exclude_doc_ids: set[str] | None = None,
    scope_doc_ids: Sequence[uuid.UUID] | None = None,
    viewer_user_id: uuid.UUID | None = None,
    include_unapproved: bool = False,
) -> list[Document]:
    conditions = build_document_visibility_conditions(
        workspace_id,
        project_id=project_id,
        scope_doc_ids=scope_doc_ids,
        viewer_user_id=viewer_user_id,
        include_unapproved=include_unapproved,
    )
    conditions.append(or_(
        Document.project_id.is_(None),
        Document.project_id.in_(
            select(ResearchProject.id).where(
                ResearchProject.workspace_id == workspace_id, ResearchProject.scope == "literature"
            )
        ),
    ))
    rows = await db.scalars(
        select(Document)
        .where(*conditions)
        .order_by(Document.created_at, Document.id)
        .execution_options(populate_existing=True)
    )
    return [doc for doc in rows.all() if str(doc.id) not in (exclude_doc_ids or ())]


def document_analysis_signature(documents: Sequence[Document]) -> tuple[tuple[str, str, str], ...]:
    return tuple(sorted(
        (str(doc.id), compute_document_version_tag(doc), str(doc.updated_at or ""))
        for doc in documents
    ))


ANALYSIS_ALGO_VERSION = "v4-luhn-backbone"


async def compute_corpus_fingerprint(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    documents: Sequence[Document],
    *,
    include_kg_sig: bool = False,
) -> str:
    parts: list[Any] = [ANALYSIS_ALGO_VERSION, document_analysis_signature(documents)]
    if include_kg_sig:
        # PostgreSQL's row version also changes on in-place description and embedding changes.
        for model in (KGEntity, KGRelation):
            rows = await db.execute(
                select(model.id, literal_column("xmin::text"))
                .where(model.workspace_id == workspace_id)
                .order_by(model.id)
            )
            parts.append([tuple(row) for row in rows.all()])
    return _fingerprint(parts)


async def get_snapshot_by_scope(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    view_type: str,
    scope_key: str,
    *,
    for_update: bool = False,
) -> AnalysisSnapshot | None:
    stmt = select(AnalysisSnapshot).where(
        AnalysisSnapshot.workspace_id == workspace_id,
        AnalysisSnapshot.view_type == view_type,
        AnalysisSnapshot.scope_key == scope_key,
    ).execution_options(populate_existing=True)
    return await db.scalar(stmt.with_for_update() if for_update else stmt)


async def save_snapshot(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    view_type: str,
    scope_key: str,
    *,
    params: dict[str, Any],
    corpus_fingerprint: str,
    doc_count: int,
    payload: dict[str, Any],
) -> AnalysisSnapshot:
    now = datetime.now(timezone.utc)
    fields = dict(
        params_json=params,
        corpus_fingerprint=corpus_fingerprint,
        doc_count=doc_count,
        payload_json=payload,
        updated_at=now,
    )
    stmt = (
        insert(AnalysisSnapshot)
        .values(workspace_id=workspace_id, view_type=view_type, scope_key=scope_key, **fields)
        .on_conflict_do_update(constraint="uq_analysis_snapshots_ws_view_scope", set_=fields)
        .returning(AnalysisSnapshot)
    )
    snapshot = await db.scalar(stmt.execution_options(populate_existing=True))
    assert snapshot is not None
    await db.commit()
    return snapshot

"""Unified research scope resolution, visibility filtering, and history authorization for RAG."""
from __future__ import annotations

import hashlib
import uuid
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..models import Document

ScopeMode = Literal["all", "selected"]

GENERIC_SCOPE_UNAVAILABLE_MSG = "所选文献已变化，请重新选择"
EMPTY_SELECTED_SCOPE_MSG = "请至少选择一篇文献"


class ScopeUnavailableError(ValueError):
    """Raised when an explicit document selection contains unavailable or unauthorized documents."""

    def __init__(self, message: str = GENERIC_SCOPE_UNAVAILABLE_MSG) -> None:
        super().__init__(message)


class ScopeConflictError(ValueError):
    """Raised when scope parameters conflict (e.g. scope_mode='selected' with empty doc list)."""


@dataclass
class ResolvedScope:
    """Resolved authorized scope for a single literature search or QA turn."""

    workspace_id: uuid.UUID
    project_id: uuid.UUID | None
    scope_mode: ScopeMode
    requested_doc_ids: list[uuid.UUID]
    effective_doc_ids: list[uuid.UUID]
    doc_versions: dict[str, str] = field(default_factory=dict)

    def to_snapshot(self) -> dict[str, Any]:
        """Serialize into a JSONB-safe per-turn scope snapshot."""
        return {
            "workspace_id": str(self.workspace_id),
            "project_id": str(self.project_id) if self.project_id else None,
            "scope_mode": self.scope_mode,
            "requested_doc_ids": [str(d) for d in self.requested_doc_ids],
            "effective_doc_ids": [str(d) for d in self.effective_doc_ids],
            "doc_versions": dict(self.doc_versions),
        }


def compute_document_version_tag(doc: Document) -> str:
    """Identify a source and one specific index generation, even for equal chunk counts."""
    parts = [
        str(doc.id),
        str(getattr(doc, "content_sha256", None) or ""),
        str(getattr(doc, "index_revision", None) or 1),
        str(getattr(doc, "project_id", None) or ""),
        str(getattr(doc, "title", None) or ""),
        str(getattr(doc, "year", None) or ""),
        str(doc.chunk_count or 0),
        str(doc.doc_type or "auto"),
        str(doc.source_key or ""),
        str(doc.markdown_key or ""),
    ]
    digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:24]
    return f"{doc.id}@{digest}"


def build_document_visibility_conditions(
    workspace_id: uuid.UUID,
    *,
    project_id: uuid.UUID | None = None,
    scope_doc_ids: Sequence[uuid.UUID] | None = None,
    viewer_user_id: uuid.UUID | None = None,
    include_unapproved: bool = False,
    ready_only: bool = True,
) -> list[Any]:
    """
    Build reusable SQLAlchemy filter conditions for Document visibility:
      workspace membership ∩ ready ∩ visible(approved or own or owner) ∩ project ∩ scope_doc_ids
    """
    conditions: list[Any] = [Document.workspace_id == workspace_id]
    if ready_only:
        conditions.append(Document.status == "ready")
    if not include_unapproved:
        if viewer_user_id is not None:
            conditions.append(
                or_(Document.review_status == "approved", Document.owner_id == viewer_user_id)
            )
        else:
            conditions.append(Document.review_status == "approved")
    if project_id is not None:
        conditions.append(Document.project_id == project_id)
    if scope_doc_ids is not None:
        conditions.append(Document.id.in_(list(scope_doc_ids)))
    return conditions


def normalize_requested_scope(
    *,
    scope_mode: ScopeMode | None = None,
    payload_doc_ids: Sequence[uuid.UUID] | None = None,
    session_doc_ids: Sequence[str | uuid.UUID] | None = None,
) -> tuple[ScopeMode, list[uuid.UUID]]:
    """
    Resolve backward-compatible scope_mode and requested doc UUIDs.
    - Legacy callers omitting scope_mode with empty payload_doc_ids mean 'all'.
    - scope_mode='selected' with empty doc_ids raises ScopeConflictError.
    - scope_mode='all' ignores session_doc_ids.
    """
    if scope_mode == "all":
        return "all", []

    effective: list[uuid.UUID] = []
    if payload_doc_ids is not None:
        effective = list(dict.fromkeys(payload_doc_ids))
    elif session_doc_ids:
        parsed: list[uuid.UUID] = []
        for raw in session_doc_ids:
            try:
                parsed.append(raw if isinstance(raw, uuid.UUID) else uuid.UUID(str(raw)))
            except ValueError:
                continue
        if not parsed:
            raise ScopeUnavailableError("会话的文献范围已失效，请重新选择")
        effective = list(dict.fromkeys(parsed))

    if scope_mode == "selected":
        if not effective:
            raise ScopeConflictError(EMPTY_SELECTED_SCOPE_MSG)
        return "selected", effective

    return ("selected" if effective else "all"), effective


async def resolve_literature_scope(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    *,
    viewer_user_id: uuid.UUID | None = None,
    include_unapproved: bool = False,
    project_id: uuid.UUID | None = None,
    scope_mode: ScopeMode | None = None,
    requested_doc_ids: Sequence[uuid.UUID] | None = None,
    session_doc_ids: Sequence[str | uuid.UUID] | None = None,
) -> ResolvedScope:
    """
    Intersect workspace membership, project, explicit selection, ready status, and visibility.
    Raises ScopeUnavailableError (generic message, no title leak) if any explicitly selected
    document is missing, unready, in another workspace/project, or unauthorized.
    """
    resolved_mode, req_ids = normalize_requested_scope(
        scope_mode=scope_mode,
        payload_doc_ids=requested_doc_ids,
        session_doc_ids=session_doc_ids,
    )

    conditions = build_document_visibility_conditions(
        workspace_id,
        project_id=project_id,
        scope_doc_ids=req_ids if resolved_mode == "selected" else None,
        viewer_user_id=viewer_user_id,
        include_unapproved=include_unapproved,
        ready_only=True,
    )
    visible_docs = (await db.scalars(select(Document).where(*conditions).execution_options(populate_existing=True))).all()
    visible_by_id = {doc.id: doc for doc in visible_docs}

    if resolved_mode == "selected":
        missing = [doc_id for doc_id in req_ids if doc_id not in visible_by_id]
        if missing:
            raise ScopeUnavailableError(GENERIC_SCOPE_UNAVAILABLE_MSG)
        effective_ids = [doc_id for doc_id in req_ids if doc_id in visible_by_id]
    else:
        effective_ids = [doc.id for doc in visible_docs]

    doc_versions = {
        str(doc_id): compute_document_version_tag(visible_by_id[doc_id])
        for doc_id in effective_ids
        if doc_id in visible_by_id
    }
    return ResolvedScope(
        workspace_id=workspace_id,
        project_id=project_id,
        scope_mode=resolved_mode,
        requested_doc_ids=req_ids,
        effective_doc_ids=effective_ids,
        doc_versions=doc_versions,
    )


def scope_changed(
    previous_snapshot: dict[str, Any] | None,
    current_snapshot: dict[str, Any] | None,
) -> bool:
    """Return True if the effective document scope or project changed between turns."""
    if not previous_snapshot or not current_snapshot:
        return False
    if previous_snapshot.get("project_id") != current_snapshot.get("project_id"):
        return True
    if previous_snapshot.get("scope_mode") != current_snapshot.get("scope_mode"):
        return True
    prev_ids = set(previous_snapshot.get("effective_doc_ids") or [])
    curr_ids = set(current_snapshot.get("effective_doc_ids") or [])
    return (prev_ids != curr_ids
            or previous_snapshot.get("doc_versions") != current_snapshot.get("doc_versions")
            or previous_snapshot.get("workspace_id") != current_snapshot.get("workspace_id"))


def filter_authorized_history(
    messages: Sequence[dict[str, Any]],
    *,
    current_scope_snapshot: dict[str, Any] | None,
    visible_doc_ids: Iterable[str | uuid.UUID] | None,
) -> list[dict[str, str]]:
    """
    Filter conversation history for follow-up coreference resolution:
    - If a previous turn had a different scope_snapshot from current_scope_snapshot, stop inheriting
      turns from before that scope change.
    - Exclude any assistant turn whose cited documents are no longer in visible_doc_ids.
    - Legacy rows without scope_snapshot cannot be verified as same-scope when current_scope_snapshot
      is narrowed to selected docs, so conservatively drop unverified assistant answers if needed.
    """
    visible_set = {str(d) for d in (visible_doc_ids or [])} if visible_doc_ids is not None else None
    current_effective = set((current_scope_snapshot or {}).get("effective_doc_ids") or [])

    # Walk from newest to oldest and stop at a scope boundary
    kept_reversed: list[dict[str, str]] = []
    for msg in reversed(list(messages)):
        role = str(msg.get("role") or "")
        content = str(msg.get("content") or "").strip()
        if role not in {"user", "assistant"} or not content:
            continue

        msg_snapshot = msg.get("scope_snapshot")
        if msg_snapshot and current_scope_snapshot:
            if scope_changed(msg_snapshot, current_scope_snapshot):
                break

        if role == "assistant":
            if current_scope_snapshot and not msg_snapshot:
                continue
            citations = msg.get("citations") or []
            cited_doc_ids = {
                str(c.get("document_id"))
                for c in citations
                if isinstance(c, dict) and c.get("document_id")
            }
            if visible_set is not None and cited_doc_ids and not cited_doc_ids.issubset(visible_set):
                continue
            if current_effective and cited_doc_ids and not cited_doc_ids.issubset(current_effective):
                continue

        kept_reversed.append({"role": role, "content": content})

    kept_reversed.reverse()
    return kept_reversed


def mask_unauthorized_citations(
    citations: Sequence[dict[str, Any]],
    visible_doc_ids: Iterable[str | uuid.UUID],
) -> tuple[list[dict[str, Any]], bool]:
    """
    Intersect persisted message citations with currently visible documents.
    Returns (sanitized_citations, any_masked).
    """
    visible_set = {str(d) for d in visible_doc_ids}
    sanitized: list[dict[str, Any]] = []
    any_masked = False
    for cit in citations:
        if not isinstance(cit, dict):
            continue
        doc_id = str(cit.get("document_id") or "")
        if doc_id and doc_id in visible_set:
            sanitized.append(cit)
        else:
            any_masked = True
            sanitized.append(
                {
                    "chunk_id": cit.get("chunk_id"),
                    "document_id": doc_id,
                    "document_title": "（该文献已不可用或权限已变更）",
                    "section_title": None,
                    "page_number": None,
                    "snippet": "当前账号无权查看该历史引用原文，或文献已被移除。",
                    "score": 0.0,
                    "unavailable": True,
                }
            )
    return sanitized, any_masked

def snapshot_still_visible(snapshot: dict | None, current: ResolvedScope) -> bool:
    """For a buffered stream, every originally eligible source must remain valid."""
    if not snapshot or snapshot.get("workspace_id") != str(current.workspace_id):
        return False
    versions = snapshot.get("doc_versions") or {}
    return all(
        doc_id in current.doc_versions and current.doc_versions[doc_id] == versions.get(doc_id)
        for doc_id in snapshot.get("effective_doc_ids", [])
    )


def history_payload(message: Any, current: ResolvedScope, live_chunks: set[tuple[str, str]]) -> dict:
    """Return only replayable text. A removed source can invalidate the entire synthesis."""
    snapshot = message.scope_snapshot or {}
    versions = snapshot.get("doc_versions") or {}
    citations = list(message.citations or [])
    evidence = list(message.evidence or [])
    graph = dict(message.graph_context or {})
    has_graph = any(graph.values())
    allowed = snapshot_still_visible(snapshot, current)
    sources = citations + evidence

    def valid(item: dict) -> bool:
        did = str(item.get("document_id") or "")
        if did not in current.doc_versions:
            return False
        if versions.get(did) == current.doc_versions[did]:
            return True
        # A pre-upgrade version used an 8-hex tag. Require the original chunk
        # identity to still be present and owned by this exact visible document.
        old_tag = versions.get(did, "")
        return (isinstance(old_tag, str) and old_tag.startswith(did + "@")
                and len(old_tag) == len(did) + 9
                and (did, str(item.get("chunk_id"))) in live_chunks)

    if message.role == "assistant" and (
        (has_graph and not allowed) or (not sources and not allowed)
        or not all(isinstance(item, dict) and valid(item) for item in sources)
    ):
        return dict(content="该回答的文献已变更或当前无权查看，请重新提问。",
                    citations=[], evidence=[], graph_context={}, answer_status="insufficient",
                    rewritten_query=None, scope_snapshot=None)
    check = message.verification or {}
    return dict(
        content=message.content, rewritten_query=message.rewritten_query if allowed else None,
        citations=citations, evidence=evidence, graph_context=graph,
        scope_snapshot=snapshot if allowed else None, answer_status=message.answer_status,
        citation_issues=check.get("citation_issues", []), missing_slots=check.get("missing_slots", []),
    )

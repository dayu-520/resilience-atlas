"""
Backwards-compatible facade for literature parsing, chunking, retrieval, ingestion, and RAG QA.

All core implementations live in `app.rag.*`. Existing callers and tests importing from
`app.services.literature` continue to work without modification.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from sqlalchemy.ext.asyncio import AsyncSession

from ..llm import EmbeddingClient, LLMClient
from ..rag import (
    DEFAULT_CHUNK_MAX_CHARS,
    DEFAULT_CHUNK_OVERLAP_CHARS,
    DEFAULT_GRADE_SCORE_THRESHOLD,
    DOCUMENT_MEDIA_TYPES,
    SUPPORTED_DOCUMENT_EXTENSIONS,
    ChunkData,
    DocumentTooLargeError,
    ParsedDocument,
    ParsedSegment,
    PreparedLiteratureQA,
    RagResult,
    RagState,
    _academic_rerank_candidates,
    _build_snippet,
    _build_unconfigured_llm_fallback,
    _call_external_rerank,
    _clean_text,
    _decode_text_bytes,
    _default_item_text,
    _detect_academic_heading,
    _extract_abstract,
    _extract_authors,
    _extract_centered_parent_window,
    _extract_keywords,
    _extract_overlap_tail,
    _extract_query_phrases,
    _extract_year,
    _fetch_adjacent_chunk_windows,
    _format_citation_header,
    _format_markdown_table,
    _is_references_heading,
    _merge_adjacent_segments,
    _parse_docx_bytes,
    _parse_markdown_or_text_bytes,
    _parse_pdf_bytes,
    _pick_title,
    _search_literature_chunks_internal,
    _split_lines_with_academic_structure,
    _split_long_text_units,
    _split_markdown_table_chunks,
    build_rag_graph,
    chunk_document_segments,
    citation_check_node,
    cosine_similarity,
    ensure_document_markdown,
    estimate_token_count,
    expand_academic_queries,
    expand_node,
    extract_deterministic_subqueries,
    format_chunk_context_header,
    generate_node,
    grade_node,
    ingest_document,
    parse_document_bytes,
    rechunk_document,
    reciprocal_rank_fusion,
    retrieve_node,
    rewrite_followup_query,
    rewrite_node,
    route_after_grade,
    route_node,
    run_rag,
    score_lexical_chunks,
    search_literature_chunks,
    tokenize_bilingual,
)
from ..rag import (
    answer_literature_question as _rag_answer_literature_question,
)
from ..rag import (
    prepare_literature_qa as _rag_prepare_literature_qa,
)
from ..schemas import LiteratureAskResponse

_ORIGINAL_SEARCH_CHUNKS = search_literature_chunks


async def prepare_literature_qa(
    db: AsyncSession | None,
    workspace_id: uuid.UUID,
    question: str,
    history_messages: Sequence[dict[str, str]] | None = None,
    project_id: uuid.UUID | None = None,
    scope_doc_ids: list[uuid.UUID] | None = None,
    top_k: int = 10,
    llm_client: LLMClient | None = None,
    embedding_client: EmbeddingClient | None = None,
    viewer_user_id: uuid.UUID | None = None,
    include_unapproved: bool = False,
) -> PreparedLiteratureQA:
    """Delegate to `app.rag.prepare_literature_qa`, preserving monkeypatched `search_literature_chunks`."""
    custom_search = (
        search_literature_chunks if search_literature_chunks is not _ORIGINAL_SEARCH_CHUNKS else None
    )
    return await _rag_prepare_literature_qa(
        db=db,
        workspace_id=workspace_id,
        question=question,
        history_messages=history_messages,
        project_id=project_id,
        scope_doc_ids=scope_doc_ids,
        top_k=top_k,
        llm_client=llm_client,
        embedding_client=embedding_client,
        viewer_user_id=viewer_user_id,
        include_unapproved=include_unapproved,
        search_fn=custom_search,
    )


async def answer_literature_question(
    db: AsyncSession | None,
    workspace_id: uuid.UUID,
    question: str,
    project_id: uuid.UUID | None = None,
    scope_doc_ids: list[uuid.UUID] | None = None,
    top_k: int = 10,
    llm_client: LLMClient | None = None,
    embedding_client: EmbeddingClient | None = None,
    viewer_user_id: uuid.UUID | None = None,
    include_unapproved: bool = False,
    *,
    use_agentic_rag: bool = False,
) -> LiteratureAskResponse:
    """Delegate to `app.rag.answer_literature_question`, preserving monkeypatched `search_literature_chunks`."""
    custom_search = (
        search_literature_chunks if search_literature_chunks is not _ORIGINAL_SEARCH_CHUNKS else None
    )
    return await _rag_answer_literature_question(
        db=db,
        workspace_id=workspace_id,
        question=question,
        project_id=project_id,
        scope_doc_ids=scope_doc_ids,
        top_k=top_k,
        llm_client=llm_client,
        embedding_client=embedding_client,
        viewer_user_id=viewer_user_id,
        include_unapproved=include_unapproved,
        use_agentic_rag=use_agentic_rag,
        search_fn=custom_search,
    )


__all__ = [
    "DEFAULT_CHUNK_MAX_CHARS",
    "DEFAULT_CHUNK_OVERLAP_CHARS",
    "DEFAULT_GRADE_SCORE_THRESHOLD",
    "DOCUMENT_MEDIA_TYPES",
    "SUPPORTED_DOCUMENT_EXTENSIONS",
    "ChunkData",
    "DocumentTooLargeError",
    "ParsedDocument",
    "ParsedSegment",
    "PreparedLiteratureQA",
    "RagResult",
    "RagState",
    "_academic_rerank_candidates",
    "_build_snippet",
    "_build_unconfigured_llm_fallback",
    "_call_external_rerank",
    "_clean_text",
    "_decode_text_bytes",
    "_default_item_text",
    "_detect_academic_heading",
    "_extract_abstract",
    "_extract_authors",
    "_extract_centered_parent_window",
    "_extract_keywords",
    "_extract_overlap_tail",
    "_extract_query_phrases",
    "_extract_year",
    "_fetch_adjacent_chunk_windows",
    "_format_citation_header",
    "_format_markdown_table",
    "_is_references_heading",
    "_merge_adjacent_segments",
    "_parse_docx_bytes",
    "_parse_markdown_or_text_bytes",
    "_parse_pdf_bytes",
    "_pick_title",
    "_search_literature_chunks_internal",
    "_split_lines_with_academic_structure",
    "_split_long_text_units",
    "_split_markdown_table_chunks",
    "answer_literature_question",
    "build_rag_graph",
    "chunk_document_segments",
    "citation_check_node",
    "cosine_similarity",
    "ensure_document_markdown",
    "estimate_token_count",
    "expand_academic_queries",
    "expand_node",
    "extract_deterministic_subqueries",
    "format_chunk_context_header",
    "generate_node",
    "grade_node",
    "ingest_document",
    "parse_document_bytes",
    "prepare_literature_qa",
    "rechunk_document",
    "reciprocal_rank_fusion",
    "retrieve_node",
    "rewrite_followup_query",
    "rewrite_node",
    "route_after_grade",
    "route_node",
    "run_rag",
    "score_lexical_chunks",
    "search_literature_chunks",
    "tokenize_bilingual",
]

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .models import (
    DatasetStatus,
    DatasetType,
    WorkspaceApplicationStatus,
    WorkspaceRole,
)


USERNAME_PATTERN = r"^[^\s/\\]+$"


class UserCreate(BaseModel):
    username: str = Field(min_length=2, max_length=40, pattern=USERNAME_PATTERN)
    password: str = Field(min_length=8, max_length=128)
    display_name: str = Field(min_length=1, max_length=80)
    workspace_name: str = Field(default="我的工作室", min_length=1, max_length=120)


class LoginRequest(BaseModel):
    username: str
    password: str


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    username: str
    display_name: str
    is_admin: bool = False


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


class RegistrationResponse(BaseModel):
    status: Literal["active", "pending"]
    message: str
    user: UserOut
    access_token: str | None = None
    token_type: str = "bearer"


class WorkspaceOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    name: str
    slug: str
    role: WorkspaceRole | None = None


class MemberInvite(BaseModel):
    username: str = Field(min_length=2, max_length=40)
    role: WorkspaceRole = WorkspaceRole.viewer


class MemberOut(BaseModel):
    id: uuid.UUID
    username: str
    display_name: str
    role: WorkspaceRole


class WorkspaceApplicationOut(BaseModel):
    id: uuid.UUID
    user_id: uuid.UUID
    username: str
    display_name: str
    status: WorkspaceApplicationStatus
    requested_role: WorkspaceRole
    created_at: datetime


class WorkspaceApplicationPatch(BaseModel):
    status: Literal["approved", "rejected"]
    role: WorkspaceRole = WorkspaceRole.viewer


class AdminUserOut(BaseModel):
    id: uuid.UUID
    username: str
    display_name: str
    created_at: datetime
    workspace_count: int
    is_blocked: bool
    is_admin: bool


class AdminUserPatch(BaseModel):
    blocked: bool


class AdminOverviewOut(BaseModel):
    user_count: int
    active_user_count: int
    blocked_user_count: int
    workspace_count: int
    dataset_count: int
    storage_bytes: int


class AdminWorkspaceOut(BaseModel):
    id: uuid.UUID
    name: str
    slug: str
    owner_id: uuid.UUID
    owner_name: str
    owner_username: str
    member_count: int
    dataset_count: int
    storage_bytes: int
    created_at: datetime


class AdminDatasetOut(BaseModel):
    id: uuid.UUID
    name: str
    workspace_id: uuid.UUID
    workspace_name: str
    owner_id: uuid.UUID
    owner_name: str
    type: DatasetType
    status: DatasetStatus
    source_filename: str
    size_bytes: int
    created_at: datetime


class AdminTransferOwner(BaseModel):
    user_id: uuid.UUID


ProjectScope = Literal["dataset", "literature"]


class ResearchProjectCreate(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=2000)
    color: str = Field(default="#3b82f6", max_length=24)
    scope: ProjectScope = "dataset"


class ResearchProjectPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=2000)
    color: str | None = Field(default=None, max_length=24)


class ResearchProjectOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    workspace_id: uuid.UUID
    scope: ProjectScope = "dataset"
    name: str
    description: str | None = None
    color: str = "#3b82f6"
    dataset_count: int = 0
    document_count: int = 0
    created_at: datetime
    updated_at: datetime


class DatasetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    workspace_id: uuid.UUID
    project_id: uuid.UUID | None = None
    project_name: str | None = None
    owner_id: uuid.UUID
    owner_name: str | None = None
    name: str
    description: str | None
    type: DatasetType
    status: DatasetStatus
    source_kind: str = "upload"
    review_status: str = "approved"
    review_note: str | None = None
    reviewed_at: datetime | None = None
    tags: list[str] = Field(default_factory=list)
    lineage: dict = Field(default_factory=dict)
    error_message: str | None
    geometry_type: str | None
    source_crs: str | None
    bounds: dict | None
    fields: list
    statistics: dict
    style: dict
    source_filename: str
    size_bytes: int
    feature_count: int | None
    created_at: datetime
    updated_at: datetime


class DatasetPatch(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=180)
    description: str | None = Field(default=None, max_length=4000)
    project_id: uuid.UUID | None = None
    tags: list[str] | None = None
    style: dict | None = None


class IdentifyRequest(BaseModel):
    lng: float = Field(ge=-180, le=180)
    lat: float = Field(ge=-90, le=90)


class IdentifyResponse(BaseModel):
    region: dict | None
    datasets: list[DatasetOut]
    point: dict[str, float]


class DocumentOcrProgressOut(BaseModel):
    stage: str = "ocr"
    done_pages: int = 0
    total_pages: int = 0
    engine: str | None = None
    message: str | None = None


class DocumentOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    workspace_id: uuid.UUID
    project_id: uuid.UUID | None = None
    project_name: str | None = None
    owner_id: uuid.UUID
    owner_name: str | None = None
    title: str
    authors: str | None = None
    year: int | None = None
    abstract: str | None = None
    keywords: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    source_filename: str
    size_bytes: int
    page_count: int
    chunk_count: int
    doc_type: str = "auto"
    has_markdown: bool = False
    has_source: bool = True
    embedding_model: str | None = None
    status: str
    review_status: str = "approved"
    review_note: str | None = None
    reviewed_at: datetime | None = None
    error_message: str | None = None
    ocr_progress: DocumentOcrProgressOut | None = None
    created_at: datetime
    updated_at: datetime


class DocumentPatch(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=240)
    authors: str | None = Field(default=None, max_length=300)
    year: int | None = Field(default=None, ge=1900, le=2100)
    abstract: str | None = Field(default=None, max_length=8000)
    keywords: list[str] | None = None
    tags: list[str] | None = None
    project_id: uuid.UUID | None = None


class LiteratureSearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=1000)
    project_id: uuid.UUID | None = None
    scope_doc_ids: list[uuid.UUID] | None = None
    top_k: int = Field(default=10, ge=1, le=20)


class LiteratureCitation(BaseModel):
    document_version: str | None = None
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    document_title: str
    authors: str | None = None
    year: int | None = None
    page_number: int | None = None
    section_title: str | None = None
    snippet: str
    score: float
    chunk_kind: str | None = None
    figure_label: str | None = None
    has_figure_image: bool = False
    parent_context: str | None = None
    parent_page_start: int | None = None
    parent_page_end: int | None = None


class LiteratureAskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    project_id: uuid.UUID | None = None
    scope_doc_ids: list[uuid.UUID] | None = None
    top_k: int = Field(default=10, ge=1, le=15)


class LiteratureAskResponse(BaseModel):
    citation_issues: list[str] = Field(default_factory=list)
    answer: str
    citations: list[LiteratureCitation]
    retrieval_mode: str
    rewritten_query: str | None = None
    graph_context: dict = Field(default_factory=dict)
    answer_status: str | None = None
    claims: list[dict] = Field(default_factory=list)
    evidence: list[dict] = Field(default_factory=list)
    missing_slots: list[str] = Field(default_factory=list)


class LiteratureSessionCreate(BaseModel):
    title: str | None = Field(default=None, max_length=180)
    scope_doc_ids: list[uuid.UUID] = Field(default_factory=list)


class LiteratureSessionPatch(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=180)
    scope_doc_ids: list[uuid.UUID] | None = None


class LiteratureMessageOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    session_id: uuid.UUID
    role: str
    content: str
    rewritten_query: str | None = None
    citations: list = Field(default_factory=list)
    graph_context: dict = Field(default_factory=dict)
    scope_snapshot: dict | None = None
    answer_status: str | None = None
    evidence: list | None = None
    citation_issues: list[str] = Field(default_factory=list)
    missing_slots: list[str] = Field(default_factory=list)
    created_at: datetime


class LiteratureSessionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: uuid.UUID
    workspace_id: uuid.UUID
    user_id: uuid.UUID
    title: str
    scope_doc_ids: list[str] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime
    message_count: int = 0


class LiteratureSessionDetailOut(LiteratureSessionOut):
    messages: list[LiteratureMessageOut] = Field(default_factory=list)


class LiteratureSessionAskRequest(BaseModel):
    scope_mode: Literal["all", "selected"] | None = None
    question: str = Field(min_length=1, max_length=4000)
    project_id: uuid.UUID | None = None
    scope_doc_ids: list[uuid.UUID] | None = None
    top_k: int = Field(default=10, ge=1, le=15)


class KGNodeOut(BaseModel):
    id: uuid.UUID
    name: str
    entity_type: str
    description: str = ""
    mention_count: int = 1
    source_doc_ids: list[str] = Field(default_factory=list)
    source_chunk_ids: list[str] = Field(default_factory=list)
    degree: int = 0
    weighted_degree: float = 0.0
    pagerank: float = 0.0
    betweenness: float = 0.0
    k_core: int = 0
    community_id: int = 0
    community_label: str = ""
    tier: str = "periphery"


class KGEdgeOut(BaseModel):
    id: uuid.UUID
    source_entity_id: uuid.UUID
    target_entity_id: uuid.UUID
    source_name: str = ""
    target_name: str = ""
    relation_type: str
    description: str = ""
    weight: float = 1.0
    source_doc_ids: list[str] = Field(default_factory=list)


class LLRTermOut(BaseModel):
    term: str
    llr: float
    p_value: float = 0.0


class KGCommunityOut(BaseModel):
    id: int
    label: str
    size: int
    hub_entity: str
    dominant_type: str = ""
    top_entities: list[str] = Field(default_factory=list)
    silhouette: float | None = None
    mean_year: float | None = None
    llr_label: str = ""
    top_llr_terms: list[LLRTermOut] = Field(default_factory=list)


class KGStatsOut(BaseModel):
    entity_count: int = 0
    relation_count: int = 0
    type_counts: dict[str, int] = Field(default_factory=dict)
    doc_coverage: int = 0
    total_docs: int = 0
    uncovered_docs: int = 0
    community_count: int = 0
    modularity_q: float = 0.0
    density: float = 0.0
    avg_clustering: float = 0.0


class AnalysisSnapshotMetaOut(BaseModel):
    from_snapshot: bool = False
    is_stale: bool = False
    snapshot_updated_at: datetime | None = None
    snapshot_doc_count: int = 0
    current_doc_count: int = 0
    saved_params: dict[str, Any] = Field(default_factory=dict)


class KnowledgeGraphOut(BaseModel):
    nodes: list[KGNodeOut] = Field(default_factory=list)
    edges: list[KGEdgeOut] = Field(default_factory=list)
    communities: list[KGCommunityOut] = Field(default_factory=list)
    stats: KGStatsOut
    snapshot: AnalysisSnapshotMetaOut | None = None


class CooccurrenceNodeOut(BaseModel):
    id: str
    term: str
    frequency: int
    doc_frequency: int
    chunk_frequency: int = 0
    tfidf: float = 0.0
    degree: int = 0
    weighted_degree: float = 0.0
    pagerank: float = 0.0
    betweenness: float = 0.0
    k_core: int = 0
    composite_score: float = 0.0
    tier: str = "periphery"
    community_id: int = 0
    community_label: str = ""
    source: str = "term_extraction"
    sample_doc_ids: list[str] = Field(default_factory=list)


class CooccurrenceEdgeOut(BaseModel):
    source: str
    target: str
    co_count: int
    salton_cosine: float = 0.0
    jaccard: float = 0.0
    weight: float = 1.0


class CooccurrenceMetaOut(BaseModel):
    node_count: int = 0
    edge_count: int = 0
    total_docs: int = 0
    total_chunks: int = 0
    community_count: int = 0
    modularity_q: float = 0.0
    weighted_silhouette: float = 0.0
    density: float = 0.0
    avg_clustering: float = 0.0
    tier_counts: dict[str, int] = Field(default_factory=dict)
    algorithm_summary: str = ""


class CooccurrenceNetworkOut(BaseModel):
    nodes: list[CooccurrenceNodeOut] = Field(default_factory=list)
    edges: list[CooccurrenceEdgeOut] = Field(default_factory=list)
    communities: list[KGCommunityOut] = Field(default_factory=list)
    meta: CooccurrenceMetaOut
    snapshot: AnalysisSnapshotMetaOut | None = None


class TopicChordEvidenceOut(BaseModel):
    document_id: str
    document_title: str
    page_number: int | None = None
    section_title: str | None = None
    snippet: str


class TopicChordTermOut(BaseModel):
    id: str
    term: str
    frequency: int
    topic_prob: float = 0.0
    relevance: float = 0.0
    weighted_degree: float = 0.0
    doc_frequency: int = 0
    sample_doc_ids: list[str] = Field(default_factory=list)


class TopicChordLinkOut(BaseModel):
    source: str
    target: str
    co_count: int
    salton_cosine: float = 0.0
    jaccard: float = 0.0
    weight: float = 1.0
    sample_evidence: list[TopicChordEvidenceOut] = Field(default_factory=list)


class TopicChordTopicOut(BaseModel):
    topic_id: int
    code: str  # "(a)", "(b)", "(c)" ...
    label: str
    llr_label: str = ""
    summary: str = ""
    doc_count: int = 0
    chunk_count: int = 0
    share: float = 0.0
    coherence_umass: float | None = None
    silhouette: float | None = None
    mean_year: float | None = None
    top_keywords: list[str] = Field(default_factory=list)
    top_llr_terms: list[LLRTermOut] = Field(default_factory=list)
    terms: list[TopicChordTermOut] = Field(default_factory=list)
    links: list[TopicChordLinkOut] = Field(default_factory=list)
    sample_doc_ids: list[str] = Field(default_factory=list)


class TopicChordMetaOut(BaseModel):
    method: str = "lda"  # "lda" | "louvain" | "semantic"
    topic_count: int = 0
    total_docs: int = 0
    total_chunks: int = 0
    vocab_size: int = 0
    lambda_relevance: float = 0.6
    perplexity: float | None = None
    coherence_umass: float | None = None
    modularity_q: float | None = None
    weighted_silhouette: float = 0.0
    algorithm_summary: str = ""


class TopicChordDiagramOut(BaseModel):
    topics: list[TopicChordTopicOut] = Field(default_factory=list)
    meta: TopicChordMetaOut
    snapshot: AnalysisSnapshotMetaOut | None = None


class TopicChordPolishItem(BaseModel):
    topic_id: int
    keywords: list[str] = Field(default_factory=list)


class TopicChordPolishRequest(BaseModel):
    topics: list[TopicChordPolishItem] = Field(default_factory=list)
    project_id: uuid.UUID | None = None
    exclude_doc_ids: list[str] | None = None


class TopicChordPolishResponse(BaseModel):
    titles: dict[str, str] = Field(default_factory=dict)
    snapshot_updated_at: datetime | None = None


class KGBuildRequest(BaseModel):
    doc_id: uuid.UUID | None = None
    project_id: uuid.UUID | None = None
    force: bool = False
    auto_refine: bool = True


class KGRefineRequest(BaseModel):
    project_id: uuid.UUID | None = None
    use_llm: bool = True
    similarity_threshold: float = Field(default=0.87, ge=0.75, le=0.98)


class KGRefineResultOut(BaseModel):
    workspace_id: uuid.UUID
    project_id: uuid.UUID | None = None
    before_entities: int = 0
    after_entities: int = 0
    merged_clusters: int = 0
    entities_merged: int = 0
    noise_removed: int = 0
    types_corrected: int = 0
    relations_before: int = 0
    relations_after: int = 0
    used_llm: bool = False
    sample_merges: list[dict[str, Any]] = Field(default_factory=list)
    sample_removed: list[str] = Field(default_factory=list)


class GraphCommunityProfileOut(BaseModel):
    community_id: int
    label: str
    core_focus: str
    key_terms: list[str] = Field(default_factory=list)
    doc_count: int = 0
    node_count: int = 0


class GraphBridgeConceptOut(BaseModel):
    name: str
    betweenness: float = 0.0
    connected_communities: list[str] = Field(default_factory=list)
    role_explanation: str = ""


class GraphResearchGapOut(BaseModel):
    community_a: str
    community_b: str
    cross_edges: int = 0
    gap_description: str = ""
    opportunity: str = ""


class GraphInsightRequest(BaseModel):
    view_type: Literal["kg", "cooccurrence", "topic_chord"] = "kg"
    project_id: uuid.UUID | None = None
    exclude_doc_ids: list[str] | None = None
    method: str = "semantic"
    num_topics: int = 4
    refresh: bool = False


class GraphInsightOut(BaseModel):
    view_type: Literal["kg", "cooccurrence", "topic_chord"]
    overview: str = ""
    community_profiles: list[GraphCommunityProfileOut] = Field(default_factory=list)
    bridge_concepts: list[GraphBridgeConceptOut] = Field(default_factory=list)
    research_gaps: list[GraphResearchGapOut] = Field(default_factory=list)
    used_llm: bool = False
    generated_at: datetime | None = None


class KGBuildStatusOut(BaseModel):
    workspace_id: uuid.UUID
    status: str = "idle"
    progress: float = 0.0
    processed_docs: int = 0
    total_docs: int = 0
    entities_created: int = 0
    relations_created: int = 0
    current_doc_title: str | None = None
    error: str | None = None
    updated_at: datetime | None = None


class DocumentChunkOut(BaseModel):
    id: uuid.UUID
    chunk_index: int
    page_number: int | None = None
    section_title: str | None = None
    token_count: int
    char_count: int
    content: str
    chunk_level: str = "child"
    parent_chunk_index: int | None = None
    chunk_kind: str = "section"
    heading_path: list[str] = Field(default_factory=list)
    page_end: int | None = None
    figure_label: str | None = None
    has_figure_image: bool = False


class DocumentMarkdownOut(BaseModel):
    document_id: uuid.UUID
    title: str
    doc_type: str
    page_count: int
    chunk_count: int
    markdown: str


class DocumentRechunkRequest(BaseModel):
    doc_type: Literal["auto", "report", "paper", "policy", "standard", "general"] = "auto"
    chunk_size: int = Field(default=680, ge=250, le=2000)
    chunk_overlap: int = Field(default=120, ge=0, le=400)


class AssetReviewDecision(BaseModel):
    status: Literal["approved", "rejected"]
    note: str | None = Field(default=None, max_length=1000)


class WorkspaceReviewStats(BaseModel):
    approved_datasets: int = 0
    pending_datasets: int = 0
    rejected_datasets: int = 0
    approved_documents: int = 0
    pending_documents: int = 0
    rejected_documents: int = 0
    pending_applications: int = 0
    member_count: int = 0


class WorkspaceReviewQueueOut(BaseModel):
    pending_datasets: list[DatasetOut] = Field(default_factory=list)
    pending_documents: list[DocumentOut] = Field(default_factory=list)
    pending_applications: list[WorkspaceApplicationOut] = Field(default_factory=list)
    stats: WorkspaceReviewStats

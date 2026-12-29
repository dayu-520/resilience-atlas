import type { FeatureCollection, Geometry } from 'geojson'

export type DataMode = 'shared' | 'local'
export type DatasetType = 'vector' | 'raster'
export type DatasetStatus = 'processing' | 'ready' | 'failed'
export type DatasetSourceKind = 'upload' | 'web_fetch' | 'agent_analysis'
export type WorkspaceRole = 'owner' | 'editor' | 'viewer'

export interface User {
  id: string
  username: string
  display_name: string
  is_admin?: boolean
}

export interface AdminUser extends User {
  created_at: string
  workspace_count: number
  is_blocked: boolean
  is_admin: boolean
}

export interface AdminOverview {
  user_count: number
  active_user_count: number
  blocked_user_count: number
  workspace_count: number
  dataset_count: number
  storage_bytes: number
}

export interface AdminWorkspace {
  id: string
  name: string
  slug: string
  owner_id: string
  owner_name: string
  owner_username: string
  member_count: number
  dataset_count: number
  storage_bytes: number
  created_at: string
}

export interface AdminDataset {
  id: string
  name: string
  workspace_id: string
  workspace_name: string
  owner_id: string
  owner_name: string
  type: DatasetType
  status: DatasetStatus
  source_filename: string
  size_bytes: number
  created_at: string
}

export interface Workspace {
  id: string
  name: string
  slug: string
  role: WorkspaceRole
}

export interface WorkspaceApplication {
  id: string
  user_id: string
  username: string
  display_name: string
  status: 'pending' | 'approved' | 'rejected'
  requested_role: WorkspaceRole
  created_at: string
}

export type ProjectScope = 'dataset' | 'literature'

export interface ResearchProject {
  id: string
  workspace_id: string
  scope?: ProjectScope
  name: string
  description?: string | null
  color: string
  dataset_count: number
  document_count: number
  created_at: string
  updated_at: string
}

export interface FieldInfo {
  name: string
  type: 'number' | 'text' | 'date'
}

export interface Bounds {
  west: number
  south: number
  east: number
  north: number
}

export interface Dataset {
  id: string
  workspace_id: string
  project_id?: string | null
  project_name?: string | null
  owner_id: string
  owner_name?: string | null
  name: string
  description?: string | null
  type: DatasetType
  status: DatasetStatus
  source_kind?: DatasetSourceKind | string
  review_status?: 'approved' | 'pending_review' | 'rejected' | string
  review_note?: string | null
  reviewed_at?: string | null
  tags?: string[]
  lineage?: Record<string, unknown>
  error_message?: string | null
  geometry_type?: string | null
  source_crs?: string | null
  bounds: Bounds | null
  fields: FieldInfo[]
  statistics: Record<string, unknown>
  style: Partial<LayerStyle>
  source_filename: string
  size_bytes: number
  feature_count?: number | null
  created_at: string
  updated_at: string
  local?: boolean
}

export type VectorRenderMode = 'single' | 'unique' | 'graduated'
export type LineDashStyle = 'solid' | 'dashed' | 'dotted' | 'dashdot'

export interface LayerStyle {
  opacity: number
  field: string | null
  vectorMode?: VectorRenderMode
  vectorClassify?: 'quantile' | 'equal' | 'manual'
  vectorManualBreaks?: string
  rampName: string
  reverseRamp?: boolean
  classes: number
  singleColor: string
  outlineColor: string
  outlineWeight?: number
  fillOpacity?: number
  hollowFill?: boolean
  weight: number
  dashStyle?: LineDashStyle
  lineCap?: 'round' | 'butt'
  roadCasing?: boolean
  casingColor?: string
  casingWidth?: number
  graduatedSize?: boolean
  minSize?: number
  maxSize?: number
  categoryPalette?: string
  categoryColors?: Record<string, string>
  radius: number
  rasterMode: 'classified' | 'continuous'
  classify: 'quantile' | 'equal' | 'manual'
  manualBreaks: string
  min: number
  max: number
  breaks: number[]
  legendTitle?: string
  legendUnit?: string
}

export interface LoadedLayer {
  dataset: Dataset
  style: LayerStyle
  visible: boolean
  loading: boolean
  detectedKind?: 'point' | 'line' | 'polygon'
  categoryValues?: string[]
  error?: string
}

export interface IdentifyResult {
  region: {
    adcode: string
    name: string
    level: string
    parent?: string | null
    geometry: Geometry
  } | null
  datasets: Dataset[]
  point: { lat: number; lng: number }
}

export interface LocalDatasetRecord {
  meta: Dataset
  preview: FeatureCollection | ArrayBuffer
  source: Blob
}

export type DocTypeTemplate = 'auto' | 'report' | 'paper' | 'policy' | 'standard' | 'general'

export interface DocumentOcrProgress {
  stage: string
  done_pages: number
  total_pages: number
  engine?: string | null
  message?: string | null
}

export interface DocumentItem {
  id: string
  workspace_id: string
  project_id?: string | null
  project_name?: string | null
  owner_id: string
  owner_name?: string | null
  title: string
  authors?: string | null
  year?: number | null
  abstract?: string | null
  keywords: string[]
  tags: string[]
  source_filename: string
  size_bytes: number
  page_count: number
  chunk_count: number
  doc_type?: DocTypeTemplate | string
  has_markdown?: boolean
  has_source?: boolean
  embedding_model?: string | null
  status: 'processing' | 'ready' | 'failed' | string
  review_status?: 'approved' | 'pending_review' | 'rejected' | string
  review_note?: string | null
  reviewed_at?: string | null
  error_message?: string | null
  ocr_progress?: DocumentOcrProgress | null
  created_at: string
  updated_at: string
}

export interface LiteratureCitation {
  document_version?: string | null
  chunk_id: string
  document_id: string
  document_title: string
  authors?: string | null
  year?: number | null
  page_number?: number | null
  section_title?: string | null
  snippet: string
  score: number
  chunk_kind?: string | null
  figure_label?: string | null
  has_figure_image?: boolean
  parent_context?: string | null
  parent_page_start?: number | null
  parent_page_end?: number | null
}

export interface LiteratureAskResponse {
  answer: string
  citations: LiteratureCitation[]
  retrieval_mode: string
  rewritten_query?: string | null
  graph_context?: LiteratureGraphContext
}

export interface LiteratureGraphEntityHit {
  id: string
  name: string
  entity_type: string
  description?: string
  mention_count?: number
  source_doc_ids?: string[]
}

export interface LiteratureGraphRelationHit {
  id?: string
  source: string
  target: string
  relation_type: string
  description?: string
  weight?: number
}

export interface LiteratureGraphContext {
  entities?: LiteratureGraphEntityHit[]
  relations?: LiteratureGraphRelationHit[]
  summary_text?: string
}

export interface LiteratureSession {
  id: string
  workspace_id: string
  user_id: string
  title: string
  scope_doc_ids: string[]
  created_at: string
  updated_at: string
  message_count: number
}

export interface LiteratureEvidenceItem {
  id: string
  citation_index: number
  document_id: string
  document_version: string
  document_title: string
  chunk_id: string
  table?: string | null
  row?: string | null
  column?: string | null
  quote?: string
  page?: number | null
  section_title?: string | null
  score?: number
}

export interface LiteratureMessage {
  id: string
  session_id: string
  role: 'user' | 'assistant' | string
  content: string
  rewritten_query?: string | null
  citations: LiteratureCitation[]
  graph_context?: LiteratureGraphContext
  scope_snapshot?: Record<string, unknown> | null
  answer_status?: 'answer' | 'partial' | 'insufficient' | 'extracts_only' | string | null
  evidence?: LiteratureEvidenceItem[] | null
  missing_slots?: string[]
  citation_issues?: string[]
  created_at: string
}

export interface LiteratureSessionDetail extends LiteratureSession {
  messages: LiteratureMessage[]
}

export interface KGNode {
  id: string
  name: string
  entity_type: string
  description: string
  mention_count: number
  source_doc_ids: string[]
  source_chunk_ids: string[]
  degree?: number
  weighted_degree?: number
  pagerank?: number
  betweenness?: number
  k_core?: number
  community_id?: number
  community_label?: string
  tier?: 'core' | 'semicore' | 'semiperiphery' | 'periphery' | string
}

export interface KGEdge {
  id: string
  source_entity_id: string
  target_entity_id: string
  source_name: string
  target_name: string
  relation_type: string
  description: string
  weight: number
  source_doc_ids: string[]
}

export interface LLRTermItem {
  term: string
  llr: number
  p_value: number
}

export interface KGCommunity {
  id: number
  label: string
  size: number
  hub_entity: string
  dominant_type?: string
  top_entities: string[]
  silhouette?: number | null
  mean_year?: number | null
  llr_label?: string
  top_llr_terms?: LLRTermItem[]
}

export interface KGStats {
  entity_count: number
  relation_count: number
  type_counts: Record<string, number>
  doc_coverage: number
  total_docs?: number
  uncovered_docs?: number
  community_count?: number
  modularity_q?: number
  density?: number
  avg_clustering?: number
}

export interface AnalysisSnapshotMeta {
  from_snapshot: boolean
  is_stale: boolean
  snapshot_updated_at?: string | null
  snapshot_doc_count: number
  current_doc_count: number
  saved_params?: Record<string, unknown>
}

export interface KnowledgeGraphData {
  nodes: KGNode[]
  edges: KGEdge[]
  communities?: KGCommunity[]
  stats: KGStats
  snapshot?: AnalysisSnapshotMeta | null
}

export interface CooccurrenceNode {
  id: string
  term: string
  frequency: number
  doc_frequency: number
  chunk_frequency: number
  tfidf: number
  degree: number
  weighted_degree: number
  pagerank: number
  betweenness: number
  k_core: number
  composite_score: number
  tier: 'core' | 'semicore' | 'semiperiphery' | 'periphery' | string
  community_id: number
  community_label: string
  source: 'kg_entity' | 'term_extraction' | string
  sample_doc_ids: string[]
}

export interface CooccurrenceEdge {
  source: string
  target: string
  co_count: number
  salton_cosine: number
  jaccard: number
  weight: number
}

export interface CooccurrenceMeta {
  node_count: number
  edge_count: number
  total_docs: number
  total_chunks: number
  community_count: number
  modularity_q: number
  weighted_silhouette?: number
  density: number
  avg_clustering: number
  tier_counts: Record<string, number>
  algorithm_summary: string
}

export interface CooccurrenceNetworkData {
  nodes: CooccurrenceNode[]
  edges: CooccurrenceEdge[]
  communities: KGCommunity[]
  meta: CooccurrenceMeta
  snapshot?: AnalysisSnapshotMeta | null
}

export interface TopicChordEvidence {
  document_id: string
  document_title: string
  page_number?: number | null
  section_title?: string | null
  snippet: string
}

export interface TopicChordTerm {
  id: string
  term: string
  frequency: number
  topic_prob: number
  relevance: number
  weighted_degree: number
  doc_frequency: number
  sample_doc_ids: string[]
}

export interface TopicChordLink {
  source: string
  target: string
  co_count: number
  salton_cosine: number
  jaccard: number
  weight: number
  sample_evidence: TopicChordEvidence[]
}

export interface TopicChordTopic {
  topic_id: number
  code: string
  label: string
  llr_label?: string
  summary?: string
  doc_count: number
  chunk_count: number
  share: number
  coherence_umass?: number | null
  silhouette?: number | null
  mean_year?: number | null
  top_keywords: string[]
  top_llr_terms?: LLRTermItem[]
  terms: TopicChordTerm[]
  links: TopicChordLink[]
  sample_doc_ids: string[]
}

export interface TopicChordMeta {
  method: 'lda' | 'louvain' | 'semantic' | string
  topic_count: number
  total_docs: number
  total_chunks: number
  vocab_size: number
  lambda_relevance: number
  perplexity?: number | null
  coherence_umass?: number | null
  modularity_q?: number | null
  weighted_silhouette?: number
  algorithm_summary: string
}

export interface TopicChordDiagramData {
  topics: TopicChordTopic[]
  meta: TopicChordMeta
  snapshot?: AnalysisSnapshotMeta | null
}

export interface KGBuildStatus {
  workspace_id: string
  status: 'idle' | 'running' | 'completed' | 'failed' | string
  progress: number
  processed_docs: number
  total_docs: number
  entities_created: number
  relations_created: number
  current_doc_title?: string | null
  error?: string | null
  updated_at?: string | null
}

export interface KGRefineResult {
  workspace_id: string
  project_id?: string | null
  before_entities: number
  after_entities: number
  merged_clusters: number
  entities_merged: number
  noise_removed: number
  types_corrected: number
  relations_before: number
  relations_after: number
  used_llm: boolean
  sample_merges: Array<{ primary: string; type: string; merged: string[] }>
  sample_removed: string[]
}

export interface GraphCommunityProfile {
  community_id: number
  label: string
  core_focus: string
  key_terms: string[]
  doc_count: number
  node_count: number
}

export interface GraphBridgeConcept {
  name: string
  betweenness: number
  connected_communities: string[]
  role_explanation: string
}

export interface GraphResearchGap {
  community_a: string
  community_b: string
  cross_edges: number
  gap_description: string
  opportunity: string
}

export interface GraphInsightData {
  view_type: 'kg' | 'cooccurrence' | 'topic_chord'
  overview: string
  community_profiles: GraphCommunityProfile[]
  bridge_concepts: GraphBridgeConcept[]
  research_gaps: GraphResearchGap[]
  used_llm: boolean
  generated_at?: string | null
}

export interface DocumentChunkItem {
  id: string
  chunk_index: number
  page_number?: number | null
  page_end?: number | null
  section_title?: string | null
  token_count: number
  char_count: number
  content: string
  chunk_level?: 'parent' | 'child' | string
  parent_chunk_index?: number | null
  chunk_kind?: 'section' | 'clause' | 'table' | 'figure' | 'paragraph' | string
  heading_path?: string[]
  figure_label?: string | null
  has_figure_image?: boolean
}

export interface DocumentMarkdownResponse {
  document_id: string
  title: string
  doc_type: string
  page_count: number
  chunk_count: number
  markdown: string
}

export interface WorkspaceReviewStats {
  approved_datasets: number
  pending_datasets: number
  rejected_datasets: number
  approved_documents: number
  pending_documents: number
  rejected_documents: number
  pending_applications: number
  member_count: number
}

export interface WorkspaceReviewQueue {
  pending_datasets: Dataset[]
  pending_documents: DocumentItem[]
  pending_applications: WorkspaceApplication[]
  stats: WorkspaceReviewStats
}

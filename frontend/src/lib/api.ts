import type {
  AdminDataset,
  AdminOverview,
  AdminUser,
  AdminWorkspace,
  CooccurrenceNetworkData,
  TopicChordDiagramData,
  Dataset,
  DocumentChunkItem,
  DocumentItem,
  DocumentMarkdownResponse,
  IdentifyResult,
  KGBuildStatus,
  KGRefineResult,
  GraphInsightData,
  KnowledgeGraphData,
  LiteratureAskResponse,
  LiteratureCitation,
  LiteratureSession,
  LiteratureSessionDetail,
  ProjectScope,
  ResearchProject,
  User,
  Workspace,
  WorkspaceApplication,
  WorkspaceReviewQueue,
  WorkspaceRole,
} from '../types'

const API_URL = (import.meta.env.VITE_API_URL || 'http://localhost:8000/api').replace(/\/$/, '')
const TOKEN_KEY = 'resilience_atlas_token'

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message)
  }
}

export const authToken = {
  get: () => localStorage.getItem(TOKEN_KEY),
  set: (token: string) => localStorage.setItem(TOKEN_KEY, token),
  clear: () => localStorage.removeItem(TOKEN_KEY),
}

async function request<T>(path: string, options: RequestInit = {}): Promise<T> {
  const headers = new Headers(options.headers)
  const token = authToken.get()
  if (token) headers.set('Authorization', `Bearer ${token}`)
  if (options.body && !(options.body instanceof FormData)) headers.set('Content-Type', 'application/json')
  const response = await fetch(`${API_URL}${path}`, { ...options, headers })
  if (!response.ok) {
    let message = `请求失败 (${response.status})`
    try {
      const payload = await response.json()
      message = payload.detail || message
    } catch { /* response was not JSON */ }
    if (response.status === 401) authToken.clear()
    throw new ApiError(response.status, message)
  }
  if (response.status === 204) return undefined as T
  return response.json() as Promise<T>
}

export interface SseStreamEvent {
  event: string
  data: Record<string, unknown>
}

export const api = {
  async login(username: string, password: string) {
    const result = await request<{ access_token: string; user: User }>('/auth/login', {
      method: 'POST', body: JSON.stringify({ username, password }),
    })
    authToken.set(result.access_token)
    return result.user
  },
  async register(input: { username: string; password: string; display_name: string; workspace_name: string }) {
    const result = await request<{ status: 'active' | 'pending'; message: string; access_token: string | null; user: User }>('/auth/register', {
      method: 'POST', body: JSON.stringify(input),
    })
    if (result.access_token) authToken.set(result.access_token)
    return result
  },
  me: () => request<User>('/auth/me'),
  workspaces: () => request<Workspace[]>('/workspaces'),

  // Research Projects (scoped independently per workspace: dataset vs literature)
  projects: (workspaceId: string, scope?: ProjectScope) =>
    request<ResearchProject[]>(`/workspaces/${workspaceId}/projects${scope ? `?scope=${scope}` : ''}`),
  createProject: (
    workspaceId: string,
    input: { name: string; description?: string; color?: string; scope?: ProjectScope },
  ) =>
    request<ResearchProject>(`/workspaces/${workspaceId}/projects`, {
      method: 'POST',
      body: JSON.stringify(input),
    }),
  patchProject: (projectId: string, patch: { name?: string; description?: string; color?: string }) =>
    request<ResearchProject>(`/projects/${projectId}`, {
      method: 'PATCH',
      body: JSON.stringify(patch),
    }),
  deleteProject: (projectId: string) => request<void>(`/projects/${projectId}`, { method: 'DELETE' }),

  // Datasets
  datasets: (workspaceId: string, query = '', projectId?: string | null) => {
    const params = new URLSearchParams()
    if (query) params.set('query', query)
    if (projectId) params.set('project_id', projectId)
    const qs = params.toString()
    return request<Dataset[]>(`/workspaces/${workspaceId}/datasets${qs ? `?${qs}` : ''}`)
  },
  async upload(
    workspaceId: string,
    file: File,
    name: string,
    epsg?: string,
    description = '',
    projectId?: string | null,
    tags = '',
  ) {
    const form = new FormData()
    form.append('file', file)
    form.append('name', name)
    form.append('description', description)
    if (epsg) form.append('epsg', epsg)
    if (projectId) form.append('project_id', projectId)
    if (tags) form.append('tags', tags)
    return request<Dataset>(`/workspaces/${workspaceId}/datasets`, { method: 'POST', body: form })
  },
  patchDataset: (
    id: string,
    patch: Partial<Pick<Dataset, 'name' | 'description' | 'style' | 'project_id' | 'tags'>>,
  ) => request<Dataset>(`/datasets/${id}`, { method: 'PATCH', body: JSON.stringify(patch) }),
  deleteDataset: (id: string) => request<void>(`/datasets/${id}`, { method: 'DELETE' }),
  async preview(id: string): Promise<Response> {
    const response = await fetch(`${API_URL}/datasets/${id}/preview`, { headers: { Authorization: `Bearer ${authToken.get()}` } })
    if (!response.ok) throw new ApiError(response.status, '无法读取地图预览')
    return response
  },
  async download(
    id: string,
    filename: string,
    options?: { format?: 'geojson' | 'gpkg' | 'shp' | 'csv'; crs?: 'wgs84' | 'gcj02' },
  ) {
    const params = new URLSearchParams()
    if (options?.format) params.set('format', options.format)
    if (options?.crs) params.set('crs', options.crs)
    const qs = params.toString()
    const response = await fetch(`${API_URL}/datasets/${id}/download${qs ? `?${qs}` : ''}`, {
      headers: { Authorization: `Bearer ${authToken.get()}` },
    })
    if (!response.ok) throw new ApiError(response.status, '下载失败')
    const url = URL.createObjectURL(await response.blob())
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = filename
    anchor.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  },
  identify: async (workspaceId: string, lng: number, lat: number): Promise<IdentifyResult> => {
    const result = await request<Omit<IdentifyResult, 'point'>>(`/workspaces/${workspaceId}/identify?lng=${lng}&lat=${lat}`)
    return { ...result, point: { lng, lat } }
  },

  // Literature & Hybrid RAG
  documents: (workspaceId: string, query = '', projectId?: string | null) => {
    const params = new URLSearchParams()
    if (query) params.set('query', query)
    if (projectId) params.set('project_id', projectId)
    const qs = params.toString()
    return request<DocumentItem[]>(`/workspaces/${workspaceId}/documents${qs ? `?${qs}` : ''}`)
  },
  async uploadDocument(
    workspaceId: string,
    file: File,
    meta: {
      title?: string
      authors?: string
      year?: string
      projectId?: string | null
      tags?: string
      docType?: string
    } = {},
  ) {
    const form = new FormData()
    form.append('file', file)
    if (meta.title) form.append('title', meta.title)
    if (meta.authors) form.append('authors', meta.authors)
    if (meta.year) form.append('year', meta.year)
    if (meta.projectId) form.append('project_id', meta.projectId)
    if (meta.tags) form.append('tags', meta.tags)
    if (meta.docType) form.append('doc_type', meta.docType)
    return request<DocumentItem>(`/workspaces/${workspaceId}/documents`, { method: 'POST', body: form })
  },
  async documentPreviewBlobUrl(id: string): Promise<string> {
    const response = await fetch(`${API_URL}/documents/${id}/preview`, {
      headers: { Authorization: `Bearer ${authToken.get()}` },
    })
    if (!response.ok) throw new ApiError(response.status, '无法在线预览文献')
    const bytes = await response.arrayBuffer()
    return URL.createObjectURL(new Blob([bytes], { type: 'application/pdf' }))
  },
  async documentFigureBlobUrl(documentId: string, chunkId: string): Promise<string> {
    const response = await fetch(`${API_URL}/documents/${documentId}/figures/${chunkId}`, {
      headers: { Authorization: `Bearer ${authToken.get()}` },
    })
    if (!response.ok) throw new ApiError(response.status, '无法加载插图')
    return URL.createObjectURL(await response.blob())
  },
  getDocument: (id: string) => request<DocumentItem>(`/documents/${id}`),
  documentMarkdown: (id: string) => request<DocumentMarkdownResponse>(`/documents/${id}/markdown`),
  documentChunks: (id: string) => request<DocumentChunkItem[]>(`/documents/${id}/chunks`),
  rechunkDocument: (
    id: string,
    payload: {
      doc_type: 'auto' | 'report' | 'paper' | 'policy' | 'standard' | 'general'
      chunk_size: number
      chunk_overlap: number
    },
  ) =>
    request<DocumentItem>(`/documents/${id}/rechunk`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  async replaceDocumentSource(id: string, file: File, docType: string = 'auto') {
    const form = new FormData()
    form.append('file', file)
    form.append('doc_type', docType)
    return request<DocumentItem>(`/documents/${id}/replace-source`, { method: 'POST', body: form })
  },
  patchDocument: (
    id: string,
    patch: Partial<Pick<DocumentItem, 'title' | 'authors' | 'year' | 'abstract' | 'keywords' | 'tags' | 'project_id'>>,
  ) => request<DocumentItem>(`/documents/${id}`, { method: 'PATCH', body: JSON.stringify(patch) }),
  deleteDocument: (id: string) => request<void>(`/documents/${id}`, { method: 'DELETE' }),
  async downloadDocument(id: string, filename: string) {
    const response = await fetch(`${API_URL}/documents/${id}/download`, {
      headers: { Authorization: `Bearer ${authToken.get()}` },
    })
    if (!response.ok) throw new ApiError(response.status, '文献下载失败')
    const url = URL.createObjectURL(await response.blob())
    const anchor = document.createElement('a')
    anchor.href = url
    anchor.download = filename
    anchor.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  },
  searchLiterature: (workspaceId: string, query: string, projectId?: string | null, topK = 10) =>
    request<LiteratureCitation[]>(`/workspaces/${workspaceId}/literature/search`, {
      method: 'POST',
      body: JSON.stringify({ query, project_id: projectId || null, top_k: topK }),
    }),
  askLiterature: (workspaceId: string, question: string, projectId?: string | null, topK = 10) =>
    request<LiteratureAskResponse>(`/workspaces/${workspaceId}/literature/ask`, {
      method: 'POST',
      body: JSON.stringify({ question, project_id: projectId || null, top_k: topK }),
    }),
  literatureSessions: (workspaceId: string) =>
    request<LiteratureSession[]>(`/workspaces/${workspaceId}/literature/sessions`),
  createLiteratureSession: (
    workspaceId: string,
    input: { title?: string; scope_doc_ids?: string[] } = {},
  ) =>
    request<LiteratureSession>(`/workspaces/${workspaceId}/literature/sessions`, {
      method: 'POST',
      body: JSON.stringify(input),
    }),
  literatureRun: (sessionId: string) =>
    request<{ running: boolean; done: boolean }>(`/literature/sessions/${sessionId}/active-run`),
  getLiteratureSession: (sessionId: string) =>
    request<LiteratureSessionDetail>(`/literature/sessions/${sessionId}`),
  patchLiteratureSession: (
    sessionId: string,
    patch: { title?: string; scope_doc_ids?: string[] },
  ) =>
    request<LiteratureSession>(`/literature/sessions/${sessionId}`, {
      method: 'PATCH',
      body: JSON.stringify(patch),
    }),
  deleteLiteratureSession: (sessionId: string) =>
    request<void>(`/literature/sessions/${sessionId}`, { method: 'DELETE' }),
  async streamLiteratureAsk(
    sessionId: string,
    payload: { question: string; scope_mode?: 'all' | 'selected'; project_id?: string | null; scope_doc_ids?: string[] | null; top_k?: number },
    onEvent: (event: SseStreamEvent) => void,
    signal?: AbortSignal,
  ): Promise<void> {
    const response = await fetch(`${API_URL}/literature/sessions/${sessionId}/ask/stream`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${authToken.get() || ''}`,
        'Content-Type': 'application/json',
        Accept: 'text/event-stream',
      },
      body: JSON.stringify(payload),
      signal,
    })
    if (!response.ok) {
      let message = `文献问答请求失败 (${response.status})`
      try {
        const err = await response.json()
        message = err.detail || message
      } catch { /* ignore */ }
      throw new ApiError(response.status, message)
    }
    const reader = response.body?.getReader()
    if (!reader) return
    const decoder = new TextDecoder()
    let buffer = ''
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const blocks = buffer.split(/\r?\n\r?\n/)
      buffer = blocks.pop() || ''
      for (const block of blocks) {
        if (!block.trim()) continue
        let eventName = 'message'
        const dataLines: string[] = []
        for (const line of block.split(/\r?\n/)) {
          if (line.startsWith('event:')) eventName = line.slice(6).trim()
          else if (line.startsWith('data:')) dataLines.push(line.slice(5).trim())
        }
        if (!dataLines.length) continue
        try {
          const parsed = JSON.parse(dataLines.join('\n')) as Record<string, unknown>
          onEvent({ event: eventName, data: parsed })
        } catch { /* ignore malformed frame */ }
      }
    }
  },
  knowledgeGraph: (
    workspaceId: string,
    params: {
      entityType?: string
      q?: string
      maxNodes?: number
      includeNoise?: boolean
      projectId?: string | null
      excludeDocIds?: string[]
      useSaved?: boolean
      refresh?: boolean
    } = {},
  ) => {
    const qs = new URLSearchParams()
    if (params.entityType) qs.set('entity_type', params.entityType)
    if (params.q) qs.set('q', params.q)
    if (params.maxNodes) qs.set('max_nodes', String(params.maxNodes))
    if (params.includeNoise) qs.set('include_noise', 'true')
    if (params.projectId) qs.set('project_id', params.projectId)
    if (params.excludeDocIds?.length) qs.set('exclude_doc_ids', params.excludeDocIds.join(','))
    if (params.useSaved) qs.set('use_saved', 'true')
    if (params.refresh) qs.set('refresh', 'true')
    const queryStr = qs.toString()
    return request<KnowledgeGraphData>(
      `/workspaces/${workspaceId}/knowledge-graph${queryStr ? `?${queryStr}` : ''}`,
    )
  },
  buildKnowledgeGraph: (
    workspaceId: string,
    input: { doc_id?: string | null; project_id?: string | null; force?: boolean; auto_refine?: boolean } = {},
  ) =>
    request<KGBuildStatus>(`/workspaces/${workspaceId}/knowledge-graph/build`, {
      method: 'POST',
      body: JSON.stringify(input),
    }),
  refineKnowledgeGraph: (
    workspaceId: string,
    input: { project_id?: string | null; use_llm?: boolean; similarity_threshold?: number } = {},
  ) =>
    request<KGRefineResult>(`/workspaces/${workspaceId}/knowledge-graph/refine`, {
      method: 'POST',
      body: JSON.stringify(input),
    }),
  graphAiInsight: (
    workspaceId: string,
    input: {
      view_type: 'kg' | 'cooccurrence' | 'topic_chord'
      project_id?: string | null
      exclude_doc_ids?: string[]
      method?: string
      num_topics?: number
      refresh?: boolean
    },
  ) =>
    request<GraphInsightData>(`/workspaces/${workspaceId}/literature/graph-insight`, {
      method: 'POST',
      body: JSON.stringify(input),
    }),
  knowledgeGraphStatus: (workspaceId: string) =>
    request<KGBuildStatus>(`/workspaces/${workspaceId}/knowledge-graph/status`),
  literatureCooccurrence: (
    workspaceId: string,
    params: {
      topN?: number
      minFreq?: number
      minCooccurrence?: number
      useAiRefine?: boolean
      projectId?: string | null
      excludeDocIds?: string[]
      useSaved?: boolean
      refresh?: boolean
    } = {},
  ) => {
    const qs = new URLSearchParams()
    if (params.topN) qs.set('top_n', String(params.topN))
    if (params.minFreq) qs.set('min_freq', String(params.minFreq))
    if (params.minCooccurrence) qs.set('min_cooccurrence', String(params.minCooccurrence))
    if (typeof params.useAiRefine === 'boolean') qs.set('use_ai_refine', params.useAiRefine ? 'true' : 'false')
    if (params.projectId) qs.set('project_id', params.projectId)
    if (params.excludeDocIds?.length) qs.set('exclude_doc_ids', params.excludeDocIds.join(','))
    if (params.useSaved) qs.set('use_saved', 'true')
    if (params.refresh) qs.set('refresh', 'true')
    const queryStr = qs.toString()
    return request<CooccurrenceNetworkData>(
      `/workspaces/${workspaceId}/literature/cooccurrence${queryStr ? `?${queryStr}` : ''}`,
    )
  },
  literatureTopicChord: (
    workspaceId: string,
    params: {
      method?: 'lda' | 'louvain' | 'semantic'
      numTopics?: number
      termsPerTopic?: number
      minFreq?: number
      minCooccurrence?: number
      lambdaRelevance?: number
      useLlmNaming?: boolean
      projectId?: string | null
      excludeDocIds?: string[]
      useSaved?: boolean
      refresh?: boolean
    } = {},
  ) => {
    const qs = new URLSearchParams()
    if (params.method) qs.set('method', params.method)
    if (params.numTopics) qs.set('num_topics', String(params.numTopics))
    if (params.termsPerTopic) qs.set('terms_per_topic', String(params.termsPerTopic))
    if (params.minFreq) qs.set('min_freq', String(params.minFreq))
    if (params.minCooccurrence) qs.set('min_cooccurrence', String(params.minCooccurrence))
    if (typeof params.lambdaRelevance === 'number') qs.set('lambda_relevance', String(params.lambdaRelevance))
    if (params.useLlmNaming) qs.set('use_llm_naming', 'true')
    if (params.projectId) qs.set('project_id', params.projectId)
    if (params.excludeDocIds?.length) qs.set('exclude_doc_ids', params.excludeDocIds.join(','))
    if (params.useSaved) qs.set('use_saved', 'true')
    if (params.refresh) qs.set('refresh', 'true')
    const queryStr = qs.toString()
    return request<TopicChordDiagramData>(
      `/workspaces/${workspaceId}/literature/topic-chord${queryStr ? `?${queryStr}` : ''}`,
    )
  },
  polishTopicChordTitles: (
    workspaceId: string,
    payload: {
      topics: Array<{ topic_id: number; keywords: string[] }>
      project_id?: string | null
      exclude_doc_ids?: string[]
    },
  ) =>
    request<{ titles: Record<string, string>; snapshot_updated_at?: string | null }>(
      `/workspaces/${workspaceId}/literature/topic-chord/polish-titles`,
      {
        method: 'POST',
        body: JSON.stringify(payload),
      },
    ),

  // Workspace Admin Review Console
  reviewQueue: (workspaceId: string) =>
    request<WorkspaceReviewQueue>(`/workspaces/${workspaceId}/review/queue`),
  reviewDataset: (workspaceId: string, datasetId: string, status: 'approved' | 'rejected', note = '') =>
    request<Dataset>(`/workspaces/${workspaceId}/review/datasets/${datasetId}`, {
      method: 'PATCH',
      body: JSON.stringify({ status, note: note || null }),
    }),
  reviewDocument: (workspaceId: string, documentId: string, status: 'approved' | 'rejected', note = '') =>
    request<DocumentItem>(`/workspaces/${workspaceId}/review/documents/${documentId}`, {
      method: 'PATCH',
      body: JSON.stringify({ status, note: note || null }),
    }),

  // Team & Admin
  members: (workspaceId: string) => request<Array<User & { role: WorkspaceRole }>>(`/workspaces/${workspaceId}/members`),
  invite: (workspaceId: string, username: string, role: WorkspaceRole) => request(`/workspaces/${workspaceId}/members`, { method: 'POST', body: JSON.stringify({ username, role }) }),
  applications: (workspaceId: string) => request<WorkspaceApplication[]>(`/workspaces/${workspaceId}/applications`),
  reviewApplication: (workspaceId: string, applicationId: string, status: 'approved' | 'rejected', role: WorkspaceRole = 'viewer') => request<WorkspaceApplication>(`/workspaces/${workspaceId}/applications/${applicationId}`, { method: 'PATCH', body: JSON.stringify({ status, role }) }),
  adminUsers: () => request<AdminUser[]>('/admin/users'),
  setUserBlocked: (id: string, blocked: boolean) => request<AdminUser>(`/admin/users/${id}`, { method: 'PATCH', body: JSON.stringify({ blocked }) }),
  deleteAdminUser: (id: string) => request<void>(`/admin/users/${id}`, { method: 'DELETE' }),
  adminOverview: () => request<AdminOverview>('/admin/overview'),
  adminWorkspaces: () => request<AdminWorkspace[]>('/admin/workspaces'),
  adminWorkspaceMembers: (workspaceId: string) => request<Array<User & { role: WorkspaceRole }>>(`/admin/workspaces/${workspaceId}/members`),
  removeAdminWorkspaceMember: (workspaceId: string, userId: string) => request<void>(`/admin/workspaces/${workspaceId}/members/${userId}`, { method: 'DELETE' }),
  transferAdminWorkspaceOwner: (workspaceId: string, userId: string) => request<Array<User & { role: WorkspaceRole }>>(`/admin/workspaces/${workspaceId}/transfer-owner`, { method: 'POST', body: JSON.stringify({ user_id: userId }) }),
  adminDatasets: () => request<AdminDataset[]>('/admin/datasets'),
}

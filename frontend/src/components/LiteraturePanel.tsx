import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import {
  ArrowLeft,
  BookOpen,
  Cloud,
  Disc3,
  Download,
  FileCode,
  FileText,
  FolderPlus,
  GripHorizontal,
  Layers,
  LoaderCircle,
  MessageSquarePlus,
  MessageSquareText,
  Moon,
  Network,
  Orbit,
  Pencil,
  Plus,
  ScanText,
  Search,
  Send,
  Sparkles,
  Square,
  Sun,
  Trash2,
  UploadCloud,
  X,
} from 'lucide-react'
import { api } from '../lib/api'
import { useAppStore } from '../store'
import type {
  DocumentItem,
  KGStats,
  LiteratureCitation,
  LiteratureGraphContext,
  LiteratureMessage,
  LiteratureSession,
} from '../types'
import { CitationCardDeck } from './CitationCardDeck'
import { CooccurrenceView } from './CooccurrenceView'
import { DocumentReaderModal } from './DocumentReaderModal'
import { KnowledgeGraphView } from './KnowledgeGraphView'
import { LiteratureAnswer } from './LiteratureAnswer'
import { TopicChordView } from './TopicChordView'

type StudioView = 'qa' | 'library' | 'kg' | 'cooccurrence' | 'chord'
type DocTypeChoice = 'auto' | 'report' | 'paper' | 'policy' | 'standard' | 'general'

interface PendingDoc {
  file: File
  title: string
  authors: string
  year: string
  tags: string
  projectId: string
  docType: DocTypeChoice
}

interface Props {
  onBackToMap?: () => void
}

const SAMPLE_QUESTIONS = [
  '当前文献库中有哪些城市韧性评价指标与权重方法？',
  '文献里主要采用了哪些空间分析或计量建模方法？',
  '研究区在灾害适应或基础设施韧性方面有哪些关键结论？',
  '对比不同文献对核心影响因子的实证发现与规划启示',
]

const LIBRARY_GROUP_COLORS = ['#8a7352', '#3d8a7a', '#55759b', '#7e6a96', '#b8686d', '#3e8e66', '#9e7d4b', '#4d8299']

function sizeLabel(bytes: number) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`
}

function fileExt(filename: string) {
  return (filename.split('.').pop() || '').toLowerCase()
}

export function LiteraturePanel({ onBackToMap }: Props) {
  const mode = useAppStore((state) => state.mode)
  const workspace = useAppStore((state) => state.workspace)
  const allProjects = useAppStore((state) => state.projects)
  const activeProjectId = useAppStore((state) => state.activeLiteratureProjectId)
  const documents = useAppStore((state) => state.documents)
  const setMode = useAppStore((state) => state.setMode)
  const setProjects = useAppStore((state) => state.setProjects)
  const setActiveProjectId = useAppStore((state) => state.setActiveLiteratureProjectId)
  const setDocuments = useAppStore((state) => state.setDocuments)
  const upsertDocument = useAppStore((state) => state.upsertDocument)
  const removeDocumentState = useAppStore((state) => state.removeDocument)
  const setBusy = useAppStore((state) => state.setBusy)
  const notify = useAppStore((state) => state.notify)
  const user = useAppStore((state) => state.user)

  // Default landing view is the clean Juice Lab × Antigravity Chat Stage ('qa')
  const [view, setView] = useState<StudioView>('qa')
  const [sidebarSearch, setSidebarSearch] = useState('')
  const [query, setQuery] = useState('')
  const [dragging, setDragging] = useState(false)
  const [pending, setPending] = useState<PendingDoc[]>([])
  const [loadingDocs, setLoadingDocs] = useState(false)
  const [allDocCount, setAllDocCount] = useState<number | null>(null)
  const [retryingDocs, setRetryingDocs] = useState<Record<string, boolean>>({})
  const [showGroupModal, setShowGroupModal] = useState(false)
  const [editingGroupId, setEditingGroupId] = useState<string | null>(null)
  const [groupName, setGroupName] = useState('')
  const [groupDesc, setGroupDesc] = useState('')
  const [groupColor, setGroupColor] = useState(LIBRARY_GROUP_COLORS[0])
  const [savingGroup, setSavingGroup] = useState(false)
  const replaceTargetDocRef = useRef<DocumentItem | null>(null)
  const replaceInputRef = useRef<HTMLInputElement>(null)
  const [kgStats, setKgStats] = useState<KGStats | null>(null)
  const [readingState, setReadingState] = useState<{
    doc: DocumentItem
    tab: 'markdown' | 'pdf' | 'chunks'
    page?: number | null
  } | null>(null)

  // Theme sync for footer switcher
  const [theme, setTheme] = useState<'light' | 'dark'>(() =>
    typeof document !== 'undefined' && document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light',
  )

  useEffect(() => {
    if (typeof document === 'undefined') return
    const sync = () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light')
    sync()
    const observer = new MutationObserver(sync)
    observer.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] })
    return () => observer.disconnect()
  }, [])

  function toggleTheme() {
    const next = theme === 'dark' ? 'light' : 'dark'
    document.documentElement.dataset.theme = next
    localStorage.setItem('resilience_theme', next)
    setTheme(next)
  }

  // RAG Q&A session & streaming states
  const [sessions, setSessions] = useState<LiteratureSession[]>([])
  const [activeSessionId, setActiveSessionId] = useState<string | null>(null)
  const [messages, setMessages] = useState<LiteratureMessage[]>([])
  const [loadingSession, setLoadingSession] = useState(false)
  const [scopeMode, setScopeMode] = useState<'all' | 'selected'>('all')
  const [scopeDocIds, setScopeDocIds] = useState<string[]>([])
  const [showScopePicker, setShowScopePicker] = useState(false)
  const [topK, setTopK] = useState<6 | 10 | 15>(10)
  const [answerMode, setAnswerMode] = useState<'deep' | 'evidence'>('deep')

  // Top / Bottom Full-Width Split Evidence Dock state
  const [activeCitationMsgId, setActiveCitationMsgId] = useState<string | null>(null)
  const [activeCitationIdx, setActiveCitationIdx] = useState<number>(0)
  const [evidenceDockCollapsed, setEvidenceDockCollapsed] = useState(false)
  const [splitRatio, setSplitRatio] = useState(0.54)
  const [isSplitting, setIsSplitting] = useState(false)

  const [question, setQuestion] = useState('')
  const [asking, setAsking] = useState(false)
  const [streamingQuestion, setStreamingQuestion] = useState('')
  const [streamingAnswer, setStreamingAnswer] = useState('')
  const [streamingCitations, setStreamingCitations] = useState<LiteratureCitation[]>([])
  const [streamingGraphCtx, setStreamingGraphCtx] = useState<LiteratureGraphContext | null>(null)
  const [streamingRewrittenQuery, setStreamingRewrittenQuery] = useState<string | null>(null)
  const [askError, setAskError] = useState('')
  const [copiedMsgId, setCopiedMsgId] = useState<string | null>(null)

  const questionRef = useRef<HTMLTextAreaElement>(null)
  const follow = useRef(true)
  const thread = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const abortRef = useRef<AbortController | null>(null)
  const splitContainerRef = useRef<HTMLDivElement>(null)
  const requests = useRef({ history: 0, docs: 0, sessions: 0 })

  useEffect(() => {
    setActiveSessionId(null)
    setMessages([])
    setSessions([])
    setStreamingCitations([])
    setStreamingGraphCtx(null)
    setStreamingQuestion('')
    setStreamingAnswer('')
    setScopeMode('all')
    setScopeDocIds([])
    setLoadingSession(false)
    setAsking(false)
    const counters = requests.current
    return () => {
      counters.history++
      counters.sessions++
      counters.docs++
      abortRef.current?.abort()
      abortRef.current = null
    }
  }, [workspace?.id, user?.id, mode])

  useEffect(() => {
    setLoadingSession(false)
    setStreamingQuestion('')
    setStreamingAnswer('')
    setStreamingCitations([])
    const counters = requests.current
    return () => {
      counters.history++
      counters.docs++
      abortRef.current?.abort()
    }
  }, [activeProjectId])

  useEffect(() => {
    const el = thread.current
    if (el && follow.current) el.scrollTop = el.scrollHeight
  }, [messages, streamingAnswer, streamingQuestion, view])

  const editable = mode === 'shared' && !!workspace
  const canDeleteDoc = (doc: DocumentItem) =>
    !!workspace && (workspace.role === 'owner' || doc.owner_id === user?.id)

  const projects = useMemo(
    () => allProjects.filter((project) => project.scope === 'literature'),
    [allProjects],
  )

  const projectMap = useMemo(() => {
    const map = new Map<string, (typeof projects)[number]>()
    for (const project of projects) map.set(project.id, project)
    return map
  }, [projects])

  const activeProject = activeProjectId ? projectMap.get(activeProjectId) || null : null

  const refreshProjects = useCallback(async () => {
    if (mode !== 'shared' || !workspace) return
    try {
      setProjects(await api.projects(workspace.id))
    } catch {
      /* soft error */
    }
  }, [mode, setProjects, workspace])

  const libraryQuery = view === 'library' ? query.trim() : ''
  const refreshDocuments = useCallback(async () => {
    const request = ++requests.current.docs
    if (mode !== 'shared' || !workspace) {
      setLoadingDocs(false)
      setDocuments([])
      return
    }
    setLoadingDocs(true)
    try {
      const list = await api.documents(workspace.id, libraryQuery, activeProjectId)
      if (request !== requests.current.docs) return
      setDocuments(list)
      if (!activeProjectId && !libraryQuery.trim()) {
        setAllDocCount(list.length)
      }
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '无法读取文献知识库' })
    } finally {
      if (request === requests.current.docs) setLoadingDocs(false)
    }
  }, [activeProjectId, libraryQuery, mode, notify, setDocuments, workspace])

  const refreshSessions = useCallback(async () => {
    const request = ++requests.current.sessions
    if (mode !== 'shared' || !workspace) {
      setSessions([])
      return
    }
    try {
      const rows = await api.literatureSessions(workspace.id)
      if (request === requests.current.sessions) setSessions(rows)
    } catch {
      /* ignore soft session list error */
    }
  }, [mode, workspace])

  const loadSessionDetail = useCallback(
    async (sessionId: string) => {
      const request = ++requests.current.history
      abortRef.current?.abort()
      setActiveSessionId(null)
      setMessages([])
      setActiveCitationMsgId(null)
      setLoadingSession(true)
      setView('qa')
      try {
        // An interrupted browser connection does not cancel the server task.
        // Recover the committed result without posting another model request.
        let run = await api.literatureRun(sessionId)
        const deadline = Date.now() + 180_000
        while (run.running && request === requests.current.history) {
          if (Date.now() > deadline) throw new Error("后台仍在处理，请稍后重新打开会话。")
          await new Promise((resolve) => window.setTimeout(resolve, 1500))
          if (request !== requests.current.history) return
          run = await api.literatureRun(sessionId)
        }
        if (request !== requests.current.history) return
        const detail = await api.getLiteratureSession(sessionId)
        if (request !== requests.current.history) return
        setActiveSessionId(detail.id)
        const loaded = detail.messages || []
        setMessages(loaded)
        const lastWithCites = [...loaded]
          .reverse()
          .find((m) => m.role === 'assistant' && m.citations?.length > 0)
        setActiveCitationMsgId(lastWithCites?.id ?? null)
        setActiveCitationIdx(0)
        const scoped = detail.scope_doc_ids || []
        setScopeDocIds(scoped)
        setScopeMode(scoped.length > 0 ? 'selected' : 'all')
        follow.current = true
        setAskError('')
        setShowScopePicker(false)
      } catch (error) {
        notify({ type: 'error', message: error instanceof Error ? error.message : '无法加载对话历史' })
      } finally {
        if (request === requests.current.history) setLoadingSession(false)
      }
    },
    [notify],
  )

  useEffect(() => {
    void refreshProjects()
  }, [refreshProjects])

  useEffect(() => {
    void refreshDocuments()
  }, [refreshDocuments])

  useEffect(() => {
    void refreshSessions()
  }, [refreshSessions])

  useEffect(() => {
    setKgStats(null)
    if (mode !== 'shared' || !workspace) return
    let cancelled = false
    api.knowledgeGraph(workspace.id, { maxNodes: 120, projectId: activeProjectId, useSaved: true })
      .then((res) => { if (!cancelled) setKgStats(res.stats) })
      .catch(() => { if (!cancelled) setKgStats(null) })
    return () => { cancelled = true }
  }, [mode, workspace, activeProjectId])

  const totalDocCount = useMemo(() => {
    if (!activeProjectId) return documents.length
    if (allDocCount !== null) return allDocCount
    return projects.reduce((sum, p) => sum + (p.document_count || 0), 0)
  }, [activeProjectId, allDocCount, documents.length, projects])

  const readyDocs = useMemo(
    () => documents.filter((doc) => doc.status === 'ready' && (!activeProjectId || doc.project_id === activeProjectId)),
    [activeProjectId, documents],
  )

  const libraryMetrics = useMemo(() => {
    let ready = 0
    let chunks = 0
    let pages = 0
    for (const d of documents) {
      if (d.status === 'ready') ready += 1
      chunks += d.chunk_count || 0
      pages += d.page_count || 0
    }
    return { total: documents.length, ready, chunks, pages }
  }, [documents])

  const filteredSessions = useMemo(() => {
    const q = sidebarSearch.trim().toLowerCase()
    if (!q) return sessions
    return sessions.filter((s) => s.title.toLowerCase().includes(q))
  }, [sessions, sidebarSearch])

  function chooseFiles(files: FileList | File[]) {
    const accepted = Array.from(files).filter((file) => /\.(pdf|docx|md|txt)$/i.test(file.name))
    if (!accepted.length) {
      return notify({ type: 'error', message: '请选择 PDF、DOCX、Markdown 或 TXT 文献文件' })
    }
    const seen = new Set<string>()
    const unique: File[] = []
    let dupInBatch = 0
    for (const file of accepted) {
      const sig = `${file.name.toLowerCase()}::${file.size}`
      if (seen.has(sig)) {
        dupInBatch++
        continue
      }
      seen.add(sig)
      unique.push(file)
    }
    if (dupInBatch > 0) {
      notify({ type: 'info', message: `已自动过滤本次重复选择的 ${dupInBatch} 个相同文件` })
    }
    setPending(
      unique.map((file) => ({
        file,
        title: file.name.replace(/\.[^.]+$/, ''),
        authors: '',
        year: '',
        tags: '',
        projectId: activeProjectId || '',
        docType: 'auto',
      })),
    )
  }

  const processingDocIdsKey = useMemo(
    () =>
      documents
        .filter((d) => d.status === 'processing')
        .map((d) => d.id)
        .sort()
        .join(','),
    [documents],
  )

  useEffect(() => {
    if (mode !== 'shared' || !processingDocIdsKey) return
    const ids = processingDocIdsKey.split(',').filter(Boolean)
    let cancelled = false
    const timer = window.setInterval(() => {
      void Promise.all(
        ids.map(async (id) => {
          try {
            const latest = await api.getDocument(id)
            if (cancelled) return
            upsertDocument(latest)
            if (latest.status === 'ready') {
              void refreshProjects()
              notify({
                type: 'success',
                message: `「${latest.title}」OCR 解析完成，已生成 ${latest.chunk_count} 个检索切片`,
              })
            } else if (latest.status === 'failed') {
              notify({
                type: 'error',
                message: `「${latest.title}」OCR 解析失败：${latest.error_message || '请重试'}`,
              })
            }
          } catch {
            /* ignore transient polling errors */
          }
        }),
      )
    }, 2000)
    return () => {
      cancelled = true
      window.clearInterval(timer)
    }
  }, [mode, notify, processingDocIdsKey, refreshProjects, upsertDocument])

  async function uploadPending() {
    if (!pending.length || !workspace) return
    const items = [...pending]
    let succeeded = 0
    let backgroundProcessingCount = 0
    let skippedDuplicates = 0
    let completed = 0
    const concurrency = Math.min(3, items.length)
    let cursor = 0
    setBusy(`正在并发上传入库 0 / ${items.length}`)

    const worker = async () => {
      while (cursor < items.length) {
        const idx = cursor++
        const item = items[idx]
        try {
          const created = await api.uploadDocument(workspace.id, item.file, {
            title: item.title.trim() || item.file.name.replace(/\.[^.]+$/, ''),
            authors: item.authors.trim() || undefined,
            year: item.year.trim() || undefined,
            tags: item.tags.trim() || undefined,
            projectId: item.projectId || null,
            docType: item.docType,
          })
          if (created.status === 'processing') {
            backgroundProcessingCount++
          } else {
            succeeded++
          }
        } catch (error) {
          const msg = error instanceof Error ? error.message : '上传入库失败'
          const status = typeof (error as { status?: unknown })?.status === 'number'
            ? (error as { status: number }).status
            : 0
          if (status === 409 || msg.includes('已自动去重')) {
            skippedDuplicates++
            notify({ type: 'info', message: `${item.file.name}：${msg}` })
          } else {
            notify({ type: 'error', message: `${item.file.name}：${msg}` })
          }
        } finally {
          completed++
          setBusy(`正在并发上传入库 ${completed} / ${items.length}`)
        }
      }
    }

    await Promise.all(Array.from({ length: concurrency }, () => worker()))
    setBusy(null)
    setPending([])
    await Promise.all([refreshDocuments(), refreshProjects()])
    if (succeeded && backgroundProcessingCount) {
      notify({
        type: 'success',
        message: `已即时入库 ${succeeded} 篇，另有 ${backgroundProcessingCount} 篇已进入后台并发解析队列`,
      })
    } else if (backgroundProcessingCount) {
      notify({
        type: 'info',
        message: `已上传 ${backgroundProcessingCount} 篇文献并进入后台并发解析与向量索引队列，可继续其他操作`,
      })
    } else if (succeeded) {
      notify({
        type: 'success',
        message:
          skippedDuplicates > 0
            ? `已入库 ${succeeded} 篇文献，自动去重跳过 ${skippedDuplicates} 篇重复文件`
            : `已入库 ${succeeded} 篇文献并建立检索索引`,
      })
    }
  }

  async function handleDownloadDoc(docId: string, filename: string) {
    try {
      await api.downloadDocument(docId, filename)
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '文献下载失败' })
    }
  }

  async function handleOcrRetry(doc: DocumentItem) {
    if (retryingDocs[doc.id]) return
    const allowedTypes = new Set<DocTypeChoice>(['auto', 'report', 'paper', 'policy', 'standard', 'general'])
    const docType: DocTypeChoice =
      doc.doc_type && allowedTypes.has(doc.doc_type as DocTypeChoice)
        ? (doc.doc_type as DocTypeChoice)
        : 'auto'
    setRetryingDocs((prev) => ({ ...prev, [doc.id]: true }))
    try {
      const updated = await api.rechunkDocument(doc.id, {
        doc_type: docType,
        chunk_size: 900,
        chunk_overlap: 150,
      })
      upsertDocument(updated)
      await refreshProjects()
      if (updated.status === 'ready') {
        notify({ type: 'success', message: `「${updated.title}」OCR 重新解析成功，已生成 ${updated.chunk_count} 个检索切片` })
      } else {
        notify({ type: 'info', message: `「${updated.title}」已进入后台双引擎 OCR 识别，进度将实时刷新` })
      }
    } catch (error) {
      notify({
        type: 'error',
        message: `OCR 重新解析失败：${error instanceof Error ? error.message : '请检查 PDF 文件或后端 OCR 配置'}`,
      })
    } finally {
      setRetryingDocs((prev) => {
        const next = { ...prev }
        delete next[doc.id]
        return next
      })
    }
  }

  function triggerReplaceSource(doc: DocumentItem) {
    replaceTargetDocRef.current = doc
    replaceInputRef.current?.click()
  }

  async function handleReplaceSourceFile(file: File | null | undefined) {
    const target = replaceTargetDocRef.current
    replaceTargetDocRef.current = null
    if (!target || !file) return
    const allowedTypes = new Set<DocTypeChoice>(['auto', 'report', 'paper', 'policy', 'standard', 'general'])
    const docType: DocTypeChoice =
      target.doc_type && allowedTypes.has(target.doc_type as DocTypeChoice)
        ? (target.doc_type as DocTypeChoice)
        : 'auto'
    setRetryingDocs((prev) => ({ ...prev, [target.id]: true }))
    try {
      const updated = await api.replaceDocumentSource(target.id, file, docType)
      upsertDocument(updated)
      await refreshProjects()
      if (updated.status === 'ready') {
        notify({ type: 'success', message: `「${updated.title}」补传原件并解析成功，已生成 ${updated.chunk_count} 个检索切片` })
      } else {
        notify({ type: 'info', message: `「${updated.title}」原件已补传，正在后台 OCR 识别中…` })
      }
    } catch (error) {
      notify({
        type: 'error',
        message: `补传原件失败：${error instanceof Error ? error.message : '请检查 PDF 文件'}`,
      })
    } finally {
      setRetryingDocs((prev) => {
        const next = { ...prev }
        delete next[target.id]
        return next
      })
    }
  }

  function openCreateGroupModal() {
    setEditingGroupId(null)
    setGroupName('')
    setGroupDesc('')
    setGroupColor(LIBRARY_GROUP_COLORS[projects.length % LIBRARY_GROUP_COLORS.length])
    setShowGroupModal(true)
  }

  function openEditGroupModal(project: (typeof projects)[number]) {
    setEditingGroupId(project.id)
    setGroupName(project.name)
    setGroupDesc(project.description || '')
    setGroupColor(project.color || LIBRARY_GROUP_COLORS[0])
    setShowGroupModal(true)
  }

  async function handleSaveGroup(event: React.FormEvent) {
    event.preventDefault()
    if (!workspace || !groupName.trim()) return
    setSavingGroup(true)
    try {
      if (editingGroupId) {
        const updated = await api.patchProject(editingGroupId, {
          name: groupName.trim(),
          description: groupDesc.trim() || undefined,
          color: groupColor,
        })
        await refreshProjects()
        notify({ type: 'success', message: `已更新文献库「${updated.name}」` })
      } else {
        const created = await api.createProject(workspace.id, {
          name: groupName.trim(),
          description: groupDesc.trim() || undefined,
          color: groupColor,
          scope: 'literature',
        })
        await refreshProjects()
        setActiveProjectId(created.id)
        notify({ type: 'success', message: `已新建文献库「${created.name}」，现在可直接上传文献到该组` })
      }
      setShowGroupModal(false)
      setEditingGroupId(null)
      setGroupName('')
      setGroupDesc('')
    } catch (error) {
      notify({
        type: 'error',
        message: error instanceof Error ? error.message : editingGroupId ? '更新文献库失败' : '新建文献库失败',
      })
    } finally {
      setSavingGroup(false)
    }
  }

  async function handleDeleteGroup(project: (typeof projects)[number]) {
    if (!window.confirm(`确定删除文献库分组“${project.name}”吗？\n组内已有文献不会被删除，将自动保留在“全部文献”中。`)) {
      return
    }
    try {
      await api.deleteProject(project.id)
      if (activeProjectId === project.id) {
        setActiveProjectId(null)
      }
      await Promise.all([refreshProjects(), refreshDocuments()])
      notify({ type: 'success', message: `已删除文献库分组「${project.name}」` })
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '删除文献库分组失败' })
    }
  }

  async function handleMoveDocToGroup(doc: DocumentItem, nextProjectId: string) {
    try {
      const updated = await api.patchDocument(doc.id, { project_id: nextProjectId || null })
      if (activeProjectId && (updated.project_id || '') !== activeProjectId) {
        removeDocumentState(doc.id)
      } else {
        upsertDocument(updated)
      }
      await refreshProjects()
      const targetName = nextProjectId ? projectMap.get(nextProjectId)?.name || '目标文献库' : '未分组'
      notify({ type: 'success', message: `已将「${doc.title}」移至「${targetName}」` })
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '移动文献分组失败' })
    }
  }

  async function handleDeleteDoc(doc: DocumentItem) {
    if (!window.confirm(`确定删除文献“${doc.title}”吗？其切片与向量索引也将一并清除。`)) return
    try {
      await api.deleteDocument(doc.id)
      removeDocumentState(doc.id)
      await refreshProjects()
      notify({ type: 'success', message: '文献已删除' })
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '删除文献失败' })
    }
  }

  async function startNewConversation() {
    const request = ++requests.current.history
    abortRef.current?.abort()
    setLoadingSession(false)
    setView('qa')
    setAskError('')
    setShowScopePicker(false)
    setActiveCitationMsgId(null)
    setActiveCitationIdx(0)
    if (!workspace) return
    setActiveSessionId(null)
    setMessages([])
    try {
      const created = await api.createLiteratureSession(workspace.id, {
        scope_doc_ids: scopeMode === 'selected' ? scopeDocIds : [],
      })
      if (request !== requests.current.history) return
      setSessions((prev) => [created, ...prev])
      setActiveSessionId(created.id)
    } catch {
      // Allow lazy session creation on first send
    }
    window.setTimeout(() => questionRef.current?.focus(), 60)
  }

  async function handleDeleteSession(sessionId: string) {
    try {
      await api.deleteLiteratureSession(sessionId)
      setSessions((prev) => prev.filter((s) => s.id !== sessionId))
      if (activeSessionId === sessionId) {
        setActiveSessionId(null)
        setMessages([])
        setActiveCitationMsgId(null)
      }
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '删除对话失败' })
    }
  }

  const invalidScope =
    scopeMode === 'selected' &&
    (!scopeDocIds.length || scopeDocIds.some((id) => !readyDocs.some((doc) => doc.id === id)))
  const locked = asking || loadingSession

  function abortStream() {
    abortRef.current?.abort()
    abortRef.current = null
  }

  async function submitQuestion() {
    const raw = question.trim()
    if (!raw || !workspace || locked || invalidScope || loadingDocs) return
    const q = answerMode === 'evidence' ? `请仅基于原文逐条列出与以下问题直接相关的精确证据与出处：${raw}` : raw

    setQuestion('')
    setAskError('')
    setShowScopePicker(false)
    follow.current = true
    setAsking(true)
    setStreamingQuestion(raw)
    setStreamingAnswer('')
    setStreamingCitations([])
    setStreamingGraphCtx(null)
    setStreamingRewrittenQuery(null)

    const controller = new AbortController()
    abortRef.current = controller

    let targetSessionId = activeSessionId
    try {
      if (!targetSessionId) {
        const created = await api.createLiteratureSession(workspace.id, {
          scope_doc_ids: scopeMode === 'selected' ? scopeDocIds : [],
        })
        if (controller.signal.aborted) return
        targetSessionId = created.id
        setActiveSessionId(created.id)
        setSessions((prev) => [created, ...prev])
      }

      let liveCitations: LiteratureCitation[] = []
      let liveGraphCtx: LiteratureGraphContext = {}
      let liveRewritten: string | null = null
      let liveIssues: string[] = []
      let liveAnswer = ''
      let liveAnswerStatus: string | null = null
      let liveEvidence: LiteratureMessage['evidence'] = null
      let liveMissingSlots: string[] = []
      let messageId = ''
      let streamError = ''

      await api.streamLiteratureAsk(
        targetSessionId,
        {
          question: q,
          project_id: activeProjectId,
          scope_doc_ids: scopeMode === 'selected' ? scopeDocIds : [],
          top_k: topK,
          scope_mode: scopeMode,
        },
        (evt) => {
          if (controller.signal.aborted) return
          if (Array.isArray(evt.data.citation_issues)) liveIssues = evt.data.citation_issues.map(String)
          if (evt.event === 'retrieval') {
            liveCitations = (evt.data.citations as LiteratureCitation[]) || []
            liveGraphCtx = (evt.data.graph_context as LiteratureGraphContext) || {}
            liveRewritten = (evt.data.rewritten_query as string) || null
            setStreamingCitations(liveCitations)
            setStreamingGraphCtx(liveGraphCtx)
            setStreamingRewrittenQuery(liveRewritten)
            if (liveCitations.length > 0) {
              setActiveCitationMsgId('stream')
              setActiveCitationIdx(0)
              setEvidenceDockCollapsed(false)
            }
          } else if (evt.event === 'error') {
            streamError = String(evt.data.message || '回答生成失败')
          } else if (evt.event === 'delta') {
            const delta = String(evt.data.delta || '')
            liveAnswer += delta
            setStreamingAnswer(liveAnswer)
          } else if (evt.event === 'verification') {
            if (typeof evt.data.answer_status === 'string') liveAnswerStatus = evt.data.answer_status
            if (Array.isArray(evt.data.evidence)) liveEvidence = evt.data.evidence as LiteratureMessage['evidence']
            if (Array.isArray(evt.data.missing_slots)) liveMissingSlots = evt.data.missing_slots.map(String)
          } else if (evt.event === 'done') {
            messageId = String(evt.data.message_id || '')
            if (typeof evt.data.answer_status === 'string') liveAnswerStatus = evt.data.answer_status
            if (Array.isArray(evt.data.evidence)) liveEvidence = evt.data.evidence as LiteratureMessage['evidence']
            if (Array.isArray(evt.data.missing_slots)) liveMissingSlots = evt.data.missing_slots.map(String)
            const newTitle = evt.data.session_title as string | undefined
            if (newTitle && targetSessionId) {
              setSessions((prev) => prev.map((s) => (s.id === targetSessionId ? { ...s, title: newTitle } : s)))
            }
          }
        },
        controller.signal,
      )

      if (controller.signal.aborted) return
      if (streamError || !messageId) {
        throw new Error(streamError || '连接中断，可从左侧历史会话检查回答是否已保存。')
      }
      const nowIso = new Date().toISOString()
      const userMsg: LiteratureMessage = {
        id: `local-u-${Date.now()}`,
        session_id: targetSessionId,
        role: 'user',
        content: raw,
        rewritten_query: liveRewritten,
        citations: [],
        created_at: nowIso,
      }
      const assistantMsg: LiteratureMessage = {
        id: messageId,
        session_id: targetSessionId,
        role: 'assistant',
        content: liveAnswer || '未生成有效回答，请查阅下方溯源文献卡片。',
        rewritten_query: liveRewritten,
        citations: liveCitations,
        graph_context: liveGraphCtx,
        answer_status: liveAnswerStatus,
        evidence: liveEvidence,
        missing_slots: liveMissingSlots,
        citation_issues: liveIssues,
        created_at: nowIso,
      }
      setMessages((prev) => [...prev, userMsg, assistantMsg])
      if (liveCitations.length > 0) {
        setActiveCitationMsgId(messageId)
        setActiveCitationIdx(0)
        setEvidenceDockCollapsed(false)
      }
      setStreamingQuestion('')
      setStreamingAnswer('')
      setStreamingCitations([])
      setStreamingGraphCtx(null)
      void refreshSessions()
    } catch (error) {
      if ((error as { name?: string })?.name === 'AbortError') {
        notify({ type: 'info', message: '已停止接收，后台完成后可从对话历史查看。' })
      } else {
        setQuestion(raw)
        setAskError(error instanceof Error ? error.message : '文献问答失败，请重试。')
      }
      setStreamingQuestion('')
      setStreamingAnswer('')
    } finally {
      if (!abortRef.current || abortRef.current === controller) {
        abortRef.current = null
        setAsking(false)
      }
    }
  }

  async function handleCopyAnswer(msgId: string, text: string) {
    if (!text) return
    try {
      await navigator.clipboard.writeText(text)
      setCopiedMsgId(msgId)
      setTimeout(() => setCopiedMsgId(null), 1800)
    } catch {
      notify({ type: 'error', message: '无法写入剪贴板' })
    }
  }

  function citationFilename(citation: LiteratureCitation) {
    const matched = documents.find((doc) => doc.id === citation.document_id)
    if (matched?.source_filename) return matched.source_filename
    return `${citation.document_title.replace(/[\\/:*?"<>|]/g, '_')}.pdf`
  }

  function handleOpenCitationDoc(citation: LiteratureCitation) {
    const doc = documents.find((d) => d.id === citation.document_id)
    if (doc) setReadingState({ doc, tab: 'pdf', page: citation.page_number })
    else notify({ type: 'error', message: '当前文献库下无法打开此文献，请切换到全部文献后重试。' })
  }

  // Draggable horizontal splitter between top conversation zone and bottom evidence dock
  function handleSplitterPointerDown(e: React.PointerEvent<HTMLDivElement>) {
    e.preventDefault()
    setIsSplitting(true)
    const container = splitContainerRef.current
    if (!container) return
    const rect = container.getBoundingClientRect()

    const onMove = (ev: PointerEvent) => {
      const next = (ev.clientY - rect.top) / Math.max(240, rect.height)
      setSplitRatio(Math.min(0.76, Math.max(0.28, next)))
    }
    const onUp = () => {
      setIsSplitting(false)
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
    }
    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', onUp)
  }

  const conversation: LiteratureMessage[] = useMemo(
    () =>
      asking
        ? [
            ...messages,
            { id: 'question', session_id: '', role: 'user', content: streamingQuestion, citations: [], created_at: '' },
            {
              id: 'stream',
              session_id: '',
              role: 'assistant',
              content: streamingAnswer,
              citations: streamingCitations,
              rewritten_query: streamingRewrittenQuery,
              graph_context: streamingGraphCtx ?? undefined,
              created_at: '',
            },
          ]
        : messages,
    [asking, messages, streamingAnswer, streamingCitations, streamingGraphCtx, streamingQuestion, streamingRewrittenQuery],
  )

  // Determine which assistant message currently drives the dedicated Full-Width Bottom Evidence Dock
  const assistantMessagesWithCites = useMemo(
    () => conversation.filter((m) => m.role === 'assistant' && m.citations?.length > 0),
    [conversation],
  )

  const activeEvidenceMsg = useMemo(() => {
    if (!assistantMessagesWithCites.length) return null
    if (activeCitationMsgId) {
      const exact = assistantMessagesWithCites.find((m) => m.id === activeCitationMsgId)
      if (exact) return exact
    }
    return assistantMessagesWithCites[assistantMessagesWithCites.length - 1]
  }, [activeCitationMsgId, assistantMessagesWithCites])

  const activeTurnIndex = activeEvidenceMsg
    ? assistantMessagesWithCites.findIndex((m) => m.id === activeEvidenceMsg.id) + 1
    : 0

  const todayDisplay = useMemo(
    () =>
      new Date().toLocaleDateString('zh-CN', {
        year: 'numeric',
        month: 'long',
        day: 'numeric',
      }),
    [],
  )

  if (mode === 'local' || !workspace) {
    return (
      <div className="lit-studio lit-studio-disconnected">
        <div className="lit-master-shell lit-disconnected-shell">
          <div className="lit-workspace-notice">
            <BookOpen />
            <b>科研文献工作室需要云端工作室</b>
            <p>
              文献解析、Hybrid RAG 溯源问答、3D 知识图谱与核心—边缘词频共现分析依托工作室云端存储与计算引擎。
              {workspace
                ? '当前处于浏览器本地模式，切换至团队云端即可使用。'
                : '请先登录并进入工作室空间后再使用文献知识库。'}
            </p>
            <div style={{ display: 'flex', gap: 10, marginTop: 6 }}>
              {workspace && mode === 'local' && (
                <button type="button" className="primary-button" onClick={() => setMode('shared')}>
                  <Cloud size={15} />
                  切换到团队云端
                </button>
              )}
              {onBackToMap && (
                <button type="button" className="secondary-button" onClick={onBackToMap}>
                  <ArrowLeft size={15} />
                  返回地图工作台
                </button>
              )}
            </div>
          </div>
        </div>
      </div>
    )
  }

  const composerElement = (
    <div className="lit-composer-shell">
      {showScopePicker && (
        <div className="qa-picker lit-scope-popover">
          <div className="qa-actions">
            <select
              aria-label="文献范围"
              value={scopeMode}
              onChange={(e) => setScopeMode(e.target.value as 'all' | 'selected')}
            >
              <option value="all">当前范围全部就绪文献</option>
              <option value="selected">指定文献</option>
            </select>
            <select
              aria-label="检索片段上限"
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value) as 6 | 10 | 15)}
            >
              {[6, 10, 15].map((n) => (
                <option key={n} value={n}>
                  最多 {n} 段
                </option>
              ))}
            </select>
            <button type="button" className="text-button" onClick={() => setShowScopePicker(false)}>
              收起
            </button>
          </div>
          {scopeMode === 'selected' && (
            <>
              <button type="button" className="text-button" onClick={() => setScopeDocIds([])}>
                清空选择
              </button>
              {!readyDocs.length && <p>暂无就绪文献，请先上传或切换课题。</p>}
              {readyDocs.map((doc) => (
                <label key={doc.id}>
                  <input
                    type="checkbox"
                    checked={scopeDocIds.includes(doc.id)}
                    onChange={(e) =>
                      setScopeDocIds(
                        e.target.checked ? [...scopeDocIds, doc.id] : scopeDocIds.filter((id) => id !== doc.id),
                      )
                    }
                  />
                  {doc.title} {doc.year}
                </label>
              ))}
            </>
          )}
        </div>
      )}

      <div className="rag-input-box lit-composer-box">
        {invalidScope && (
          <button type="button" className="text-button" onClick={() => setShowScopePicker(true)}>
            {scopeDocIds.length ? '部分文献不在当前范围，请重新选择' : '请至少选择一篇文献'}
          </button>
        )}
        {askError && (
          <div role="alert" className="qa-warning">
            {askError}
          </div>
        )}
        <textarea
          ref={questionRef}
          aria-label="文献问题"
          maxLength={4000}
          value={question}
          onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={(event) => {
            if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing && event.keyCode !== 229) {
              event.preventDefault()
              void submitQuestion()
            }
          }}
          placeholder={
            messages.length
              ? '继续追问文献细节，或提出新的跨文献对比问题…'
              : '输入科研问题，支持混合检索、图谱推理与原文溯源…'
          }
          disabled={locked}
        />
        <div className="rag-input-footer">
          <div className="lit-composer-pills">
            <button
              type="button"
              className="lit-mini-pill"
              disabled={locked}
              onClick={() => setShowScopePicker((v) => !v)}
            >
              <BookOpen size={12} />
              <span>
                {activeProject?.name || '全部文献库'} ·{' '}
                {scopeMode === 'selected' ? `已选 ${scopeDocIds.length} 篇` : `${readyDocs.length} 篇就绪`}
              </span>
            </button>
            <div className="lit-mode-toggle" role="group" aria-label="回答模式">
              <button
                type="button"
                className={answerMode === 'deep' ? 'active' : ''}
                onClick={() => setAnswerMode('deep')}
                disabled={locked}
              >
                深度回答
              </button>
              <button
                type="button"
                className={answerMode === 'evidence' ? 'active' : ''}
                onClick={() => setAnswerMode('evidence')}
                disabled={locked}
              >
                仅查证据
              </button>
            </div>
          </div>

          <div className="lit-composer-send">
            <span className="lit-enter-hint">Enter 发送 · Shift+Enter 换行</span>
            {asking ? (
              <button type="button" className="secondary-button lit-stop-btn" onClick={abortStream}>
                <Square size={12} />
                停止
              </button>
            ) : (
              <button
                type="button"
                className="primary-button"
                disabled={!question.trim() || locked || invalidScope || loadingDocs}
                onClick={() => void submitQuestion()}
              >
                <Send size={13} />
                发送
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  )

  return (
    <div className="lit-studio">
      {/* Master Floating Rounded Porcelain-Pearl Shell (1:1 Juice Lab Architecture) */}
      <div className="lit-master-shell">
        {/* Left Porcelain Sidebar (~264px) */}
        <aside className="lit-sidebar">
          <div className="lit-sidebar-head">
            <div className="lit-studio-brand">
              <span className="lit-studio-emblem">
                <Sparkles size={15} />
              </span>
              <div>
                <b>文献科研工作室</b>
                <small>{workspace.name}</small>
              </div>
            </div>
          </div>

          {/* Pure-White Pill Search Bar */}
          <div className="search-box lit-sidebar-search">
            <Search size={13} />
            <input
              value={sidebarSearch}
              onChange={(e) => {
                setSidebarSearch(e.target.value)
                if (view === 'library') setQuery(e.target.value)
              }}
              placeholder="搜索会话或文献…"
            />
            {sidebarSearch && (
              <button
                type="button"
                className="kg-search-clear"
                onClick={() => {
                  setSidebarSearch('')
                  if (view === 'library') setQuery('')
                }}
              >
                <X size={12} />
              </button>
            )}
          </div>

          {/* Navigation Tiles: Full-width Library Foundation + 2x2 Square Analytical/AI Tiles */}
          <div className="lit-tile-grid" role="tablist" aria-label="文献工作室功能切换">
            <button
              type="button"
              role="tab"
              aria-selected={view === 'library'}
              className={`lit-nav-tile is-wide ${view === 'library' ? 'active' : ''}`}
              onClick={() => setView('library')}
            >
              <div className="lit-tile-top">
                <span className="lit-tile-icon">
                  <BookOpen size={16} />
                </span>
                <div className="lit-wide-copy">
                  <b>文献库</b>
                  <small>导入、分组与原文阅览</small>
                </div>
                <em>{libraryMetrics.ready} 篇</em>
              </div>
            </button>

            <button
              type="button"
              className={`lit-nav-tile ${view === 'qa' ? 'active' : ''}`}
              disabled={locked}
              onClick={() => void startNewConversation()}
            >
              <div className="lit-tile-top">
                <span className="lit-tile-icon">
                  <MessageSquarePlus size={16} />
                </span>
                <em>QA</em>
              </div>
              <b>新建对话</b>
              <small>溯源问答</small>
            </button>

            <button
              type="button"
              role="tab"
              aria-selected={view === 'kg'}
              className={`lit-nav-tile ${view === 'kg' ? 'active' : ''}`}
              onClick={() => setView('kg')}
            >
              <div className="lit-tile-top">
                <span className="lit-tile-icon">
                  <Network size={16} />
                </span>
                {kgStats && kgStats.entity_count > 0 && <em>{kgStats.entity_count}</em>}
              </div>
              <b>知识图谱</b>
              <small>3D星云·社区</small>
            </button>

            <button
              type="button"
              role="tab"
              aria-selected={view === 'cooccurrence'}
              className={`lit-nav-tile ${view === 'cooccurrence' ? 'active' : ''}`}
              onClick={() => setView('cooccurrence')}
            >
              <div className="lit-tile-top">
                <span className="lit-tile-icon">
                  <Orbit size={16} />
                </span>
                <em>4层</em>
              </div>
              <b>词频共现</b>
              <small>核心—边缘图</small>
            </button>

            <button
              type="button"
              role="tab"
              aria-selected={view === 'chord'}
              className={`lit-nav-tile ${view === 'chord' ? 'active' : ''}`}
              onClick={() => setView('chord')}
            >
              <div className="lit-tile-top">
                <span className="lit-tile-icon">
                  <Disc3 size={16} />
                </span>
                <em>多主题</em>
              </div>
              <b>主题弦图</b>
              <small>LDA·LLR 弦图</small>
            </button>
          </div>

          {/* Persistent Session History List */}
          <div className="lit-history-section">
            <div className="lit-history-head">
              <span>对话历史</span>
              <em>{sessions.length}</em>
            </div>
            <div className="lit-history-list">
              {!filteredSessions.length ? (
                <p className="lit-history-empty">
                  {sidebarSearch ? '未找到匹配会话' : '开启第一轮文献提问后将自动记录'}
                </p>
              ) : (
                filteredSessions.map((sess) => {
                  const isActive = view === 'qa' && sess.id === activeSessionId
                  return (
                    <div key={sess.id} className={`lit-history-item ${isActive ? 'active' : ''}`}>
                      <button
                        type="button"
                        className="lit-history-select"
                        disabled={locked}
                        onClick={() => void loadSessionDetail(sess.id)}
                      >
                        <MessageSquareText size={13} />
                        <span title={sess.title}>{sess.title}</span>
                        <small>{new Date(sess.updated_at).toLocaleDateString()}</small>
                      </button>
                      <button
                        type="button"
                        className="lit-history-del"
                        title="删除会话"
                        onClick={() => void handleDeleteSession(sess.id)}
                      >
                        <Trash2 size={12} />
                      </button>
                    </div>
                  )
                })
              )}
            </div>
          </div>

          {/* Sidebar Footer: Pearl Theme Pill + Workspace Count */}
          <footer className="lit-sidebar-foot">
            <button type="button" className="lit-theme-pill" onClick={toggleTheme}>
              {theme === 'dark' ? <Sun size={13} /> : <Moon size={13} />}
              <span>{theme === 'dark' ? '陶瓷浅白' : '曜石钛黑'}</span>
            </button>
            <span className="lit-ws-pill" title={workspace.name}>
              <Layers size={12} />
              {readyDocs.length} 篇就绪
            </span>
          </footer>
        </aside>

        {/* Right Full-Width Main Stage */}
        <section className="lit-studio-main">
          {/* Sleek Juice Lab Top Header Bar spanning 100% width */}
          <header className="lit-main-topbar">
            <div className="lit-main-topbar-left">
              <h1>
                {view === 'qa'
                  ? '文献科研对话'
                  : view === 'library'
                    ? '文献知识库'
                    : view === 'kg'
                      ? '三维科研知识图谱'
                      : view === 'cooccurrence'
                        ? '核心—边缘词频共现网络'
                        : '多主题特征词共现弦图'}
              </h1>
              <span className="lit-main-date">
                {todayDisplay} · 已索引 {readyDocs.length} 篇文献
              </span>
            </div>

            <div className="lit-main-topbar-right">
              {view === 'qa' && (
                <>
                  <div className="lit-top-pill-group" role="group" aria-label="顶部模式切换">
                    <button
                      type="button"
                      className={answerMode === 'deep' ? 'active' : ''}
                      onClick={() => setAnswerMode('deep')}
                      disabled={locked}
                    >
                      深度回答
                    </button>
                    <button
                      type="button"
                      className={answerMode === 'evidence' ? 'active' : ''}
                      onClick={() => setAnswerMode('evidence')}
                      disabled={locked}
                    >
                      仅查证据
                    </button>
                  </div>
                  <button
                    type="button"
                    className="lit-top-pill-btn"
                    disabled={locked}
                    onClick={() => setShowScopePicker((v) => !v)}
                  >
                    <BookOpen size={13} />
                    <span>
                      {scopeMode === 'selected' ? `指定 ${scopeDocIds.length} 篇` : '全库范围'} · Top-{topK}
                    </span>
                  </button>
                </>
              )}
              {onBackToMap && (
                <button type="button" className="lit-back-map-btn" onClick={onBackToMap} title="返回地图工作台">
                  <ArrowLeft size={13} />
                  <span>返回地图</span>
                </button>
              )}
            </div>
          </header>

          {view === 'qa' ? (
            <div className="lit-qa-stage">
              {projects.length > 0 && (
                <div className="lit-stage-topbar">
                  <div className="project-bar" aria-label="按文献库筛选文献">
                    <button
                      type="button"
                      className={`project-chip ${activeProjectId === null ? 'active' : ''}`}
                      disabled={locked}
                      onClick={() => setActiveProjectId(null)}
                    >
                      <span>全部文献</span>
                      {totalDocCount > 0 && <span className="project-count">{totalDocCount}</span>}
                    </button>
                    {projects.map((project) => (
                      <button
                        key={project.id}
                        type="button"
                        className={`project-chip ${activeProjectId === project.id ? 'active' : ''}`}
                        disabled={locked}
                        onClick={() => setActiveProjectId(activeProjectId === project.id ? null : project.id)}
                      >
                        <span className="project-dot" style={{ background: project.color || '#c28b37' }} />
                        <span>{project.name}</span>
                        <span className="project-count">{project.document_count}</span>
                      </button>
                    ))}
                  </div>
                </div>
              )}

              {conversation.length === 0 && !loadingSession ? (
                /* Clean Full-Width Welcome Stage (No top doc card clutter) */
                <div className="lit-welcome-stage">
                  <div className="lit-welcome-inner">
                    <span className="lit-welcome-badge">
                      <Sparkles size={20} />
                    </span>
                    <h2>想从文献库中了解什么？</h2>
                    <p className="lit-welcome-subtitle">
                      当前空间已索引 <b>{readyDocs.length}</b> 篇文献 · 支持混合检索、知识图谱推理与精确原文溯源
                    </p>

                    {composerElement}

                    <div className="lit-welcome-chips">
                      {SAMPLE_QUESTIONS.map((sample) => (
                        <button
                          key={sample}
                          type="button"
                          className="lit-welcome-chip"
                          disabled={asking}
                          onClick={() => {
                            setQuestion(sample)
                            questionRef.current?.focus()
                          }}
                        >
                          <Sparkles size={12} />
                          <span>{sample}</span>
                        </button>
                      ))}
                    </div>
                  </div>
                </div>
              ) : (
                /* FULL-WIDTH TOP/BOTTOM SPLIT with TWO INDEPENDENT MOUSE-WHEEL SCROLL ZONES */
                <div
                  ref={splitContainerRef}
                  className={`lit-split-stage ${isSplitting ? 'is-splitting' : ''}`}
                >
                  {/* TOP ZONE: Full-Width Independent Scrollable Conversation + Docked Composer */}
                  <div
                    className="lit-top-chat-zone"
                    style={
                      activeEvidenceMsg && !evidenceDockCollapsed
                        ? { flex: `0 0 ${Math.round(splitRatio * 1000) / 10}%` }
                        : { flex: '1 1 auto' }
                    }
                  >
                    <div
                      className="qa-thread lit-chat-thread-full"
                      ref={thread}
                      onScroll={(event) => {
                        const el = event.currentTarget
                        follow.current = el.scrollHeight - el.clientHeight - el.scrollTop < 48
                      }}
                    >
                      <div className="lit-chat-full-stream">
                        {loadingSession && (
                          <div className="empty-state">
                            <LoaderCircle className="spin" />
                            <b>正在加载历史对话…</b>
                          </div>
                        )}

                        {conversation.map((msg) =>
                          msg.role === 'user' ? (
                            <div key={msg.id} className="rag-question-echo">
                              {msg.content}
                            </div>
                          ) : (
                            <LiteratureAnswer
                              key={msg.id}
                              message={msg}
                              live={msg.id === 'stream'}
                              copied={copiedMsgId === msg.id}
                              hideCitationDeck
                              isCitationActive={activeEvidenceMsg?.id === msg.id}
                              selectedCitationIndex={activeEvidenceMsg?.id === msg.id ? activeCitationIdx : null}
                              onActivateCitations={() => {
                                if (msg.citations?.length) {
                                  setActiveCitationMsgId(msg.id)
                                  setActiveCitationIdx(0)
                                  setEvidenceDockCollapsed(false)
                                }
                              }}
                              onSelectCitation={(_citation, idx) => {
                                setActiveCitationMsgId(msg.id)
                                setActiveCitationIdx(idx)
                                setEvidenceDockCollapsed(false)
                              }}
                              onCopy={() => void handleCopyAnswer(msg.id, msg.content)}
                              onOpen={handleOpenCitationDoc}
                              onDownload={(c) => void handleDownloadDoc(c.document_id, citationFilename(c))}
                            />
                          ),
                        )}
                      </div>
                    </div>

                    <div className="lit-chat-composer-dock-full">{composerElement}</div>
                  </div>

                  {/* Draggable Horizontal Glass Splitter Bar */}
                  {activeEvidenceMsg && !evidenceDockCollapsed && (
                    <div
                      className="lit-split-handle"
                      role="separator"
                      aria-orientation="horizontal"
                      aria-label="拖动调整对话区与溯源文献区高度比例"
                      onPointerDown={handleSplitterPointerDown}
                    >
                      <span className="lit-split-pill">
                        <GripHorizontal size={14} />
                      </span>
                    </div>
                  )}

                  {/* BOTTOM ZONE: Full-Width Independent Scrollable Juice Lab 3D Card Deck + Inline Original Reader */}
                  {activeEvidenceMsg && (
                    <div
                      className={`lit-bottom-evidence-zone ${evidenceDockCollapsed ? 'is-collapsed' : ''}`}
                    >
                      <CitationCardDeck
                        showInlineReader
                        citations={activeEvidenceMsg.citations}
                        evidence={activeEvidenceMsg.evidence}
                        activeIndex={activeCitationIdx}
                        turnLabel={
                          assistantMessagesWithCites.length > 1
                            ? `第 ${activeTurnIndex} / ${assistantMessagesWithCites.length} 轮回答`
                            : undefined
                        }
                        rewrittenQuery={activeEvidenceMsg.rewritten_query}
                        graphEntities={activeEvidenceMsg.graph_context?.entities?.map((e) => e.name)}
                        collapsed={evidenceDockCollapsed}
                        onToggleCollapse={() => setEvidenceDockCollapsed((v) => !v)}
                        onSelect={(idx) => setActiveCitationIdx(idx)}
                        onOpen={handleOpenCitationDoc}
                        onDownload={(c) => void handleDownloadDoc(c.document_id, citationFilename(c))}
                      />
                    </div>
                  )}
                </div>
              )}
            </div>
          ) : view === 'library' ? (
            /* Full-Screen Document Library View */
            <div className="lit-library-stage">
              <div className="lit-kpi-strip">
                <article>
                  <div className="lit-kpi-copy">
                    <span>已导入文献</span>
                    <div className="lit-kpi-value">
                      <b>{libraryMetrics.total}</b>
                      <em className="lit-kpi-unit">篇</em>
                    </div>
                    <small className="lit-kpi-trend neutral">
                      {activeProject ? `分组 · ${activeProject.name}` : '全库归档规模'}
                    </small>
                  </div>
                  <svg className="lit-kpi-spark" viewBox="0 0 68 30" fill="none" aria-hidden="true">
                    <path
                      d="M2 22 L11 19 L18 23 L27 14 L35 17 L44 10 L54 13 L66 5"
                      stroke="currentColor"
                      strokeWidth="1.25"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                </article>
                <article>
                  <div className="lit-kpi-copy">
                    <span>解析就绪</span>
                    <div className="lit-kpi-value">
                      <b>{libraryMetrics.ready}</b>
                      <em className="lit-kpi-unit">篇</em>
                    </div>
                    <small className="lit-kpi-trend">
                      ▲{' '}
                      {libraryMetrics.total > 0
                        ? `${Math.round((libraryMetrics.ready / libraryMetrics.total) * 100)}%`
                        : '0%'}{' '}
                      可供检索
                    </small>
                  </div>
                  <svg className="lit-kpi-spark" viewBox="0 0 68 30" fill="none" aria-hidden="true">
                    <path
                      d="M2 24 L12 20 L21 16 L30 18 L39 11 L49 12 L57 7 L66 4"
                      stroke="currentColor"
                      strokeWidth="1.25"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                </article>
                <article>
                  <div className="lit-kpi-copy">
                    <span>文本切片</span>
                    <div className="lit-kpi-value">
                      <b>{libraryMetrics.chunks.toLocaleString()}</b>
                      <em className="lit-kpi-unit">段</em>
                    </div>
                    <small className="lit-kpi-trend neutral">
                      均 {libraryMetrics.ready > 0 ? Math.round(libraryMetrics.chunks / libraryMetrics.ready) : 0} 段/篇
                    </small>
                  </div>
                  <svg className="lit-kpi-spark" viewBox="0 0 68 30" fill="none" aria-hidden="true">
                    <path
                      d="M2 18 L10 22 L19 15 L28 20 L38 11 L46 16 L56 9 L66 11"
                      stroke="currentColor"
                      strokeWidth="1.25"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                </article>
                <article>
                  <div className="lit-kpi-copy">
                    <span>总页数</span>
                    <div className="lit-kpi-value">
                      <b>{libraryMetrics.pages.toLocaleString()}</b>
                      <em className="lit-kpi-unit">页</em>
                    </div>
                    <small className="lit-kpi-trend neutral">
                      均 {libraryMetrics.total > 0 ? Math.round(libraryMetrics.pages / libraryMetrics.total) : 0} 页/篇
                    </small>
                  </div>
                  <svg className="lit-kpi-spark" viewBox="0 0 68 30" fill="none" aria-hidden="true">
                    <path
                      d="M2 21 L12 17 L20 19 L30 12 L40 15 L49 8 L58 10 L66 6"
                      stroke="currentColor"
                      strokeWidth="1.25"
                      strokeLinecap="round"
                      strokeLinejoin="round"
                    />
                  </svg>
                </article>
              </div>

              {editable ? (
                <section
                  className={`upload-zone lit-upload-hero ${dragging ? 'dragging' : ''}`}
                  onClick={() => inputRef.current?.click()}
                  onDragOver={(event) => {
                    event.preventDefault()
                    setDragging(true)
                  }}
                  onDragLeave={() => setDragging(false)}
                  onDrop={(event) => {
                    event.preventDefault()
                    setDragging(false)
                    chooseFiles(event.dataTransfer.files)
                  }}
                >
                  <input
                    ref={inputRef}
                    hidden
                    type="file"
                    multiple
                    accept=".pdf,.docx,.md,.txt"
                    onChange={(event) => {
                      if (event.target.files) chooseFiles(event.target.files)
                      event.target.value = ''
                    }}
                  />
                  <span className="upload-icon">
                    <UploadCloud />
                  </span>
                  <div>
                    <b>
                      {activeProject
                        ? `拖放或批量上传文献至「${activeProject.name}」`
                        : '拖放或批量上传科研文献'}
                    </b>
                    <p>
                      {activeProject
                        ? `新上传的 PDF · DOCX · Markdown · TXT 将自动归入「${activeProject.name}」文献库，自动解析并建立检索索引`
                        : '支持 PDF · DOCX · Markdown · TXT，自动转换结构化 Markdown、建立父子切片与向量索引'}
                    </p>
                  </div>
                  <button type="button" className="primary-button">
                    <Plus size={15} />
                    {activeProject ? '上传到当前组' : '导入文献'}
                  </button>
                </section>
              ) : (
                <div className="read-only-note">
                  你是查看者，可以浏览、下载文献和发起 RAG 问答，但不能上传或删除文献。
                </div>
              )}

              <input
                ref={replaceInputRef}
                hidden
                type="file"
                accept=".pdf,.docx,.md,.txt"
                onChange={(event) => {
                  const picked = event.target.files?.[0]
                  event.target.value = ''
                  void handleReplaceSourceFile(picked)
                }}
              />

              <div className="lit-library-toolbar">
                <div className="project-bar" aria-label="按文献库分组筛选文献">
                  <button
                    type="button"
                    className={`project-chip ${activeProjectId === null ? 'active' : ''}`}
                    onClick={() => setActiveProjectId(null)}
                  >
                    <span>全部文献</span>
                    {totalDocCount > 0 && <span className="project-count">{totalDocCount}</span>}
                  </button>
                  {projects.map((project) => (
                    <button
                      key={project.id}
                      type="button"
                      className={`project-chip ${activeProjectId === project.id ? 'active' : ''}`}
                      onClick={() => setActiveProjectId(activeProjectId === project.id ? null : project.id)}
                      title={project.description || project.name}
                    >
                      <span className="project-dot" style={{ background: project.color || '#c28b37' }} />
                      <span>{project.name}</span>
                      <span className="project-count">{project.document_count}</span>
                    </button>
                  ))}
                  {editable && (
                    <button
                      type="button"
                      className="project-add-btn lit-group-add-btn"
                      onClick={openCreateGroupModal}
                    >
                      <FolderPlus size={13} />
                      新建文献库
                    </button>
                  )}
                  {editable && activeProject && (
                    <div className="lit-active-group-actions">
                      <button
                        type="button"
                        className="lit-group-icon-btn"
                        title={`编辑「${activeProject.name}」`}
                        onClick={() => openEditGroupModal(activeProject)}
                      >
                        <Pencil size={12} />
                      </button>
                      <button
                        type="button"
                        className="lit-group-icon-btn danger"
                        title={`删除分组「${activeProject.name}」`}
                        onClick={() => void handleDeleteGroup(activeProject)}
                      >
                        <Trash2 size={12} />
                      </button>
                    </div>
                  )}
                </div>

                <div className="search-box lit-lib-search">
                  <Search size={14} />
                  <input
                    value={query}
                    onChange={(event) => setQuery(event.target.value)}
                    onKeyDown={(event) => event.key === 'Enter' && void refreshDocuments()}
                    placeholder="搜索文献标题、作者或关键词…"
                  />
                </div>
              </div>

              <div className="lit-doc-grid">
                {!documents.length && !loadingDocs && (
                  <div className="empty-state" style={{ gridColumn: '1 / -1' }}>
                    <BookOpen />
                    <b>还没有文献</b>
                    <span>
                      {editable
                        ? '从上方拖入 PDF / DOCX / MD 论文，构建工作室可溯源知识库'
                        : '等待工作室成员上传研究文献'}
                    </span>
                  </div>
                )}

                {documents.map((doc, docIndex) => {
                  const ext = fileExt(doc.source_filename)
                  const project = doc.project_id ? projectMap.get(doc.project_id) : null
                  const projectName = doc.project_name || project?.name
                  const authorYear = [doc.authors, doc.year ? String(doc.year) : ''].filter(Boolean).join(' · ')
                  const finishVariant = (docIndex % 5) + 1

                  return (
                    <article
                      className={`doc-card lit-grid-doc-card lit-card-finish-${finishVariant}`}
                      key={doc.id}
                    >
                      <span className="lit-card-iridescence" aria-hidden="true" />
                      <div className="lit-card-top">
                        <span
                          className={`doc-icon ${ext === 'pdf' ? 'pdf' : ext === 'docx' ? 'docx' : ext === 'md' ? 'md' : ''}`}
                        >
                          {ext === 'md' ? <FileCode /> : <FileText />}
                        </span>

                        <div className="doc-info">
                          <div className="doc-title">
                            <b
                              title={`${doc.title}（点击在线阅览）`}
                              style={{ cursor: 'pointer' }}
                              onClick={() => setReadingState({ doc, tab: 'pdf' })}
                            >
                              {doc.title}
                            </b>
                          </div>

                          <p className="doc-meta-line">
                            <span>{doc.page_count} 页</span>
                            <span>·</span>
                            <span>{doc.chunk_count} 切片</span>
                            <span>·</span>
                            <span>{sizeLabel(doc.size_bytes)}</span>
                            {doc.status === 'processing' && (
                              <>
                                <span>·</span>
                                <LoaderCircle className="spin" size={12} />
                              </>
                            )}
                          </p>
                        </div>
                      </div>

                      {doc.status === 'processing' && (
                        <div className="doc-ocr-progress">
                          <div className="doc-ocr-progress-head">
                            <LoaderCircle size={12} className="spin" />
                            <span>
                              {doc.ocr_progress?.message ||
                                (doc.ocr_progress && doc.ocr_progress.total_pages > 0
                                  ? `OCR 识别中 ${doc.ocr_progress.done_pages}/${doc.ocr_progress.total_pages} 页`
                                  : '正在后台解析与 OCR 识别…')}
                            </span>
                          </div>
                          {doc.ocr_progress && doc.ocr_progress.total_pages > 0 && (
                            <div className="doc-ocr-bar-track">
                              <div
                                className="doc-ocr-bar-fill"
                                style={{
                                  width: `${Math.min(
                                    100,
                                    Math.max(
                                      6,
                                      Math.round((doc.ocr_progress.done_pages / doc.ocr_progress.total_pages) * 100),
                                    ),
                                  )}%`,
                                }}
                              />
                            </div>
                          )}
                        </div>
                      )}

                      {doc.status === 'failed' && (
                        <div className="doc-failed-bar">
                          {doc.error_message && <em className="doc-error">{doc.error_message}</em>}
                          {editable && doc.has_source !== false && (
                            <button
                              type="button"
                              className="ocr-retry-btn"
                              disabled={Boolean(retryingDocs[doc.id])}
                              onClick={() => void handleOcrRetry(doc)}
                            >
                              {retryingDocs[doc.id] ? (
                                <>
                                  <LoaderCircle size={12} className="spin" />
                                  正在提交 OCR…
                                </>
                              ) : (
                                <>
                                  <ScanText size={12} />
                                  OCR 重新解析
                                </>
                              )}
                            </button>
                          )}
                          {editable && doc.has_source === false && (
                            <button
                              type="button"
                              className="ocr-retry-btn"
                              disabled={Boolean(retryingDocs[doc.id])}
                              onClick={() => triggerReplaceSource(doc)}
                            >
                              {retryingDocs[doc.id] ? (
                                <>
                                  <LoaderCircle size={12} className="spin" />
                                  正在上传原件…
                                </>
                              ) : (
                                <>
                                  <UploadCloud size={12} />
                                  补传原件并 OCR
                                </>
                              )}
                            </button>
                          )}
                        </div>
                      )}

                      <div className="lit-card-bottom">
                        <div className="doc-badges">
                          {authorYear && (
                            <span className="author-badge" title={authorYear}>
                              {authorYear}
                            </span>
                          )}
                          {editable && projects.length > 0 ? (
                            <label
                              className="project-pill lit-doc-group-select"
                              title="切换所属文献库分组"
                              onClick={(event) => event.stopPropagation()}
                            >
                              <span
                                className="project-dot"
                                style={{ background: project?.color || '#94a3b8' }}
                              />
                              <select
                                aria-label={`修改「${doc.title}」的文献库分组`}
                                value={doc.project_id || ''}
                                onChange={(event) => void handleMoveDocToGroup(doc, event.target.value)}
                              >
                                <option value="">未分组</option>
                                {projects.map((p) => (
                                  <option key={p.id} value={p.id}>
                                    {p.name}
                                  </option>
                                ))}
                              </select>
                            </label>
                          ) : (
                            projectName && (
                              <span className="project-pill" title={projectName}>
                                <span className="project-dot" style={{ background: project?.color || '#8a7352' }} />
                                {projectName}
                              </span>
                            )
                          )}
                          {doc.tags?.map((tag) => (
                            <span className="tag-pill" key={tag}>
                              #{tag}
                            </span>
                          ))}
                        </div>

                        <div className="doc-actions">
                          <button
                            type="button"
                            title="在线阅览原文"
                            onClick={() => setReadingState({ doc, tab: 'pdf' })}
                          >
                            <BookOpen size={14} />
                          </button>
                          <button
                            type="button"
                            title="查看 Markdown 结构化文本"
                            onClick={() => setReadingState({ doc, tab: 'markdown' })}
                          >
                            <FileCode size={14} />
                          </button>
                          <button
                            type="button"
                            title="下载原文"
                            onClick={() => void handleDownloadDoc(doc.id, doc.source_filename)}
                          >
                            <Download size={14} />
                          </button>
                          {canDeleteDoc(doc) && (
                            <button
                              type="button"
                              className="danger-icon"
                              title="删除文献"
                              onClick={() => void handleDeleteDoc(doc)}
                            >
                              <Trash2 size={14} />
                            </button>
                          )}
                        </div>
                      </div>
                    </article>
                  )
                })}
              </div>
            </div>
          ) : view === 'kg' ? (
            <KnowledgeGraphView
              workspaceId={workspace.id}
              documents={documents}
              projects={projects}
              editable={editable}
              onOpenDocument={(doc) => setReadingState({ doc, tab: 'pdf' })}
              onNotify={notify}
              onStatsChange={setKgStats}
            />
          ) : view === 'cooccurrence' ? (
            <CooccurrenceView
              workspaceId={workspace.id}
              workspaceName={workspace.name}
              documents={documents}
              projects={projects}
              onOpenDocument={(doc) => setReadingState({ doc, tab: 'pdf' })}
              onNotify={notify}
            />
          ) : (
            <TopicChordView
              workspaceId={workspace.id}
              workspaceName={workspace.name}
              documents={documents}
              projects={projects}
              onOpenDocument={(doc) => setReadingState({ doc, tab: 'pdf' })}
              onNotify={notify}
            />
          )}
        </section>
      </div>

      {/* Upload Confirmation Modal */}
      {pending.length > 0 &&
        createPortal(
          <div
            className="modal-backdrop"
            onMouseDown={(event) => event.target === event.currentTarget && setPending([])}
          >
            <section className="upload-modal">
              <header>
                <div>
                  <span>文献入库与索引</span>
                  <h2>确认文献元信息</h2>
                </div>
                <button type="button" onClick={() => setPending([])}>
                  <X />
                </button>
              </header>

              <div className="lit-upload-form">
                {pending.map((item, index) => (
                  <div className="lit-pending-card" key={`${item.file.name}-${index}`}>
                    <div className="lit-pending-head">
                      <span title={item.file.name}>{item.file.name}</span>
                      <span>{sizeLabel(item.file.size)}</span>
                    </div>

                    <div className="upload-meta-field">
                      <small>文献标题</small>
                      <input
                        value={item.title}
                        onChange={(event) =>
                          setPending((current) =>
                            current.map((entry, i) => (i === index ? { ...entry, title: event.target.value } : entry)),
                          )
                        }
                        placeholder="输入论文或报告标题"
                      />
                    </div>

                    <div className="lit-pending-grid">
                      <label className="upload-meta-field">
                        <small>作者（可选）</small>
                        <input
                          value={item.authors}
                          onChange={(event) =>
                            setPending((current) =>
                              current.map((entry, i) =>
                                i === index ? { ...entry, authors: event.target.value } : entry,
                              ),
                            )
                          }
                          placeholder="如：张三, 李四"
                        />
                      </label>
                      <label className="upload-meta-field">
                        <small>年份（可选）</small>
                        <input
                          value={item.year}
                          onChange={(event) =>
                            setPending((current) =>
                              current.map((entry, i) =>
                                i === index
                                  ? { ...entry, year: event.target.value.replace(/\D/g, '').slice(0, 4) }
                                  : entry,
                              ),
                            )
                          }
                          placeholder="2025"
                        />
                      </label>
                    </div>

                    <div className="lit-pending-grid-2">
                      <label className="upload-meta-field">
                        <small>归属文献库分组（可选）</small>
                        <select
                          value={item.projectId}
                          onChange={(event) =>
                            setPending((current) =>
                              current.map((entry, i) =>
                                i === index ? { ...entry, projectId: event.target.value } : entry,
                              ),
                            )
                          }
                        >
                          <option value="">不指定分组（放入全部文献）</option>
                          {projects.map((project) => (
                            <option key={project.id} value={project.id}>
                              {project.name}
                            </option>
                          ))}
                        </select>
                      </label>
                      <label className="upload-meta-field">
                        <small>标签（逗号分隔，可选）</small>
                        <input
                          value={item.tags}
                          onChange={(event) =>
                            setPending((current) =>
                              current.map((entry, i) =>
                                i === index ? { ...entry, tags: event.target.value } : entry,
                              ),
                            )
                          }
                          placeholder="城市韧性, 洪涝评估"
                        />
                      </label>
                    </div>
                  </div>
                ))}
              </div>

              <footer>
                <span>共 {pending.length} 篇文献</span>
                <div>
                  <button type="button" className="secondary-button" onClick={() => setPending([])}>
                    取消
                  </button>
                  <button type="button" className="primary-button" onClick={() => void uploadPending()}>
                    <UploadCloud size={16} />
                    确认入库
                  </button>
                </div>
              </footer>
            </section>
          </div>,
          document.body,
        )}

      {showGroupModal &&
        createPortal(
          <div
            className="modal-backdrop"
            onMouseDown={(event) => event.target === event.currentTarget && setShowGroupModal(false)}
          >
            <section className="upload-modal project-modal">
              <header>
                <div>
                  <span>文献库分组管理</span>
                  <h2>{editingGroupId ? '编辑文献库分组' : '新建文献库'}</h2>
                </div>
                <button type="button" onClick={() => setShowGroupModal(false)}>
                  <X />
                </button>
              </header>
              <form className="project-form" onSubmit={(event) => void handleSaveGroup(event)}>
                <label className="upload-meta-field">
                  <small>文献库名称 *</small>
                  <input
                    required
                    maxLength={120}
                    value={groupName}
                    onChange={(event) => setGroupName(event.target.value)}
                    placeholder="例如：低空经济政策法规、城市内涝韧性论文"
                    autoFocus
                  />
                </label>
                <label className="upload-meta-field">
                  <small>分组说明（可选）</small>
                  <textarea
                    rows={3}
                    maxLength={2000}
                    value={groupDesc}
                    onChange={(event) => setGroupDesc(event.target.value)}
                    placeholder="简要说明该文献库收纳的主题范围或研究方向"
                  />
                </label>
                <div className="upload-meta-field">
                  <small>标识颜色</small>
                  <div className="color-swatches">
                    {LIBRARY_GROUP_COLORS.map((swatch) => (
                      <button
                        key={swatch}
                        type="button"
                        className={`color-swatch ${groupColor === swatch ? 'active' : ''}`}
                        style={{ background: swatch }}
                        aria-label={`选择颜色 ${swatch}`}
                        onClick={() => setGroupColor(swatch)}
                      />
                    ))}
                  </div>
                </div>
                <footer style={{ padding: '12px 0 0', marginTop: 4 }}>
                  <span />
                  <div>
                    <button
                      type="button"
                      className="secondary-button"
                      onClick={() => setShowGroupModal(false)}
                    >
                      取消
                    </button>
                    <button
                      type="submit"
                      className="primary-button"
                      disabled={!groupName.trim() || savingGroup}
                    >
                      {savingGroup ? <LoaderCircle className="spin" size={15} /> : <FolderPlus size={15} />}
                      {editingGroupId ? '保存修改' : '创建文献库'}
                    </button>
                  </div>
                </footer>
              </form>
            </section>
          </div>,
          document.body,
        )}

      {readingState && (
        <DocumentReaderModal
          document={readingState.doc}
          editable={false}
          mode="reader"
          initialTab={readingState.tab}
          initialPage={readingState.page}
          onClose={() => setReadingState(null)}
        />
      )}
    </div>
  )
}

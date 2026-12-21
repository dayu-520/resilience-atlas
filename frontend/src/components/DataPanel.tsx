import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import {
  Check,
  Cloud,
  Code2,
  Copy,
  Database,
  Download,
  ExternalLink,
  FileArchive,
  FileImage,
  FolderPlus,
  GitBranch,
  Globe,
  Info,
  Layers,
  LoaderCircle,
  Plus,
  Search,
  Sparkles,
  Trash2,
  UploadCloud,
  X,
} from 'lucide-react'
import { api } from '../lib/api'
import { localRepository } from '../lib/localRepository'
import { useAppStore } from '../store'
import type { Dataset, FieldInfo } from '../types'

interface PendingFile {
  file: File
  name: string
  epsg: string
}

const PROJECT_COLORS = [
  '#4a91ff',
  '#41d5c7',
  '#38d39f',
  '#ffcc66',
  '#a78bfa',
  '#f472b6',
  '#fb7185',
]

function sizeLabel(bytes: number) {
  return bytes < 1024 * 1024
    ? `${Math.max(1, Math.round(bytes / 1024))} KB`
    : `${(bytes / 1024 / 1024).toFixed(1)} MB`
}

function sourceKindLabel(kind?: string | null) {
  if (kind === 'web_fetch') return '联网数据'
  if (kind === 'agent_analysis') return 'AI 分析'
  return '用户上传'
}

function fieldTypeLabel(type: FieldInfo['type']) {
  if (type === 'number') return '数值'
  if (type === 'date') return '日期'
  return '文本'
}

function asString(value: unknown): string | null {
  return typeof value === 'string' && value.trim() ? value.trim() : null
}

function asStringList(value: unknown): string[] {
  if (!Array.isArray(value)) return []
  return value
    .map((item) => {
      if (typeof item === 'string') return item.trim()
      if (item && typeof item === 'object') {
        const record = item as Record<string, unknown>
        return asString(record.name) || asString(record.id) || ''
      }
      return ''
    })
    .filter(Boolean)
}

function extractLineageDetails(lineage?: Record<string, unknown>) {
  const data = lineage || {}
  const sourceUrl =
    asString(data.source_url) ||
    asString(data.url) ||
    asString(data.endpoint) ||
    asString(data.download_url)
  const toolName =
    asString(data.tool) ||
    asString(data.tool_name) ||
    asString(data.operation) ||
    asString(data.method)
  const parameters =
    (data.parameters && typeof data.parameters === 'object' ? data.parameters : null) ||
    (data.params && typeof data.params === 'object' ? data.params : null) ||
    (data.arguments && typeof data.arguments === 'object' ? data.arguments : null)
  const pythonCode =
    asString(data.code) || asString(data.python_code) || asString(data.script)
  const parentRefs = [
    ...asStringList(data.parent_datasets),
    ...asStringList(data.parent_dataset_ids),
    ...asStringList(data.input_datasets),
    ...asStringList(data.inputs),
    ...asStringList(data.source_dataset_ids),
  ]
  const uniqueParents = Array.from(new Set(parentRefs))
  const origin = asString(data.origin) || asString(data.provider) || asString(data.source)
  const summary = asString(data.summary) || asString(data.note) || asString(data.query)

  const consumedKeys = new Set([
    'source_url',
    'url',
    'endpoint',
    'download_url',
    'tool',
    'tool_name',
    'operation',
    'method',
    'parameters',
    'params',
    'arguments',
    'code',
    'python_code',
    'script',
    'parent_datasets',
    'parent_dataset_ids',
    'input_datasets',
    'inputs',
    'source_dataset_ids',
    'origin',
    'provider',
    'source',
    'summary',
    'note',
    'query',
    'filename',
  ])
  const extraEntries = Object.entries(data).filter(
    ([key, val]) => !consumedKeys.has(key) && val !== null && val !== undefined && val !== '',
  )

  const hasRichLineage = Boolean(
    sourceUrl || toolName || parameters || pythonCode || uniqueParents.length > 0 || extraEntries.length > 0,
  )

  return {
    sourceUrl,
    toolName,
    parameters: parameters as Record<string, unknown> | null,
    pythonCode,
    parentRefs: uniqueParents,
    origin,
    summary,
    extraEntries,
    hasRichLineage,
  }
}

export function DataPanel() {
  const mode = useAppStore((state) => state.mode)
  const workspace = useAppStore((state) => state.workspace)
  const allProjects = useAppStore((state) => state.projects)
  const activeProjectId = useAppStore((state) => state.activeDataProjectId)
  const datasets = useAppStore((state) => state.datasets)
  const layers = useAppStore((state) => state.layers)
  const setMode = useAppStore((state) => state.setMode)
  const setProjects = useAppStore((state) => state.setProjects)
  const setActiveProjectId = useAppStore((state) => state.setActiveDataProjectId)
  const setDatasets = useAppStore((state) => state.setDatasets)
  const loadLayer = useAppStore((state) => state.loadLayer)
  const removeDatasetState = useAppStore((state) => state.removeDataset)
  const setBusy = useAppStore((state) => state.setBusy)
  const notify = useAppStore((state) => state.notify)

  const [query, setQuery] = useState('')
  const [pending, setPending] = useState<PendingFile[]>([])
  const [uploadProjectId, setUploadProjectId] = useState('')
  const [uploadTags, setUploadTags] = useState('')
  const [dragging, setDragging] = useState(false)

  // Project creation modal states
  const [showCreateProject, setShowCreateProject] = useState(false)
  const [projectName, setProjectName] = useState('')
  const [projectDesc, setProjectDesc] = useState('')
  const [projectColor, setProjectColor] = useState(PROJECT_COLORS[0])
  const [creatingProject, setCreatingProject] = useState(false)

  // Lineage / metadata modal state
  const [inspectDataset, setInspectDataset] = useState<Dataset | null>(null)
  const [copiedCode, setCopiedCode] = useState(false)

  const inputRef = useRef<HTMLInputElement>(null)
  const editable = mode === 'local' || !!workspace

  const projects = useMemo(
    () => allProjects.filter((p) => (p.scope || 'dataset') === 'dataset'),
    [allProjects],
  )

  const projectMap = useMemo(() => {
    const map = new Map<string, (typeof projects)[number]>()
    for (const p of projects) map.set(p.id, p)
    return map
  }, [projects])

  const datasetMap = useMemo(() => {
    const map = new Map<string, Dataset>()
    for (const d of datasets) map.set(d.id, d)
    return map
  }, [datasets])

  const refreshProjects = useCallback(async () => {
    if (mode !== 'shared' || !workspace) return
    try {
      setProjects(await api.projects(workspace.id))
    } catch {
      /* keep dataset list functional even if project list fails */
    }
  }, [mode, setProjects, workspace])

  const refresh = useCallback(async () => {
    try {
      setDatasets(
        mode === 'local'
          ? await localRepository.list()
          : workspace
            ? await api.datasets(workspace.id, query, activeProjectId)
            : [],
      )
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '无法读取数据资源库' })
    }
  }, [activeProjectId, mode, notify, query, setDatasets, workspace])

  useEffect(() => {
    void refreshProjects()
  }, [refreshProjects])

  useEffect(() => {
    void refresh()
  }, [refresh])

  const filtered = useMemo(
    () =>
      mode === 'shared'
        ? datasets
        : datasets.filter((item) => item.name.toLowerCase().includes(query.toLowerCase())),
    [datasets, mode, query],
  )

  const totalDatasetCount = useMemo(() => {
    if (!activeProjectId) return datasets.length
    return projects.reduce((sum, p) => sum + (p.dataset_count || 0), 0)
  }, [activeProjectId, datasets.length, projects])

  function choose(files: FileList | File[]) {
    const accepted = Array.from(files).filter((file) => /\.(zip|json|geojson|tif|tiff)$/i.test(file.name))
    if (!accepted.length) return notify({ type: 'error', message: '请选择 ZIP、GeoJSON 或 GeoTIFF 文件' })
    setUploadProjectId(activeProjectId || '')
    setUploadTags('')
    setPending(accepted.map((file) => ({ file, name: file.name.replace(/\.[^.]+$/, ''), epsg: '' })))
  }

  async function uploadAll() {
    if (!pending.length || (mode === 'shared' && !workspace)) return
    let succeeded = 0
    setBusy(`正在处理 1 / ${pending.length}`)
    for (let index = 0; index < pending.length; index++) {
      const item = pending[index]
      setBusy(`正在处理 ${index + 1} / ${pending.length} · ${item.name}`)
      try {
        if (mode === 'local') {
          await localRepository.ingest(item.file, item.name, item.epsg)
        } else {
          await api.upload(
            workspace!.id,
            item.file,
            item.name,
            item.epsg,
            '',
            uploadProjectId || null,
            uploadTags.trim(),
          )
        }
        succeeded++
      } catch (error) {
        notify({ type: 'error', message: `${item.file.name}：${error instanceof Error ? error.message : '处理失败'}` })
      }
    }
    setBusy(null)
    setPending([])
    await Promise.all([refresh(), refreshProjects()])
    if (succeeded) notify({ type: 'success', message: `已入库 ${succeeded} 个数据集` })
  }

  async function handleCreateProject(event: React.FormEvent) {
    event.preventDefault()
    if (!workspace || !projectName.trim() || creatingProject) return
    setCreatingProject(true)
    try {
      const created = await api.createProject(workspace.id, {
        name: projectName.trim(),
        description: projectDesc.trim() || undefined,
        color: projectColor,
        scope: 'dataset',
      })
      const updated = await api.projects(workspace.id)
      setProjects(updated)
      setActiveProjectId(created.id)
      setShowCreateProject(false)
      setProjectName('')
      setProjectDesc('')
      setProjectColor(PROJECT_COLORS[0])
      notify({ type: 'success', message: `已创建数据分组「${created.name}」` })
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '创建数据分组失败' })
    } finally {
      setCreatingProject(false)
    }
  }

  async function remove(dataset: Dataset) {
    if (!window.confirm(`确定删除“${dataset.name}”吗？源文件也会被删除。`)) return
    try {
      if (dataset.local) await localRepository.remove(dataset.id)
      else await api.deleteDataset(dataset.id)
      removeDatasetState(dataset.id)
      if (!dataset.local) await refreshProjects()
      notify({ type: 'success', message: '数据集已删除' })
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '删除失败' })
    }
  }

  async function download(dataset: Dataset) {
    try {
      if (dataset.local) await localRepository.download(dataset.id)
      else await api.download(dataset.id, dataset.source_filename)
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '下载失败' })
    }
  }

  async function handleCopyCode(code: string) {
    try {
      await navigator.clipboard.writeText(code)
      setCopiedCode(true)
      setTimeout(() => setCopiedCode(false), 1800)
    } catch {
      notify({ type: 'error', message: '无法复制代码到剪贴板' })
    }
  }

  const inspectLineage = useMemo(
    () => (inspectDataset ? extractLineageDetails(inspectDataset.lineage) : null),
    [inspectDataset],
  )

  return (
    <div className="panel-body data-panel">
      <section className="mode-switcher">
        <button className={mode === 'shared' ? 'active' : ''} onClick={() => setMode('shared')} disabled={!workspace}>
          <Cloud size={16} />
          <span>
            <b>团队云端</b>
            <small>{workspace?.name || '需要登录'}</small>
          </span>
        </button>
        <button className={mode === 'local' ? 'active' : ''} onClick={() => setMode('local')}>
          <Database size={16} />
          <span>
            <b>浏览器本地</b>
            <small>仅当前设备可见</small>
          </span>
        </button>
      </section>

      {/* Spatial Dataset Group Filter & Quick Create Bar */}
      {mode === 'shared' && workspace && (
        <div className="project-bar" aria-label="数据分组筛选栏">
          <button
            type="button"
            className={`project-chip ${activeProjectId === null ? 'active' : ''}`}
            onClick={() => setActiveProjectId(null)}
          >
            <span>全部</span>
            {totalDatasetCount > 0 && <span className="project-count">{totalDatasetCount}</span>}
          </button>
          {projects.map((project) => (
            <button
              key={project.id}
              type="button"
              className={`project-chip ${activeProjectId === project.id ? 'active' : ''}`}
              onClick={() => setActiveProjectId(activeProjectId === project.id ? null : project.id)}
              title={project.description || project.name}
            >
              <span className="project-dot" style={{ background: project.color || '#4a91ff' }} />
              <span>{project.name}</span>
              <span className="project-count">{project.dataset_count}</span>
            </button>
          ))}
          {editable && (
            <button
              type="button"
              className="project-add-btn"
              onClick={() => setShowCreateProject(true)}
            >
              <Plus size={12} />
              新建数据组
            </button>
          )}
        </div>
      )}

      {editable && (
        <section
          className={`upload-zone ${dragging ? 'dragging' : ''}`}
          onClick={() => inputRef.current?.click()}
          onDragOver={(event) => {
            event.preventDefault()
            setDragging(true)
          }}
          onDragLeave={() => setDragging(false)}
          onDrop={(event) => {
            event.preventDefault()
            setDragging(false)
            choose(event.dataTransfer.files)
          }}
        >
          <input
            ref={inputRef}
            hidden
            type="file"
            multiple
            accept=".zip,.json,.geojson,.tif,.tiff"
            onChange={(event) => {
              if (event.target.files) choose(event.target.files)
              event.target.value = ''
            }}
          />
          <span className="upload-icon">
            <UploadCloud />
          </span>
          <div>
            <b>拖放或选择空间数据</b>
            <p>Shapefile ZIP · GeoJSON · GeoTIFF，支持批量上传</p>
          </div>
          <button type="button" className="small-button">
            <Plus size={15} />
            选择文件
          </button>
        </section>
      )}

      {!editable && (
        <div className="read-only-note">你是查看者，可以浏览、制图和下载，但不能上传或删除共享数据。</div>
      )}

      <div className="section-heading">
        <div>
          <h3>数据资源库</h3>
          <span>{filtered.length} 个数据集</span>
        </div>
        <div className="search-box">
          <Search size={14} />
          <input
            value={query}
            onChange={(event) => setQuery(event.target.value)}
            onKeyDown={(event) => event.key === 'Enter' && void refresh()}
            placeholder="搜索名称"
          />
        </div>
      </div>

      <div className="dataset-list">
        {!filtered.length && (
          <div className="empty-state">
            <Database />
            <b>还没有数据</b>
            <span>{editable ? '从上方上传第一份空间数据' : '等待工作室成员上传数据'}</span>
          </div>
        )}
        {filtered.map((dataset) => {
          const loaded = layers.some((item) => item.dataset.id === dataset.id)
          const project = dataset.project_id ? projectMap.get(dataset.project_id) : null
          const projectName = dataset.project_name || project?.name
          const lineageInfo = extractLineageDetails(dataset.lineage)
          const hasMetadata = Boolean(
            lineageInfo.hasRichLineage ||
              (dataset.lineage && Object.keys(dataset.lineage).length > 0) ||
              dataset.fields?.length > 0 ||
              dataset.bounds ||
              dataset.source_crs,
          )
          const showSourceBadge =
            dataset.source_kind === 'web_fetch' || dataset.source_kind === 'agent_analysis'
          const showReviewBadge =
            !dataset.local && (dataset.review_status === 'pending_review' || dataset.review_status === 'rejected')
          const hasMetaRow = Boolean(
            showSourceBadge || showReviewBadge || projectName || (dataset.tags && dataset.tags.length > 0),
          )

          return (
            <article className="dataset-card" key={dataset.id}>
              <span className={`file-kind ${dataset.type}`}>
                {dataset.type === 'raster' ? <FileImage /> : <FileArchive />}
              </span>
              <div className="dataset-info">
                <div className="dataset-title">
                  <b title={dataset.name}>{dataset.name}</b>
                  <span>{dataset.local ? '本地' : dataset.owner_name || '团队'}</span>
                </div>
                <p>
                  {dataset.geometry_type || (dataset.type === 'raster' ? '栅格数据' : '矢量数据')} ·{' '}
                  {dataset.feature_count != null ? `${dataset.feature_count.toLocaleString()} 要素 · ` : ''}
                  {sizeLabel(dataset.size_bytes)}
                </p>
                <small>
                  {dataset.source_crs || '坐标系未记录'} · {new Date(dataset.created_at).toLocaleDateString('zh-CN')}
                </small>
                {hasMetaRow && (
                  <div className="dataset-meta-row">
                    {dataset.review_status === 'pending_review' && (
                      <span className="review-status-pill pending_review">待管理员审核</span>
                    )}
                    {dataset.review_status === 'rejected' && (
                      <span className="review-status-pill rejected">已驳回</span>
                    )}
                    {dataset.source_kind === 'web_fetch' && (
                      <span className="source-badge web_fetch">
                        <Globe />
                        联网数据
                      </span>
                    )}
                    {dataset.source_kind === 'agent_analysis' && (
                      <span className="source-badge agent_analysis">
                        <Sparkles />
                        AI 分析
                      </span>
                    )}
                    {projectName && (
                      <span className="project-pill" title={projectName}>
                        <span
                          className="project-dot"
                          style={{ background: project?.color || '#4a91ff' }}
                        />
                        {projectName}
                      </span>
                    )}
                    {dataset.tags?.map((tag) => (
                      <span className="tag-pill" key={tag}>
                        #{tag}
                      </span>
                    ))}
                  </div>
                )}
                {dataset.review_status === 'rejected' && dataset.review_note && (
                  <div className="review-reject-note">驳回意见：{dataset.review_note}</div>
                )}
                {dataset.status === 'failed' && <em>{dataset.error_message}</em>}
              </div>
              <div className="dataset-actions">
                <button
                  type="button"
                  className="load-button"
                  disabled={loaded || dataset.status !== 'ready'}
                  onClick={() => loadLayer(dataset)}
                >
                  {loaded ? '已加载' : dataset.status === 'processing' ? <LoaderCircle className="spin" size={15} /> : '加载'}
                </button>
                {hasMetadata && (
                  <button
                    type="button"
                    title="数据血缘与元信息"
                    onClick={() => {
                      setCopiedCode(false)
                      setInspectDataset(dataset)
                    }}
                  >
                    {lineageInfo.hasRichLineage || showSourceBadge ? <GitBranch size={14} /> : <Info size={14} />}
                  </button>
                )}
                <button type="button" title="下载源文件" onClick={() => void download(dataset)}>
                  <Download size={15} />
                </button>
                {editable && (
                  <button type="button" className="danger-icon" title="删除" onClick={() => void remove(dataset)}>
                    <Trash2 size={15} />
                  </button>
                )}
              </div>
            </article>
          )
        })}
      </div>

      {/* Batch Upload Confirmation Modal */}
      {pending.length > 0 &&
        createPortal(
          <div
            className="modal-backdrop"
            onMouseDown={(event) => event.target === event.currentTarget && setPending([])}
          >
            <section className="upload-modal">
              <header>
                <div>
                  <span>批量入库</span>
                  <h2>确认名称与坐标系</h2>
                </div>
                <button type="button" onClick={() => setPending([])}>
                  <X />
                </button>
              </header>
              <div className="projection-tip">
                只有文件缺少或写错坐标系时才填写 EPSG。常见：WGS84 为 4326，北京 2000 高斯投影可能为 4547。
              </div>

              {mode === 'shared' && (
                <div className="upload-meta-grid">
                  <label className="upload-meta-field">
                    <small>归属数据分组（可选）</small>
                    <select
                      value={uploadProjectId}
                      onChange={(event) => setUploadProjectId(event.target.value)}
                    >
                      <option value="">不指定分组</option>
                      {projects.map((project) => (
                        <option key={project.id} value={project.id}>
                          {project.name}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="upload-meta-field">
                    <small>批量标签（逗号分隔，可选）</small>
                    <input
                      value={uploadTags}
                      onChange={(event) => setUploadTags(event.target.value)}
                      placeholder="例如：洪涝, 韧性指标, 2024"
                    />
                  </label>
                </div>
              )}

              <div className="pending-list">
                {pending.map((item, index) => (
                  <div className="pending-row" key={`${item.file.name}-${index}`}>
                    <span className="extension">{item.file.name.split('.').pop()?.toUpperCase()}</span>
                    <label>
                      <small>数据名称</small>
                      <input
                        value={item.name}
                        onChange={(event) =>
                          setPending((current) =>
                            current.map((entry, i) => (i === index ? { ...entry, name: event.target.value } : entry)),
                          )
                        }
                      />
                    </label>
                    <label className="epsg-field">
                      <small>EPSG（可选）</small>
                      <input
                        value={item.epsg}
                        onChange={(event) =>
                          setPending((current) =>
                            current.map((entry, i) =>
                              i === index ? { ...entry, epsg: event.target.value.replace(/\D/g, '') } : entry,
                            ),
                          )
                        }
                        placeholder="自动识别"
                      />
                    </label>
                  </div>
                ))}
              </div>
              <footer>
                <span>共 {pending.length} 个文件</span>
                <div>
                  <button type="button" className="secondary-button" onClick={() => setPending([])}>
                    取消
                  </button>
                  <button type="button" className="primary-button" onClick={() => void uploadAll()}>
                    <UploadCloud size={16} />
                    确认入库
                  </button>
                </div>
              </footer>
            </section>
          </div>,
          document.body,
        )}

      {/* Create Research Project Modal */}
      {showCreateProject &&
        createPortal(
          <div
            className="modal-backdrop"
            onMouseDown={(event) => event.target === event.currentTarget && setShowCreateProject(false)}
          >
            <section className="upload-modal project-modal">
              <header>
                <div>
                  <span>空间数据分组管理</span>
                  <h2>新建数据分组</h2>
                </div>
                <button type="button" onClick={() => setShowCreateProject(false)}>
                  <X />
                </button>
              </header>
              <form className="project-form" onSubmit={(event) => void handleCreateProject(event)}>
                <label className="upload-meta-field">
                  <small>数据分组名称 *</small>
                  <input
                    required
                    maxLength={120}
                    value={projectName}
                    onChange={(event) => setProjectName(event.target.value)}
                    placeholder="例如：长三角路网底图 / 山东地形栅格"
                    autoFocus
                  />
                </label>
                <label className="upload-meta-field">
                  <small>分组说明（可选）</small>
                  <textarea
                    rows={3}
                    maxLength={2000}
                    value={projectDesc}
                    onChange={(event) => setProjectDesc(event.target.value)}
                    placeholder="简要记录研究区范围、数据来源或用途（与文献库相互独立）"
                  />
                </label>
                <div className="upload-meta-field">
                  <small>标识颜色</small>
                  <div className="color-swatches">
                    {PROJECT_COLORS.map((swatch) => (
                      <button
                        key={swatch}
                        type="button"
                        className={`color-swatch ${projectColor === swatch ? 'active' : ''}`}
                        style={{ background: swatch }}
                        aria-label={`选择颜色 ${swatch}`}
                        onClick={() => setProjectColor(swatch)}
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
                      onClick={() => setShowCreateProject(false)}
                    >
                      取消
                    </button>
                    <button
                      type="submit"
                      className="primary-button"
                      disabled={!projectName.trim() || creatingProject}
                    >
                      {creatingProject ? <LoaderCircle className="spin" size={15} /> : <FolderPlus size={15} />}
                      创建数据组
                    </button>
                  </div>
                </footer>
              </form>
            </section>
          </div>,
          document.body,
        )}

      {/* Data Lineage & Metadata Modal */}
      {inspectDataset &&
        inspectLineage &&
        createPortal(
          <div
            className="modal-backdrop"
            onMouseDown={(event) => event.target === event.currentTarget && setInspectDataset(null)}
          >
            <section className="lineage-modal">
              <header>
                <div>
                  <div className="lineage-kicker">
                    <GitBranch size={13} />
                    <span>数据血缘与元信息</span>
                    <span className={`source-badge ${inspectDataset.source_kind || 'upload'}`}>
                      {sourceKindLabel(inspectDataset.source_kind)}
                    </span>
                  </div>
                  <h2>{inspectDataset.name}</h2>
                </div>
                <button type="button" onClick={() => setInspectDataset(null)}>
                  <X size={18} />
                </button>
              </header>

              <div className="lineage-body">
                {/* Lineage Section */}
                <section className="lineage-section">
                  <h3>
                    <GitBranch />
                    数据血缘与生成记录
                  </h3>
                  <div className="lineage-kv-grid">
                    <div className="lineage-kv">
                      <small>来源类型</small>
                      <span>{sourceKindLabel(inspectDataset.source_kind)}</span>
                    </div>
                    {inspectLineage.origin && (
                      <div className="lineage-kv">
                        <small>来源标识</small>
                        <span>{inspectLineage.origin}</span>
                      </div>
                    )}
                    {inspectLineage.toolName && (
                      <div className="lineage-kv full">
                        <small>分析工具 / 操作</small>
                        <span>{inspectLineage.toolName}</span>
                      </div>
                    )}
                    {inspectLineage.sourceUrl && (
                      <div className="lineage-kv full">
                        <small>数据源地址（URL）</small>
                        <a href={inspectLineage.sourceUrl} target="_blank" rel="noopener noreferrer">
                          <span>{inspectLineage.sourceUrl}</span>
                          <ExternalLink size={12} />
                        </a>
                      </div>
                    )}
                    {inspectLineage.summary && (
                      <div className="lineage-kv full">
                        <small>说明 / 查询条件</small>
                        <span>{inspectLineage.summary}</span>
                      </div>
                    )}
                    {inspectLineage.parentRefs.length > 0 && (
                      <div className="lineage-kv full">
                        <small>上游父数据集</small>
                        <div className="lineage-parent-list">
                          {inspectLineage.parentRefs.map((ref) => {
                            const matched = datasetMap.get(ref)
                            return (
                              <span className="lineage-parent-chip" key={ref}>
                                <Layers size={12} />
                                {matched ? matched.name : ref}
                              </span>
                            )
                          })}
                        </div>
                      </div>
                    )}
                    {inspectLineage.extraEntries.map(([key, val]) => (
                      <div className="lineage-kv" key={key}>
                        <small>{key}</small>
                        <span>{typeof val === 'object' ? JSON.stringify(val) : String(val)}</span>
                      </div>
                    ))}
                  </div>

                  {inspectLineage.parameters && Object.keys(inspectLineage.parameters).length > 0 && (
                    <div className="code-block">
                      <div className="code-block-header">
                        <span>工具参数（JSON）</span>
                      </div>
                      <pre>{JSON.stringify(inspectLineage.parameters, null, 2)}</pre>
                    </div>
                  )}

                  {inspectLineage.pythonCode && (
                    <div className="code-block">
                      <div className="code-block-header">
                        <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                          <Code2 size={12} />
                          可复现 Python 代码
                        </span>
                        <button
                          type="button"
                          onClick={() => void handleCopyCode(inspectLineage.pythonCode!)}
                        >
                          {copiedCode ? <Check size={12} /> : <Copy size={12} />}
                          {copiedCode ? '已复制' : '复制代码'}
                        </button>
                      </div>
                      <pre>{inspectLineage.pythonCode}</pre>
                    </div>
                  )}
                </section>

                {/* Spatial Metadata Section */}
                <section className="lineage-section">
                  <h3>
                    <Info />
                    空间元信息
                  </h3>
                  <div className="lineage-kv-grid">
                    <div className="lineage-kv">
                      <small>数据类型</small>
                      <span>
                        {inspectDataset.geometry_type ||
                          (inspectDataset.type === 'raster' ? '栅格数据' : '矢量数据')}
                      </span>
                    </div>
                    <div className="lineage-kv">
                      <small>原始坐标系（CRS）</small>
                      <span>{inspectDataset.source_crs || '未记录'}</span>
                    </div>
                    <div className="lineage-kv">
                      <small>要素数量 / 大小</small>
                      <span>
                        {inspectDataset.feature_count != null
                          ? `${inspectDataset.feature_count.toLocaleString()} 要素 · `
                          : ''}
                        {sizeLabel(inspectDataset.size_bytes)}
                      </span>
                    </div>
                    <div className="lineage-kv">
                      <small>归属数据组</small>
                      <span>
                        {inspectDataset.project_name ||
                          (inspectDataset.project_id ? projectMap.get(inspectDataset.project_id)?.name : null) ||
                          '未归属'}
                      </span>
                    </div>
                    <div className="lineage-kv">
                      <small>原始文件名</small>
                      <span>{inspectDataset.source_filename}</span>
                    </div>
                    <div className="lineage-kv">
                      <small>入库时间</small>
                      <span>{new Date(inspectDataset.created_at).toLocaleString('zh-CN')}</span>
                    </div>
                    {inspectDataset.bounds && (
                      <div className="lineage-kv full">
                        <small>空间范围（WGS84 Bounds）</small>
                        <span>
                          西 {inspectDataset.bounds.west.toFixed(4)} · 南 {inspectDataset.bounds.south.toFixed(4)} ·
                          东 {inspectDataset.bounds.east.toFixed(4)} · 北 {inspectDataset.bounds.north.toFixed(4)}
                        </span>
                      </div>
                    )}
                    {inspectDataset.tags && inspectDataset.tags.length > 0 && (
                      <div className="lineage-kv full">
                        <small>标签</small>
                        <div className="dataset-meta-row" style={{ marginTop: 2 }}>
                          {inspectDataset.tags.map((tag) => (
                            <span className="tag-pill" key={tag}>
                              #{tag}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                </section>

                {/* Fields List Section */}
                {inspectDataset.fields && inspectDataset.fields.length > 0 && (
                  <section className="lineage-section">
                    <h3>
                      <Database />
                      属性字段列表（{inspectDataset.fields.length}）
                    </h3>
                    <div className="lineage-fields">
                      {inspectDataset.fields.map((field) => (
                        <span className="lineage-field-pill" key={field.name}>
                          <span>{field.name}</span>
                          <em>{fieldTypeLabel(field.type)}</em>
                        </span>
                      ))}
                    </div>
                  </section>
                )}
              </div>

              <footer>
                <button
                  type="button"
                  className="secondary-button"
                  onClick={() => void download(inspectDataset)}
                >
                  <Download size={14} />
                  下载源文件
                </button>
                <button
                  type="button"
                  className="primary-button"
                  onClick={() => setInspectDataset(null)}
                >
                  关闭
                </button>
              </footer>
            </section>
          </div>,
          document.body,
        )}
    </div>
  )
}

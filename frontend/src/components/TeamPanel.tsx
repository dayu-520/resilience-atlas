import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  BookOpen,
  ClipboardList,
  Crown,
  Database,
  Download,
  FileCode2,
  FileText,
  FolderKanban,
  Layers,
  MapPin,
  Search,
  Trash2,
  UserCheck,
  UserPlus,
  UserRound,
  Users,
  UserX,
} from 'lucide-react'
import { api } from '../lib/api'
import { useAppStore } from '../store'
import type { Dataset, DocumentItem, User, WorkspaceApplication, WorkspaceRole } from '../types'
import { DocumentReaderModal } from './DocumentReaderModal'
import { PlatformAdminPanel } from './PlatformAdminPanel'

interface Props {
  onZoomDataset?: (dataset: Dataset) => void
}

function sizeLabel(bytes: number) {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`
}

function docTypeLabel(docType?: string | null) {
  if (docType === 'policy') return '政策法规'
  if (docType === 'standard') return '标准规范'
  if (docType === 'report') return '研究报告'
  if (docType === 'paper') return '学术论文'
  return '通用文档'
}

export function TeamPanel({ onZoomDataset }: Props) {
  const workspace = useAppStore((state) => state.workspace)
  const currentUser = useAppStore((state) => state.user)
  const datasets = useAppStore((state) => state.datasets)
  const documents = useAppStore((state) => state.documents)
  const setDatasets = useAppStore((state) => state.setDatasets)
  const setDocuments = useAppStore((state) => state.setDocuments)
  const upsertDocument = useAppStore((state) => state.upsertDocument)
  const removeDatasetState = useAppStore((state) => state.removeDataset)
  const removeDocumentState = useAppStore((state) => state.removeDocument)
  const setPendingReviewCount = useAppStore((state) => state.setPendingReviewCount)
  const loadLayer = useAppStore((state) => state.loadLayer)
  const notify = useAppStore((state) => state.notify)

  const [subTab, setSubTab] = useState<'members' | 'content'>('members')
  const [contentKind, setContentKind] = useState<'datasets' | 'documents'>('datasets')
  const [selectedMemberId, setSelectedMemberId] = useState<string>('all')
  const [contentQuery, setContentQuery] = useState('')
  const [members, setMembers] = useState<Array<User & { role: WorkspaceRole }>>([])
  const [applications, setApplications] = useState<WorkspaceApplication[]>([])
  const [applicationRoles, setApplicationRoles] = useState<Record<string, WorkspaceRole>>({})
  const [username, setUsername] = useState('')
  const [role, setRole] = useState<WorkspaceRole>('editor')
  const [reviewing, setReviewing] = useState<string | null>(null)
  const [inspectDoc, setInspectDoc] = useState<{
    doc: DocumentItem
    tab: 'markdown' | 'pdf' | 'chunks'
  } | null>(null)

  const isOwner = workspace?.role === 'owner'

  const refresh = useCallback(async () => {
    if (!workspace) return
    try {
      const [memberList, dsList, docList] = await Promise.all([
        api.members(workspace.id),
        api.datasets(workspace.id).catch(() => datasets),
        api.documents(workspace.id).catch(() => documents),
      ])
      if (useAppStore.getState().workspace?.id !== workspace.id) return
      setMembers(memberList)
      setDatasets(dsList)
      setDocuments(docList)
      if (workspace.role === 'owner') {
        const { pending_applications: pending, stats } = await api.reviewQueue(workspace.id)
        if (useAppStore.getState().workspace?.id !== workspace.id) return
        setApplications(pending)
        setPendingReviewCount(stats.pending_datasets + stats.pending_documents + stats.pending_applications)
        setApplicationRoles((current) =>
          Object.fromEntries(pending.map((item) => [item.id, current[item.id] || item.requested_role || 'editor'])),
        )
      } else {
        setApplications([])
        setPendingReviewCount(0)
      }
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '管理信息读取失败' })
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [notify, setDatasets, setDocuments, setPendingReviewCount, workspace])

  useEffect(() => {
    void refresh()
  }, [refresh])

  useEffect(() => {
    if (!isOwner && subTab === 'content') setSubTab('members')
  }, [isOwner, subTab])

  const countsByMember = useMemo(() => {
    const map = new Map<string, { datasets: number; documents: number }>()
    for (const d of datasets) {
      const entry = map.get(d.owner_id) || { datasets: 0, documents: 0 }
      entry.datasets += 1
      map.set(d.owner_id, entry)
    }
    for (const doc of documents) {
      const entry = map.get(doc.owner_id) || { datasets: 0, documents: 0 }
      entry.documents += 1
      map.set(doc.owner_id, entry)
    }
    return map
  }, [datasets, documents])

  const filteredDatasets = useMemo(() => {
    const q = contentQuery.trim().toLowerCase()
    return datasets.filter((d) => {
      if (selectedMemberId !== 'all' && d.owner_id !== selectedMemberId) return false
      if (!q) return true
      return (
        d.name.toLowerCase().includes(q) ||
        (d.owner_name || '').toLowerCase().includes(q) ||
        (d.source_filename || '').toLowerCase().includes(q)
      )
    })
  }, [contentQuery, datasets, selectedMemberId])

  const filteredDocuments = useMemo(() => {
    const q = contentQuery.trim().toLowerCase()
    return documents.filter((doc) => {
      if (selectedMemberId !== 'all' && doc.owner_id !== selectedMemberId) return false
      if (!q) return true
      return (
        doc.title.toLowerCase().includes(q) ||
        (doc.owner_name || '').toLowerCase().includes(q) ||
        (doc.source_filename || '').toLowerCase().includes(q)
      )
    })
  }, [contentQuery, documents, selectedMemberId])

  async function invite(event: React.FormEvent) {
    event.preventDefault()
    if (!workspace) return
    try {
      await api.invite(workspace.id, username, role)
      setUsername('')
      await refresh()
      notify({ type: 'success', message: '成员已加入工作室' })
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '添加失败' })
    }
  }

  async function review(application: WorkspaceApplication, status: 'approved' | 'rejected') {
    if (!workspace) return
    setReviewing(application.id)
    try {
      const selectedRole = applicationRoles[application.id] || 'editor'
      await api.reviewApplication(workspace.id, application.id, status, selectedRole)
      await refresh()
      notify({
        type: 'success',
        message: status === 'approved' ? `已同意 ${application.username} 加入工作室` : `已拒绝 ${application.username} 的申请`,
      })
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '审批失败' })
    } finally {
      setReviewing(null)
    }
  }

  async function handleDeleteDataset(ds: Dataset) {
    if (!window.confirm(`确定从工作室永久删除空间数据“${ds.name}”吗？`)) return
    try {
      await api.deleteDataset(ds.id)
      removeDatasetState(ds.id)
      notify({ type: 'success', message: `已删除空间数据“${ds.name}”` })
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '删除数据失败' })
    }
  }

  async function handleDeleteDocument(doc: DocumentItem) {
    if (!window.confirm(`确定从工作室永久删除文献“${doc.title}”及其 Markdown 与 AI 切片吗？`)) return
    try {
      await api.deleteDocument(doc.id)
      removeDocumentState(doc.id)
      notify({ type: 'success', message: `已删除文献“${doc.title}”` })
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '删除文献失败' })
    }
  }

  function openMemberContent(memberId: string, kind: 'datasets' | 'documents' = 'datasets') {
    setSelectedMemberId(memberId)
    setContentKind(kind)
    setSubTab('content')
  }

  if (!workspace) {
    return (
      <div className="panel-body">
        <div className="empty-state large">
          <Users />
          <b>本地工作台没有团队管理</b>
          <span>登录后可进入共享工作空间</span>
        </div>
      </div>
    )
  }

  return (
    <div className="panel-body team-panel">
      {isOwner && (
        <div className="team-subtabs inline">
          <button className={subTab === 'members' ? 'active' : ''} onClick={() => setSubTab('members')}>
            <Users size={13} />
            成员管理
            {applications.length > 0 && <em>{applications.length}</em>}
          </button>
          <button className={subTab === 'content' ? 'active' : ''} onClick={() => setSubTab('content')}>
            <FolderKanban size={13} />
            内容管理
            <em>{datasets.length + documents.length}</em>
          </button>
        </div>
      )}

      {subTab === 'members' ? (
        <>
          <div className="section-heading">
            <div>
              <h3>工作室成员</h3>
              <span>
                {workspace.name} · {members.length} 人
              </span>
            </div>
            <span className="role-badge">{workspace.role === 'owner' ? '管理员' : workspace.role === 'editor' ? '编辑者' : '查看者'}</span>
          </div>
          {currentUser?.is_admin && <PlatformAdminPanel />}
          {isOwner && (
            <section className="invite-card application-card">
              <div>
                <ClipboardList />
                <span>
                  <b>加入申请</b>
                  <small>{applications.length ? `${applications.length} 个申请等待处理` : '当前没有待处理申请'}</small>
                </span>
              </div>
              {!!applications.length && (
                <div className="member-list application-list">
                  {applications.map((application) => (
                    <article key={application.id}>
                      <span className="avatar">{application.display_name.slice(0, 1).toUpperCase()}</span>
                      <div>
                        <b>{application.display_name}</b>
                        <span>
                          @{application.username} · {new Date(application.created_at).toLocaleDateString('zh-CN')}
                        </span>
                      </div>
                      <select
                        value={applicationRoles[application.id] || 'editor'}
                        onChange={(event) =>
                          setApplicationRoles((current) => ({
                            ...current,
                            [application.id]: event.target.value as WorkspaceRole,
                          }))
                        }
                      >
                        <option value="editor">普通成员（上传数据与文献）</option>
                      </select>
                      <button
                        className="approve-application"
                        disabled={reviewing === application.id}
                        onClick={() => void review(application, 'approved')}
                        title="同意"
                      >
                        <UserCheck />
                        同意
                      </button>
                      <button
                        className="reject-application"
                        disabled={reviewing === application.id}
                        onClick={() => void review(application, 'rejected')}
                        title="拒绝"
                      >
                        <UserX />
                        拒绝
                      </button>
                    </article>
                  ))}
                </div>
              )}
            </section>
          )}
          {isOwner && (
            <form className="invite-card" onSubmit={invite}>
              <div>
                <UserPlus />
                <span>
                  <b>直接添加已注册账号</b>
                  <small>输入用户名并分配权限</small>
                </span>
              </div>
              <input
                required
                value={username}
                onChange={(event) => setUsername(event.target.value)}
                placeholder="用户名"
              />
              <div className="invite-actions">
                <select value={role} onChange={(event) => setRole(event.target.value as WorkspaceRole)}>
                  <option value="editor">普通成员 · 可上传数据与文献</option>
                </select>
                <button className="primary-button">添加成员</button>
              </div>
            </form>
          )}

          <div className="member-list">
            {members.map((member) => {
              const counts = countsByMember.get(member.id) || { datasets: 0, documents: 0 }
              return (
                <article key={member.id} style={{ flexWrap: 'wrap', gap: 8 }}>
                  <span className="avatar">{member.display_name.slice(0, 1).toUpperCase()}</span>
                  <div style={{ flex: 1, minWidth: 120 }}>
                    <b>
                      {member.display_name}
                      {member.id === currentUser?.id && <em>你</em>}
                    </b>
                    <span>
                      @{member.username} · {counts.datasets} 份数据 · {counts.documents} 篇文献
                    </span>
                  </div>
                  <span className={`member-role ${member.role}`}>
                    {member.role === 'owner' ? <Crown /> : <UserRound />}
                    {member.role === 'owner' ? '管理员' : '成员'}
                  </span>
                  {isOwner && (counts.datasets > 0 || counts.documents > 0) && (
                    <div style={{ width: '100%', display: 'flex', gap: 6, paddingLeft: 44 }}>
                      <button
                        type="button"
                        className="small-button"
                        onClick={() => openMemberContent(member.id, 'datasets')}
                      >
                        <Database size={12} />
                        空间数据 ({counts.datasets})
                      </button>
                      <button
                        type="button"
                        className="small-button"
                        onClick={() => openMemberContent(member.id, 'documents')}
                      >
                        <BookOpen size={12} />
                        文献文档 ({counts.documents})
                      </button>
                    </div>
                  )}
                </article>
              )
            })}
          </div>

          <div className="permission-grid">
            <div>
              <Crown />
              <b>管理员</b>
              <span>成员管理、内容删除与 AI 切片维护</span>
            </div>
            <div>
              <UserRound />
              <b>成员</b>
              <span>上传数据与文献（无需审核）、浏览、制图与问答</span>
            </div>
          </div>
        </>
      ) : (
        <>
          <div className="section-heading">
            <div>
              <h3>内容管理</h3>
              <span>按成员查看空间数据与文献文档，支持查看 MD / AI 切片及后台删除</span>
            </div>
          </div>

          <div style={{ display: 'flex', gap: 8, marginBottom: 10 }}>
            <select
              value={selectedMemberId}
              onChange={(e) => setSelectedMemberId(e.target.value)}
              style={{ flex: '0 0 138px', fontSize: 12 }}
              title="按上传成员筛选"
            >
              <option value="all">全部成员</option>
              {members.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.display_name}
                </option>
              ))}
            </select>
            <div className="search-box" style={{ flex: 1 }}>
              <Search size={13} />
              <input
                value={contentQuery}
                onChange={(e) => setContentQuery(e.target.value)}
                placeholder="筛选数据名、文献标题或上传人"
              />
            </div>
          </div>

          <div className="lit-subtabs" role="tablist" style={{ marginBottom: 10 }}>
            <button
              type="button"
              role="tab"
              aria-selected={contentKind === 'datasets'}
              className={contentKind === 'datasets' ? 'active' : ''}
              onClick={() => setContentKind('datasets')}
            >
              <Database size={14} />
              <span>空间数据</span>
              <span className="tab-badge">{filteredDatasets.length}</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={contentKind === 'documents'}
              className={contentKind === 'documents' ? 'active' : ''}
              onClick={() => setContentKind('documents')}
            >
              <BookOpen size={14} />
              <span>文献文档</span>
              <span className="tab-badge">{filteredDocuments.length}</span>
            </button>
          </div>

          {contentKind === 'datasets' ? (
            <div className="doc-list">
              {!filteredDatasets.length && (
                <div className="empty-state">
                  <Database />
                  <b>暂无匹配的空间数据</b>
                </div>
              )}
              {filteredDatasets.map((ds) => (
                <article className="doc-card" key={ds.id}>
                  <span className="doc-icon">
                    <Database size={16} />
                  </span>
                  <div className="doc-info">
                    <div className="doc-title">
                      <b title={ds.name}>{ds.name}</b>
                    </div>
                    <p className="doc-meta-line">
                      <span>上传人：{ds.owner_name || '成员'}</span>
                      <span>·</span>
                      <span>{ds.type === 'raster' ? '栅格' : ds.geometry_type || '矢量'}</span>
                      {ds.feature_count != null && (
                        <>
                          <span>·</span>
                          <span>{ds.feature_count} 要素</span>
                        </>
                      )}
                      <span>·</span>
                      <span>{sizeLabel(ds.size_bytes)}</span>
                    </p>
                  </div>
                  <div className="doc-actions">
                    <button
                      type="button"
                      title="加载并定位到地图"
                      onClick={() => {
                        loadLayer(ds, { openStyle: false })
                        onZoomDataset?.(ds)
                      }}
                    >
                      <MapPin size={14} />
                    </button>
                    <button
                      type="button"
                      title="下载源文件"
                      onClick={() => void api.download(ds.id, ds.source_filename)}
                    >
                      <Download size={14} />
                    </button>
                    <button
                      type="button"
                      className="danger-icon"
                      title="后台删除数据"
                      onClick={() => void handleDeleteDataset(ds)}
                    >
                      <Trash2 size={14} />
                    </button>
                  </div>
                </article>
              ))}
            </div>
          ) : (
            <div className="doc-list">
              {!filteredDocuments.length && (
                <div className="empty-state">
                  <FileText />
                  <b>暂无匹配的文献文档</b>
                </div>
              )}
              {filteredDocuments.map((doc) => (
                <article className="doc-card" key={doc.id}>
                  <span className="doc-icon pdf">
                    <FileText size={16} />
                  </span>
                  <div className="doc-info">
                    <div className="doc-title">
                      <b
                        title={`${doc.title}（点击查看标准化 Markdown 与切片）`}
                        style={{ cursor: 'pointer' }}
                        onClick={() => setInspectDoc({ doc, tab: 'markdown' })}
                      >
                        {doc.title}
                      </b>
                    </div>
                    <p className="doc-meta-line">
                      <span>上传人：{doc.owner_name || '成员'}</span>
                      <span>·</span>
                      <span>{doc.page_count} 页</span>
                      <span>·</span>
                      <span>{doc.chunk_count} 检索切片</span>
                      <span>·</span>
                      <span>{sizeLabel(doc.size_bytes)}</span>
                    </p>
                    <div className="doc-badges">
                      <span className="author-badge">{docTypeLabel(doc.doc_type)}</span>
                      <span className={`index-pill ${doc.embedding_model ? 'hybrid' : 'lexical'}`}>
                        {doc.embedding_model ? '向量+关键词' : '关键词检索'}
                      </span>
                    </div>
                  </div>
                  <div className="doc-actions">
                    <button
                      type="button"
                      title="查看标准化 Markdown"
                      onClick={() => setInspectDoc({ doc, tab: 'markdown' })}
                    >
                      <FileCode2 size={14} />
                    </button>
                    <button
                      type="button"
                      title="查看父子切片与重切策略"
                      onClick={() => setInspectDoc({ doc, tab: 'chunks' })}
                    >
                      <Layers size={14} />
                    </button>
                    <button
                      type="button"
                      title="下载原文"
                      onClick={() => void api.downloadDocument(doc.id, doc.source_filename)}
                    >
                      <Download size={14} />
                    </button>
                    <button
                      type="button"
                      className="danger-icon"
                      title="后台删除文献"
                      onClick={() => void handleDeleteDocument(doc)}
                    >
                      <Trash2 size={14} />
                    </button>
                  </div>
                </article>
              ))}
            </div>
          )}
        </>
      )}

      {inspectDoc && (
        <DocumentReaderModal
          document={inspectDoc.doc}
          editable={isOwner}
          mode="admin"
          initialTab={inspectDoc.tab}
          onClose={() => setInspectDoc(null)}
          onUpdated={(updated) => {
            upsertDocument(updated)
            setInspectDoc((prev) => (prev ? { ...prev, doc: updated } : null))
          }}
        />
      )}
    </div>
  )
}

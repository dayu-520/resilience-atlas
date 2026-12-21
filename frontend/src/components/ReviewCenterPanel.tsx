import { useCallback, useEffect, useState } from 'react'
import {
  BookOpen,
  Check,
  Database,
  Download,
  Eye,
  RefreshCw,
  ShieldCheck,
  UserCheck,
  X,
} from 'lucide-react'
import { api } from '../lib/api'
import { useAppStore } from '../store'
import type { Dataset, DocumentItem, WorkspaceApplication, WorkspaceReviewQueue, WorkspaceRole } from '../types'

interface Props {
  onZoomDataset?: (dataset: Dataset) => void
}

type ReviewTab = 'datasets' | 'documents' | 'applications'

function formatSize(bytes: number) {
  return bytes < 1024 * 1024
    ? `${Math.max(1, Math.round(bytes / 1024))} KB`
    : `${(bytes / 1024 / 1024).toFixed(1)} MB`
}

export function ReviewCenterPanel({ onZoomDataset }: Props) {
  const workspace = useAppStore((state) => state.workspace)
  const mode = useAppStore((state) => state.mode)
  const upsertDataset = useAppStore((state) => state.upsertDataset)
  const upsertDocument = useAppStore((state) => state.upsertDocument)
  const loadLayer = useAppStore((state) => state.loadLayer)
  const setPendingReviewCount = useAppStore((state) => state.setPendingReviewCount)
  const notify = useAppStore((state) => state.notify)

  const [tab, setTab] = useState<ReviewTab>('datasets')
  const [queue, setQueue] = useState<WorkspaceReviewQueue | null>(null)
  const [loading, setLoading] = useState(false)
  const [notes, setNotes] = useState<Record<string, string>>({})
  const [appRoles, setAppRoles] = useState<Record<string, WorkspaceRole>>({})
  const [busyId, setBusyId] = useState<string | null>(null)

  const isOwner = mode === 'shared' && workspace?.role === 'owner'

  const refresh = useCallback(async () => {
    if (!workspace || !isOwner) return
    setLoading(true)
    try {
      const data = await api.reviewQueue(workspace.id)
      setQueue(data)
      setPendingReviewCount(
        data.stats.pending_datasets + data.stats.pending_documents + data.stats.pending_applications,
      )
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '无法加载审核队列' })
    } finally {
      setLoading(false)
    }
  }, [isOwner, notify, setPendingReviewCount, workspace])

  useEffect(() => {
    void refresh()
  }, [refresh])

  if (!isOwner || !workspace) {
    return (
      <div className="panel-body">
        <div className="empty-state large">
          <ShieldCheck />
          <b>仅工作室管理员可访问审核中心</b>
          <span>普通研究员上传的数据与文献将由管理员审核后进入工作室正式共享库</span>
        </div>
      </div>
    )
  }

  async function decideDataset(dataset: Dataset, decision: 'approved' | 'rejected') {
    if (!workspace) return
    setBusyId(dataset.id)
    try {
      const updated = await api.reviewDataset(workspace.id, dataset.id, decision, notes[dataset.id] || '')
      upsertDataset(updated)
      notify({
        type: 'success',
        message: decision === 'approved' ? `已审核通过「${dataset.name}」，已对全员可见` : `已驳回「${dataset.name}」`,
      })
      await refresh()
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '审核操作失败' })
    } finally {
      setBusyId(null)
    }
  }

  async function decideDocument(doc: DocumentItem, decision: 'approved' | 'rejected') {
    if (!workspace) return
    setBusyId(doc.id)
    try {
      const updated = await api.reviewDocument(workspace.id, doc.id, decision, notes[doc.id] || '')
      upsertDocument(updated)
      notify({
        type: 'success',
        message: decision === 'approved' ? `已审核通过文献《${doc.title}》，已进入全员 RAG 知识库` : `已驳回文献《${doc.title}》`,
      })
      await refresh()
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '文献审核失败' })
    } finally {
      setBusyId(null)
    }
  }

  async function decideApplication(app: WorkspaceApplication, decision: 'approved' | 'rejected') {
    if (!workspace) return
    setBusyId(app.id)
    try {
      await api.reviewApplication(workspace.id, app.id, decision, appRoles[app.id] || 'editor')
      notify({
        type: 'success',
        message: decision === 'approved' ? `已批准 ${app.display_name} 加入工作室` : `已拒绝 ${app.display_name} 的加入申请`,
      })
      await refresh()
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '审批申请失败' })
    } finally {
      setBusyId(null)
    }
  }

  const stats = queue?.stats

  return (
    <div className="panel-body review-panel">
      <div className="review-banner">
        <div>
          <span className="admin-role-chip"><ShieldCheck size={13} />工作室管理员视图</span>
          <p>审核成员提交的空间数据、论文文献与加入申请；通过后自动进入全室共享库与 RAG 检索库。</p>
        </div>
        <button className="small-button" onClick={() => void refresh()} disabled={loading} title="刷新队列">
          <RefreshCw size={13} className={loading ? 'spin' : ''} />
        </button>
      </div>

      {stats && (
        <section className="review-kpi-grid">
          <article>
            <span>空间数据</span>
            <b>{stats.approved_datasets}</b>
            <small className={stats.pending_datasets > 0 ? 'warn' : ''}>待审 {stats.pending_datasets}</small>
          </article>
          <article>
            <span>文献知识</span>
            <b>{stats.approved_documents}</b>
            <small className={stats.pending_documents > 0 ? 'warn' : ''}>待审 {stats.pending_documents}</small>
          </article>
          <article>
            <span>工作室成员</span>
            <b>{stats.member_count}</b>
            <small className={stats.pending_applications > 0 ? 'warn' : ''}>申请 {stats.pending_applications}</small>
          </article>
        </section>
      )}

      <div className="review-tabs">
        <button className={tab === 'datasets' ? 'active' : ''} onClick={() => setTab('datasets')}>
          <Database size={13} />待审数据 <em>{queue?.pending_datasets.length ?? 0}</em>
        </button>
        <button className={tab === 'documents' ? 'active' : ''} onClick={() => setTab('documents')}>
          <BookOpen size={13} />待审文献 <em>{queue?.pending_documents.length ?? 0}</em>
        </button>
        <button className={tab === 'applications' ? 'active' : ''} onClick={() => setTab('applications')}>
          <UserCheck size={13} />加入申请 <em>{queue?.pending_applications.length ?? 0}</em>
        </button>
      </div>

      {tab === 'datasets' && (
        <div className="review-list">
          {!queue?.pending_datasets.length ? (
            <div className="empty-state">
              <Database />
              <b>暂无待审核的空间数据</b>
              <span>成员上传新图层后会出现在这里，可先加载到地图预览再决策</span>
            </div>
          ) : (
            queue.pending_datasets.map((dataset) => (
              <article className="review-item" key={dataset.id}>
                <header>
                  <div>
                    <b title={dataset.name}>{dataset.name}</b>
                    <span>
                      上传人：{dataset.owner_name || '成员'} · {dataset.geometry_type || dataset.type} ·{' '}
                      {dataset.feature_count != null ? `${dataset.feature_count.toLocaleString()} 要素 · ` : ''}
                      {formatSize(dataset.size_bytes)}
                    </span>
                    <small>
                      {dataset.source_crs || '未知坐标系'} · {new Date(dataset.created_at).toLocaleString('zh-CN')}
                    </small>
                  </div>
                  <div className="review-preview-btns">
                    <button
                      className="small-button"
                      onClick={() => {
                        loadLayer(dataset, { openStyle: false })
                        onZoomDataset?.(dataset)
                      }}
                      title="加载到地图进行预审"
                    >
                      <Eye size={13} />地图预审
                    </button>
                    <button
                      className="small-button"
                      onClick={() => void api.download(dataset.id, dataset.source_filename)}
                      title="下载源文件"
                    >
                      <Download size={13} />
                    </button>
                  </div>
                </header>
                <input
                  className="review-note-input"
                  value={notes[dataset.id] || ''}
                  onChange={(event) => setNotes((prev) => ({ ...prev, [dataset.id]: event.target.value }))}
                  placeholder="审核意见（可选，驳回时建议填写修改原因）"
                />
                <div className="review-decision-row">
                  <button
                    className="approve-btn"
                    disabled={busyId === dataset.id}
                    onClick={() => void decideDataset(dataset, 'approved')}
                  >
                    <Check size={14} />通过并入共享库
                  </button>
                  <button
                    className="reject-btn"
                    disabled={busyId === dataset.id}
                    onClick={() => void decideDataset(dataset, 'rejected')}
                  >
                    <X size={14} />驳回
                  </button>
                </div>
              </article>
            ))
          )}
        </div>
      )}

      {tab === 'documents' && (
        <div className="review-list">
          {!queue?.pending_documents.length ? (
            <div className="empty-state">
              <BookOpen />
              <b>暂无待审核的文献资料</b>
              <span>成员上传 PDF/Word/Markdown 论文后会在这里等待审核入 RAG 库</span>
            </div>
          ) : (
            queue.pending_documents.map((doc) => (
              <article className="review-item" key={doc.id}>
                <header>
                  <div>
                    <b title={doc.title}>{doc.title}</b>
                    <span>
                      上传人：{doc.owner_name || '成员'} · {doc.authors || '未标注作者'} {doc.year ? `(${doc.year})` : ''}
                    </span>
                    <small>
                      {doc.page_count} 页 · {doc.chunk_count} 个检索切片 · {formatSize(doc.size_bytes)}
                    </small>
                  </div>
                  <div className="review-preview-btns">
                    <button
                      className="small-button"
                      onClick={() => void api.downloadDocument(doc.id, doc.source_filename)}
                      title="下载原文检查"
                    >
                      <Download size={13} />原文
                    </button>
                  </div>
                </header>
                {doc.abstract && <p className="review-abstract">{doc.abstract.slice(0, 220)}</p>}
                <input
                  className="review-note-input"
                  value={notes[doc.id] || ''}
                  onChange={(event) => setNotes((prev) => ({ ...prev, [doc.id]: event.target.value }))}
                  placeholder="审核意见（可选）"
                />
                <div className="review-decision-row">
                  <button
                    className="approve-btn"
                    disabled={busyId === doc.id}
                    onClick={() => void decideDocument(doc, 'approved')}
                  >
                    <Check size={14} />通过并入 RAG 库
                  </button>
                  <button
                    className="reject-btn"
                    disabled={busyId === doc.id}
                    onClick={() => void decideDocument(doc, 'rejected')}
                  >
                    <X size={14} />驳回
                  </button>
                </div>
              </article>
            ))
          )}
        </div>
      )}

      {tab === 'applications' && (
        <div className="review-list">
          {!queue?.pending_applications.length ? (
            <div className="empty-state">
              <UserCheck />
              <b>暂无待审批的加入申请</b>
              <span>新成员注册加入工作室后会显示在此处</span>
            </div>
          ) : (
            queue.pending_applications.map((app) => (
              <article className="review-item" key={app.id}>
                <header>
                  <div>
                    <b>{app.display_name}</b>
                    <span>@{app.username}</span>
                    <small>申请时间：{new Date(app.created_at).toLocaleString('zh-CN')}</small>
                  </div>
                  <select
                    className="review-role-select"
                    value={appRoles[app.id] || 'editor'}
                    onChange={(event) =>
                      setAppRoles((prev) => ({ ...prev, [app.id]: event.target.value as WorkspaceRole }))
                    }
                  >
                    <option value="editor">研究员（可上传待审）</option>
                    <option value="viewer">查看者（只读浏览）</option>
                  </select>
                </header>
                <div className="review-decision-row">
                  <button
                    className="approve-btn"
                    disabled={busyId === app.id}
                    onClick={() => void decideApplication(app, 'approved')}
                  >
                    <Check size={14} />同意加入
                  </button>
                  <button
                    className="reject-btn"
                    disabled={busyId === app.id}
                    onClick={() => void decideApplication(app, 'rejected')}
                  >
                    <X size={14} />拒绝
                  </button>
                </div>
              </article>
            ))
          )}
        </div>
      )}
    </div>
  )
}

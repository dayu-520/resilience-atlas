import { AlertCircle, CheckCircle2, RefreshCw } from 'lucide-react'
import type { AnalysisSnapshotMeta } from '../types'

interface Props {
  snapshot?: AnalysisSnapshotMeta | null
  loading: boolean
  onRefresh: () => void
  refreshLabel?: string
}

function formatSnapshotTime(iso?: string | null): string {
  if (!iso) return ''
  const d = new Date(iso)
  if (Number.isNaN(d.getTime())) return ''
  return d.toLocaleString('zh-CN', {
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
  })
}

export function SnapshotStatusBar({
  snapshot,
  loading,
  onRefresh,
  refreshLabel = '更新分析',
}: Props) {
  if (!snapshot) return null
  const timeText = formatSnapshotTime(snapshot.snapshot_updated_at)

  return (
    <div className={`viz-snapshot-bar ${snapshot.is_stale ? 'is-stale' : ''}`}>
      <div className="viz-snapshot-info">
        {snapshot.is_stale ? (
          <>
            <AlertCircle size={13} />
            <span>
              文献库已变动（快照 {snapshot.snapshot_doc_count} 篇 → 当前 {snapshot.current_doc_count} 篇）
            </span>
          </>
        ) : (
          <>
            <CheckCircle2 size={13} />
            <span>
              已保留上次结果{timeText ? ` · ${timeText}` : ''}
            </span>
          </>
        )}
      </div>
      <button
        type="button"
        className={`viz-snapshot-btn ${snapshot.is_stale ? 'is-primary' : ''}`}
        disabled={loading}
        onClick={onRefresh}
        title="按当前文献库与参数重新计算并覆盖保存快照"
      >
        <RefreshCw size={11} className={loading ? 'spin' : ''} />
        <span>{loading ? '更新中…' : snapshot.is_stale ? '立即更新' : refreshLabel}</span>
      </button>
    </div>
  )
}

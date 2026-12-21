import { useMemo, useState } from 'react'
import { ChevronDown, ChevronUp, Filter } from 'lucide-react'
import type { DocumentItem, ResearchProject } from '../types'

interface Props {
  projects: ResearchProject[]
  documents: DocumentItem[]
  projectId: string | null
  excludeDocIds: string[]
  onProjectChange: (nextProjectId: string | null) => void
  onExcludeChange: (nextExcludeIds: string[]) => void
}

export function CorpusFilterSection({
  projects,
  documents,
  projectId,
  excludeDocIds,
  onProjectChange,
  onExcludeChange,
}: Props) {
  const [expanded, setExpanded] = useState(false)

  const scopedReadyDocs = useMemo(
    () =>
      documents.filter(
        (d) => d.status === 'ready' && (!projectId || d.project_id === projectId),
      ),
    [documents, projectId],
  )

  const excludeSet = useMemo(() => new Set(excludeDocIds), [excludeDocIds])
  const includedCount = useMemo(
    () => scopedReadyDocs.filter((d) => !excludeSet.has(d.id)).length,
    [scopedReadyDocs, excludeSet],
  )

  const hasExcludedInScope = includedCount < scopedReadyDocs.length

  function toggleDoc(docId: string, checked: boolean) {
    if (checked) {
      onExcludeChange(excludeDocIds.filter((id) => id !== docId))
    } else if (!excludeSet.has(docId)) {
      onExcludeChange([...excludeDocIds, docId])
    }
  }

  return (
    <section className="kg-side-block corpus-filter-block">
      <div className="kg-side-block-head">
        <span className="corpus-head-title">
          <Filter size={12} />
          文献范围筛选
        </span>
        <span className="corpus-count-pill">
          已纳入 {includedCount} / {scopedReadyDocs.length} 篇
        </span>
      </div>

      {/* Project Selector Dropdown */}
      <select
        aria-label="按课题筛选文献范围"
        className="corpus-project-select"
        value={projectId || ''}
        onChange={(e) => {
          onProjectChange(e.target.value || null)
          onExcludeChange([])
        }}
      >
        <option value="">全部文献（跨课题全库）</option>
        {projects.map((p) => (
          <option key={p.id} value={p.id}>
            课题：{p.name} ({p.document_count} 篇)
          </option>
        ))}
      </select>

      {/* Collapsible Per-Document Exclude List */}
      <div className="corpus-list-bar">
        <button
          type="button"
          className="corpus-expand-btn"
          onClick={() => setExpanded((v) => !v)}
        >
          <span>{expanded ? '收起单篇排除列表' : '按单篇勾选 / 排除文献'}</span>
          {expanded ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
        </button>
        {hasExcludedInScope && (
          <button
            type="button"
            className="text-button corpus-restore-btn"
            onClick={() => onExcludeChange([])}
          >
            恢复全选
          </button>
        )}
      </div>

      {expanded && (
        <div className="corpus-doc-checklist">
          {scopedReadyDocs.length === 0 ? (
            <p className="kg-side-empty">当前筛选范围内暂无就绪文献</p>
          ) : (
            scopedReadyDocs.map((doc) => {
              const checked = !excludeSet.has(doc.id)
              return (
                <label key={doc.id} className={`corpus-doc-check ${checked ? '' : 'excluded'}`}>
                  <input
                    type="checkbox"
                    checked={checked}
                    onChange={(e) => toggleDoc(doc.id, e.target.checked)}
                  />
                  <span title={doc.title}>{doc.title}</span>
                  {doc.year && <small>{doc.year}</small>}
                </label>
              )
            })
          )}
        </div>
      )}
    </section>
  )
}

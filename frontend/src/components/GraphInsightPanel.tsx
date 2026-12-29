import { useState } from 'react'
import { ChevronDown, ChevronUp, LoaderCircle, RefreshCw, Sparkles } from 'lucide-react'
import { api } from '../lib/api'
import type { GraphInsightData } from '../types'

interface GraphInsightPanelProps {
  workspaceId: string
  viewType: 'kg' | 'cooccurrence' | 'topic_chord'
  projectId?: string | null
  excludeDocIds?: string[]
  method?: string
  numTopics?: number
  disabled?: boolean
  onNotify?: (notice: { type: 'info' | 'success' | 'error'; message: string }) => void
}

export function GraphInsightPanel({
  workspaceId,
  viewType,
  projectId,
  excludeDocIds,
  method,
  numTopics,
  disabled,
  onNotify,
}: GraphInsightPanelProps) {
  const [insight, setInsight] = useState<GraphInsightData | null>(null)
  const [loading, setLoading] = useState(false)
  const [open, setOpen] = useState(false)

  async function runInsight(refresh: boolean) {
    setLoading(true)
    try {
      const res = await api.graphAiInsight(workspaceId, {
        view_type: viewType,
        project_id: projectId || null,
        exclude_doc_ids: excludeDocIds?.length ? excludeDocIds : undefined,
        method,
        num_topics: numTopics,
        refresh,
      })
      setInsight(res)
      setOpen(true)
      if (refresh && onNotify) {
        onNotify({
          type: 'success',
          message: res.used_llm ? 'AI 图谱科研洞察已更新' : '已基于图谱拓扑生成结构解读',
        })
      }
    } catch (err) {
      if (onNotify) {
        onNotify({
          type: 'error',
          message: err instanceof Error ? err.message : '生成 AI 图谱洞察失败',
        })
      }
    } finally {
      setLoading(false)
    }
  }

  return (
    <div
      style={{
        marginTop: '10px',
        padding: '10px',
        borderRadius: '8px',
        border: '1px solid rgba(99, 102, 241, 0.25)',
        background: 'rgba(99, 102, 241, 0.05)',
        fontSize: '12px',
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: '6px' }}>
        <button
          type="button"
          onClick={() => (insight ? setOpen((v) => !v) : void runInsight(false))}
          disabled={loading || disabled}
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: '5px',
            background: 'none',
            border: 'none',
            padding: 0,
            color: 'inherit',
            fontWeight: 600,
            cursor: 'pointer',
            fontSize: '12px',
          }}
        >
          {loading ? <LoaderCircle size={13} className="spin" /> : <Sparkles size={13} />}
          <span>AI 图谱脉络与空白洞察</span>
          {insight && (open ? <ChevronUp size={13} /> : <ChevronDown size={13} />)}
        </button>
        <button
          type="button"
          className="small-button"
          disabled={loading || disabled}
          onClick={() => void runInsight(true)}
          title="基于当前图谱拓扑重新生成 AI 科研洞察"
          style={{ padding: '2px 7px', fontSize: '11px' }}
        >
          <RefreshCw size={11} />
          {insight ? '刷新' : '生成'}
        </button>
      </div>

      {open && insight && (
        <div style={{ marginTop: '8px', display: 'flex', flexDirection: 'column', gap: '8px', lineHeight: 1.55 }}>
          <div style={{ opacity: 0.92 }}>{insight.overview}</div>

          {insight.community_profiles.length > 0 && (
            <div>
              <div style={{ fontWeight: 600, marginBottom: '4px' }}>社区研究焦点</div>
              {insight.community_profiles.slice(0, 5).map((cp) => (
                <div key={cp.community_id} style={{ marginBottom: '4px' }}>
                  <b>{cp.label}</b>
                  <span style={{ opacity: 0.7 }}>（{cp.doc_count}篇）</span>：{cp.core_focus}
                </div>
              ))}
            </div>
          )}

          {insight.bridge_concepts.length > 0 && (
            <div>
              <div style={{ fontWeight: 600, marginBottom: '4px' }}>关键跨社区桥接枢纽</div>
              {insight.bridge_concepts.slice(0, 4).map((b) => (
                <div key={b.name} style={{ marginBottom: '3px' }}>
                  <b>{b.name}</b>：{b.role_explanation}
                </div>
              ))}
            </div>
          )}

          {insight.research_gaps.length > 0 && (
            <div>
              <div style={{ fontWeight: 600, marginBottom: '4px' }}>结构洞与潜在研究空白</div>
              {insight.research_gaps.slice(0, 3).map((g, idx) => (
                <div key={`${g.community_a}-${g.community_b}-${idx}`} style={{ marginBottom: '4px' }}>
                  <b>
                    {g.community_a} × {g.community_b}
                  </b>
                  <span style={{ opacity: 0.7 }}>（跨连边 {g.cross_edges}）</span>：{g.gap_description}{' '}
                  <span style={{ color: '#4f46e5' }}>{g.opportunity}</span>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

import { useState } from 'react'
import { createPortal } from 'react-dom'
import { Check, Copy, Download, Table2, X } from 'lucide-react'
import type { LLRTermItem } from '../types'

export interface CiteSpaceClusterRow {
  clusterId: number
  code: string
  size: number
  docCount?: number
  silhouette: number | null
  meanYear: number | null
  llrLabel: string
  displayLabel: string
  topLlrTerms: LLRTermItem[]
  fallbackTerms: string[]
}

interface Props {
  title: string
  subtitle?: string
  rows: CiteSpaceClusterRow[]
  modularityQ?: number | null
  weightedSilhouette?: number | null
  perplexity?: number | null
  coherenceUmass?: number | null
  totalDocs?: number
  onClose: () => void
  onNotify: (item: { type: 'success' | 'error' | 'info'; message: string }) => void
}

function formatPValue(p: number): string {
  if (p < 0.0001) return 'p<0.0001'
  if (p < 0.001) return 'p<0.001'
  if (p < 0.01) return 'p<0.01'
  return `p=${p.toFixed(3)}`
}

function silhouetteVerdict(s?: number | null): { text: string; tone: 'high' | 'mid' | 'low' } {
  if (typeof s !== 'number' || !Number.isFinite(s)) return { text: '—', tone: 'low' }
  if (s >= 0.7) return { text: 'S ≥ 0.7 高信度', tone: 'high' }
  if (s >= 0.5) return { text: 'S ≥ 0.5 聚类合理', tone: 'mid' }
  return { text: 'S < 0.5 偏松散', tone: 'low' }
}

function qVerdict(q?: number | null): { text: string; tone: 'high' | 'low' } | null {
  if (typeof q !== 'number' || !Number.isFinite(q)) return null
  return q > 0.3
    ? { text: 'Q > 0.3 结构显著', tone: 'high' }
    : { text: 'Q ≤ 0.3 结构偏弱', tone: 'low' }
}

function formatTopLlrCell(row: CiteSpaceClusterRow): string {
  if (row.topLlrTerms.length > 0) {
    return row.topLlrTerms
      .slice(0, 6)
      .map((t) => `${t.term} (${t.llr.toFixed(2)}, ${formatPValue(t.p_value)})`)
      .join('; ')
  }
  return row.fallbackTerms.slice(0, 6).join('、')
}

export function CiteSpaceClusterTableModal({
  title,
  subtitle,
  rows,
  modularityQ,
  weightedSilhouette,
  perplexity,
  coherenceUmass,
  totalDocs,
  onClose,
  onNotify,
}: Props) {
  const [copiedMd, setCopiedMd] = useState(false)
  const [copiedReport, setCopiedReport] = useState(false)

  const sInfo = silhouetteVerdict(weightedSilhouette)
  const qInfo = qVerdict(modularityQ)

  function buildMarkdownTable(): string {
    const header = '| Cluster ID | Size | Silhouette (S) | Mean Year | LLR 聚类标签 | Top LLR 特征词 (G², p) |'
    const sep = '| :---: | :---: | :---: | :---: | :--- | :--- |'
    const body = rows.map((r) => {
      const sil = r.silhouette != null ? r.silhouette.toFixed(3) : '—'
      const yr = r.meanYear != null ? r.meanYear.toFixed(1) : '—'
      const label = (r.llrLabel || r.displayLabel).replace(/\|/g, '/')
      const terms = formatTopLlrCell(r).replace(/\|/g, '/')
      return `| #${r.clusterId} | ${r.size} | ${sil} | ${yr} | ${label} | ${terms} |`
    })
    return [header, sep, ...body].join('\n')
  }

  function buildCiteSpaceSentence(): string {
    const parts: string[] = []
    if (typeof modularityQ === 'number' && Number.isFinite(modularityQ)) {
      parts.push(`模块度 Q = ${modularityQ.toFixed(3)}${modularityQ > 0.3 ? '（>0.3，聚类结构显著）' : ''}`)
    }
    if (typeof weightedSilhouette === 'number' && Number.isFinite(weightedSilhouette)) {
      const desc =
        weightedSilhouette >= 0.7
          ? '（>0.7，聚类高效且令人信服）'
          : weightedSilhouette >= 0.5
            ? '（>0.5，聚类结果合理）'
            : ''
      parts.push(`加权平均轮廓值 S = ${weightedSilhouette.toFixed(3)}${desc}`)
    }
    if (typeof perplexity === 'number' && Number.isFinite(perplexity)) {
      parts.push(`LDA 困惑度 Perplexity = ${perplexity.toFixed(2)}`)
    }
    if (typeof coherenceUmass === 'number' && Number.isFinite(coherenceUmass)) {
      parts.push(`UMass 语义一致性 = ${coherenceUmass.toFixed(3)}`)
    }
    const clusterList = rows
      .map(
        (r) =>
          `${r.llrLabel || `#${r.clusterId} ${r.displayLabel}`}（Size=${r.size}${r.silhouette != null ? `, S=${r.silhouette.toFixed(3)}` : ''}${r.meanYear != null ? `, Mean Year=${r.meanYear.toFixed(1)}` : ''}）`,
      )
      .join('、')
    return (
      `基于 ${totalDocs ?? '当前'} 篇样本文献构建关键词共现与主题聚类网络，共形成 ${rows.length} 个核心聚类，` +
      `${parts.join('，')}。采用 Dunning (1993) 对数似然率（LLR）算法提取各聚类特征标签，依次为：${clusterList}。`
    )
  }

  function handleDownloadCsv() {
    const headers = ['Cluster ID', 'Code', 'Size', 'Silhouette (S)', 'Mean Year', 'LLR Label', 'Display Title', 'Top LLR Terms']
    const esc = (val: string | number) => `"${String(val).replace(/"/g, '""')}"`
    const lines = [
      headers.map(esc).join(','),
      ...rows.map((r) =>
        [
          `#${r.clusterId}`,
          r.code,
          r.size,
          r.silhouette != null ? r.silhouette.toFixed(4) : '',
          r.meanYear != null ? r.meanYear.toFixed(1) : '',
          r.llrLabel || r.displayLabel,
          r.displayLabel,
          formatTopLlrCell(r),
        ]
          .map(esc)
          .join(','),
      ),
    ]
    // UTF-8 BOM so Excel displays Chinese flawlessly
    const blob = new Blob(['\uFEFF' + lines.join('\r\n')], { type: 'text/csv;charset=utf-8;' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${title.replace(/[\\/:*?"<>|]/g, '_')}-CiteSpace聚类统计表.csv`
    a.click()
    URL.revokeObjectURL(url)
    onNotify({ type: 'success', message: '已导出 CiteSpace 格式聚类统计表（UTF-8 CSV，Excel 可直接打开）' })
  }

  async function handleCopyMarkdown() {
    try {
      await navigator.clipboard.writeText(buildMarkdownTable())
      setCopiedMd(true)
      window.setTimeout(() => setCopiedMd(false), 1800)
      onNotify({ type: 'success', message: '已复制论文三线表（Markdown 格式，可直接粘贴至文档）' })
    } catch {
      onNotify({ type: 'error', message: '无法写入剪贴板' })
    }
  }

  async function handleCopySentence() {
    try {
      await navigator.clipboard.writeText(buildCiteSpaceSentence())
      setCopiedReport(true)
      window.setTimeout(() => setCopiedReport(false), 1800)
      onNotify({ type: 'success', message: '已复制 CiteSpace 学术结果描述句（含 Q / S / LLR 指标）' })
    } catch {
      onNotify({ type: 'error', message: '无法写入剪贴板' })
    }
  }

  return createPortal(
    <div
      className="modal-backdrop"
      onMouseDown={(e) => {
        if (e.target === e.currentTarget) onClose()
      }}
    >
      <section className="upload-modal citespace-table-modal" role="dialog" aria-label="CiteSpace 聚类汇总统计表">
        <header>
          <div>
            <span>CITESPACE CLUSTER SUMMARY · LLR & SILHOUETTE</span>
            <h2>
              <Table2 size={18} style={{ verticalAlign: '-3px', marginRight: 7 }} />
              {title}
            </h2>
            {subtitle && <p className="citespace-modal-sub">{subtitle}</p>}
          </div>
          <button type="button" onClick={onClose} aria-label="关闭统计表">
            <X />
          </button>
        </header>

        {/* Academic Quality Evaluation Banner */}
        <div className="citespace-verdict-bar">
          {typeof modularityQ === 'number' && Number.isFinite(modularityQ) && (
            <div className="citespace-stat-chip">
              <small>模块度 Modularity Q</small>
              <b>{modularityQ.toFixed(4)}</b>
              {qInfo && <em className={`tone-${qInfo.tone}`}>{qInfo.text}</em>}
            </div>
          )}
          <div className="citespace-stat-chip">
            <small>加权平均轮廓值 Silhouette S</small>
            <b>{typeof weightedSilhouette === 'number' ? weightedSilhouette.toFixed(4) : '—'}</b>
            <em className={`tone-${sInfo.tone}`}>{sInfo.text}</em>
          </div>
          {typeof perplexity === 'number' && Number.isFinite(perplexity) && (
            <div className="citespace-stat-chip">
              <small>LDA 困惑度 Perplexity</small>
              <b>{perplexity.toFixed(2)}</b>
              <em className="tone-mid">数值越低拟合越好</em>
            </div>
          )}
          <div className="citespace-stat-chip">
            <small>聚类数量 / 样本数</small>
            <b>
              {rows.length} 类 · {totalDocs ?? '—'} 篇
            </b>
            <em className="tone-mid">Dunning (1993) LLR 命名</em>
          </div>
        </div>

        {/* Standard CiteSpace Three-Line Publication Table */}
        <div className="citespace-table-scroll">
          <table className="citespace-pub-table">
            <thead>
              <tr>
                <th>Cluster ID</th>
                <th>Size</th>
                <th>Silhouette (S)</th>
                <th>Mean Year</th>
                <th>LLR 聚类标签</th>
                <th>Top LLR 特征词（对数似然率 G², p）</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => {
                const silTone =
                  r.silhouette != null && r.silhouette >= 0.7
                    ? 'high'
                    : r.silhouette != null && r.silhouette >= 0.5
                      ? 'mid'
                      : 'low'
                return (
                  <tr key={r.clusterId}>
                    <td>
                      <span className="citespace-cid-pill">#{r.clusterId}</span>
                    </td>
                    <td>{r.size}</td>
                    <td>
                      <span className={`citespace-sil-val tone-${silTone}`}>
                        {r.silhouette != null ? r.silhouette.toFixed(3) : '—'}
                      </span>
                    </td>
                    <td>{r.meanYear != null ? r.meanYear.toFixed(1) : '—'}</td>
                    <td className="citespace-llr-name">{r.llrLabel || r.displayLabel}</td>
                    <td className="citespace-llr-terms">{formatTopLlrCell(r)}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>

        <footer>
          <span>标准判据：Modularity Q &gt; 0.3 表示结构显著；Silhouette S &gt; 0.5 合理，S &gt; 0.7 高度可信</span>
          <div className="citespace-modal-actions">
            <button type="button" className="secondary-button" onClick={() => void handleCopySentence()}>
              {copiedReport ? <Check size={13} /> : <Copy size={13} />}
              {copiedReport ? '已复制分析句' : '复制论文表述句'}
            </button>
            <button type="button" className="secondary-button" onClick={() => void handleCopyMarkdown()}>
              {copiedMd ? <Check size={13} /> : <Copy size={13} />}
              {copiedMd ? '已复制表格' : '复制三线表'}
            </button>
            <button type="button" className="primary-button" onClick={handleDownloadCsv}>
              <Download size={13} />
              导出 Excel CSV
            </button>
          </div>
        </footer>
      </section>
    </div>,
    document.body,
  )
}

import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import {
  BookOpen,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  ExternalLink,
  FileCode2,
  FileText,
  Layers,
  LoaderCircle,
  RefreshCw,
  Search,
  X,
} from 'lucide-react'
import { api } from '../lib/api'
import { readMarkdownTable } from '../lib/markdownTables'
import { useAppStore } from '../store'
import type { DocTypeTemplate, DocumentChunkItem, DocumentItem, DocumentMarkdownResponse } from '../types'
import { FigureThumbnail } from './FigureThumbnail'
import { LiteratureExcerpt } from './LiteratureExcerpt'
import { MarkdownTable } from './MarkdownTable'
import { MathBlock, MathInline, readDisplayMathBlock, splitInlineMathTokens } from './MathRenderer'

interface Props {
  document: DocumentItem
  editable: boolean
  mode?: 'reader' | 'admin'
  initialTab?: 'markdown' | 'pdf' | 'chunks'
  initialPage?: number | null
  onClose: () => void
  onUpdated?: (doc: DocumentItem) => void
}

function renderStandardMarkdown(markdown: string) {
  const lines = markdown.split('\n')
  const nodes: React.ReactNode[] = []
  let i = 0
  let key = 0

  while (i < lines.length) {
    const raw = lines[i]
    const line = raw.trim()
    if (!line) {
      i++
      continue
    }
    const pageMatch = /^<!--\s*page:\s*(\d+)\s*-->$/.exec(line)
    if (pageMatch) {
      nodes.push(
        <div key={key++} className="page-divider">
          第 {pageMatch[1]} 页
        </div>,
      )
      i++
      continue
    }
    if (line.startsWith('<!--')) {
      i++
      continue
    }
    if (line.startsWith('### ')) {
      nodes.push(<h3 key={key++}>{line.slice(4)}</h3>)
      i++
      continue
    }
    if (line.startsWith('## ')) {
      nodes.push(<h2 key={key++}>{line.slice(3)}</h2>)
      i++
      continue
    }
    if (line.startsWith('# ')) {
      nodes.push(<h1 key={key++}>{line.slice(2)}</h1>)
      i++
      continue
    }
    const table = readMarkdownTable(lines, i)
    if (table) {
      nodes.push(<MarkdownTable key={key++} table={table} />)
      i = table.nextLine
      continue
    }
    const mathBlock = readDisplayMathBlock(lines, i)
    if (mathBlock) {
      nodes.push(<MathBlock key={key++} latex={mathBlock.latex} />)
      if (mathBlock.trailingText) {
        const segs = splitInlineMathTokens(mathBlock.trailingText.replace(/\*\*(.+?)\*\*/g, '$1'))
        nodes.push(
          <p key={key++}>
            {segs.map((seg, sIdx) =>
              seg.type === 'inline-math' ? (
                <MathInline key={sIdx} latex={seg.value} />
              ) : seg.type === 'display-math' ? (
                <MathBlock key={sIdx} latex={seg.value} />
              ) : (
                <span key={sIdx}>{seg.value}</span>
              ),
            )}
          </p>,
        )
      }
      i = mathBlock.nextLine
      continue
    }
    const cleanLine = line.replace(/\*\*(.+?)\*\*/g, '$1')
    const segs = splitInlineMathTokens(cleanLine)
    nodes.push(
      <p key={key++}>
        {segs.map((seg, sIdx) =>
          seg.type === 'inline-math' ? (
            <MathInline key={sIdx} latex={seg.value} />
          ) : seg.type === 'display-math' ? (
            <MathBlock key={sIdx} latex={seg.value} />
          ) : (
            <span key={sIdx}>{seg.value}</span>
          ),
        )}
      </p>,
    )
    i++
  }
  return nodes
}

export function DocumentReaderModal({
  document: doc,
  editable,
  mode = 'reader',
  initialTab,
  initialPage,
  onClose,
  onUpdated,
}: Props) {
  const notify = useAppStore((state) => state.notify)
  const isPdf = doc.source_filename.toLowerCase().endsWith('.pdf')
  const isAdminView = mode === 'admin'

  const [tab, setTab] = useState<'markdown' | 'pdf' | 'chunks'>(
    initialTab || (isAdminView ? 'markdown' : isPdf ? 'pdf' : 'markdown'),
  )
  const [mdData, setMdData] = useState<DocumentMarkdownResponse | null>(null)
  const [chunks, setChunks] = useState<DocumentChunkItem[]>([])
  const [pdfUrl, setPdfUrl] = useState<string | null>(null)
  const [pdfError, setPdfError] = useState<string | null>(null)
  const pdfUrlRef = useRef<string | null>(null)
  const [loading, setLoading] = useState(false)
  const [chunkQuery, setChunkQuery] = useState('')

  // Rechunk controls
  const [docType, setDocType] = useState<DocTypeTemplate>(
    (['auto', 'report', 'paper', 'policy', 'standard', 'general'].includes(doc.doc_type || '')
      ? (doc.doc_type as DocTypeTemplate)
      : 'auto'),
  )
  const [chunkSize, setChunkSize] = useState(720)
  const [chunkOverlap, setChunkOverlap] = useState(120)
  const [rechunking, setRechunking] = useState(false)
  const [collapsedParents, setCollapsedParents] = useState<Record<number, boolean>>({})

  const loadMarkdownAndChunks = useCallback(async () => {
    setLoading(true)
    try {
      const [mdRes, chunkList] = await Promise.all([api.documentMarkdown(doc.id), api.documentChunks(doc.id)])
      setMdData(mdRes)
      setChunks(chunkList)
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '读取文献内容失败' })
    } finally {
      setLoading(false)
    }
  }, [doc.id, notify])

  useEffect(() => {
    if (!isAdminView && isPdf) return
    void loadMarkdownAndChunks()
  }, [isAdminView, isPdf, loadMarkdownAndChunks])

  const loadPdfPreview = useCallback(async () => {
    if (!isPdf) return
    setPdfError(null)
    try {
      const url = await api.documentPreviewBlobUrl(doc.id)
      if (pdfUrlRef.current) URL.revokeObjectURL(pdfUrlRef.current)
      pdfUrlRef.current = url
      setPdfUrl(url)
    } catch (error) {
      const msg = error instanceof Error ? error.message : '无法加载 PDF 预览'
      setPdfError(msg)
      notify({ type: 'error', message: msg })
    }
  }, [doc.id, isPdf, notify])

  useEffect(() => {
    if (tab !== 'pdf' || !isPdf || pdfUrlRef.current) return
    let cancelled = false
    setPdfError(null)
    api
      .documentPreviewBlobUrl(doc.id)
      .then((url) => {
        if (cancelled) {
          URL.revokeObjectURL(url)
          return
        }
        if (pdfUrlRef.current) URL.revokeObjectURL(pdfUrlRef.current)
        pdfUrlRef.current = url
        setPdfUrl(url)
      })
      .catch((error) => {
        if (cancelled) return
        const msg = error instanceof Error ? error.message : '无法加载 PDF 预览'
        setPdfError(msg)
        notify({ type: 'error', message: msg })
      })
    return () => {
      cancelled = true
    }
  }, [doc.id, isPdf, notify, tab])

  useEffect(() => {
    return () => {
      if (pdfUrlRef.current) {
        URL.revokeObjectURL(pdfUrlRef.current)
        pdfUrlRef.current = null
      }
    }
  }, [doc.id])

  const childChunks = useMemo(() => {
    const hasParentLevel = chunks.some((c) => c.chunk_level === 'parent')
    return hasParentLevel ? chunks.filter((c) => c.chunk_level !== 'parent') : chunks
  }, [chunks])

  const groupedTree = useMemo(() => {
    const q = chunkQuery.trim().toLowerCase()
    const matches = (c: DocumentChunkItem) =>
      !q ||
      c.content.toLowerCase().includes(q) ||
      (c.section_title || '').toLowerCase().includes(q) ||
      String(c.page_number || '').includes(q)

    const parentMap = new Map<number, DocumentChunkItem>()
    for (const c of chunks) {
      if (c.chunk_level === 'parent') parentMap.set(c.chunk_index, c)
    }

    if (parentMap.size === 0) {
      const matched = chunks.filter(matches)
      return matched.length ? [{ parent: null as DocumentChunkItem | null, children: matched }] : []
    }

    const groups: { parent: DocumentChunkItem | null; children: DocumentChunkItem[] }[] = []
    const byParent = new Map<number, DocumentChunkItem[]>()
    for (const c of childChunks) {
      if (!matches(c)) continue
      const pIdx = c.parent_chunk_index ?? -1
      const list = byParent.get(pIdx) || []
      list.push(c)
      byParent.set(pIdx, list)
    }
    for (const [pIdx, children] of byParent.entries()) {
      groups.push({ parent: parentMap.get(pIdx) || null, children })
    }
    return groups
  }, [chunkQuery, chunks, childChunks])

  function chunkKindLabel(kind?: string | null) {
    if (kind === 'table') return '数据表格'
    if (kind === 'figure') return '插图索引'
    if (kind === 'formula') return '数学公式'
    if (kind === 'clause') return '法规/标准条款'
    if (kind === 'paragraph') return '长节分段'
    return '完整章节'
  }

  async function handleRechunk() {
    setRechunking(true)
    try {
      const updated = await api.rechunkDocument(doc.id, {
        doc_type: docType,
        chunk_size: chunkSize,
        chunk_overlap: chunkOverlap,
      })
      onUpdated?.(updated)
      await loadMarkdownAndChunks()
      notify({
        type: 'success',
        message: `已重新转换 Markdown 并生成 ${updated.chunk_count} 个结构化切片（类型：${updated.doc_type}）`,
      })
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '重新切片失败' })
    } finally {
      setRechunking(false)
    }
  }

  function downloadMarkdown() {
    if (!mdData) return
    const blob = new Blob([mdData.markdown], { type: 'text/markdown;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const a = window.document.createElement('a')
    a.href = url
    a.download = `${doc.title.replace(/[\\/:*?"<>|]/g, '_')}.md`
    a.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  function copyMarkdown() {
    if (!mdData) return
    void navigator.clipboard.writeText(mdData.markdown)
    notify({ type: 'success', message: '标准化 Markdown 已复制到剪贴板' })
  }

  const resolvedType = mdData?.doc_type || doc.doc_type
  const docTypeLabel =
    resolvedType === 'policy'
      ? '政策法规（按条款原子切分）'
      : resolvedType === 'standard'
        ? '标准规范（按条文与参数表切分）'
        : resolvedType === 'report'
          ? '研究报告/白皮书（保留全文）'
          : resolvedType === 'paper'
            ? '学术论文（跳过文末参考文献）'
            : '通用知识文档（保留全文）'

  return createPortal(
    <div className="modal-backdrop" onMouseDown={(event) => event.target === event.currentTarget && onClose()}>
      <section className="reader-modal">
        <header className="reader-header">
          <div>
            <small>
              {isAdminView
                ? `${docTypeLabel} · ${mdData?.page_count ?? doc.page_count} 页 · ${childChunks.length || doc.chunk_count} 个检索切片`
                : `${doc.source_filename} · ${doc.page_count} 页`}
            </small>
            <h2>{doc.title}</h2>
          </div>
          <div style={{ display: 'flex', gap: 6 }}>
            {isPdf && pdfUrl && (
              <a
                className="small-button"
                href={pdfUrl}
                target="_blank"
                rel="noopener noreferrer"
                title="在新标签页中打开 PDF"
                style={{ textDecoration: 'none' }}
              >
                <ExternalLink size={14} />
                新标签页打开
              </a>
            )}
            <button
              className="small-button"
              onClick={() => void api.downloadDocument(doc.id, doc.source_filename)}
              title="下载原始文件"
            >
              <Download size={14} />
              下载原文件
            </button>
            <button className="small-button" onClick={onClose} title="关闭">
              <X size={15} />
            </button>
          </div>
        </header>

        {isAdminView && (
          <nav className="reader-tabs">
            <button className={tab === 'markdown' ? 'active' : ''} onClick={() => setTab('markdown')}>
              <FileCode2 size={14} />
              标准化 Markdown
            </button>
            {isPdf && (
              <button className={tab === 'pdf' ? 'active' : ''} onClick={() => setTab('pdf')}>
                <BookOpen size={14} />
                PDF 原文阅读
              </button>
            )}
            <button className={tab === 'chunks' ? 'active' : ''} onClick={() => setTab('chunks')}>
              <Layers size={14} />
              RAG 切片透视 ({childChunks.length})
            </button>
            <span className="spacer" />
            {tab === 'markdown' && mdData && (
              <>
                <button onClick={copyMarkdown}>
                  <Copy size={13} />
                  复制 MD
                </button>
                <button onClick={downloadMarkdown}>
                  <Download size={13} />
                  导出 .md
                </button>
              </>
            )}
          </nav>
        )}

        <div className="reader-body">
          {loading && tab !== 'pdf' ? (
            <div className="empty-state large">
              <LoaderCircle className="spin" />
              <b>正在加载标准化 Markdown 与切片...</b>
            </div>
          ) : tab === 'markdown' ? (
            <article className="reader-md-view">
              {mdData?.markdown ? (
                renderStandardMarkdown(mdData.markdown)
              ) : (
                <div className="empty-state">
                  <FileText />
                  <b>暂无 Markdown 内容</b>
                </div>
              )}
            </article>
          ) : tab === 'pdf' ? (
            pdfUrl ? (
              <iframe
                className="reader-pdf-frame"
                src={initialPage && initialPage > 1 ? `${pdfUrl}#page=${initialPage}` : pdfUrl}
                title={doc.title}
              />
            ) : pdfError ? (
              <div className="empty-state large">
                <FileText />
                <b>{pdfError}</b>
                <p>请点击重试，或直接下载原文件到本地阅读。</p>
                <button className="small-button" onClick={() => void loadPdfPreview()}>
                  <RefreshCw size={14} />
                  重试加载 PDF
                </button>
              </div>
            ) : (
              <div className="empty-state large">
                <LoaderCircle className="spin" />
                <b>正在加载 PDF 原文...</b>
              </div>
            )
          ) : (
            <div>
              {editable && (
                <div className="rechunk-toolbar">
                  <label>
                    文档类型策略
                    <select
                      value={docType}
                      onChange={(e) => setDocType(e.target.value as DocTypeTemplate)}
                    >
                      <option value="auto">自动识别（5 类模板）</option>
                      <option value="paper">学术论文（过滤文末参考文献）</option>
                      <option value="report">研究报告 / 白皮书（保留全文）</option>
                      <option value="policy">政策文件 / 法律法规（按条款）</option>
                      <option value="standard">国标 / 行标 / 团标（按条文与表）</option>
                      <option value="general">通用知识文档（保留全文）</option>
                    </select>
                  </label>
                  <label>
                    目标块长（字）
                    <input
                      type="number"
                      min={250}
                      max={2000}
                      step={50}
                      value={chunkSize}
                      onChange={(e) => setChunkSize(Number(e.target.value) || 680)}
                      style={{ width: 92 }}
                    />
                  </label>
                  <label>
                    块间重叠（字）
                    <input
                      type="number"
                      min={0}
                      max={400}
                      step={20}
                      value={chunkOverlap}
                      onChange={(e) => setChunkOverlap(Number(e.target.value) || 0)}
                      style={{ width: 84 }}
                    />
                  </label>
                  <button className="primary-button" disabled={rechunking} onClick={() => void handleRechunk()}>
                    <RefreshCw size={13} className={rechunking ? 'spin' : ''} />
                    {rechunking ? '正在重转 MD 并切片...' : '重新转 MD 并切片'}
                  </button>
                  <div className="search-box" style={{ marginLeft: 'auto', width: 180 }}>
                    <Search size={13} />
                    <input
                      value={chunkQuery}
                      onChange={(e) => setChunkQuery(e.target.value)}
                      placeholder="筛选切片内容/页码"
                    />
                  </div>
                </div>
              )}

              <div className="chunk-inspector-list">
                {groupedTree.map((group, gIdx) => {
                  const pKey = group.parent ? group.parent.chunk_index : -(gIdx + 1)
                  const collapsed = Boolean(collapsedParents[pKey])
                  const pTitle = group.parent?.section_title || group.children[0]?.section_title || '文首 / 摘要'
                  const pStart = group.parent?.page_number ?? group.children[0]?.page_number
                  const pEnd = group.parent?.page_end ?? group.children[group.children.length - 1]?.page_end ?? pStart
                  const pageRange = pStart ? (pEnd && pEnd !== pStart ? `P.${pStart}–${pEnd}` : `P.${pStart}`) : ''

                  return (
                    <section key={pKey} style={{ display: 'grid', gap: 8 }}>
                      {group.parent && (
                        <button
                          type="button"
                          onClick={() => setCollapsedParents((prev) => ({ ...prev, [pKey]: !prev[pKey] }))}
                          style={{
                            display: 'flex',
                            alignItems: 'center',
                            justifyContent: 'space-between',
                            gap: 10,
                            padding: '8px 12px',
                            borderRadius: 10,
                            border: '1px solid var(--border-subtle)',
                            background: 'rgba(74, 145, 255, 0.08)',
                            color: 'var(--text-primary)',
                            cursor: 'pointer',
                            textAlign: 'left',
                            fontSize: 12,
                          }}
                        >
                          <span style={{ display: 'flex', alignItems: 'center', gap: 6, fontWeight: 600 }}>
                            {collapsed ? <ChevronRight size={14} /> : <ChevronDown size={14} />}
                            <span>父章节：{pTitle}</span>
                          </span>
                          <span style={{ color: 'var(--text-secondary)', fontSize: 11, whiteSpace: 'nowrap' }}>
                            {pageRange ? `${pageRange} · ` : ''}
                            {group.children.length} 个子切片 · 父块 {group.parent.token_count || group.parent.char_count} 词元
                          </span>
                        </button>
                      )}
                      {!collapsed &&
                        group.children.map((ch) => (
                          <article className="chunk-inspector-card" key={ch.id} style={group.parent ? { marginLeft: 14 } : undefined}>
                            <header>
                              <b>
                                #{ch.chunk_index + 1}
                                {ch.page_number ? ` · 第 ${ch.page_number} 页` : ''}
                                <span
                                  style={{
                                    marginLeft: 8,
                                    padding: '1px 6px',
                                    borderRadius: 999,
                                    fontSize: 10,
                                    fontWeight: 500,
                                    background:
                                      ch.chunk_kind === 'table'
                                        ? 'rgba(16, 185, 129, 0.16)'
                                        : ch.chunk_kind === 'figure'
                                          ? 'rgba(168, 85, 247, 0.16)'
                                          : ch.chunk_kind === 'formula'
                                            ? 'rgba(6, 182, 212, 0.16)'
                                            : ch.chunk_kind === 'clause'
                                              ? 'rgba(245, 158, 11, 0.16)'
                                              : 'rgba(74, 145, 255, 0.16)',
                                  }}
                                >
                                  {chunkKindLabel(ch.chunk_kind)}
                                </span>
                              </b>
                              <span>
                                {ch.section_title || '正文'} · {ch.token_count || ch.char_count} 词元
                              </span>
                            </header>
                            {ch.has_figure_image && (
                              <div style={{ marginBottom: 8 }}>
                                <FigureThumbnail documentId={doc.id} chunkId={ch.id} label={ch.figure_label} maxHeight={160} />
                              </div>
                            )}
                            <LiteratureExcerpt text={ch.content} className="chunk-inspector-excerpt" />
                          </article>
                        ))}
                    </section>
                  )
                })}
                {!groupedTree.length && (
                  <div className="empty-state">
                    <Layers />
                    <b>没有匹配的切片</b>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </section>
    </div>,
    window.document.body,
  )
}

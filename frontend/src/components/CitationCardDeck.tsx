import { useEffect, useMemo, useState } from 'react'
import {
  BookOpen,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  ChevronUp,
  Download,
  FileText,
  Layers,
  List,
  LoaderCircle,
  Maximize2,
  Sparkles,
} from 'lucide-react'
import { api } from '../lib/api'
import { summarizeExcerpt } from '../lib/markdownTables'
import type { DocumentChunkItem, LiteratureCitation, LiteratureEvidenceItem } from '../types'
import { FigureThumbnail } from './FigureThumbnail'
import { EvidenceTableAnchor, LiteratureExcerpt } from './LiteratureExcerpt'

// Lightweight in-memory cache of document chunks so switching citation cards shows full original paragraphs instantaneously
const docChunksCache = new Map<string, DocumentChunkItem[]>()

interface DocCitationEntry {
  citation: LiteratureCitation
  citationIndex: number
}

interface DocCitationGroup {
  docKey: string
  documentId: string
  documentTitle: string
  authors?: string | null
  year?: number | null
  bestScore?: number
  items: DocCitationEntry[]
}

function groupCitationsByDocument(citations: LiteratureCitation[]): DocCitationGroup[] {
  const byKey = new Map<string, DocCitationGroup>()
  const groups: DocCitationGroup[] = []
  citations.forEach((citation, citationIndex) => {
    const docKey = citation.document_id || citation.document_title || `doc-${citationIndex}`
    let group = byKey.get(docKey)
    if (!group) {
      group = {
        docKey,
        documentId: citation.document_id,
        documentTitle: citation.document_title,
        authors: citation.authors,
        year: citation.year,
        bestScore: typeof citation.score === 'number' ? citation.score : undefined,
        items: [],
      }
      byKey.set(docKey, group)
      groups.push(group)
    } else if (
      typeof citation.score === 'number' &&
      (group.bestScore === undefined || citation.score > group.bestScore)
    ) {
      group.bestScore = citation.score
    }
    group.items.push({ citation, citationIndex })
  })
  return groups
}

function formatGroupBadge(items: DocCitationEntry[]): string {
  if (items.length <= 1) return `[${(items[0]?.citationIndex ?? 0) + 1}]`
  if (items.length <= 3) return items.map((it) => `[${it.citationIndex + 1}]`).join('')
  return `[${items[0].citationIndex + 1}][${items[1].citationIndex + 1}]+${items.length - 2}`
}

interface Props {
  citations: LiteratureCitation[]
  evidence?: LiteratureEvidenceItem[] | null
  activeIndex: number | null
  onSelect: (index: number) => void
  onOpen: (citation: LiteratureCitation) => void
  onDownload: (citation: LiteratureCitation) => void
  showInlineReader?: boolean
  turnLabel?: string
  collapsed?: boolean
  onToggleCollapse?: () => void
  rewrittenQuery?: string | null
  graphEntities?: string[]
}

export function CitationCardDeck({
  citations,
  evidence,
  activeIndex,
  onSelect,
  onOpen,
  onDownload,
  showInlineReader = false,
  turnLabel,
  collapsed = false,
  onToggleCollapse,
  rewrittenQuery,
  graphEntities,
}: Props) {
  const [focused, setFocused] = useState(0)
  const [hoveredGroup, setHoveredGroup] = useState<number | null>(null)
  const [viewMode, setViewMode] = useState<'deck' | 'list'>('deck')
  const [chunkDetail, setChunkDetail] = useState<DocumentChunkItem | null>(null)
  const [loadingChunk, setLoadingChunk] = useState(false)

  const docGroups = useMemo(() => groupCitationsByDocument(citations), [citations])

  useEffect(() => {
    if (activeIndex != null && activeIndex >= 0 && activeIndex < citations.length) {
      setFocused(activeIndex)
    } else if (focused >= citations.length) {
      setFocused(0)
    }
  }, [activeIndex, citations.length, focused])

  const safeFocused = Math.min(Math.max(0, focused), Math.max(0, citations.length - 1))
  const activeCitation = citations[safeFocused] || null
  const focusedGroupIdx = Math.max(
    0,
    docGroups.findIndex((g) => g.items.some((it) => it.citationIndex === safeFocused)),
  )
  const activeGroup = docGroups[focusedGroupIdx] || null

  // Enrich focused citation with full paragraph from api.documentChunks when inline reader is active
  useEffect(() => {
    if (!showInlineReader || collapsed || !activeCitation?.document_id || !activeCitation?.chunk_id) {
      setChunkDetail(null)
      return
    }
    const docId = activeCitation.document_id
    const chunkId = activeCitation.chunk_id
    const cached = docChunksCache.get(docId)
    if (cached) {
      setChunkDetail(cached.find((c) => c.id === chunkId) || null)
      setLoadingChunk(false)
      return
    }
    let cancelled = false
    setLoadingChunk(true)
    api
      .documentChunks(docId)
      .then((list) => {
        docChunksCache.set(docId, list)
        if (!cancelled) {
          setChunkDetail(list.find((c) => c.id === chunkId) || null)
        }
      })
      .catch(() => {
        if (!cancelled) setChunkDetail(null)
      })
      .finally(() => {
        if (!cancelled) setLoadingChunk(false)
      })
    return () => {
      cancelled = true
    }
  }, [activeCitation?.chunk_id, activeCitation?.document_id, collapsed, showInlineReader])

  if (!citations.length || !docGroups.length) return null

  const selectCitationIndex = (idx: number) => {
    setFocused(idx)
    onSelect(idx)
  }

  const selectGroup = (groupIdx: number) => {
    const group = docGroups[groupIdx]
    if (!group) return
    // Keep current citation if it already belongs to this document; otherwise pick its first cited passage
    const existing = group.items.find((it) => it.citationIndex === safeFocused)
    selectCitationIndex(existing ? existing.citationIndex : group.items[0].citationIndex)
  }

  const goPrev = () => {
    const nextGroup = (focusedGroupIdx - 1 + docGroups.length) % docGroups.length
    selectGroup(nextGroup)
  }

  const goNext = () => {
    const nextGroup = (focusedGroupIdx + 1) % docGroups.length
    selectGroup(nextGroup)
  }

  const formatScore = (score?: number) => {
    if (typeof score !== 'number' || !Number.isFinite(score)) return null
    if (score <= 1) return `${Math.round(score * 100)}%`
    return score.toFixed(2)
  }

  const activeEvList = evidence?.filter((item) => item.citation_index === safeFocused + 1) ?? []
  const activeEv = activeEvList[0]
  const activeChunk = chunkDetail && chunkDetail.id === activeCitation?.chunk_id ? chunkDetail : null
  const fullVerbatimText = activeChunk?.content || activeCitation?.snippet || ''
  const headingPathText = activeChunk?.heading_path?.length ? activeChunk.heading_path.join(' / ') : null

  return (
    <div className={`cite-deck-root ${showInlineReader ? 'is-studio-dock' : ''}`}>
      {/* Header Micro-Strip */}
      <div className="cite-deck-topbar">
        <div className="cite-deck-heading">
          <Sparkles size={13} />
          <span>
            本次回答溯源文献（{docGroups.length} 篇
            {citations.length > docGroups.length ? ` · 共 ${citations.length} 处` : ''}）
          </span>
          {turnLabel && <span className="cite-turn-pill">{turnLabel}</span>}
          <em>
            {focusedGroupIdx + 1} / {docGroups.length}
          </em>
        </div>

        <div className="cite-deck-controls">
          {!collapsed && viewMode === 'deck' && docGroups.length > 1 && (
            <div className="cite-deck-dots is-inline" aria-label="溯源文献页码">
              {docGroups.map((group, gIdx) => (
                <button
                  key={group.docKey}
                  type="button"
                  className={gIdx === focusedGroupIdx ? 'active' : ''}
                  onClick={() => selectGroup(gIdx)}
                  title={`查看文献 ${group.documentTitle}（${group.items.length} 处引用）`}
                />
              ))}
            </div>
          )}
          {!collapsed && viewMode === 'deck' && docGroups.length > 1 && (
            <div className="cite-deck-nav">
              <button type="button" onClick={goPrev} aria-label="上一篇文献" title="上一篇文献">
                <ChevronLeft size={14} />
              </button>
              <button type="button" onClick={goNext} aria-label="下一篇文献" title="下一篇文献">
                <ChevronRight size={14} />
              </button>
            </div>
          )}
          {!collapsed && (
            <div className="cite-deck-mode-switch" role="group" aria-label="引文视图切换">
              <button
                type="button"
                className={viewMode === 'deck' ? 'active' : ''}
                onClick={() => setViewMode('deck')}
              >
                <Layers size={11} />
                立体卡片
              </button>
              <button
                type="button"
                className={viewMode === 'list' ? 'active' : ''}
                onClick={() => setViewMode('list')}
              >
                <List size={11} />
                列表视图
              </button>
            </div>
          )}
          {onToggleCollapse && (
            <button
              type="button"
              className="cite-collapse-btn"
              onClick={onToggleCollapse}
              title={collapsed ? '展开溯源文献与原文对照' : '折叠溯源区'}
            >
              {collapsed ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
              <span>{collapsed ? '展开溯源' : '折叠'}</span>
            </button>
          )}
        </div>
      </div>

      {!collapsed && (
        <>
          {viewMode === 'deck' ? (
            /* 1:1 ZIXO Stepped Upright Silk-Pearl & Prismatic Opal Card Deck tucked behind the Frosted Glass Shelf */
            <div className="cite-juice-showcase">
              <div className="cite-luminous-bloom" aria-hidden="true" />
              <div className="cite-deck-stage">
                {docGroups.map((group, gIdx) => {
                  const rawOffset = gIdx - focusedGroupIdx
                  let offset = rawOffset
                  if (docGroups.length > 3) {
                    if (rawOffset > docGroups.length / 2) offset = rawOffset - docGroups.length
                    else if (rawOffset < -docGroups.length / 2) offset = rawOffset + docGroups.length
                  }
                  if (Math.abs(offset) > 2) return null

                  const isCenter = offset === 0
                  const absOffset = Math.abs(offset)
                  const sign = Math.sign(offset)
                  const innerSpread = showInlineReader ? 156 : 136
                  const outerSpread = showInlineReader ? 286 : 246
                  const translateX = absOffset === 0 ? 0 : absOffset === 1 ? sign * innerSpread : sign * outerSpread
                  const baseY = absOffset === 0 ? 0 : absOffset === 1 ? 20 : 38
                  const hoverLift = !isCenter && hoveredGroup === gIdx ? -7 : 0
                  const translateY = baseY + hoverLift
                  const scale = isCenter ? 1 : absOffset === 1 ? 0.91 : 0.83
                  const zIndex = isCenter ? 30 : absOffset === 1 ? 20 : 10
                  const opacity = isCenter ? 1 : absOffset === 1 ? 0.96 : 0.86

                  const activeEntry =
                    group.items.find((it) => it.citationIndex === safeFocused) || group.items[0]
                  const displayCite = activeEntry.citation
                  const scoreLabel = formatScore(group.bestScore ?? displayCite.score)
                  const badgeText = formatGroupBadge(group.items)
                  const uniquePages = Array.from(
                    new Set(group.items.map((it) => it.citation.page_number).filter(Boolean)),
                  )
                  const svgUid = `silk-${gIdx}-${absOffset}`

                  return (
                    <div
                      key={group.docKey}
                      role="button"
                      tabIndex={0}
                      aria-label={`溯源文献: ${group.documentTitle}（${group.items.length} 处引用）`}
                      className={`cite-3d-card ${isCenter ? 'is-center' : 'is-flank'} ${offset === -2 ? 'is-left-outer' : offset === 2 ? 'is-right-outer' : ''}`}
                      style={{
                        transform: `translate3d(${translateX}px, ${translateY}px, 0) scale(${scale})`,
                        zIndex,
                        opacity,
                      }}
                      onMouseEnter={() => setHoveredGroup(gIdx)}
                      onMouseLeave={() => setHoveredGroup((prev) => (prev === gIdx ? null : prev))}
                      onClick={() => selectGroup(gIdx)}
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' || e.key === ' ') {
                          e.preventDefault()
                          selectGroup(gIdx)
                        }
                      }}
                    >
                      {/* Flowing Satin Silk Ribbon Fold / Opal Glass Caustic Wave */}
                      <svg
                        className="cite-card-silk-wave"
                        viewBox="0 0 360 210"
                        preserveAspectRatio="none"
                        aria-hidden="true"
                      >
                        <defs>
                          <linearGradient id={`${svgUid}-a`} x1="0%" y1="0%" x2="100%" y2="100%">
                            <stop offset="0%" stopColor="currentColor" stopOpacity={isCenter ? '0.36' : '0.22'} />
                            <stop offset="48%" stopColor="currentColor" stopOpacity={isCenter ? '0.06' : '0.04'} />
                            <stop offset="100%" stopColor="currentColor" stopOpacity={isCenter ? '0.28' : '0.16'} />
                          </linearGradient>
                          <filter id={`${svgUid}-blur`} x="-20%" y="-20%" width="140%" height="140%">
                            <feGaussianBlur stdDeviation={isCenter ? '14' : '11'} />
                          </filter>
                        </defs>
                        <path
                          d="M-30 165 C 55 150, 95 45, 195 72 C 275 94, 305 15, 390 10 L 390 230 L -30 230 Z"
                          fill={`url(#${svgUid}-a)`}
                          filter={`url(#${svgUid}-blur)`}
                        />
                        {isCenter && (
                          <path
                            d="M-20 42 C 75 18, 128 130, 232 96 C 296 75, 336 122, 385 110"
                            fill="none"
                            stroke="rgba(255,255,255,0.48)"
                            strokeWidth="26"
                            filter={`url(#${svgUid}-blur)`}
                          />
                        )}
                      </svg>
                      <div className="cite-3d-card-sheen" aria-hidden="true" />
                      <div className="cite-3d-card-head">
                        <span className="cite-3d-index">{badgeText}</span>
                        <div className="cite-3d-meta">
                          <b title={group.documentTitle}>{group.documentTitle}</b>
                          <small>
                            {[
                              group.items.length > 1 ? `引用 ${group.items.length} 处` : displayCite.section_title,
                              uniquePages.length === 1
                                ? `第 ${uniquePages[0]} 页`
                                : uniquePages.length > 1
                                  ? `第 ${uniquePages.slice(0, 3).join('/')} 页`
                                  : null,
                              group.year ? String(group.year) : null,
                            ]
                              .filter(Boolean)
                              .join(' · ') || '原文检索片段'}
                          </small>
                        </div>
                        {scoreLabel && <span className="cite-3d-score">{scoreLabel}</span>}
                      </div>

                      <p className="cite-3d-snippet">{summarizeExcerpt(displayCite.snippet)}</p>

                      <div className="cite-3d-foot">
                        <span className="cite-3d-author">
                          <FileText size={11} />
                          {group.authors || '工作室文献库'}
                        </span>
                        {isCenter ? (
                          <span className="cite-wave-mark" aria-hidden="true">
                            <svg width="16" height="16" viewBox="0 0 20 20" fill="none">
                              <path d="M5.5 7.2a5 5 0 0 1 0 5.6" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" opacity="0.5" />
                              <path d="M8.8 5.2a8 8 0 0 1 0 9.6" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" opacity="0.72" />
                              <path d="M12.2 3.4a11 11 0 0 1 0 13.2" stroke="currentColor" strokeWidth="1.4" strokeLinecap="round" opacity="0.92" />
                            </svg>
                          </span>
                        ) : (
                          <span className="cite-active-tag">
                            {group.items.length > 1 ? `${group.items.length} 处引用` : '点击聚焦'}
                          </span>
                        )}
                      </div>
                    </div>
                  )
                })}
              </div>
            </div>
          ) : (
            <div className="cite-list-view">
              {docGroups.map((group, gIdx) => {
                const isSelected = gIdx === focusedGroupIdx
                const lead = group.items.find((it) => it.citationIndex === safeFocused) || group.items[0]
                const scoreLabel = formatScore(group.bestScore ?? lead.citation.score)
                return (
                  <article
                    key={group.docKey}
                    className={`cite-list-row ${isSelected ? 'active' : ''}`}
                    onClick={() => selectGroup(gIdx)}
                  >
                    <span className="cite-3d-index">{formatGroupBadge(group.items)}</span>
                    <div className="cite-list-main">
                      <div className="cite-list-title">
                        <b>{group.documentTitle}</b>
                        {group.items.length > 1 && (
                          <span className="cite-hit-count-pill">共 {group.items.length} 处引用</span>
                        )}
                        <span>
                          {[lead.citation.section_title, lead.citation.page_number ? `p.${lead.citation.page_number}` : null]
                            .filter(Boolean)
                            .join(' · ')}
                        </span>
                        {scoreLabel && <em>{scoreLabel}</em>}
                      </div>
                      <p>{summarizeExcerpt(lead.citation.snippet)}</p>
                    </div>
                    {!showInlineReader && (
                      <div className="cite-3d-actions">
                        <button
                          type="button"
                          className="cite-locate-btn"
                          onClick={(e) => {
                            e.stopPropagation()
                            onOpen(lead.citation)
                          }}
                        >
                          <BookOpen size={12} />
                          定位原文
                        </button>
                      </div>
                    )}
                  </article>
                )
              })}
            </div>
          )}

          {/* Compact Frosted Glass Shelf overlapping the bottom edge of the stepped cards when inline reader is off */}
          {!showInlineReader && viewMode === 'deck' && activeCitation && activeGroup && (
            <div className="cite-compact-shelf">
              <div className="cite-compact-shelf-info">
                <b title={activeCitation.document_title}>{activeCitation.document_title}</b>
                <small>
                  {[
                    activeGroup.items.length > 1 ? `命中 ${activeGroup.items.length} 处` : activeCitation.section_title,
                    activeCitation.page_number ? `第 ${activeCitation.page_number} 页` : null,
                    activeCitation.authors,
                  ]
                    .filter(Boolean)
                    .join(' · ') || '点击定位原文查看详情'}
                </small>
              </div>
              <div className="cite-3d-actions">
                <button
                  type="button"
                  className="cite-locate-btn"
                  onClick={() => onOpen(activeCitation)}
                >
                  <BookOpen size={12} />
                  定位原文
                </button>
                <button
                  type="button"
                  className="cite-dl-icon"
                  title="下载原文献"
                  onClick={() => onDownload(activeCitation)}
                >
                  <Download size={12} />
                </button>
              </div>
            </div>
          )}

          {/* Inline Verbatim Original-Text Reader Bento (Directly overlapping bottom edge of Stepped Cards!) */}
          {showInlineReader && activeCitation && activeGroup && (
            <section className="cite-inline-reader" aria-label="原文溯源对照阅读器">
              <header className="cite-reader-head">
                <div className="cite-reader-title-block">
                  <div className="cite-reader-title-row">
                    <span className="cite-3d-index">[{safeFocused + 1}]</span>
                    <h4>{activeCitation.document_title}</h4>
                    {activeGroup.items.length > 1 && (
                      <span className="cite-hit-count-pill">本文命中 {activeGroup.items.length} 处</span>
                    )}
                    {formatScore(activeCitation.score) && (
                      <span className="cite-3d-score">相关度 {formatScore(activeCitation.score)}</span>
                    )}
                  </div>
                  <div className="cite-reader-breadcrumb">
                    {[
                      activeCitation.authors,
                      activeCitation.year ? `${activeCitation.year} 年` : null,
                      headingPathText || activeCitation.section_title,
                      activeCitation.page_number ? `第 ${activeCitation.page_number} 页` : null,
                    ]
                      .filter(Boolean)
                      .join(' · ') || '工作室文献索引原文'}
                  </div>
                </div>

                <div className="cite-reader-actions">
                  <button
                    type="button"
                    className="secondary-button cite-reader-btn"
                    onClick={() => onDownload(activeCitation)}
                  >
                    <Download size={13} />
                    下载原件
                  </button>
                  <button
                    type="button"
                    className="primary-button cite-reader-btn"
                    onClick={() => onOpen(activeCitation)}
                  >
                    <Maximize2 size={13} />
                    全屏查看完整文献
                  </button>
                </div>
              </header>

              {/* Multi-passage switcher when this document was cited multiple times */}
              {activeGroup.items.length > 1 && (
                <div className="cite-doc-hits-bar" role="tablist" aria-label="该文献被召回的引用片段">
                  <span className="cite-doc-hits-label">该文件共引用 {activeGroup.items.length} 处，点选切换原文：</span>
                  <div className="cite-doc-hits-pills">
                    {activeGroup.items.map(({ citation, citationIndex }) => {
                      const isHitActive = citationIndex === safeFocused
                      const hitScore = formatScore(citation.score)
                      return (
                        <button
                          key={citation.chunk_id || citationIndex}
                          type="button"
                          role="tab"
                          aria-selected={isHitActive}
                          className={`cite-doc-hit-pill ${isHitActive ? 'active' : ''}`}
                          onClick={() => selectCitationIndex(citationIndex)}
                        >
                          <b>[{citationIndex + 1}]</b>
                          <span>
                            {citation.section_title
                              ? citation.section_title.slice(0, 18)
                              : citation.page_number
                                ? `第 ${citation.page_number} 页`
                                : `片段 ${citationIndex + 1}`}
                          </span>
                          {citation.page_number && <em>p.{citation.page_number}</em>}
                          {hitScore && <small>{hitScore}</small>}
                        </button>
                      )
                    })}
                  </div>
                </div>
              )}

              <EvidenceTableAnchor evidence={activeEv} />
              {activeCitation.has_figure_image && (
                <div className="cite-reader-figure">
                  <FigureThumbnail
                    documentId={activeCitation.document_id}
                    chunkId={activeCitation.chunk_id}
                    label={activeCitation.figure_label}
                    maxHeight={180}
                  />
                </div>
              )}

              <div className="cite-reader-body">
                {loadingChunk && (
                  <span className="cite-reader-loading">
                    <LoaderCircle size={12} className="spin" />
                    正在加载完整原文段落…
                  </span>
                )}
                <LiteratureExcerpt
                  text={fullVerbatimText}
                  highlightCells={activeEvList}
                  className="cite-reader-verbatim"
                />
                {activeCitation.parent_context && (
                  <details className="cite-reader-parent">
                    <summary>展开所在章节完整上下文</summary>
                    <LiteratureExcerpt text={activeCitation.parent_context} className="cite-reader-parent-excerpt" />
                  </details>
                )}
              </div>

              {(rewrittenQuery || (graphEntities && graphEntities.length > 0)) && (
                <footer className="cite-reader-meta-foot">
                  {rewrittenQuery && <span>检索改写：{rewrittenQuery}</span>}
                  {graphEntities && graphEntities.length > 0 && (
                    <span>图谱关联概念：{graphEntities.slice(0, 8).join('、')}</span>
                  )}
                </footer>
              )}
            </section>
          )}
        </>
      )}
    </div>
  )
}

import { Fragment, useEffect, useRef, useState, type ReactNode } from 'react'
import { BookOpen, Check, Copy, Download, LoaderCircle } from 'lucide-react'
import { readMarkdownTable } from '../lib/markdownTables'
import type { LiteratureCitation, LiteratureMessage } from '../types'
import { CitationCardDeck } from './CitationCardDeck'
import { FigureThumbnail } from './FigureThumbnail'
import { EvidenceTableAnchor, LiteratureExcerpt } from './LiteratureExcerpt'
import { MarkdownTable } from './MarkdownTable'
import { MathBlock, MathInline, readDisplayMathBlock, splitInlineMathTokens } from './MathRenderer'

function renderPlainWithMath(text: string, keyPrefix: string): ReactNode[] {
  const segments = splitInlineMathTokens(text)
  return segments.map((seg, i) => {
    const key = `${keyPrefix}-${i}`
    if (seg.type === 'inline-math') {
      return <MathInline key={key} latex={seg.value} />
    }
    if (seg.type === 'display-math') {
      return <MathBlock key={key} latex={seg.value} />
    }
    return <Fragment key={key}>{seg.value}</Fragment>
  })
}

function renderInlineFormatted(
  text: string,
  renderCitation: (index: number) => ReactNode,
): ReactNode[] {
  const tokenRegex = /(\*\*[^*]+\*\*|`[^`]+`|\[\d+(?:\s*[,，]\s*\d+)*\])/g
  const parts = text.split(tokenRegex)
  return parts.map((part, idx) => {
    if (!part) return null
    if (part.startsWith('**') && part.endsWith('**') && part.length > 4) {
      return <strong key={idx}>{renderInlineFormatted(part.slice(2, -2), renderCitation)}</strong>
    }
    if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
      return <code key={idx}>{part.slice(1, -1)}</code>
    }
    if (part.startsWith('[') && part.endsWith(']') && /^\[\d+(?:\s*[,，]\s*\d+)*\]$/.test(part)) {
      return <Fragment key={idx}>{part.slice(1, -1).split(/[,，]/).map((n, i) =>
        <Fragment key={i}>{renderCitation(Number(n) - 1)}</Fragment>)}</Fragment>
    }
    return <Fragment key={idx}>{renderPlainWithMath(part, `m-${idx}`)}</Fragment>
  })
}

function FormattedAnswer({
  text,
  renderCitation,
}: {
  text: string
  renderCitation: (index: number) => ReactNode
}) {
  const lines = text.replace(/\r\n/g, '\n').split('\n')
  const blocks: ReactNode[] = []
  let listType: 'ul' | 'ol' | null = null
  let listStart = 1
  let listItems: string[] = []
  let paraLines: string[] = []

  const flushPara = () => {
    if (!paraLines.length) return
    const key = `p-${blocks.length}`
    blocks.push(
      <p key={key}>
        {paraLines.map((line, i) => (
          <Fragment key={i}>
            {i > 0 && <br />}
            {renderInlineFormatted(line, renderCitation)}
          </Fragment>
        ))}
      </p>,
    )
    paraLines = []
  }

  const flushList = () => {
    if (!listType || !listItems.length) return
    const key = `list-${blocks.length}`
    if (listType === 'ol') {
      blocks.push(
        <ol key={key} start={listStart}>
          {listItems.map((item, i) => (
            <li key={i}>{renderInlineFormatted(item, renderCitation)}</li>
          ))}
        </ol>,
      )
    } else {
      blocks.push(
        <ul key={key}>
          {listItems.map((item, i) => (
            <li key={i}>{renderInlineFormatted(item, renderCitation)}</li>
          ))}
        </ul>,
      )
    }
    listType = null
    listStart = 1
    listItems = []
  }

  for (let idx = 0; idx < lines.length; idx += 1) {
    const trimmed = lines[idx].trim()
    if (!trimmed) {
      flushPara()
      // Peek ahead past consecutive blank lines: keep the same <ol>/<ul> open for loose Markdown lists
      // so "1. ...\n\n2. ...\n\n3. ..." renders as 1. 2. 3. instead of resetting every item back to 1.!
      if (listType) {
        let nextNonEmpty = ''
        for (let j = idx + 1; j < lines.length; j += 1) {
          const cand = lines[j].trim()
          if (cand) {
            nextNonEmpty = cand
            break
          }
        }
        const continuesSameList =
          (listType === 'ol' && /^\d+[.)、]\s*(.+)$/.test(nextNonEmpty)) ||
          (listType === 'ul' && /^[-*•]\s+(.+)$/.test(nextNonEmpty))
        if (!continuesSameList) {
          flushList()
        }
      }
      continue
    }
    const table = readMarkdownTable(lines, idx)
    if (table) {
      flushPara()
      flushList()
      blocks.push(
        <MarkdownTable
          key={`table-${blocks.length}`}
          table={table}
          renderCell={(cell) => renderInlineFormatted(cell, renderCitation)}
        />,
      )
      idx = table.nextLine - 1
      continue
    }
    const mathBlock = readDisplayMathBlock(lines, idx)
    if (mathBlock) {
      flushPara()
      flushList()
      blocks.push(<MathBlock key={`math-${blocks.length}`} latex={mathBlock.latex} />)
      if (mathBlock.trailingText) {
        paraLines.push(mathBlock.trailingText)
      }
      idx = mathBlock.nextLine - 1
      continue
    }
    const headingMatch = trimmed.match(/^#{1,4}\s+(.+)$/)
    if (headingMatch) {
      flushPara()
      flushList()
      blocks.push(<h4 key={`h-${blocks.length}`}>{renderInlineFormatted(headingMatch[1], renderCitation)}</h4>)
      continue
    }
    const ulMatch = trimmed.match(/^[-*•]\s+(.+)$/)
    if (ulMatch) {
      flushPara()
      if (listType !== 'ul') {
        flushList()
        listType = 'ul'
      }
      listItems.push(ulMatch[1])
      continue
    }
    const olMatch = trimmed.match(/^(\d+)[.)、]\s*(.+)$/)
    if (olMatch) {
      flushPara()
      const parsedNum = Number(olMatch[1])
      if (listType !== 'ol') {
        flushList()
        listType = 'ol'
        listStart = Number.isFinite(parsedNum) && parsedNum >= 1 ? parsedNum : 1
      }
      listItems.push(olMatch[2])
      continue
    }
    flushList()
    paraLines.push(trimmed)
  }
  flushPara()
  flushList()

  return <div className="rag-answer-body">{blocks}</div>
}


const ANSWER_STATUS_LABEL: Record<string, { label: string; tone: string }> = {
  answer: { label: '已生成', tone: 'neutral' },
  partial: { label: '部分证据', tone: 'partial' },
  insufficient: { label: '证据不足', tone: 'insufficient' },
  extracts_only: { label: '仅原文摘录', tone: 'neutral' },
}

const FEEDBACK_REASONS = [
  { id: 'unsupported', label: '来源不支持' },
  { id: 'wrong_number', label: '数值有误' },
  { id: 'missing_source', label: '漏文献' },
] as const

export function LiteratureAnswer({
  message,
  live,
  copied,
  onCopy,
  onOpen,
  onDownload,
  onFeedback,
  hideCitationDeck = false,
  isCitationActive = false,
  selectedCitationIndex = null,
  onSelectCitation,
  onActivateCitations,
}: {
  message: LiteratureMessage
  live?: boolean
  copied: boolean
  onCopy: () => void
  onOpen: (citation: LiteratureCitation) => void
  onDownload: (citation: LiteratureCitation) => void
  onFeedback?: (payload: { messageId: string; evidenceId?: string; reason: string }) => void
  hideCitationDeck?: boolean
  isCitationActive?: boolean
  selectedCitationIndex?: number | null
  onSelectCitation?: (citation: LiteratureCitation, index: number) => void
  onActivateCitations?: () => void
}) {
  const [active, setActive] = useState<number | null>(null)
  const [submittedFeedback, setSubmittedFeedback] = useState<string | null>(null)
  const excerpt = useRef<HTMLElement>(null)
  useEffect(() => {
    if (!hideCitationDeck && active != null) excerpt.current?.scrollIntoView({ block: 'nearest' })
  }, [active, hideCitationDeck])
  const { citations, content } = message
  const used = new Set<number>()
  let invalid = false
  for (const ref of content.matchAll(/\[(\d+(?:\s*[,，]\s*\d+)*)\]/g)) {
    for (const n of ref[1].split(/[,，]/)) {
      const index = Number(n) - 1
      if (citations[index]) used.add(index)
      else invalid = true
    }
  }
  const effectiveActive = hideCitationDeck ? (isCitationActive ? selectedCitationIndex : null) : active
  const source = hideCitationDeck || active == null ? null : citations[active]
  const activeEvidence =
    effectiveActive != null && message.evidence
      ? message.evidence.find((e) => e.citation_index === effectiveActive + 1)
      : null
  const sources = new Set([...used].map((i) => citations[i].document_id))
  const status = !citations.length ? '未找到匹配片段' : '引用 ' + sources.size + ' 篇 · ' + used.size + ' 个片段'
  const issues = message.citation_issues || []
  const statusBadge = live
    ? { label: '草稿', tone: 'draft' }
    : issues.length > 0
      ? { label: '需复核', tone: 'partial' }
      : message.answer_status
      ? ANSWER_STATUS_LABEL[message.answer_status]
      : null
  const missingSlots = message.missing_slots || []
  const select = (i: number) => {
    if (hideCitationDeck && citations[i] && onSelectCitation) {
      onSelectCitation(citations[i], i)
      return
    }
    setActive((prev) => (prev === i ? null : i))
  }

  const handleFeedback = (reason: string) => {
    setSubmittedFeedback(reason)
    onFeedback?.({
      messageId: message.id,
      evidenceId: activeEvidence?.id,
      reason,
    })
  }

  return (
    <article
      className={`rag-answer-card ${hideCitationDeck && isCitationActive ? 'is-dock-active' : ''}`}
      onClick={() => {
        if (hideCitationDeck && citations.length > 0 && onActivateCitations) {
          onActivateCitations()
        }
      }}
    >
      <header className="rag-answer-header">
        {live ? <span role="status" className="rag-answer-header-left">
          <LoaderCircle size={14} className="spin" />
          {content ? '草稿 · 正在回答' : citations.length ? '正在整理证据' : '正在检索文献'}
        </span> : (
          <span className="rag-answer-header-left">
            <b>{status}</b>
            {statusBadge && (
              <span className={`rag-status-pill rag-status-${statusBadge.tone}`}>{statusBadge.label}</span>
            )}
          </span>
        )}
        <div className="rag-answer-header-right">
          {hideCitationDeck && citations.length > 0 && (
            <button
              type="button"
              className={`rag-dock-sync-btn ${isCitationActive ? 'active' : ''}`}
              onClick={(e) => {
                e.stopPropagation()
                onActivateCitations?.()
              }}
            >
              <BookOpen size={12} />
              {isCitationActive ? `已在下方展示 ${citations.length} 处溯源` : `查看本条 ${citations.length} 处溯源`}
            </button>
          )}
          {!live && <button type="button" className="rag-copy-btn" onClick={(e) => { e.stopPropagation(); onCopy() }}>
            {copied ? <Check size={13} /> : <Copy size={13} />}{copied ? '已复制' : '复制回答'}
          </button>}
        </div>
      </header>
      {!live && issues.length > 0 && (
        <div className="qa-warning" role="alert">
          {issues.length} 项引用或事实检查未通过，请核对原文中的对象、数值和单位后再使用。
        </div>
      )}
      {!live && missingSlots.length > 0 && (
        <div className="qa-warning" role="status">
          缺失依据：{missingSlots.join('、')}
        </div>
      )}
      {!live && (invalid || (citations.length > 0 && !used.size)) &&
        <div className="qa-warning" role="status">{invalid ? '部分引用编号无对应原文。' : '回答没有标注出处。'}请对照检索片段核实。</div>}
      {content && <FormattedAnswer text={content} renderCitation={index =>
        citations[index] ? (
          <button type="button" className="inline-cite" aria-pressed={effectiveActive === index}
            title={citations[index].document_title}
            onClick={(e) => { e.stopPropagation(); select(index) }}>
            [{index + 1}]
          </button>
        ) : <span title="无对应原文">[{index + 1}]</span>
      } />}
      {!hideCitationDeck && !!citations.length && (
        <div className="qa-evidence">
          <CitationCardDeck
            citations={citations}
            evidence={message.evidence}
            activeIndex={active}
            onSelect={(idx) => setActive(idx)}
            onOpen={onOpen}
            onDownload={onDownload}
          />
          {source && (
            <section ref={excerpt} className="qa-excerpt">
              <b>
                [{(active ?? 0) + 1}] {source.document_title}
              </b>
              <small>
                {[source.authors, source.year, source.section_title, source.page_number && '第 ' + source.page_number + ' 页']
                  .filter(Boolean)
                  .join(' · ')}
              </small>
              <EvidenceTableAnchor evidence={activeEvidence} />
              {source.has_figure_image && (
                <FigureThumbnail
                  documentId={source.document_id}
                  chunkId={source.chunk_id}
                  label={source.figure_label}
                  maxHeight={190}
                />
              )}
              <LiteratureExcerpt text={source.snippet} />
              {source.parent_context && (
                <details>
                  <summary>上下文片段</summary>
                  <LiteratureExcerpt text={source.parent_context} />
                </details>
              )}
              <div className="qa-actions">
                <button type="button" className="small-button" onClick={() => onOpen(source)}>
                  <BookOpen size={14} />
                  读原文
                </button>
                <button type="button" className="small-button" onClick={() => onDownload(source)}>
                  <Download size={14} />
                  下载
                </button>
                <button type="button" className="text-button" onClick={() => setActive(null)}>
                  收起
                </button>
              </div>
            </section>
          )}
          <details className="qa-all-snippets">
            <summary>全部检索片段（{citations.length}）</summary>
            {message.rewritten_query && <p>检索词 · {message.rewritten_query}</p>}
            {message.graph_context?.entities?.length ? (
              <p>相关概念 · {message.graph_context.entities.map((e) => e.name).join('、')}</p>
            ) : null}
            <div className="qa-links">
              {citations.map((c, i) => (
                <button key={c.chunk_id} type="button" onClick={() => select(i)} aria-pressed={active === i}>
                  [{i + 1}] {c.document_title} {c.page_number ? '· p.' + c.page_number : ''}
                </button>
              ))}
            </div>
          </details>
        </div>
      )}
      {!live && (
        <footer className="qa-feedback-row" aria-label="证据质量反馈">
          {submittedFeedback ? (
            <span className="qa-feedback-done">已记录反馈：{FEEDBACK_REASONS.find((r) => r.id === submittedFeedback)?.label}</span>
          ) : (
            <>
              <span className="qa-feedback-label">核验反馈：</span>
              {FEEDBACK_REASONS.map((item) => (
                <button
                  key={item.id}
                  type="button"
                  className="qa-feedback-btn"
                  onClick={() => handleFeedback(item.id)}
                >
                  {item.label}
                </button>
              ))}
            </>
          )}
        </footer>
      )}
    </article>
  )
}

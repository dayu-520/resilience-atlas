import { Fragment, type ReactNode } from 'react'
import { readCompactedMarkdownTable, readMarkdownTable } from '../lib/markdownTables'
import type { LiteratureEvidenceItem } from '../types'
import { MarkdownTable, type TableCellHighlight } from './MarkdownTable'
import { MathBlock, MathInline, readDisplayMathBlock, splitInlineMathTokens } from './MathRenderer'

function renderExcerptTextLines(text: string): ReactNode {
  const lines = text.split('\n')
  return lines.map((line, lineIdx) => {
    const segs = splitInlineMathTokens(line)
    return (
      <Fragment key={lineIdx}>
        {lineIdx > 0 && '\n'}
        {segs.map((seg, i) =>
          seg.type === 'inline-math' ? (
            <MathInline key={i} latex={seg.value} />
          ) : seg.type === 'display-math' ? (
            <MathBlock key={i} latex={seg.value} />
          ) : (
            <Fragment key={i}>{seg.value}</Fragment>
          ),
        )}
      </Fragment>
    )
  })
}

export function LiteratureExcerpt({
  text,
  className,
  highlightCells,
}: {
  text: string
  className?: string
  highlightCells?: TableCellHighlight[]
}) {
  const lines = text.split(/\r?\n/)
  const blocks: ReactNode[] = []
  let textStart = 0
  let lineIndex = 0
  while (lineIndex < lines.length) {
    const mathBlock = readDisplayMathBlock(lines, lineIndex)
    if (mathBlock) {
      if (lineIndex > textStart) {
        blocks.push(<p key={textStart}>{renderExcerptTextLines(lines.slice(textStart, lineIndex).join('\n'))}</p>)
      }
      blocks.push(<MathBlock key={`math-${lineIndex}`} latex={mathBlock.latex} />)
      if (mathBlock.trailingText) {
        blocks.push(<p key={`math-tail-${lineIndex}`}>{renderExcerptTextLines(mathBlock.trailingText)}</p>)
      }
      lineIndex = mathBlock.nextLine
      textStart = lineIndex
      continue
    }
    const multiline = readMarkdownTable(lines, lineIndex)
    const table = multiline ?? readCompactedMarkdownTable(lines[lineIndex])
    if (!table) {
      lineIndex += 1
      continue
    }
    if (lineIndex > textStart) {
      blocks.push(<p key={textStart}>{renderExcerptTextLines(lines.slice(textStart, lineIndex).join('\n'))}</p>)
    }
    blocks.push(<MarkdownTable key={lineIndex} table={table} highlightCells={highlightCells} />)
    lineIndex = multiline?.nextLine ?? lineIndex + 1
    textStart = lineIndex
  }
  if (!blocks.length) return <p className={className}>{renderExcerptTextLines(text)}</p>
  if (textStart < lines.length) {
    blocks.push(<p key={textStart}>{renderExcerptTextLines(lines.slice(textStart).join('\n'))}</p>)
  }
  return <div className={className ? `literature-excerpt ${className}` : 'literature-excerpt'}>{blocks}</div>
}

export function EvidenceTableAnchor({ evidence }: { evidence?: LiteratureEvidenceItem | null }) {
  if (!evidence || !(evidence.table || evidence.row || evidence.column)) return null
  const fields = [
    ['表格', evidence.table],
    ['行', evidence.row],
    ['列', evidence.column],
    ['摘录', evidence.quote],
  ]
  return (
    <dl className="qa-table-anchor">
      {fields.map(([label, value]) => value && (
        <div key={label}>
          <dt>{label}</dt>
          <dd>{label === '摘录' ? <LiteratureExcerpt text={value} /> : value}</dd>
        </div>
      ))}
    </dl>
  )
}

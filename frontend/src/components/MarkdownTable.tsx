import type { ReactNode } from 'react'
import type { MarkdownTableBlock } from '../lib/markdownTables'

export interface TableCellHighlight {
  row?: string | null
  column?: string | null
  quote?: string | null
}

function normCell(text: string | null | undefined): string {
  return (text || '').replace(/\s+/g, '').toLowerCase()
}

function isHighlighted(
  table: MarkdownTableBlock,
  row: string[],
  colIndex: number,
  cell: string,
  highlights?: TableCellHighlight[],
): boolean {
  if (!highlights?.length) return false
  const headerNorm = normCell(table.header[colIndex])
  const rowHeadNorm = normCell(row[0])
  const rowAltNorm = row.length > 2 ? normCell(row[1]) : ''
  const cellNorm = normCell(cell)
  return highlights.some((item) => {
    const targetCol = normCell(item.column)
    const targetRow = normCell(item.row)
    const targetQuote = normCell(item.quote)
    if (!targetCol || !targetRow) return false
    const colMatch = headerNorm === targetCol
    const rowMatch = rowHeadNorm === targetRow || (rowAltNorm !== '' && rowAltNorm === targetRow)
    const quoteMatch = !targetQuote || cellNorm === targetQuote
    return colMatch && rowMatch && quoteMatch
  })
}

export function MarkdownTable({
  table,
  renderCell = (cell) => cell,
  highlightCells,
}: {
  table: MarkdownTableBlock
  renderCell?: (cell: string) => ReactNode
  highlightCells?: TableCellHighlight[]
}) {
  return (
    <div className="markdown-table-scroll" role="region" aria-label="表格，可横向滚动" tabIndex={0}>
      <table className="markdown-table">
        <thead>
          <tr>
            {table.header.map((cell, index) => (
              <th key={index} scope="col" data-align={table.align[index]}>{renderCell(cell)}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {table.rows.map((row, index) => (
            <tr key={index}>
              {row.map((cell, column) => {
                const hit = isHighlighted(table, row, column, cell, highlightCells)
                return (
                  <td
                    key={column}
                    data-align={table.align[column]}
                    data-highlighted={hit ? 'true' : undefined}
                    className={hit ? 'is-highlighted-cell' : undefined}
                  >
                    {renderCell(cell)}
                  </td>
                )
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

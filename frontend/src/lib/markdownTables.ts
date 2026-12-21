export interface MarkdownTableBlock {
  header: string[]
  align: Array<'left' | 'center' | 'right' | undefined>
  rows: string[][]
  nextLine: number
}

function splitRow(line: string): string[] | null {
  const text = line.trim()
  const cells = ['']
  let lastDelimiter = -1
  for (let i = 0; i < text.length; i += 1) {
    const char = text[i]
    if (char === '\\' && (text[i + 1] === '|' || text[i + 1] === '\\')) {
      cells[cells.length - 1] += text[i + 1]
      i += 1
    } else if (char === '|') {
      cells.push('')
      lastDelimiter = i
    } else {
      cells[cells.length - 1] += char
    }
  }
  if (lastDelimiter < 0) return null
  if (text.startsWith('|')) cells.shift()
  if (lastDelimiter === text.length - 1) cells.pop()
  return cells.map((cell) => cell.trim())
}

function readDivider(line: string, columns: number): string[] | null {
  const divider = splitRow(line)
  return divider?.length === columns && divider.every((cell) => /^:?-+:?$/.test(cell)) ? divider : null
}

export function readMarkdownTable(lines: string[], start: number): MarkdownTableBlock | null {
  if (start + 1 >= lines.length) return null
  const header = splitRow(lines[start])
  if (!header?.length) return null
  const divider = readDivider(lines[start + 1], header.length)
  if (!divider) return null

  const align = divider.map((cell) => {
    if (cell.endsWith(':')) return cell.startsWith(':') ? 'center' : 'right'
    return cell.startsWith(':') ? 'left' : undefined
  })
  const rows: string[][] = []
  let nextLine = start + 2
  while (nextLine < lines.length) {
    const row = splitRow(lines[nextLine])
    // Truncated or irregular rows remain verbatim so a value never shifts columns.
    if (!row || row.length !== header.length) break
    rows.push(row)
    nextLine += 1
  }

  return { header, align, rows, nextLine }
}

export function readCompactedMarkdownTable(line: string): MarkdownTableBlock | null {
  // Older snippets may have joined complete boundary-delimited rows with a space.
  // Only use a reconstructed table when every row and the divider are still complete.
  if (!line.trim().startsWith('|') || !line.trim().endsWith('|')) return null
  const lines = line.trim().split(/(?<=\|)\s+(?=\|)/)
  if (lines.length < 3) return null
  const table = readMarkdownTable(lines, 0)
  return table?.nextLine === lines.length && table.rows.length ? table : null
}

export function summarizeExcerpt(text: string): string {
  const lines = text.split(/\r?\n/)
  for (let i = 0; i < lines.length; i += 1) {
    const table = readMarkdownTable(lines, i) ?? readCompactedMarkdownTable(lines[i])
    if (table) return table.header.filter(Boolean).join(' · ') || text
  }
  return text
}

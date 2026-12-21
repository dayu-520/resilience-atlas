import katex from 'katex'
import 'katex/dist/katex.min.css'

export interface InlineMathSegment {
  type: 'text' | 'inline-math' | 'display-math'
  value: string
}

export interface DisplayMathBlockMatch {
  latex: string
  nextLine: number
  trailingText: string
}

const MATH_SIGNAL_RE = /[\\^_=<>+\-*/{}()[\]|∑∫∏√≤≥≠≈∈∀∃α-ωΑ-Ω]/
const PURE_CURRENCY_RE = /^\d+(?:[.,]\d+)?(?:\s*(?:万|亿|元|美元|k|m|b|%|usd|rmb|cny))?$/i
const SINGLE_VAR_RE = /^[A-Za-z](?:_[A-Za-z0-9{}]+|\^[A-Za-z0-9{}]+)?['′]?$/

function isLikelyMathExpression(raw: string): boolean {
  const trimmed = raw.trim()
  if (!trimmed || trimmed.length > 360) return false
  if (PURE_CURRENCY_RE.test(trimmed)) return false
  // Reject prose sentences accidentally caught between two `$` currency signs
  if (/[\u4e00-\u9fff]{3,}/.test(trimmed) && !/\\text\{|\\mathrm\{|\\operatorname\{/.test(trimmed)) {
    return false
  }
  if (SINGLE_VAR_RE.test(trimmed)) return true
  return MATH_SIGNAL_RE.test(trimmed)
}

/**
 * Parse a display math block starting at `lines[startIdx]` (`$$...$$` or `\[...\]`).
 * Safely handles:
 *   - Single-line `$$ expr $$` (even with trailing text after closing `$$`)
 *   - Multi-line `$$\n...\n$$` (even when closing `$$` has glued trailing prose like `$$η 为...`)
 *   - Unclosed `$$`: never swallows headings or the rest of the document (returns `null` so caller renders prose).
 */
export function readDisplayMathBlock(lines: string[], startIdx: number): DisplayMathBlockMatch | null {
  const trimmed = (lines[startIdx] ?? '').trim()
  const isBracket = trimmed.startsWith('\\[')
  const isDollar = trimmed.startsWith('$$')
  if (!isBracket && !isDollar) return null

  const openDelim = isBracket ? '\\[' : '$$'
  const closeDelim = isBracket ? '\\]' : '$$'
  const afterOpen = trimmed.slice(openDelim.length)

  // Case 1: Single-line `$$ expr $$` (possibly with trailing text)
  const sameLineClose = afterOpen.indexOf(closeDelim)
  if (sameLineClose >= 0) {
    const latex = afterOpen.slice(0, sameLineClose).trim()
    const trailingText = afterOpen.slice(sameLineClose + closeDelim.length).trim()
    if (!latex) return null
    return { latex, nextLine: startIdx + 1, trailingText }
  }

  // Case 2: Multi-line block — require a genuine closing delimiter within 28 lines & before any Markdown heading
  const mathLines: string[] = []
  if (afterOpen.trim()) mathLines.push(afterOpen.trim())
  const maxEnd = Math.min(lines.length, startIdx + 28)

  for (let j = startIdx + 1; j < maxEnd; j += 1) {
    const curRaw = lines[j]
    const cur = curRaw.trim()
    if (/^#{1,4}\s+/.test(cur)) {
      return null
    }
    const closePos = cur.indexOf(closeDelim)
    if (closePos >= 0) {
      const beforeClose = cur.slice(0, closePos).trim()
      const trailingText = cur.slice(closePos + closeDelim.length).trim()
      if (beforeClose) mathLines.push(beforeClose)
      const latex = mathLines.join('\n').trim()
      if (!latex) return null
      return { latex, nextLine: j + 1, trailingText }
    }
    mathLines.push(curRaw)
  }

  // Unclosed `$$` — fail safe so we never turn the rest of the document into a red KaTeX error block!
  return null
}

/**
 * Split a line of Markdown/LLM prose into plain text and LaTeX math segments.
 * Supports `$$...$$`, `\[...\]`, `\(...\)`, and `$...$` (including space-padded `$ \frac{4\pi A}{L^2} $`).
 * Safely ignores literal currency amounts like `$100` or `$50 到 $80`.
 */
export function splitInlineMathTokens(text: string): InlineMathSegment[] {
  if (!text || (!text.includes('$') && !text.includes('\\(') && !text.includes('\\['))) {
    return [{ type: 'text', value: text }]
  }

  const pattern = /(\$\$[^$\n]+?\$\$|\\\[[^\n]+?\\\]|\\\([^\n]+?\\\)|(?<!\\)\$(?!\$)([^$\n]+?)(?<!\\)\$)/g
  const segments: InlineMathSegment[] = []
  let lastIndex = 0
  let match: RegExpExecArray | null

  while ((match = pattern.exec(text)) !== null) {
    const full = match[0]
    const start = match.index
    let segType: 'inline-math' | 'display-math' = 'inline-math'
    let expr = ''

    if (full.startsWith('$$') && full.endsWith('$$')) {
      segType = 'display-math'
      expr = full.slice(2, -2).trim()
    } else if (full.startsWith('\\[') && full.endsWith('\\]')) {
      segType = 'display-math'
      expr = full.slice(2, -2).trim()
    } else if (full.startsWith('\\(') && full.endsWith('\\)')) {
      segType = 'inline-math'
      expr = full.slice(2, -2).trim()
    } else {
      expr = (match[2] ?? '').trim()
      if (!isLikelyMathExpression(expr)) {
        continue
      }
    }

    if (!expr) continue
    if (start > lastIndex) {
      segments.push({ type: 'text', value: text.slice(lastIndex, start) })
    }
    segments.push({ type: segType, value: expr })
    lastIndex = start + full.length
  }

  if (lastIndex < text.length) {
    segments.push({ type: 'text', value: text.slice(lastIndex) })
  }
  return segments.length ? segments : [{ type: 'text', value: text }]
}

function renderKatexHtml(latex: string, displayMode: boolean): string | null {
  const cleaned = latex.trim()
  if (!cleaned) return null
  // Guard: never let a long Chinese paragraph enter KaTeX and trigger red error output
  const cjkCount = (cleaned.match(/[\u4e00-\u9fff]/g) || []).length
  if (cjkCount >= 18 && !/\\text\{|\\mathrm\{/.test(cleaned)) {
    return null
  }
  try {
    return katex.renderToString(cleaned, {
      displayMode,
      throwOnError: true,
      strict: 'ignore',
      trust: false,
      output: 'htmlAndMathml',
    })
  } catch {
    // Retry once without `\tag{...}` (which is illegal in inline mode or inside certain environments)
    const withoutTag = cleaned.replace(/\\tag\{[^}]*\}/g, '').trim()
    if (withoutTag && withoutTag !== cleaned) {
      try {
        return katex.renderToString(withoutTag, {
          displayMode,
          throwOnError: true,
          strict: 'ignore',
          trust: false,
          output: 'htmlAndMathml',
        })
      } catch {
        // Fall through to non-red graceful fallback below
      }
    }
    return null
  }
}

export function MathInline({ latex }: { latex: string }) {
  const html = renderKatexHtml(latex, false)
  if (!html) {
    return <span className="math-fallback-inline">{latex}</span>
  }
  return <span className="math-inline" dangerouslySetInnerHTML={{ __html: html }} />
}

export function MathBlock({ latex }: { latex: string }) {
  const html = renderKatexHtml(latex, true)
  if (!html) {
    return (
      <div className="math-display-block math-fallback-block" role="region" aria-label="数学公式">
        <code>{latex}</code>
      </div>
    )
  }
  return (
    <div
      className="math-display-block"
      role="region"
      aria-label="数学公式，可横向滚动"
      tabIndex={0}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  )
}

import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import {
  BookOpen,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  FileCode2,
  GitBranch,
  LoaderCircle,
  Maximize2,
  Minimize2,
  Pencil,
  RefreshCw,
  RotateCcw,
  Sparkles,
  Table2,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'
import { api } from '../lib/api'
import {
  useVizTypography,
  type VizChordLayers,
  type VizHaloMode,
} from '../lib/vizTypography'
import { useAppStore } from '../store'
import type {
  DocumentItem,
  ResearchProject,
  TopicChordDiagramData,
  TopicChordLink,
  TopicChordTerm,
  TopicChordTopic,
} from '../types'
import { CiteSpaceClusterTableModal, type CiteSpaceClusterRow } from './CiteSpaceClusterTableModal'
import { CorpusFilterSection } from './CorpusFilterSection'
import { SnapshotStatusBar } from './SnapshotStatusBar'
import { GraphInsightPanel } from './GraphInsightPanel'
import { VizTypographyPanel } from './VizTypographyPanel'

interface ChordTransform {
  zoom: number
  panX: number
  panY: number
}

const DEFAULT_CHORD_TRANSFORM: ChordTransform = { zoom: 1, panX: 0, panY: 0 }
const MIN_CHORD_ZOOM = 0.55
const MAX_CHORD_ZOOM = 3.2

/**
 * Interactive hover-wheel zoom & drag-pan wrapper for a single chord SVG.
 * Uses native `{ passive: false }` wheel listener so hovering inside the chord disc
 * exclusively zooms the chord without scrolling the outer page, while moving outside
 * restores normal vertical page scrolling seamlessly.
 */
function ChordZoomStage({
  transform,
  viewHalf,
  onChange,
  onReset,
  children,
}: {
  transform: ChordTransform
  viewHalf: number
  onChange: (updater: (prev: ChordTransform) => ChordTransform) => void
  onReset: () => void
  children: ReactNode
}) {
  const wrapRef = useRef<HTMLDivElement | null>(null)
  const dragRef = useRef<{
    active: boolean
    moved: boolean
    startX: number
    startY: number
    origPanX: number
    origPanY: number
  }>({ active: false, moved: false, startX: 0, startY: 0, origPanX: 0, origPanY: 0 })
  const [dragging, setDragging] = useState(false)

  useEffect(() => {
    const el = wrapRef.current
    if (!el) return
    const onWheel = (event: WheelEvent) => {
      event.preventDefault()
      event.stopPropagation()
      const factor = event.deltaY < 0 ? 1.13 : 0.885
      onChange((prev) => {
        const nextZoom = Math.min(MAX_CHORD_ZOOM, Math.max(MIN_CHORD_ZOOM, prev.zoom * factor))
        if (Math.abs(nextZoom - 1) < 0.03 && prev.panX === 0 && prev.panY === 0) {
          return { zoom: 1, panX: 0, panY: 0 }
        }
        return { ...prev, zoom: nextZoom }
      })
    }
    el.addEventListener('wheel', onWheel, { passive: false })
    return () => el.removeEventListener('wheel', onWheel)
  }, [onChange])

  const handlePointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return
    dragRef.current = {
      active: true,
      moved: false,
      startX: event.clientX,
      startY: event.clientY,
      origPanX: transform.panX,
      origPanY: transform.panY,
    }
  }

  const handlePointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const d = dragRef.current
    if (!d.active) return
    const dxPx = event.clientX - d.startX
    const dyPx = event.clientY - d.startY
    if (!d.moved && Math.hypot(dxPx, dyPx) < 4) return
    if (!d.moved) {
      d.moved = true
      setDragging(true)
    }
    const el = wrapRef.current
    if (!el) return
    const rect = el.getBoundingClientRect()
    const boxSize = Math.max(1, Math.min(rect.width, rect.height))
    const svgUnitsPerPx = (viewHalf * 2) / Math.max(0.2, transform.zoom) / boxSize
    const maxPan = viewHalf * 1.15
    const nextPanX = Math.max(-maxPan, Math.min(maxPan, d.origPanX + dxPx * svgUnitsPerPx))
    const nextPanY = Math.max(-maxPan, Math.min(maxPan, d.origPanY + dyPx * svgUnitsPerPx))
    onChange((prev) => ({ ...prev, panX: nextPanX, panY: nextPanY }))
  }

  const endDrag = () => {
    dragRef.current.active = false
    setDragging(false)
  }

  return (
    <div
      ref={wrapRef}
      className={`chord-svg-wrap ${dragging ? 'is-dragging' : ''} ${transform.zoom > 1.02 || transform.panX !== 0 || transform.panY !== 0 ? 'is-zoomed' : ''}`}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={endDrag}
      onPointerLeave={endDrag}
      onPointerCancel={endDrag}
      onDoubleClick={(e) => {
        if (e.target === e.currentTarget || (e.target as HTMLElement).tagName.toLowerCase() === 'svg') {
          onReset()
        }
      }}
      title="鼠标悬停圆盘内滚轮缩放 · 拖拽平移 · 双击复位"
    >
      {children}
    </div>
  )
}

interface Props {
  workspaceId: string
  workspaceName: string
  documents: DocumentItem[]
  projects?: ResearchProject[]
  onOpenDocument: (doc: DocumentItem) => void
  onNotify: (item: { type: 'success' | 'error' | 'info'; message: string }) => void
}

type MethodKey = 'lda' | 'louvain' | 'semantic'
type MetricKey = 'co_count' | 'salton_cosine' | 'jaccard'
type PaletteKey = 'morandi' | 'prism' | 'journal'
type LabelMode = 'tangent' | 'radial'
type NamingMode = 'llr' | 'semantic'

const CHORD_PALETTES: Record<PaletteKey, { label: string; colors: string[] }> = {
  morandi: {
    label: '论文柔彩 (原图同款)',
    colors: [
      '#d99b91',
      '#b48fa8',
      '#9eb896',
      '#e3c68d',
      '#92bdd9',
      '#c9a2b6',
      '#8fb8aa',
      '#e0b296',
      '#a4a3cb',
      '#c2c693',
      '#8ab4bf',
      '#d49fad',
      '#b8a88c',
      '#8bb2cc',
      '#cc9f8e',
      '#a6b6d2',
      '#b5c4a1',
      '#d8b6c4',
      '#98c2c7',
      '#d6bd98',
      '#b09cb8',
      '#9cb59c',
      '#cfa29a',
      '#96aec7',
    ],
  },
  prism: {
    label: 'ZIXO 柔光虹彩',
    colors: [
      '#c9b38c',
      '#89b9e6',
      '#d89cb0',
      '#88c2bc',
      '#b29cd8',
      '#e0b191',
      '#99a8c9',
      '#9fc29b',
      '#cfa596',
      '#8eb6cc',
      '#c5a2c4',
      '#b8be95',
      '#93b8b0',
      '#d6b38f',
      '#9ca5cc',
      '#cc9b9c',
    ],
  },
  journal: {
    label: 'Nature 经典高对比',
    colors: [
      '#e64b35',
      '#4dbbd5',
      '#00a087',
      '#3c5488',
      '#f39b7f',
      '#8491b4',
      '#91d1c2',
      '#dc0000',
      '#7e6148',
      '#b09c85',
      '#2a7b9b',
      '#d98a2b',
      '#6c5ce7',
      '#00b894',
      '#e17055',
      '#0984e3',
    ],
  },
}

interface ArcGeom {
  term: TopicChordTerm
  index: number
  color: string
  startAngle: number
  endAngle: number
  midAngle: number
  path: string
}

interface RibbonGeom {
  id: string
  link: TopicChordLink
  sourceTerm: TopicChordTerm
  targetTerm: TopicChordTerm
  sourceColor: string
  targetColor: string
  gradId: string
  x1: number
  y1: number
  x2: number
  y2: number
  path: string
  metricValue: number
}

interface ChordGeometry {
  arcs: ArcGeom[]
  ribbons: RibbonGeom[]
  innerR: number
  outerR: number
  chordR: number
  labelR: number
}

function polarToCartesian(r: number, angle: number): [number, number] {
  return [r * Math.cos(angle), r * Math.sin(angle)]
}

function describeArcSector(innerR: number, outerR: number, startAngle: number, endAngle: number): string {
  const span = Math.max(0.002, endAngle - startAngle)
  const largeArc = span > Math.PI ? 1 : 0
  const [ox0, oy0] = polarToCartesian(outerR, startAngle)
  const [ox1, oy1] = polarToCartesian(outerR, endAngle)
  const [ix1, iy1] = polarToCartesian(innerR, endAngle)
  const [ix0, iy0] = polarToCartesian(innerR, startAngle)
  return (
    `M ${ox0.toFixed(2)} ${oy0.toFixed(2)} ` +
    `A ${outerR.toFixed(2)} ${outerR.toFixed(2)} 0 ${largeArc} 1 ${ox1.toFixed(2)} ${oy1.toFixed(2)} ` +
    `L ${ix1.toFixed(2)} ${iy1.toFixed(2)} ` +
    `A ${innerR.toFixed(2)} ${innerR.toFixed(2)} 0 ${largeArc} 0 ${ix0.toFixed(2)} ${iy0.toFixed(2)} Z`
  )
}

function describeChordRibbon(
  r: number,
  a0: number,
  a1: number,
  b0: number,
  b1: number,
): string {
  const [ax0, ay0] = polarToCartesian(r, a0)
  const [ax1, ay1] = polarToCartesian(r, a1)
  const [bx0, by0] = polarToCartesian(r, b0)
  const [bx1, by1] = polarToCartesian(r, b1)
  const largeA = a1 - a0 > Math.PI ? 1 : 0
  const largeB = b1 - b0 > Math.PI ? 1 : 0
  return (
    `M ${ax0.toFixed(2)} ${ay0.toFixed(2)} ` +
    `A ${r.toFixed(2)} ${r.toFixed(2)} 0 ${largeA} 1 ${ax1.toFixed(2)} ${ay1.toFixed(2)} ` +
    `Q 0 0 ${bx0.toFixed(2)} ${by0.toFixed(2)} ` +
    `A ${r.toFixed(2)} ${r.toFixed(2)} 0 ${largeB} 1 ${bx1.toFixed(2)} ${by1.toFixed(2)} ` +
    `Q 0 0 ${ax0.toFixed(2)} ${ay0.toFixed(2)} Z`
  )
}

function metricOfLink(link: TopicChordLink, metric: MetricKey): number {
  if (metric === 'salton_cosine') return Math.max(0.01, link.salton_cosine)
  if (metric === 'jaccard') return Math.max(0.01, link.jaccard)
  return Math.max(0.5, link.co_count)
}

function truncateRingLabel(text: string, maxChars: number): string {
  const clean = text.trim()
  if (clean.length <= maxChars) return clean
  return `${clean.slice(0, maxChars - 1)}…`
}

interface ArcLabelPlacement {
  arcIndex: number
  text: string
  visible: boolean
  isCore: boolean
  fontSize: number
  mode: 'radial' | 'tangent'
  x: number
  y: number
  rotationDeg: number
  textAnchor: 'start' | 'middle' | 'end'
  leaderPoints: string | null // SVG polyline points when nudged or radial tick
}

interface RibbonLabelPlacement {
  ribbonId: string
  text: string
  x: number
  y: number
}

function resolveCoreTermIds(arcs: ArcGeom[]): Set<string> {
  const n = arcs.length
  if (n <= 3) return new Set(arcs.map((a) => a.term.id))
  const coreCount = Math.max(3, Math.ceil(n * 0.4))
  const ranked = [...arcs].sort(
    (a, b) =>
      (b.term.weighted_degree || b.term.frequency) - (a.term.weighted_degree || a.term.frequency),
  )
  return new Set(ranked.slice(0, coreCount).map((a) => a.term.id))
}

function computeRibbonLabelPlacements(
  ribbons: RibbonGeom[],
  metric: MetricKey,
  fontSize: number,
  activeTermId: string | null,
  activeRibbonId: string | null,
): RibbonLabelPlacement[] {
  if (!ribbons.length) return []
  const prioritized = [...ribbons].sort((a, b) => {
    const score = (r: RibbonGeom) => {
      if (activeRibbonId && r.id === activeRibbonId) return 10000
      if (activeTermId && (r.link.source === activeTermId || r.link.target === activeTermId)) {
        return 5000 + r.metricValue * 10
      }
      return r.metricValue
    }
    return score(b) - score(a)
  })
  const placed: Array<{ x0: number; y0: number; x1: number; y1: number }> = []
  const out: RibbonLabelPlacement[] = []
  const maxLabels = activeTermId || activeRibbonId ? 12 : 8
  for (const rib of prioritized) {
    if (out.length >= maxLabels) break
    if (
      (activeTermId || activeRibbonId) &&
      rib.id !== activeRibbonId &&
      rib.link.source !== activeTermId &&
      rib.link.target !== activeTermId
    ) {
      continue
    }
    // Midpoint of quadratic ribbon curving through origin (0, 0) -> 0.25*P0 + 0.5*0 + 0.25*P1
    const mx = 0.32 * rib.x1 + 0.32 * rib.x2
    const my = 0.32 * rib.y1 + 0.32 * rib.y2
    const text =
      metric === 'co_count'
        ? `${rib.link.co_count}`
        : metric === 'salton_cosine'
          ? rib.link.salton_cosine.toFixed(2)
          : rib.link.jaccard.toFixed(2)
    const bw = Math.max(14, text.length * fontSize * 0.72 + 6)
    const bh = Math.max(10, fontSize + 4)
    const box = { x0: mx - bw * 0.5, y0: my - bh * 0.5, x1: mx + bw * 0.5, y1: my + bh * 0.5 }
    if (placed.some((b) => !(box.x1 + 2 < b.x0 || box.x0 - 2 > b.x1 || box.y1 + 2 < b.y0 || box.y0 - 2 > b.y1))) {
      continue
    }
    placed.push(box)
    out.push({ ribbonId: rib.id, text, x: mx, y: my })
  }
  return out
}

function estimateTextPx(text: string, fontSize: number): number {
  let units = 0
  for (const ch of text) {
    units += /[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]/.test(ch) ? 1.02 : 0.62
  }
  return units * fontSize
}

/**
 * Guaranteed collision-free circular label placement with hierarchical Core/Minor sizing & visibility:
 * - Only visible arcs reserve angular slots, giving remaining visible terms extra breathing room.
 * - Supports sizes down to 4.5px without artificial floor clamping.
 */
function computeChordLabelPlacements(
  arcs: ArcGeom[],
  outerR: number,
  labelR: number,
  labelMode: LabelMode,
  chordTypo: VizChordLayers,
  masterVisible: boolean,
  scaleFactor: number,
  maxChars: number,
): ArcLabelPlacement[] {
  const n = arcs.length
  if (!n) return []

  const TWO_PI = Math.PI * 2
  const coreIds = resolveCoreTermIds(arcs)
  const texts = arcs.map((a) => truncateRingLabel(a.term.term, maxChars))
  const isCoreList = arcs.map((a) => coreIds.has(a.term.id))
  const visibleList = arcs.map((_, i) =>
    masterVisible && (isCoreList[i] ? chordTypo.coreTerm.visible : chordTypo.minorTerm.visible),
  )
  const sizeList = arcs.map((_, i) => {
    const raw = isCoreList[i] ? chordTypo.coreTerm.size : chordTypo.minorTerm.size
    return Math.max(4, raw * scaleFactor)
  })

  // Decide which visible arcs use radial placement (all in 'radial' mode; narrow arcs in 'tangent' mode)
  const useRadial: boolean[] = arcs.map((arc, i) => {
    if (!visibleList[i]) return false
    if (labelMode === 'radial') return true
    const arcLenPx = (arc.endAngle - arc.startAngle) * (labelR + 4)
    const textW = estimateTextPx(texts[i], sizeList[i])
    return arcLenPx < textW + 10
  })

  // Collect visible radial indices in circular order and relax their angles to prevent ANY collision
  const radialIndices: number[] = []
  for (let i = 0; i < n; i += 1) {
    if (visibleList[i] && useRadial[i]) radialIndices.push(i)
  }

  const relaxedAngles = arcs.map((a) => a.midAngle)
  const rCount = radialIndices.length
  if (rCount >= 2) {
    const radialBaseR = labelR + 10
    const avgVisibleFont =
      radialIndices.reduce((s, idx) => s + sizeList[idx], 0) / Math.max(1, rCount)
    const desiredGap = (avgVisibleFont * 1.52) / radialBaseR
    const maxSafeGap = (TWO_PI / Math.max(rCount, 1)) * 0.94
    const minGap = Math.min(desiredGap, maxSafeGap)

    const baseTheta = relaxedAngles[radialIndices[0]]
    const unwrapped = radialIndices.map((idx) => {
      let a = relaxedAngles[idx]
      while (a < baseTheta) a += TWO_PI
      return a
    })

    const orig = [...unwrapped]
    for (let iter = 0; iter < 48; iter += 1) {
      let moved = false
      for (let k = 0; k < rCount; k += 1) {
        const nextK = (k + 1) % rCount
        const aCur = unwrapped[k]
        const aNext = nextK === 0 ? unwrapped[0] + TWO_PI : unwrapped[nextK]
        const gap = aNext - aCur
        if (gap < minGap) {
          const push = (minGap - gap) * 0.52
          unwrapped[k] -= push
          if (nextK === 0) unwrapped[0] += push
          else unwrapped[nextK] += push
          moved = true
        }
      }
      for (let k = 0; k < rCount; k += 1) {
        unwrapped[k] += (orig[k] - unwrapped[k]) * 0.04
      }
      if (!moved && iter > 6) break
    }

    for (let k = 0; k < rCount; k += 1) {
      let a = unwrapped[k]
      while (a > Math.PI) a -= TWO_PI
      while (a <= -Math.PI) a += TWO_PI
      relaxedAngles[radialIndices[k]] = a
    }
  }

  return arcs.map((arc, i) => {
    const text = texts[i]
    const visible = visibleList[i]
    const isCore = isCoreList[i]
    const fontSize = sizeList[i]
    if (!visible) {
      return {
        arcIndex: i,
        text,
        visible: false,
        isCore,
        fontSize,
        mode: 'radial',
        x: 0,
        y: 0,
        rotationDeg: 0,
        textAnchor: 'middle',
        leaderPoints: null,
      }
    }
    if (useRadial[i]) {
      const targetAngle = relaxedAngles[i]
      const nudged = Math.abs(targetAngle - arc.midAngle) > 0.015
      const textR = labelR + (nudged ? 15 : 8)
      const [lx, ly] = polarToCartesian(textR, targetAngle)
      const deg = (targetAngle * 180) / Math.PI
      const flip = deg > 90 || deg < -90
      const rot = flip ? deg + 180 : deg
      const anchor: 'start' | 'end' = flip ? 'end' : 'start'

      const [p0x, p0y] = polarToCartesian(outerR + 1.8, arc.midAngle)
      const [p1x, p1y] = polarToCartesian(outerR + (nudged ? 7.5 : 5.2), arc.midAngle)
      const [p2x, p2y] = polarToCartesian(textR - 3.2, targetAngle)
      const leaderPoints = nudged
        ? `${p0x.toFixed(1)},${p0y.toFixed(1)} ${p1x.toFixed(1)},${p1y.toFixed(1)} ${p2x.toFixed(1)},${p2y.toFixed(1)}`
        : `${p0x.toFixed(1)},${p0y.toFixed(1)} ${p2x.toFixed(1)},${p2y.toFixed(1)}`

      return {
        arcIndex: i,
        text,
        visible: true,
        isCore,
        fontSize,
        mode: 'radial',
        x: lx,
        y: ly,
        rotationDeg: rot,
        textAnchor: anchor,
        leaderPoints,
      }
    }

    // Wide arc tangent placement
    const deg = (arc.midAngle * 180) / Math.PI
    const [lx, ly] = polarToCartesian(labelR + 4, arc.midAngle)
    const normDeg = ((deg % 360) + 360) % 360
    const isBottom = normDeg > 15 && normDeg < 165
    const rot = isBottom ? deg - 90 : deg + 90
    return {
      arcIndex: i,
      text,
      visible: true,
      isCore,
      fontSize,
      mode: 'tangent',
      x: lx,
      y: ly,
      rotationDeg: rot,
      textAnchor: 'middle',
      leaderPoints: null,
    }
  })
}

function computeChordLayout(
  topic: TopicChordTopic,
  radius: number,
  metric: MetricKey,
  palette: string[],
  idPrefix: string,
): ChordGeometry {
  const terms = topic.terms
  const n = terms.length
  const outerR = radius
  const innerR = radius * 0.905
  const chordR = innerR - 2.2
  const labelR = outerR + 8

  if (!n) {
    return { arcs: [], ribbons: [], innerR, outerR, chordR, labelR }
  }

  const indexById = new Map<string, number>()
  terms.forEach((t, i) => indexById.set(t.id, i))

  // Build adjacency weight totals per term
  const adj: Array<Array<{ neighbor: number; weight: number; link: TopicChordLink }>> = Array.from(
    { length: n },
    () => [],
  )
  const totals = new Array<number>(n).fill(0)

  for (const link of topic.links) {
    const i = indexById.get(link.source)
    const j = indexById.get(link.target)
    if (i === undefined || j === undefined || i === j) continue
    const w = metricOfLink(link, metric)
    adj[i].push({ neighbor: j, weight: w, link })
    adj[j].push({ neighbor: i, weight: w, link })
    totals[i] += w
    totals[j] += w
  }

  // Gentle floor so minor arcs stay clearly readable instead of collapsing into 2px slivers
  const meanWeight = totals.reduce((s, v) => s + v, 0) / Math.max(1, n)
  const minSlice = Math.max(0.35, meanWeight * 0.24)
  const effectiveTotals = totals.map((v) => Math.max(v, minSlice))
  const grandTotal = effectiveTotals.reduce((s, v) => s + v, 0) || 1

  const padAngle = n <= 10 ? 0.048 : n <= 16 ? 0.036 : 0.026
  const usableAngle = Math.max(Math.PI, Math.PI * 2 - n * padAngle)

  const arcs: ArcGeom[] = []
  let cursor = -Math.PI / 2
  for (let i = 0; i < n; i += 1) {
    const span = (effectiveTotals[i] / grandTotal) * usableAngle
    const startAngle = cursor
    const endAngle = cursor + span
    const midAngle = (startAngle + endAngle) * 0.5
    const color = palette[i % palette.length]
    arcs.push({
      term: terms[i],
      index: i,
      color,
      startAngle,
      endAngle,
      midAngle,
      path: describeArcSector(innerR, outerR, startAngle, endAngle),
    })
    cursor = endAngle + padAngle
  }

  // Allocate non-overlapping sub-arcs along each sector sorted by angular neighbor order to minimize crossings
  const slotMap = new Map<string, [number, number]>()
  for (let i = 0; i < n; i += 1) {
    const arc = arcs[i]
    const list = [...adj[i]]
    // Sort neighbors in counter-clockwise angular order around the circle for minimal ribbon tangling
    list.sort((a, b) => {
      const da = (arcs[a.neighbor].midAngle - arc.midAngle + Math.PI * 2) % (Math.PI * 2)
      const db = (arcs[b.neighbor].midAngle - arc.midAngle + Math.PI * 2) % (Math.PI * 2)
      return db - da
    })
    const sumW = list.reduce((s, item) => s + item.weight, 0) || 1
    let subCursor = arc.startAngle
    const arcSpan = arc.endAngle - arc.startAngle
    for (const item of list) {
      const subSpan = (item.weight / sumW) * arcSpan
      slotMap.set(`${i}->${item.neighbor}`, [subCursor, subCursor + subSpan])
      subCursor += subSpan
    }
  }

  const ribbons: RibbonGeom[] = []
  const seenPairs = new Set<string>()
  for (const link of topic.links) {
    const i = indexById.get(link.source)
    const j = indexById.get(link.target)
    if (i === undefined || j === undefined || i === j) continue
    const key = i < j ? `${i}-${j}` : `${j}-${i}`
    if (seenPairs.has(key)) continue
    seenPairs.add(key)

    const slotA = slotMap.get(`${i}->${j}`)
    const slotB = slotMap.get(`${j}->${i}`)
    if (!slotA || !slotB) continue
    const [a0, a1] = slotA
    const [b0, b1] = slotB
    const [x1, y1] = polarToCartesian(chordR, (a0 + a1) * 0.5)
    const [x2, y2] = polarToCartesian(chordR, (b0 + b1) * 0.5)
    const gradId = `${idPrefix}-g-${i}-${j}`

    ribbons.push({
      id: `${topic.topic_id}:${link.source}:${link.target}`,
      link,
      sourceTerm: terms[i],
      targetTerm: terms[j],
      sourceColor: arcs[i].color,
      targetColor: arcs[j].color,
      gradId,
      x1,
      y1,
      x2,
      y2,
      path: describeChordRibbon(chordR, a0, a1, b0, b1),
      metricValue: metricOfLink(link, metric),
    })
  }

  // Render wider/stronger ribbons on top for clarity
  ribbons.sort((a, b) => a.metricValue - b.metricValue)

  return { arcs, ribbons, innerR, outerR, chordR, labelR }
}

function escapeXml(str: string): string {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;')
}

function buildExportSvgString(
  topics: TopicChordTopic[],
  customLabels: Record<number, string>,
  metric: MetricKey,
  palette: string[],
  labelMode: LabelMode,
  figureTitle: string,
  fontFamilySvg: string,
  chordTypo: VizChordLayers,
  masterVisible: boolean,
  haloMode: VizHaloMode,
  fontWeight: number,
): string {
  const count = topics.length
  const cols = count <= 3 ? count : count === 4 ? 2 : 3
  const rows = Math.ceil(count / cols)
  const cellW = 600
  const cellH = 600
  const padX = 40
  const topPad = 48
  const bottomPad = 70
  const totalW = cols * cellW + padX * 2
  const totalH = rows * cellH + topPad + bottomPad

  const defs: string[] = []
  const bodies: string[] = []
  const showTitle = masterVisible && chordTypo.topicTitle.visible
  const titleFontPx = chordTypo.topicTitle.size

  const maxTerms = Math.max(...topics.map((t) => t.terms.length), 10)
  topics.forEach((topic, idx) => {
    const col = idx % cols
    const row = Math.floor(idx / cols)
    const cx = padX + col * cellW + cellW / 2
    const cy = topPad + row * cellH + cellH / 2 - 20
    const scaleFactor = count === 1 ? 1.0 : 0.86 + 0.14 * (topic.terms.length / maxTerms)
    const r = 158 * scaleFactor
    const geom = computeChordLayout(topic, r, metric, palette, `exp-${idx}`)
    const placements = computeChordLabelPlacements(
      geom.arcs,
      geom.outerR,
      geom.labelR,
      labelMode,
      chordTypo,
      masterVisible,
      1.0,
      12,
    )
    const ribbonLabels =
      masterVisible && chordTypo.ribbonMetric.visible
        ? computeRibbonLabelPlacements(geom.ribbons, metric, chordTypo.ribbonMetric.size, null, null)
        : []

    for (const rib of geom.ribbons) {
      defs.push(
        `<linearGradient id="${rib.gradId}" gradientUnits="userSpaceOnUse" x1="${rib.x1.toFixed(1)}" y1="${rib.y1.toFixed(1)}" x2="${rib.x2.toFixed(1)}" y2="${rib.y2.toFixed(1)}">` +
          `<stop offset="0%" stop-color="${rib.sourceColor}" />` +
          `<stop offset="100%" stop-color="${rib.targetColor}" />` +
          `</linearGradient>`,
      )
    }

    const parts: string[] = []
    parts.push(`<g transform="translate(${cx.toFixed(1)}, ${cy.toFixed(1)})">`)
    for (const rib of geom.ribbons) {
      parts.push(`<path d="${rib.path}" fill="url(#${rib.gradId})" fill-opacity="0.45" />`)
    }
    for (let i = 0; i < geom.arcs.length; i += 1) {
      const arc = geom.arcs[i]
      const pl = placements[i]
      parts.push(
        `<path d="${arc.path}" fill="${arc.color}" stroke="#595e68" stroke-width="0.85" />`,
      )
      if (pl?.visible && pl.leaderPoints) {
        parts.push(
          `<polyline points="${pl.leaderPoints}" fill="none" stroke="#8c929e" stroke-width="0.75" stroke-linecap="round" stroke-linejoin="round" />`,
        )
      }
      if (pl?.visible) {
        const fw = pl.isCore ? Math.max(600, fontWeight) : fontWeight
        const haloAttr =
          haloMode !== 'none'
            ? ` paint-order="stroke" stroke="#ffffff" stroke-width="${Math.max(1.4, pl.fontSize * 0.26).toFixed(1)}"`
            : ''
        parts.push(
          `<text x="${pl.x.toFixed(1)}" y="${pl.y.toFixed(1)}" transform="rotate(${pl.rotationDeg.toFixed(1)} ${pl.x.toFixed(1)} ${pl.y.toFixed(1)})" ` +
            `text-anchor="${pl.textAnchor}" dominant-baseline="central" font-size="${pl.fontSize.toFixed(1)}" font-weight="${fw}" fill="#22262e"${haloAttr}>${escapeXml(pl.text)}</text>`,
        )
      }
    }
    for (const rl of ribbonLabels) {
      const rs = chordTypo.ribbonMetric.size
      const bw = Math.max(14, rl.text.length * rs * 0.72 + 6)
      const bh = Math.max(10, rs + 4)
      if (haloMode !== 'none') {
        parts.push(
          `<rect x="${(rl.x - bw * 0.5).toFixed(1)}" y="${(rl.y - bh * 0.5).toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="${(bh * 0.45).toFixed(1)}" fill="#ffffff" fill-opacity="0.88" stroke="#cbd5e1" stroke-width="0.6" />`,
        )
      }
      parts.push(
        `<text x="${rl.x.toFixed(1)}" y="${rl.y.toFixed(1)}" text-anchor="middle" dominant-baseline="central" font-size="${rs.toFixed(1)}" font-weight="600" fill="#334155">${escapeXml(rl.text)}</text>`,
      )
    }
    parts.push('</g>')

    if (showTitle) {
      const caption = `${topic.code} ${customLabels[topic.topic_id] || topic.label}`
      parts.push(
        `<text x="${cx.toFixed(1)}" y="${(topPad + row * cellH + cellH - 22).toFixed(1)}" ` +
          `text-anchor="middle" font-size="${titleFontPx.toFixed(1)}" font-weight="600" fill="#22262e">${escapeXml(caption)}</text>`,
      )
    }
    bodies.push(parts.join(''))
  })

  return (
    `<?xml version="1.0" encoding="UTF-8"?>\n` +
    `<svg xmlns="http://www.w3.org/2000/svg" width="${totalW}" height="${totalH}" viewBox="0 0 ${totalW} ${totalH}" ` +
    `style="font-family: ${escapeXml(fontFamilySvg)};">\n` +
    `<rect width="100%" height="100%" fill="#ffffff" />\n` +
    `<defs>${defs.join('')}</defs>\n` +
    `${bodies.join('\n')}\n` +
    (showTitle
      ? `<text x="${(totalW / 2).toFixed(1)}" y="${(totalH - 20).toFixed(1)}" text-anchor="middle" font-size="${(titleFontPx + 2.5).toFixed(1)}" font-weight="700" fill="#181b20">${escapeXml(figureTitle)}</text>\n`
      : '') +
    `</svg>`
  )
}

export function TopicChordView({
  workspaceId,
  workspaceName,
  documents,
  projects = [],
  onOpenDocument,
  onNotify,
}: Props) {
  const viewerId = useAppStore((s) => s.user?.id)
  const workspaceRole = useAppStore((s) => s.workspace?.role)

  const [result, setResult] = useState<{ scope: string; value: TopicChordDiagramData } | null>(null)
  const [loading, setLoading] = useState(false)
  const [aiNaming, setAiNaming] = useState(false)

  // Corpus scope
  const [selectedProjectId, setSelectedProjectId] = useState<string | null>(null)
  const [excludedDocIds, setExcludedDocIds] = useState<string[]>([])

  // Algorithm controls
  const [method, setMethod] = useState<MethodKey>('lda')
  const [numTopics, setNumTopics] = useState<number>(3)
  const [termsPerTopic, setTermsPerTopic] = useState<number>(14)
  const minFreq = 2
  const [minCooccurrence, setMinCooccurrence] = useState<number>(1)
  const [lambdaRelevance, setLambdaRelevance] = useState<number>(0.6)

  const sourceVersions = useMemo(
    () => documents.map((doc) => [doc.id, doc.updated_at, doc.status, doc.review_status, doc.project_id]).sort(),
    [documents],
  )
  const queryScope = JSON.stringify([workspaceId, viewerId, workspaceRole, sourceVersions, method, numTopics, termsPerTopic, minFreq, minCooccurrence, lambdaRelevance, selectedProjectId, excludedDocIds])
  const data = result?.scope === queryScope ? result.value : null
  const activeScopeRef = useRef<string | null>(queryScope)
  const requestSeqRef = useRef(0)
  useLayoutEffect(() => {
    activeScopeRef.current = queryScope
    return () => {
      activeScopeRef.current = null
      requestSeqRef.current += 1
    }
  }, [queryScope])

  // Per-topic hover-wheel zoom & drag-pan transforms
  const [zoomMap, setZoomMap] = useState<Record<number, ChordTransform>>({})

  const updateTopicTransform = useCallback(
    (topicId: number, updater: (prev: ChordTransform) => ChordTransform) => {
      setZoomMap((prev) => ({
        ...prev,
        [topicId]: updater(prev[topicId] || DEFAULT_CHORD_TRANSFORM),
      }))
    },
    [],
  )

  const resetTopicTransform = useCallback((topicId: number) => {
    setZoomMap((prev) => {
      if (!prev[topicId]) return prev
      const next = { ...prev }
      delete next[topicId]
      return next
    })
  }, [])

  // Visual & Typography controls (shared across all Literature Studio viz views)
  const {
    prefs: typo,
    updatePrefs: updateTypo,
    scaleBaseSize,
    resetPrefs: resetTypo,
    fontCss,
    fontSvg,
    weightNum,
  } = useVizTypography()
  const [metric, setMetric] = useState<MetricKey>('co_count')
  const [paletteKey, setPaletteKey] = useState<PaletteKey>('morandi')
  const [labelMode, setLabelMode] = useState<LabelMode>('radial')
  const [namingMode, setNamingMode] = useState<NamingMode>('semantic')
  const [focusedTopicId, setFocusedTopicId] = useState<number | null>(null)
  const [showClusterTable, setShowClusterTable] = useState(false)

  // Editable captions
  const [customLabels, setCustomLabels] = useState<Record<number, string>>({})
  const [editingTopicId, setEditingTopicId] = useState<number | null>(null)
  const [editingDraft, setEditingDraft] = useState('')

  // Hover & selection inspection
  const [hoveredKey, setHoveredKey] = useState<{ topicId: number; termId?: string; ribbonId?: string } | null>(null)
  const [selectedInspection, setSelectedInspection] = useState<
    | { kind: 'term'; topicId: number; term: TopicChordTerm }
    | { kind: 'link'; topicId: number; link: TopicChordLink; sourceTerm: TopicChordTerm; targetTerm: TopicChordTerm }
    | null
  >(null)

  const [methodOpen, setMethodOpen] = useState(false)
  const [copiedMethod, setCopiedMethod] = useState(false)


  const scopedDocs = useMemo(
    () => documents.filter((d) => !selectedProjectId || d.project_id === selectedProjectId),
    [documents, selectedProjectId],
  )
  const effectiveExcluded = useMemo(() => {
    const validIds = new Set(scopedDocs.map((d) => d.id))
    return excludedDocIds.filter((id) => validIds.has(id))
  }, [excludedDocIds, scopedDocs])

  const docMap = useMemo(() => {
    const m = new Map<string, DocumentItem>()
    for (const d of documents) m.set(d.id, d)
    return m
  }, [documents])

  const inFlightRef = useRef(false)
  const hasDataRef = useRef(false)
  hasDataRef.current = Boolean(data)

  const fetchChordData = useCallback(
    async (options: { useSaved?: boolean; refresh?: boolean; silent?: boolean } = {}) => {
      if (!workspaceId || activeScopeRef.current !== queryScope) return
      const seq = ++requestSeqRef.current
      inFlightRef.current = true
      setAiNaming(false)
      if (!options.silent) {
        setSelectedInspection(null)
        setResult(null)
        setLoading(true)
      }
      try {
        const res = await api.literatureTopicChord(workspaceId, {
          method,
          numTopics,
          termsPerTopic,
          minFreq,
          minCooccurrence,
          lambdaRelevance,
          useLlmNaming: false,
          projectId: selectedProjectId || null,
          excludeDocIds: effectiveExcluded,
          useSaved: options.useSaved,
          refresh: options.refresh,
        })
        if (seq !== requestSeqRef.current) return
        setResult({ scope: queryScope, value: res })
        if (focusedTopicId !== null && !res.topics.some((t) => t.topic_id === focusedTopicId)) {
          setFocusedTopicId(null)
        }
      } catch (err) {
        if (seq !== requestSeqRef.current) return
        if (!options.silent) {
          onNotify({
            type: 'error',
            message: err instanceof Error ? err.message : '主题共现弦图计算失败',
          })
        }
      } finally {
        if (seq === requestSeqRef.current) {
          inFlightRef.current = false
          setLoading(false)
        }
      }
    },
    [
      effectiveExcluded,
      focusedTopicId,
      lambdaRelevance,
      method,
      minCooccurrence,
      minFreq,
      numTopics,
      onNotify,
      selectedProjectId,
      termsPerTopic,
      queryScope,
      workspaceId,
    ],
  )

  // Fast lightweight AI title polish (~1-2s, never recomputes LDA/DB!)
  const handlePolishTitles = useCallback(async () => {
    if (!workspaceId || !data?.topics.length) return
    const seq = requestSeqRef.current
    setAiNaming(true)
    try {
      const res = await api.polishTopicChordTitles(workspaceId, {
        topics: data.topics.map((t) => ({
          topic_id: t.topic_id,
          keywords: t.top_keywords.length ? t.top_keywords : t.terms.slice(0, 8).map((x) => x.term),
        })),
        project_id: selectedProjectId || null,
        exclude_doc_ids: effectiveExcluded,
      })
      if (seq !== requestSeqRef.current) return
      const titles = res.titles || {}
      if (Object.keys(titles).length === 0) {
        onNotify({ type: 'info', message: '未生成新的 AI 润色标题，已保留当前主题名' })
        return
      }
      setCustomLabels({})
      setNamingMode('semantic')
      setResult((current) => {
        if (!current || current.value !== data) return current
        const prev = current.value
        const next: TopicChordDiagramData = {
          ...prev,
          topics: prev.topics.map((t) =>
            titles[String(t.topic_id)] ? { ...t, label: titles[String(t.topic_id)] } : t,
          ),
          snapshot: prev.snapshot
            ? {
                ...prev.snapshot,
                snapshot_updated_at: res.snapshot_updated_at || prev.snapshot.snapshot_updated_at,
              }
            : prev.snapshot,
        }
        return { scope: queryScope, value: next }
      })
      onNotify({ type: 'success', message: '已完成 AI 学术主题名润色并保存快照' })
    } catch (err) {
      if (seq !== requestSeqRef.current) return
      setResult(null)
      onNotify({
        type: 'error',
        message: err instanceof Error ? err.message : 'AI 主题名润色失败',
      })
    } finally {
      if (seq === requestSeqRef.current) setAiNaming(false)
    }
  }, [data, effectiveExcluded, onNotify, queryScope, selectedProjectId, workspaceId])

  useEffect(() => {
    const timer = window.setTimeout(() => void fetchChordData({ useSaved: true }), 120)
    const onFocus = () => {
      if (inFlightRef.current) return
      void fetchChordData({ useSaved: true, silent: hasDataRef.current })
    }
    window.addEventListener('focus', onFocus)
    return () => {
      window.clearTimeout(timer)
      window.removeEventListener('focus', onFocus)
    }
    // The scope identifies the inputs to the current request.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [queryScope])

  const paletteColors = CHORD_PALETTES[paletteKey].colors
  const visibleTopics = useMemo(() => {
    if (!data?.topics.length) return []
    if (focusedTopicId !== null) {
      const found = data.topics.find((t) => t.topic_id === focusedTopicId)
      return found ? [found] : data.topics
    }
    return data.topics
  }, [data, focusedTopicId])

  const maxTermCount = useMemo(
    () => Math.max(...(data?.topics.map((t) => t.terms.length) || [10]), 10),
    [data],
  )

  const activeScopeName = useMemo(() => {
    if (selectedProjectId) {
      const p = projects.find((pr) => pr.id === selectedProjectId)
      if (p) return p.name
    }
    return workspaceName || '文献语料'
  }, [projects, selectedProjectId, workspaceName])

  const figureTitle = `${activeScopeName} · ${data?.topics.length || numTopics}类主题政策特征词共现弦图`

  const resolveTopicTitle = useCallback(
    (topic: TopicChordTopic) => {
      if (customLabels[topic.topic_id]) return customLabels[topic.topic_id]
      if (namingMode === 'llr' && topic.llr_label) return topic.llr_label
      return topic.label
    },
    [customLabels, namingMode],
  )

  const resolvedLabelsMap = useMemo(() => {
    const m: Record<number, string> = {}
    if (data?.topics) {
      for (const t of data.topics) m[t.topic_id] = resolveTopicTitle(t)
    }
    return m
  }, [data, resolveTopicTitle])

  const clusterTableRows = useMemo<CiteSpaceClusterRow[]>(() => {
    if (!data?.topics.length) return []
    return data.topics.map((t) => ({
      clusterId: t.topic_id,
      code: t.code,
      size: t.terms.length,
      docCount: t.doc_count,
      silhouette: t.silhouette ?? null,
      meanYear: t.mean_year ?? null,
      llrLabel: t.llr_label || `#${t.topic_id} ${t.top_keywords[0] || t.label}`,
      displayLabel: resolveTopicTitle(t),
      topLlrTerms: t.top_llr_terms || [],
      fallbackTerms: t.top_keywords || [],
    }))
  }, [data, resolveTopicTitle])

  function startEditLabel(topic: TopicChordTopic) {
    setEditingTopicId(topic.topic_id)
    setEditingDraft(resolveTopicTitle(topic))
  }

  function commitEditLabel(topicId: number) {
    const trimmed = editingDraft.trim()
    if (trimmed) {
      setCustomLabels((prev) => ({ ...prev, [topicId]: trimmed }))
    }
    setEditingTopicId(null)
  }

  function handleExportSvg() {
    if (!data?.topics.length) return
    const svg = buildExportSvgString(
      visibleTopics,
      resolvedLabelsMap,
      metric,
      paletteColors,
      labelMode,
      figureTitle,
      fontSvg,
      typo.chord,
      typo.masterVisible,
      typo.haloMode,
      weightNum,
    )
    const blob = new Blob([svg], { type: 'image/svg+xml;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `${activeScopeName}-主题特征词共现弦图-${method.toUpperCase()}.svg`
    a.click()
    URL.revokeObjectURL(url)
    onNotify({ type: 'success', message: '已导出出版级矢量 SVG（含学术子图编号与图题）' })
  }

  function handleExportPng() {
    if (!data?.topics.length) return
    const svg = buildExportSvgString(
      visibleTopics,
      resolvedLabelsMap,
      metric,
      paletteColors,
      labelMode,
      figureTitle,
      fontSvg,
      typo.chord,
      typo.masterVisible,
      typo.haloMode,
      weightNum,
    )
    const parser = new DOMParser()
    const svgDoc = parser.parseFromString(svg, 'image/svg+xml')
    const svgEl = svgDoc.documentElement
    const w = Number(svgEl.getAttribute('width') || 1600)
    const h = Number(svgEl.getAttribute('height') || 640)
    const scale = 2.5 // ~300 DPI print clarity
    const blob = new Blob([svg], { type: 'image/svg+xml;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const img = new Image()
    img.onload = () => {
      const canvas = document.createElement('canvas')
      canvas.width = Math.round(w * scale)
      canvas.height = Math.round(h * scale)
      const ctx = canvas.getContext('2d')
      if (ctx) {
        ctx.fillStyle = '#ffffff'
        ctx.fillRect(0, 0, canvas.width, canvas.height)
        ctx.scale(scale, scale)
        ctx.drawImage(img, 0, 0)
        canvas.toBlob((pngBlob) => {
          if (!pngBlob) return
          const dlUrl = URL.createObjectURL(pngBlob)
          const a = document.createElement('a')
          a.href = dlUrl
          a.download = `${activeScopeName}-主题特征词共现弦图-300DPI.png`
          a.click()
          URL.revokeObjectURL(dlUrl)
          onNotify({ type: 'success', message: '已导出 300 DPI 高清论文 PNG 图像' })
        }, 'image/png')
      }
      URL.revokeObjectURL(url)
    }
    img.onerror = () => {
      URL.revokeObjectURL(url)
      onNotify({ type: 'error', message: 'PNG 渲染失败，请尝试导出矢量 SVG' })
    }
    img.src = url
  }

  async function handleCopyMethod() {
    if (!data?.meta.algorithm_summary) return
    try {
      await navigator.clipboard.writeText(data.meta.algorithm_summary)
      setCopiedMethod(true)
      window.setTimeout(() => setCopiedMethod(false), 1800)
    } catch {
      onNotify({ type: 'error', message: '无法写入剪贴板' })
    }
  }

  const inspectedTopic = useMemo(() => {
    if (!selectedInspection || !data) return null
    return data.topics.find((t) => t.topic_id === selectedInspection.topicId) || null
  }, [data, selectedInspection])

  const inspectedTermPartners = useMemo(() => {
    if (!selectedInspection || selectedInspection.kind !== 'term' || !inspectedTopic) return []
    const tid = selectedInspection.term.id
    const termLookup = new Map(inspectedTopic.terms.map((t) => [t.id, t]))
    return inspectedTopic.links
      .filter((l) => l.source === tid || l.target === tid)
      .map((l) => {
        const otherId = l.source === tid ? l.target : l.source
        return { link: l, partner: termLookup.get(otherId) }
      })
      .filter((x): x is { link: TopicChordLink; partner: TopicChordTerm } => Boolean(x.partner))
      .sort((a, b) => b.link.co_count - a.link.co_count)
  }, [inspectedTopic, selectedInspection])

  return (
    <div className="cooc-studio chord-studio">
      {/* Left Precision Parameter Sidebar */}
      <aside className="kg-sidebar chord-sidebar">
        {/* Algorithm Switcher Pill: LDA vs Louvain */}
        <div className="kg-mode-pill" role="tablist" aria-label="主题划分算法切换">
          <button
            type="button"
            role="tab"
            aria-selected={method === 'semantic'}
            className={method === 'semantic' ? 'active' : ''}
            onClick={() => setMethod('semantic')}
            title="基于 bge-m3 跨语种语义向量聚类，自然聚合中英文同主题文献"
          >
            <Sparkles size={12} />
            语义向量
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={method === 'lda'}
            className={method === 'lda' ? 'active' : ''}
            onClick={() => setMethod('lda')}
          >
            <Sparkles size={12} />
            LDA 主题
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={method === 'louvain'}
            className={method === 'louvain' ? 'active' : ''}
            onClick={() => setMethod('louvain')}
          >
            <GitBranch size={12} />
            Louvain
          </button>
        </div>

        {/* Academic Evaluation Metrics Strip (CiteSpace Q / Silhouette S / Perplexity) */}
        <div className="kg-sci-strip">
          <div>
            <b>{data?.meta.topic_count ?? 0}</b>
            <span>主题数 K</span>
          </div>
          <div title="CiteSpace 加权平均轮廓值 S（S>0.5 合理，S>0.7 高信度）">
            <b>{data?.meta.weighted_silhouette != null ? data.meta.weighted_silhouette.toFixed(3) : '—'}</b>
            <span>轮廓值 S</span>
          </div>
          {method === 'lda' ? (
            <>
              <div title="LDA 语料困惑度（越低拟合越好）">
                <b>{data?.meta.perplexity != null ? data.meta.perplexity.toFixed(1) : '—'}</b>
                <span>困惑度</span>
              </div>
              <div title="UMass 语义一致性 (Mimno et al., 2011)">
                <b>{data?.meta.coherence_umass != null ? data.meta.coherence_umass.toFixed(2) : '—'}</b>
                <span>一致性</span>
              </div>
            </>
          ) : (
            <>
              <div title="Louvain 模块度 Q（Q>0.3 聚类结构显著）">
                <b>{data?.meta.modularity_q != null ? data.meta.modularity_q.toFixed(3) : '—'}</b>
                <span>模块度 Q</span>
              </div>
              <div>
                <b>{data?.meta.total_docs ?? 0}</b>
                <span>覆盖文献</span>
              </div>
            </>
          )}
        </div>

        <SnapshotStatusBar
          snapshot={data?.snapshot}
          loading={loading}
          onRefresh={() => void fetchChordData({ refresh: true })}
          refreshLabel="更新弦图"
        />

        <div className="kg-sidebar-scroll">
          <GraphInsightPanel
            workspaceId={workspaceId}
            viewType="topic_chord"
            projectId={selectedProjectId}
            excludeDocIds={excludedDocIds}
            method={method}
            numTopics={numTopics}
            disabled={!data || data.topics.length === 0}
            onNotify={onNotify}
          />

          {/* Corpus Scope & Per-Document Filter */}
        <CorpusFilterSection
          documents={documents}
          projects={projects}
          projectId={selectedProjectId}
          onProjectChange={setSelectedProjectId}
          excludeDocIds={excludedDocIds}
          onExcludeChange={setExcludedDocIds}
        />

        {/* Sliders */}
        <div className="kg-core-slider">
          <div className="chord-slider-head">
            <span>主题划分数量 (K)</span>
            <b>{numTopics} 类</b>
          </div>
          <input
            type="range"
            min={2}
            max={6}
            step={1}
            value={numTopics}
            onChange={(e) => setNumTopics(Number(e.target.value))}
          />

          <div className="chord-slider-head" style={{ marginTop: 8 }}>
            <span>单主题特征词数</span>
            <b>{termsPerTopic} 词</b>
          </div>
          <input
            type="range"
            min={6}
            max={22}
            step={1}
            value={termsPerTopic}
            onChange={(e) => setTermsPerTopic(Number(e.target.value))}
          />

          <div className="chord-slider-head" style={{ marginTop: 8 }}>
            <span>最小共现频次</span>
            <b>≥ {minCooccurrence}</b>
          </div>
          <input
            type="range"
            min={1}
            max={8}
            step={1}
            value={minCooccurrence}
            onChange={(e) => setMinCooccurrence(Number(e.target.value))}
          />

          {method === 'lda' && (
            <>
              <div className="chord-slider-head" style={{ marginTop: 8 }}>
                <span>LDAvis 相关性 λ</span>
                <b>{lambdaRelevance.toFixed(2)}</b>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={lambdaRelevance}
                onChange={(e) => setLambdaRelevance(Number(e.target.value))}
              />
              <small className="chord-slider-hint">
                λ 越小越凸显主题独占词，越大越偏向高频词
              </small>
            </>
          )}
        </div>

        {/* Link Weight, Naming & Label Layout */}
        <div className="kg-core-slider chord-select-card">
          <label className="chord-field">
            <span>聚类命名算法</span>
            <select
              value={namingMode}
              onChange={(e) => {
                setNamingMode(e.target.value as NamingMode)
                setCustomLabels({})
              }}
            >
              <option value="semantic">综合特征词语义命名</option>
              <option value="llr">CiteSpace LLR 对数似然率 (#0 …)</option>
            </select>
          </label>
          <label className="chord-field">
            <span>弦带权重指标</span>
            <select value={metric} onChange={(e) => setMetric(e.target.value as MetricKey)}>
              <option value="co_count">共现频次 (Co-occurrence)</option>
              <option value="salton_cosine">Salton 余弦强度</option>
              <option value="jaccard">Jaccard 关联系数</option>
            </select>
          </label>
          <label className="chord-field">
            <span>期刊配色方案</span>
            <select value={paletteKey} onChange={(e) => setPaletteKey(e.target.value as PaletteKey)}>
              {(Object.keys(CHORD_PALETTES) as PaletteKey[]).map((pk) => (
                <option key={pk} value={pk}>
                  {CHORD_PALETTES[pk].label}
                </option>
              ))}
            </select>
          </label>
          <label className="chord-field">
            <span>外环标签排布</span>
            <select value={labelMode} onChange={(e) => setLabelMode(e.target.value as LabelMode)}>
              <option value="radial">智能防重叠外排（默认 · 细引线）</option>
              <option value="tangent">切向环形排布（窄弧自动外排）</option>
            </select>
          </label>
        </div>

        {/* Shared Hierarchical Typography & Layer Visibility Panel */}
        <VizTypographyPanel
          scope="chord"
          prefs={typo}
          onUpdate={updateTypo}
          onScaleBase={scaleBaseSize}
          onReset={resetTypo}
          defaultOpen={true}
        />

        </div>

        {/* Actions: CiteSpace Table, AI Naming & Publication Export */}
        <div className="kg-sidebar-actions chord-actions">
          <button
            type="button"
            className="primary-button chord-ai-name-btn"
            disabled={!data?.topics.length}
            onClick={() => setShowClusterTable(true)}
            title="查看 CiteSpace 聚类汇总表（含 Size / Silhouette S / Mean Year / LLR 词表与三线表导出）"
          >
            <Table2 size={13} />
            CiteSpace 聚类统计表
          </button>

          <button
            type="button"
            className="secondary-button chord-ai-name-btn"
            disabled={loading || aiNaming || !data?.topics.length}
            onClick={() => void handlePolishTitles()}
            title="极速调用大模型仅对当前主题核心词润色规范标题（无需重算弦图）"
          >
            {aiNaming ? <LoaderCircle size={13} className="spin" /> : <Sparkles size={13} />}
            {aiNaming ? 'AI 极速润色中…' : 'AI 润色学术主题名'}
          </button>

          <div className="kg-action-pair">
            <button
              type="button"
              className="secondary-button"
              disabled={loading}
              onClick={() => void fetchChordData({ refresh: true })}
            >
              <RefreshCw size={13} className={loading ? 'spin' : ''} />
              更新计算
            </button>
            <button
              type="button"
              className="secondary-button"
              disabled={!data?.topics.length}
              onClick={handleExportSvg}
            >
              <FileCode2 size={13} />
              矢量 SVG
            </button>
          </div>

          <button
            type="button"
            className="secondary-button"
            disabled={!data?.topics.length}
            onClick={handleExportPng}
            style={{ width: '100%', justifyContent: 'center' }}
          >
            <Download size={13} />
            导出 300 DPI 高清论文 PNG
          </button>
        </div>
      </aside>

      {/* Right Main Multi-Panel Chord Stage */}
      <div
        className="chord-main-stage"
        onClick={(e) => {
          if (e.target === e.currentTarget) setSelectedInspection(null)
        }}
      >
        {/* Top Topic Switcher Pills */}
        {data && data.topics.length > 0 && (
          <div className="chord-stage-bar">
            <div className="chord-topic-tabs">
              <button
                type="button"
                className={focusedTopicId === null ? 'active' : ''}
                onClick={() => setFocusedTopicId(null)}
              >
                全部 {data.topics.length} 类主题并排对比
              </button>
              {data.topics.map((t) => (
                <button
                  key={t.topic_id}
                  type="button"
                  className={focusedTopicId === t.topic_id ? 'active' : ''}
                  onClick={() => setFocusedTopicId(focusedTopicId === t.topic_id ? null : t.topic_id)}
                >
                  {t.code} {resolveTopicTitle(t)}
                </button>
              ))}
            </div>
            <span className="chord-stage-tip">圆盘内滚轮缩放 · 拖拽平移 · 圆盘外滚轮上下翻页 · 点击词/弦溯源</span>
          </div>
        )}

        {/* Multi-Panel SVG Grid */}
        <div
          className={`chord-panels-scroll ${focusedTopicId !== null ? 'is-single' : ''}`}
          onClick={(e) => {
            if (e.target === e.currentTarget) setSelectedInspection(null)
          }}
        >
          {loading && !data ? (
            <div className="empty-state chord-empty">
              <LoaderCircle size={28} className="spin" />
              <b>正在运行 {method === 'lda' ? 'LDA 主题建模与 Relevance 筛选' : 'Louvain 共现社区划分'}…</b>
              <span>正在对当前语料构建主题分层共现矩阵与环形弦图布局</span>
            </div>
          ) : !data || data.topics.length === 0 ? (
            <div className="empty-state chord-empty">
              <Sparkles size={28} />
              <b>暂无可绘制的主题共现弦图</b>
              <span>{data?.meta.algorithm_summary || '请先在左侧文献库导入并解析完成至少 1 篇科研文献'}</span>
            </div>
          ) : (
            <div className={`chord-panels-grid count-${Math.min(3, visibleTopics.length)} ${focusedTopicId !== null ? 'is-focused' : ''}`}>
              {visibleTopics.map((topic, idx) => {
                const isSingle = focusedTopicId !== null
                const relScale = isSingle ? 1.0 : 0.88 + 0.12 * (topic.terms.length / maxTermCount)
                const baseRadius = isSingle ? 176 : 132
                const radius = baseRadius * relScale
                const labelScale = isSingle ? 1.0 : 0.94
                const viewHalf = isSingle ? 312 : 244
                const geom = computeChordLayout(
                  topic,
                  radius,
                  metric,
                  paletteColors,
                  `chord-t${topic.topic_id}-${idx}`,
                )
                const placements = computeChordLabelPlacements(
                  geom.arcs,
                  geom.outerR,
                  geom.labelR,
                  labelMode,
                  typo.chord,
                  typo.masterVisible,
                  labelScale,
                  isSingle ? 14 : 10,
                )
                const topicLabel = resolveTopicTitle(topic)
                const hoverInThis = hoveredKey?.topicId === topic.topic_id ? hoveredKey : null
                const selectInThis =
                  selectedInspection?.topicId === topic.topic_id ? selectedInspection : null

                const activeTermId =
                  hoverInThis?.termId || (selectInThis?.kind === 'term' ? selectInThis.term.id : null)
                const activeRibbonId =
                  hoverInThis?.ribbonId ||
                  (selectInThis?.kind === 'link'
                    ? `${topic.topic_id}:${selectInThis.link.source}:${selectInThis.link.target}`
                    : null)

                const hasHighlight = Boolean(activeTermId || activeRibbonId)
                const ribbonLabels =
                  typo.masterVisible && typo.chord.ribbonMetric.visible
                    ? computeRibbonLabelPlacements(
                        geom.ribbons,
                        metric,
                        typo.chord.ribbonMetric.size,
                        activeTermId,
                        activeRibbonId,
                      )
                    : []
                const tf = zoomMap[topic.topic_id] || DEFAULT_CHORD_TRANSFORM
                const effHalf = viewHalf / tf.zoom
                const vbMinX = -effHalf - tf.panX
                const vbMinY = -effHalf - tf.panY
                const vbSpan = effHalf * 2
                const isModifiedZoom = Math.abs(tf.zoom - 1) > 0.02 || Math.abs(tf.panX) > 1 || Math.abs(tf.panY) > 1

                return (
                  <section
                    key={topic.topic_id}
                    className={`chord-panel-card ${isSingle ? 'is-single-card' : ''}`}
                    onClick={(e) => {
                      if (e.target === e.currentTarget) setSelectedInspection(null)
                    }}
                  >
                    <header className="chord-panel-head">
                      <div className="chord-panel-badges">
                        <span className="chord-code-pill">{topic.code}</span>
                        <span>{topic.terms.length} 词 · {topic.links.length} 弦</span>
                        {topic.silhouette != null && (
                          <span title="单聚类轮廓值 S">S={topic.silhouette.toFixed(2)}</span>
                        )}
                      </div>
                      <div className="chord-panel-tools">
                        <div className="chord-zoom-capsule" aria-label="弦图缩放控制">
                          <button
                            type="button"
                            title="缩小弦图"
                            onClick={() =>
                              updateTopicTransform(topic.topic_id, (prev) => ({
                                ...prev,
                                zoom: Math.max(MIN_CHORD_ZOOM, prev.zoom * 0.84),
                              }))
                            }
                          >
                            <ZoomOut size={11} />
                          </button>
                          <button
                            type="button"
                            className={`chord-zoom-pct ${isModifiedZoom ? 'is-active' : ''}`}
                            title="点击复位 100% 居中视角"
                            onClick={() => resetTopicTransform(topic.topic_id)}
                          >
                            {Math.round(tf.zoom * 100)}%
                          </button>
                          <button
                            type="button"
                            title="放大弦图"
                            onClick={() =>
                              updateTopicTransform(topic.topic_id, (prev) => ({
                                ...prev,
                                zoom: Math.min(MAX_CHORD_ZOOM, prev.zoom * 1.18),
                              }))
                            }
                          >
                            <ZoomIn size={11} />
                          </button>
                          {isModifiedZoom && (
                            <button
                              type="button"
                              title="重置缩放与平移"
                              onClick={() => resetTopicTransform(topic.topic_id)}
                            >
                              <RotateCcw size={11} />
                            </button>
                          )}
                        </div>
                        <button
                          type="button"
                          className="chord-zoom-btn"
                          title={isSingle ? '恢复多主题并排对比' : '放大精查此主题'}
                          onClick={() => setFocusedTopicId(isSingle ? null : topic.topic_id)}
                        >
                          {isSingle ? <Minimize2 size={13} /> : <Maximize2 size={13} />}
                        </button>
                      </div>
                    </header>

                    <ChordZoomStage
                      transform={tf}
                      viewHalf={viewHalf}
                      onChange={(updater) => updateTopicTransform(topic.topic_id, updater)}
                      onReset={() => resetTopicTransform(topic.topic_id)}
                    >
                      <svg
                        viewBox={`${vbMinX.toFixed(2)} ${vbMinY.toFixed(2)} ${vbSpan.toFixed(2)} ${vbSpan.toFixed(2)}`}
                        className="chord-svg"
                        style={{ fontFamily: fontCss }}
                        role="img"
                        aria-label={`${topic.code} ${topicLabel} 特征词共现弦图`}
                        onClick={(e) => {
                          if (e.target === e.currentTarget) setSelectedInspection(null)
                        }}
                      >
                        <defs>
                          {geom.ribbons.map((rib) => (
                            <linearGradient
                              key={rib.gradId}
                              id={rib.gradId}
                              gradientUnits="userSpaceOnUse"
                              x1={rib.x1}
                              y1={rib.y1}
                              x2={rib.x2}
                              y2={rib.y2}
                            >
                              <stop offset="0%" stopColor={rib.sourceColor} />
                              <stop offset="100%" stopColor={rib.targetColor} />
                            </linearGradient>
                          ))}
                        </defs>

                        {/* Inner translucent Bezier ribbons */}
                        <g className="chord-ribbons-layer">
                          {geom.ribbons.map((rib) => {
                            const isLit =
                              activeRibbonId === rib.id ||
                              (activeTermId != null &&
                                (rib.link.source === activeTermId || rib.link.target === activeTermId))
                            const opacity = !hasHighlight ? 0.44 : isLit ? 0.84 : 0.06
                            return (
                              <path
                                key={rib.id}
                                d={rib.path}
                                fill={`url(#${rib.gradId})`}
                                fillOpacity={opacity}
                                className={`chord-ribbon ${isLit ? 'is-lit' : ''}`}
                                onMouseEnter={() =>
                                  setHoveredKey({ topicId: topic.topic_id, ribbonId: rib.id })
                                }
                                onMouseLeave={() => setHoveredKey(null)}
                                onClick={(e) => {
                                  e.stopPropagation()
                                  setSelectedInspection({
                                    kind: 'link',
                                    topicId: topic.topic_id,
                                    link: rib.link,
                                    sourceTerm: rib.sourceTerm,
                                    targetTerm: rib.targetTerm,
                                  })
                                }}
                              >
                                <title>
                                  {`${rib.sourceTerm.term} ↔ ${rib.targetTerm.term}｜共现 ${rib.link.co_count} 次 · Salton ${rib.link.salton_cosine.toFixed(3)}`}
                                </title>
                              </path>
                            )
                          })}
                        </g>

                        {/* Outer bordered pastel ring arcs + collision-free labels & hairline leader ticks */}
                        <g className="chord-arcs-layer">
                          {geom.arcs.map((arc, arcIdx) => {
                            const isArcLit =
                              activeTermId === arc.term.id ||
                              (activeRibbonId != null &&
                                geom.ribbons.some(
                                  (r) =>
                                    r.id === activeRibbonId &&
                                    (r.link.source === arc.term.id || r.link.target === arc.term.id),
                                ))
                            const arcOpacity = !hasHighlight ? 1 : isArcLit ? 1 : 0.32
                            const pl = placements[arcIdx]

                            return (
                              <g
                                key={arc.term.id}
                                opacity={arcOpacity}
                                className="chord-arc-group"
                                onMouseEnter={() =>
                                  setHoveredKey({ topicId: topic.topic_id, termId: arc.term.id })
                                }
                                onMouseLeave={() => setHoveredKey(null)}
                                onClick={(e) => {
                                  e.stopPropagation()
                                  setSelectedInspection({
                                    kind: 'term',
                                    topicId: topic.topic_id,
                                    term: arc.term,
                                  })
                                }}
                              >
                                <path d={arc.path} fill={arc.color} className="chord-arc-path">
                                  <title>
                                    {`${arc.term.term}｜频次 ${arc.term.frequency} · 加权度 ${arc.term.weighted_degree} · 覆盖 ${arc.term.doc_frequency} 篇`}
                                  </title>
                                </path>
                                {pl?.visible && pl.leaderPoints && (
                                  <polyline
                                    points={pl.leaderPoints}
                                    className="chord-leader-line"
                                    fill="none"
                                  />
                                )}
                                {pl?.visible && (
                                  <text
                                    x={pl.x}
                                    y={pl.y}
                                    transform={`rotate(${pl.rotationDeg.toFixed(1)} ${pl.x.toFixed(1)} ${pl.y.toFixed(1)})`}
                                    textAnchor={pl.textAnchor}
                                    dominantBaseline="central"
                                    className={`chord-arc-label ${isArcLit ? 'is-lit' : ''}`}
                                    fontSize={pl.fontSize}
                                    fontWeight={isArcLit ? 700 : pl.isCore ? Math.max(600, weightNum) : weightNum}
                                    style={
                                      typo.haloMode !== 'none'
                                        ? {
                                            paintOrder: 'stroke',
                                            stroke: 'var(--panel, #ffffff)',
                                            strokeWidth: Math.max(1.4, pl.fontSize * 0.25),
                                            strokeLinejoin: 'round',
                                          }
                                        : undefined
                                    }
                                  >
                                    {pl.text}
                                  </text>
                                )}
                              </g>
                            )
                          })}
                        </g>

                        {/* Optional collision-free Ribbon Co-occurrence Metric Badges */}
                        {ribbonLabels.length > 0 && (
                          <g className="chord-ribbon-labels-layer" style={{ pointerEvents: 'none' }}>
                            {ribbonLabels.map((rl) => {
                              const rs = typo.chord.ribbonMetric.size
                              const bw = Math.max(14, rl.text.length * rs * 0.72 + 6)
                              const bh = Math.max(10, rs + 4)
                              return (
                                <g key={rl.ribbonId}>
                                  {typo.haloMode !== 'none' && (
                                    <rect
                                      x={rl.x - bw * 0.5}
                                      y={rl.y - bh * 0.5}
                                      width={bw}
                                      height={bh}
                                      rx={bh * 0.45}
                                      fill="var(--panel, #ffffff)"
                                      fillOpacity={0.88}
                                      stroke="var(--line-strong, #cbd5e1)"
                                      strokeWidth={0.65}
                                    />
                                  )}
                                  <text
                                    x={rl.x}
                                    y={rl.y}
                                    textAnchor="middle"
                                    dominantBaseline="central"
                                    fontSize={rs}
                                    fontWeight={Math.max(500, weightNum)}
                                    fill="var(--text, #1f2430)"
                                  >
                                    {rl.text}
                                  </text>
                                </g>
                              )
                            })}
                          </g>
                        )}
                      </svg>
                    </ChordZoomStage>

                    {/* Editable Academic Sub-figure Caption (obeys topicTitle visibility & size) */}
                    {typo.masterVisible && typo.chord.topicTitle.visible && (
                      <footer className="chord-panel-caption">
                        {editingTopicId === topic.topic_id ? (
                          <form
                            className="chord-caption-form"
                            onSubmit={(e) => {
                              e.preventDefault()
                              commitEditLabel(topic.topic_id)
                            }}
                          >
                            <span>{topic.code}</span>
                            <input
                              autoFocus
                              maxLength={28}
                              value={editingDraft}
                              onChange={(e) => setEditingDraft(e.target.value)}
                              onBlur={() => commitEditLabel(topic.topic_id)}
                            />
                          </form>
                        ) : (
                          <button
                            type="button"
                            className="chord-caption-btn"
                            title="点击自定义该主题的学术图注名称（导出 SVG/PNG 时同步生效）"
                            onClick={() => startEditLabel(topic)}
                            style={{
                              fontFamily: fontCss,
                              fontSize: `${typo.chord.topicTitle.size}px`,
                            }}
                          >
                            <b>
                              {topic.code} {topicLabel}
                            </b>
                            <Pencil size={11} />
                          </button>
                        )}
                      </footer>
                    )}
                  </section>
                )
              })}
            </div>
          )}
        </div>

        {/* Floating Glass Evidence Inspector Drawer when a Term or Chord is Clicked */}
        {selectedInspection && inspectedTopic && (
          <aside className="chord-inspector-drawer" aria-label="特征词与共现弦溯源检视">
            <header className="chord-inspector-head">
              <div>
                <span className="chord-code-pill">
                  {inspectedTopic.code} {resolveTopicTitle(inspectedTopic)}
                </span>
                {selectedInspection.kind === 'term' ? (
                  <h4>{selectedInspection.term.term}</h4>
                ) : (
                  <h4>
                    {selectedInspection.sourceTerm.term} ↔ {selectedInspection.targetTerm.term}
                  </h4>
                )}
              </div>
              <button
                type="button"
                className="chord-zoom-btn"
                onClick={() => setSelectedInspection(null)}
                aria-label="关闭检视面板"
              >
                <X size={14} />
              </button>
            </header>

            {selectedInspection.kind === 'term' ? (
              <div className="chord-inspector-body">
                <div className="chord-metric-grid">
                  <div>
                    <small>主题内频次</small>
                    <b>{selectedInspection.term.frequency}</b>
                  </div>
                  <div>
                    <small>共现加权度</small>
                    <b>{selectedInspection.term.weighted_degree}</b>
                  </div>
                  <div>
                    <small>覆盖文献</small>
                    <b>{selectedInspection.term.doc_frequency} 篇</b>
                  </div>
                  <div>
                    <small>{method === 'lda' ? 'LDA 概率 φ' : '社区权重'}</small>
                    <b>
                      {method === 'lda'
                        ? `${(selectedInspection.term.topic_prob * 100).toFixed(1)}%`
                        : selectedInspection.term.relevance.toFixed(1)}
                    </b>
                  </div>
                </div>

                {inspectedTermPartners.length > 0 && (
                  <div className="chord-inspector-section">
                    <h5>主题内强共现关联词（{inspectedTermPartners.length}）</h5>
                    <div className="chord-partner-list">
                      {inspectedTermPartners.slice(0, 8).map(({ link, partner }) => (
                        <button
                          key={`${link.source}-${link.target}`}
                          type="button"
                          className="chord-partner-row"
                          onClick={() =>
                            setSelectedInspection({
                              kind: 'link',
                              topicId: inspectedTopic.topic_id,
                              link,
                              sourceTerm: selectedInspection.term,
                              targetTerm: partner,
                            })
                          }
                        >
                          <span>{partner.term}</span>
                          <em>共现 {link.co_count} 次 · 余弦 {link.salton_cosine.toFixed(2)}</em>
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {selectedInspection.term.sample_doc_ids.length > 0 && (
                  <div className="chord-inspector-section">
                    <h5>溯源文献</h5>
                    <div className="chord-doc-links">
                      {selectedInspection.term.sample_doc_ids.map((did) => {
                        const doc = docMap.get(did)
                        if (!doc) return null
                        return (
                          <button
                            key={did}
                            type="button"
                            className="chord-doc-link-btn"
                            onClick={() => onOpenDocument(doc)}
                          >
                            <BookOpen size={12} />
                            <span>{doc.title}</span>
                          </button>
                        )
                      })}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="chord-inspector-body">
                <div className="chord-metric-grid">
                  <div>
                    <small>同段共现</small>
                    <b>{selectedInspection.link.co_count} 次</b>
                  </div>
                  <div>
                    <small>Salton 余弦</small>
                    <b>{selectedInspection.link.salton_cosine.toFixed(3)}</b>
                  </div>
                  <div>
                    <small>Jaccard</small>
                    <b>{selectedInspection.link.jaccard.toFixed(3)}</b>
                  </div>
                  <div>
                    <small>示例证据</small>
                    <b>{selectedInspection.link.sample_evidence.length} 段</b>
                  </div>
                </div>

                <div className="chord-inspector-section">
                  <h5>共现原文段落溯源</h5>
                  {selectedInspection.link.sample_evidence.length === 0 ? (
                    <p className="chord-empty-hint">暂无示例段落摘要</p>
                  ) : (
                    <div className="chord-evidence-list">
                      {selectedInspection.link.sample_evidence.map((ev, idx) => {
                        const doc = docMap.get(ev.document_id)
                        return (
                          <article key={`${ev.document_id}-${idx}`} className="chord-evidence-card">
                            <div className="chord-evidence-head">
                              <b title={ev.document_title}>{ev.document_title}</b>
                              {ev.page_number && <span>p.{ev.page_number}</span>}
                            </div>
                            <p>{ev.snippet}</p>
                            {doc && (
                              <button
                                type="button"
                                className="chord-open-pdf-btn"
                                onClick={() => onOpenDocument(doc)}
                              >
                                <BookOpen size={11} />
                                定位原文阅读
                              </button>
                            )}
                          </article>
                        )
                      })}
                    </div>
                  )}
                </div>
              </div>
            )}
          </aside>
        )}

        {/* Bottom Collapsible Academic Methodology Footbar */}
        <footer className="cooc-method-bar">
          <div className="cooc-method-head">
            <button
              type="button"
              className="cooc-method-toggle"
              onClick={() => setMethodOpen((v) => !v)}
            >
              {methodOpen ? <ChevronDown size={14} /> : <ChevronUp size={14} />}
              <b>科研方法论说明</b>
              <span>
                {data?.meta.method === 'lda'
                  ? `Collapsed Gibbs LDA (K=${data.meta.topic_count}) · S=${data.meta.weighted_silhouette?.toFixed(3) ?? '—'} · Perp ${data.meta.perplexity?.toFixed(1) ?? '—'}`
                  : `Louvain + LLR (Q=${data?.meta.modularity_q?.toFixed(3) ?? '—'} · S=${data?.meta.weighted_silhouette?.toFixed(3) ?? '—'}) · 覆盖 ${data?.meta.total_docs ?? 0} 篇`}
              </span>
            </button>
            <button
              type="button"
              className="small-button"
              disabled={!data?.meta.algorithm_summary}
              onClick={() => void handleCopyMethod()}
            >
              {copiedMethod ? <Check size={12} /> : <Copy size={12} />}
              {copiedMethod ? '已复制方法描述' : '复制方法论'}
            </button>
          </div>
          {methodOpen && data?.meta.algorithm_summary && (
            <p className="cooc-method-text">{data.meta.algorithm_summary}</p>
          )}
        </footer>
      </div>

      {showClusterTable && data && (
        <CiteSpaceClusterTableModal
          title={`${activeScopeName} · 主题特征词聚类统计表`}
          subtitle={`${method === 'lda' ? 'Collapsed Gibbs LDA + Dunning LLR' : 'Louvain 社区划分 + Dunning LLR'} · 共 ${data.meta.total_docs} 篇文献 / ${data.meta.total_chunks} 段落`}
          rows={clusterTableRows}
          modularityQ={data.meta.modularity_q}
          weightedSilhouette={data.meta.weighted_silhouette}
          perplexity={data.meta.perplexity}
          coherenceUmass={data.meta.coherence_umass}
          totalDocs={data.meta.total_docs}
          onClose={() => setShowClusterTable(false)}
          onNotify={onNotify}
        />
      )}
    </div>
  )
}

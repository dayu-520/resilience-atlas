import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import {
  BookOpen,
  Check,
  ChevronDown,
  ChevronUp,
  Copy,
  Download,
  FileCode2,
  LoaderCircle,
  Maximize2,
  Orbit,
  RefreshCw,
  RotateCcw,
  Table2,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'
import { api } from '../lib/api'
import {
  useVizTypography,
  type VizCoocLayers,
} from '../lib/vizTypography'
import { useAppStore } from '../store'
import type {
  CooccurrenceEdge,
  CooccurrenceNetworkData,
  CooccurrenceNode,
  DocumentItem,
  ResearchProject,
} from '../types'
import { CiteSpaceClusterTableModal, type CiteSpaceClusterRow } from './CiteSpaceClusterTableModal'
import { CorpusFilterSection } from './CorpusFilterSection'
import { SnapshotStatusBar } from './SnapshotStatusBar'
import { GraphInsightPanel } from './GraphInsightPanel'
import { VizTypographyPanel } from './VizTypographyPanel'

interface Props {
  workspaceId: string
  workspaceName: string
  documents: DocumentItem[]
  projects?: ResearchProject[]
  onOpenDocument: (doc: DocumentItem) => void
  onNotify: (item: { type: 'success' | 'error' | 'info'; message: string }) => void
}

type TierKey = 'core' | 'semicore' | 'semiperiphery' | 'periphery'
type PaletteKey = 'classic' | 'ocean' | 'champagne'

const TIER_ORDER: TierKey[] = ['core', 'semicore', 'semiperiphery', 'periphery']

const TIER_DISPLAY: Record<TierKey, string> = {
  core: 'Core',
  semicore: 'Semicore',
  semiperiphery: 'Semiperiphery',
  periphery: 'Periphery',
}

const TIER_CN: Record<TierKey, string> = {
  core: '核心层 (Core)',
  semicore: '次核心层 (Semicore)',
  semiperiphery: '半边缘层 (Semiperiphery)',
  periphery: '边缘层 (Periphery)',
}

const PALETTES: Record<PaletteKey, { label: string; colors: Record<TierKey, string> }> = {
  classic: {
    label: '经典学术四色',
    colors: {
      core: '#d94854',
      semicore: '#b5be42',
      semiperiphery: '#4ea864',
      periphery: '#4d94c4',
    },
  },
  ocean: {
    label: '深海青蓝 (AtlasOcean)',
    colors: {
      core: '#0c2d48',
      semicore: '#0369a1',
      semiperiphery: '#0ea5e9',
      periphery: '#67c5f0',
    },
  },
  champagne: {
    label: '香槟期刊配色',
    colors: {
      core: '#9f5f14',
      semicore: '#c98b32',
      semiperiphery: '#3d8f7e',
      periphery: '#5c779c',
    },
  },
}

interface PlacedNode extends CooccurrenceNode {
  tierKey: TierKey
  x: number
  y: number
  angle: number
  radius: number
  labelLines: string[]
  labelX: number
  labelY: number
  origLabelX: number
  origLabelY: number
  labelAlign: 'left' | 'right' | 'center'
  labelFontSize: number
  labelVisible: boolean
}

interface Viewport {
  x: number
  y: number
  k: number
}

function normalizeTier(raw: string): TierKey {
  if (raw === 'core' || raw === 'semicore' || raw === 'semiperiphery' || raw === 'periphery') return raw
  return 'periphery'
}

function tierRank(tier: TierKey): number {
  return TIER_ORDER.indexOf(tier)
}

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '')
  const full = clean.length === 3 ? clean.split('').map((c) => c + c).join('') : clean
  const num = parseInt(full, 16)
  if (!Number.isFinite(num)) return [77, 148, 196]
  return [(num >> 16) & 255, (num >> 8) & 255, num & 255]
}

function escapeXml(str: string): string {
  return str
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&apos;')
}

/**
 * Word-safe publication label wrapper:
 * - If text contains ASCII letters, NEVER slice inside an English word!
 *   Only wrap on spaces (' ') or after hyphens ('-') when length > 12.
 * - If text is pure CJK and len >= 6, split cleanly at balanced midpoint (max 2 lines).
 */
function wrapLabel(term: string): string[] {
  const clean = term.trim()
  if (!clean) return ['']
  // Keep bilingual "主术语 (Alias)" cleanly split on the parenthetical boundary
  const parenMatch = clean.match(/^(.+?)\s+(\([^)]+\))$/)
  if (parenMatch && clean.length > 9) {
    const main = parenMatch[1].trim()
    const alias = parenMatch[2].trim()
    if (main && alias) return [main, alias]
  }
  const hasAscii = /[A-Za-z]/.test(clean)
  if (hasAscii) {
    if (clean.length <= 12) return [clean]
    // Find space or hyphen closest to midpoint (never split inside a word!)
    const mid = Math.floor(clean.length / 2)
    let splitIdx = -1
    let bestDist = Infinity
    for (let i = 2; i < clean.length - 2; i += 1) {
      if (clean[i] === ' ' || clean[i] === '-') {
        const dist = Math.abs(i - mid)
        if (dist < bestDist) {
          bestDist = dist
          splitIdx = i
        }
      }
    }
    if (splitIdx > 0) {
      const keepHyphen = clean[splitIdx] === '-'
      const l1 = clean.slice(0, keepHyphen ? splitIdx + 1 : splitIdx).trim()
      const l2 = clean.slice(splitIdx + 1).trim()
      if (l1 && l2) return [l1, l2]
    }
    // Single unbroken English token (e.g. XGBoost, Accessibility, Customer) stays completely intact on 1 line
    return [clean]
  }
  // Pure CJK
  if (clean.length < 6) return [clean]
  if (clean.length <= 14) {
    const split = Math.ceil(clean.length / 2)
    return [clean.slice(0, split), clean.slice(split)]
  }
  return [clean.slice(0, 7), `${clean.slice(7, 13)}…`]
}

function estimateCoocTextW(text: string, fontSize: number): number {
  let units = 0
  for (const ch of text) {
    units += /[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]/.test(ch) ? 1.02 : 0.62
  }
  return units * fontSize
}

/** Compute deterministic publication-grade 4-ring geometric Core–Periphery concentric circles (centered at 0,0). */
function buildConcentricLayout(
  nodes: CooccurrenceNode[],
  ringScale: number,
  nodeScale: number,
  coocTypo: VizCoocLayers,
  masterVisible: boolean,
): { placed: PlacedNode[]; orbitRadii: Record<TierKey, number>; baseRadius: number } {
  const baseRadius = 315 * ringScale
  // Strictly geometric, evenly spaced 4 concentric rings (Core -> Semicore -> Semiperiphery -> Periphery)
  const orbitRadii: Record<TierKey, number> = {
    core: baseRadius * 0.21,
    semicore: baseRadius * 0.46,
    semiperiphery: baseRadius * 0.72,
    periphery: baseRadius * 0.97,
  }

  const maxFreq = Math.max(1, ...nodes.map((n) => n.frequency || 1))
  const minFreq = Math.min(maxFreq, ...nodes.map((n) => n.frequency || 1))
  const freqSpan = Math.max(1, maxFreq - minFreq)

  const buckets: Record<TierKey, CooccurrenceNode[]> = {
    core: [],
    semicore: [],
    semiperiphery: [],
    periphery: [],
  }
  for (const n of nodes) {
    buckets[normalizeTier(n.tier)].push(n)
  }

  // Sort each ring by community_id so topical neighbors sit along matching angular sectors across rings
  for (const tier of TIER_ORDER) {
    buckets[tier].sort((a, b) => {
      if (a.community_id !== b.community_id) return a.community_id - b.community_id
      return (b.composite_score || b.frequency) - (a.composite_score || a.frequency)
    })
  }

  const placed: PlacedNode[] = []

  // Evenly place EVERY tier strictly on its own concentric circular orbit (never collapsing into an irregular blob)
  const startAngles: Record<TierKey, number> = {
    core: -Math.PI * 0.5,
    semicore: -Math.PI * 0.5 + Math.PI / Math.max(6, buckets.semicore.length || 6),
    semiperiphery: -Math.PI * 0.5 + 0.06,
    periphery: -Math.PI * 0.5,
  }

  for (const tier of TIER_ORDER) {
    const list = buckets[tier]
    const ringR = orbitRadii[tier]
    const count = Math.max(1, list.length)
    const tierLayer = coocTypo[tier]
    const tierFontSize = tierLayer.size
    const tierVisible = masterVisible && tierLayer.visible

    list.forEach((n, idx) => {
      const normF = (n.frequency - minFreq) / freqSpan
      const tierBase =
        tier === 'core' ? 11.5 : tier === 'semicore' ? 8.2 : tier === 'semiperiphery' ? 6.4 : 5.0
      const tierGain =
        tier === 'core' ? 10.5 : tier === 'semicore' ? 7.5 : tier === 'semiperiphery' ? 5.6 : 4.2
      // Adapt circle size smoothly when a ring is dense so neighboring circles never crush each other
      const maxArcRadius = count > 1 ? Math.max(4.5, ((2 * Math.PI * ringR) / count) * 0.36) : 26
      const radius = Math.min(maxArcRadius, (tierBase + normF * tierGain) * nodeScale)

      const angle = startAngles[tier] + (idx / count) * Math.PI * 2
      const x = count === 1 && tier === 'core' ? 0 : Math.cos(angle) * ringR
      const y = count === 1 && tier === 'core' ? 0 : Math.sin(angle) * ringR

      // Crisp radial label positioning outside each node along its ring ray
      const cosA = Math.cos(angle)
      const labelOffset =
        radius + (tier === 'periphery' ? 11 : tier === 'core' ? 8 : 7.5)
      const lx = count === 1 && tier === 'core' ? 0 : x + Math.cos(angle) * labelOffset
      const ly = count === 1 && tier === 'core' ? y + radius + 11 : y + Math.sin(angle) * labelOffset
      const labelAlign: 'left' | 'right' | 'center' =
        (count === 1 && tier === 'core') || Math.abs(cosA) < 0.22
          ? 'center'
          : cosA > 0
            ? 'left'
            : 'right'

      placed.push({
        ...n,
        tierKey: tier,
        x,
        y,
        angle,
        radius,
        labelLines: wrapLabel(n.term),
        labelX: lx,
        labelY: ly,
        origLabelX: lx,
        origLabelY: ly,
        labelAlign,
        labelFontSize: tierFontSize,
        labelVisible: tierVisible,
      })
    })
  }

  // Multi-pass cross-tier 2D bounding-box label separation so adjacent & cross-ring labels stay legible
  const visibleLabels = placed.filter((p) => p.labelVisible)
  const metrics = visibleLabels.map((p) => {
    const w = Math.max(...p.labelLines.map((l) => estimateCoocTextW(l, p.labelFontSize))) + 6
    const h = p.labelLines.length * p.labelFontSize * 1.24 + 4
    return { w, h }
  })
  const getBox = (p: PlacedNode, w: number, h: number) => {
    const x0 = p.labelAlign === 'left' ? p.labelX : p.labelAlign === 'right' ? p.labelX - w : p.labelX - w * 0.5
    return { x0, x1: x0 + w, y0: p.labelY - h * 0.5, y1: p.labelY + h * 0.5 }
  }
  for (let pass = 0; pass < 10; pass += 1) {
    let anyMoved = false
    for (let i = 0; i < visibleLabels.length; i += 1) {
      for (let j = i + 1; j < visibleLabels.length; j += 1) {
        const a = visibleLabels[i]
        const b = visibleLabels[j]
        const ba = getBox(a, metrics[i].w, metrics[i].h)
        const bb = getBox(b, metrics[j].w, metrics[j].h)
        const overlapX = Math.min(ba.x1, bb.x1) - Math.max(ba.x0, bb.x0)
        const overlapY = Math.min(ba.y1, bb.y1) - Math.max(ba.y0, bb.y0)
        if (overlapX > 0 && overlapY > 0) {
          anyMoved = true
          // Prefer pushing outer / lower-priority tier further and separating along vertical axis first
          const rankA = tierRank(a.tierKey)
          const rankB = tierRank(b.tierKey)
          const weightA = rankA < rankB ? 0.28 : rankA > rankB ? 0.72 : 0.5
          const weightB = 1 - weightA
          if (overlapY <= overlapX * 1.35) {
            const dy = a.labelY - b.labelY
            const sign = dy === 0 ? (i < j ? -1 : 1) : dy > 0 ? 1 : -1
            const push = (overlapY + 2) * 0.55
            a.labelY += sign * push * weightA
            b.labelY -= sign * push * weightB
          } else {
            const dx = a.labelX - b.labelX
            const sign = dx === 0 ? (Math.cos(a.angle) >= 0 ? 1 : -1) : dx > 0 ? 1 : -1
            const push = (overlapX + 2) * 0.35
            a.labelX += sign * push * weightA
            b.labelX -= sign * push * weightB
          }
        }
      }
    }
    if (!anyMoved) break
  }

  return { placed, orbitRadii, baseRadius }
}

export function CooccurrenceView({
  workspaceId,
  workspaceName,
  documents,
  projects = [],
  onOpenDocument,
  onNotify,
}: Props) {
  const viewerId = useAppStore((s) => s.user?.id)
  const workspaceRole = useAppStore((s) => s.workspace?.role)

  // Query parameters
  const [topN, setTopN] = useState(56)
  const [minFreq, setMinFreq] = useState(2)
  const [minCooccurrence, setMinCooccurrence] = useState(
    1,
  )
  const [filterProjectId, setFilterProjectId] = useState<string | null>(null)
  const [excludeDocIds, setExcludeDocIds] = useState<string[]>([])

  // Visual tuning params (instant re-render)
  const [ringScale, setRingScale] = useState(1.0)
  const [nodeScale, setNodeScale] = useState(1.0)
  const [edgeOpacity, setEdgeOpacity] = useState(0.36)
  const {
    prefs: typo,
    updatePrefs: updateTypo,
    scaleBaseSize,
    resetPrefs: resetTypo,
    fontCss,
    fontSvg,
    weightNum,
  } = useVizTypography()
  const [paletteKey, setPaletteKey] = useState<PaletteKey>('classic')
  const [showOrbits, setShowOrbits] = useState(true)
  const [hideLowWeightEdges, setHideLowWeightEdges] = useState(false)
  const [paperWhiteBg, setPaperWhiteBg] = useState(true)

  // Data & UI state
  const [result, setResult] = useState<{ scope: string; value: CooccurrenceNetworkData } | null>(null)
  const sourceVersions = useMemo(
    () => documents.map((doc) => [doc.id, doc.updated_at, doc.status, doc.review_status, doc.project_id]).sort(),
    [documents],
  )
  const queryScope = JSON.stringify([workspaceId, viewerId, workspaceRole, sourceVersions, topN, minFreq, minCooccurrence, filterProjectId, excludeDocIds])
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

  const [loading, setLoading] = useState(false)
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null)
  const [hoveredNodeId, setHoveredNodeId] = useState<string | null>(null)
  const [showMethodBar, setShowMethodBar] = useState(false)
  const [copiedMethod, setCopiedMethod] = useState(false)
  const [showClusterTable, setShowClusterTable] = useState(false)

  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const stageRef = useRef<HTMLDivElement | null>(null)
  const sizeRef = useRef({ w: 860, h: 620 })
  const viewportRef = useRef<Viewport>({ x: 430, y: 315, k: 1 })
  const dragRef = useRef<{ active: boolean; startX: number; startY: number; origX: number; origY: number; moved: boolean }>({
    active: false,
    startX: 0,
    startY: 0,
    origX: 0,
    origY: 0,
    moved: false,
  })
  const [renderTick, setRenderTick] = useState(0)

  const docMap = useMemo(() => {
    const map = new Map<string, DocumentItem>()
    for (const d of documents) map.set(d.id, d)
    return map
  }, [documents])


  const inFlightRef = useRef(false)
  const hasDataRef = useRef(false)
  hasDataRef.current = Boolean(data)

  const fetchNetwork = useCallback(
    async (options: { useSaved?: boolean; refresh?: boolean; silent?: boolean } = {}) => {
      if (!workspaceId || activeScopeRef.current !== queryScope) return
      const seq = ++requestSeqRef.current
      inFlightRef.current = true
      if (!options.silent) {
        setResult(null)
        setLoading(true)
      }
      try {
        const res = await api.literatureCooccurrence(workspaceId, {
          topN,
          minFreq,
          minCooccurrence,
          projectId: filterProjectId || undefined,
          excludeDocIds: excludeDocIds.length ? excludeDocIds : undefined,
          useSaved: options.useSaved,
          refresh: options.refresh,
        })
        if (seq !== requestSeqRef.current) return
        setResult({ scope: queryScope, value: res })
      } catch (error) {
        if (seq !== requestSeqRef.current) return
        if (!options.silent) {
          setResult(null)
          onNotify({
            type: 'error',
            message: error instanceof Error ? error.message : '无法加载文献词频共现网络',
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
      excludeDocIds,
      filterProjectId,
      minCooccurrence,
      minFreq,
      onNotify,
      topN,
      queryScope,
      workspaceId,
    ],
  )

  useEffect(() => {
    const timer = window.setTimeout(() => void fetchNetwork({ useSaved: true }), 120)
    const onFocus = () => {
      if (inFlightRef.current) return
      void fetchNetwork({ useSaved: true, silent: hasDataRef.current })
    }
    window.addEventListener('focus', onFocus)
    return () => {
      window.clearTimeout(timer)
      window.removeEventListener('focus', onFocus)
    }
    // The scope identifies the inputs to the current request.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [queryScope])

  const layout = useMemo(() => {
    if (!data || !data.nodes.length) {
      return {
        placed: [] as PlacedNode[],
        nodeMap: new Map<string, PlacedNode>(),
        orbitRadii: { core: 42, semicore: 112, semiperiphery: 192, periphery: 272 } as Record<TierKey, number>,
        baseRadius: 295,
      }
    }
    const built = buildConcentricLayout(
      data.nodes,
      ringScale,
      nodeScale,
      typo.cooc,
      typo.masterVisible,
    )
    const nodeMap = new Map<string, PlacedNode>()
    for (const n of built.placed) nodeMap.set(n.id, n)
    return { ...built, nodeMap }
  }, [data, ringScale, nodeScale, typo.cooc, typo.masterVisible])

  const filteredEdges = useMemo(() => {
    if (!data) return [] as CooccurrenceEdge[]
    const valid = data.edges.filter((e) => layout.nodeMap.has(e.source) && layout.nodeMap.has(e.target))
    if (!hideLowWeightEdges || valid.length <= 20) return valid
    const sorted = [...valid].sort((a, b) => b.co_count - a.co_count)
    const cutoff = sorted[Math.floor(sorted.length * 0.55)]?.co_count ?? 1
    return valid.filter((e) => e.co_count >= Math.max(2, cutoff))
  }, [data, hideLowWeightEdges, layout.nodeMap])

  const adjacency = useMemo(() => {
    const map = new Map<string, Set<string>>()
    for (const n of layout.placed) map.set(n.id, new Set())
    for (const e of filteredEdges) {
      map.get(e.source)?.add(e.target)
      map.get(e.target)?.add(e.source)
    }
    return map
  }, [filteredEdges, layout.placed])

  const palette = PALETTES[paletteKey].colors
  const titleText = `${workspaceName || '当前工作室'} 文献主题共现核心—边缘网络图`
  const subtitleText = data
    ? `节点=${data.meta.node_count}个主题；边=${data.meta.edge_count}条；节点大小=出现频次；边=主题共现次数；模块度 Q=${data.meta.modularity_q.toFixed(3)}`
    : '正在分析文献库高频主题共现结构…'

  const fitView = useCallback(() => {
    const { w, h } = sizeRef.current
    const outer = layout.orbitRadii.periphery + 92
    const k = Math.min(1.25, Math.max(0.45, Math.min((w - 110) / (outer * 2), (h - 145) / (outer * 2))))
    viewportRef.current = { x: w * 0.5, y: h * 0.54, k }
    setRenderTick((t) => t + 1)
  }, [layout.orbitRadii.periphery])

  // Resize observer
  useEffect(() => {
    const stage = stageRef.current
    if (!stage || typeof window === 'undefined') return
    const handleResize = () => {
      const rect = stage.getBoundingClientRect()
      sizeRef.current = { w: Math.max(320, rect.width), h: Math.max(360, rect.height) }
      fitView()
    }
    handleResize()
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(handleResize) : null
    ro?.observe(stage)
    return () => ro?.disconnect()
  }, [fitView])

  // Shared publication canvas painter (used for live interactive canvas AND 3x 300DPI PNG export!)
  const paintPublicationCanvas = useCallback(
    (
      ctx: CanvasRenderingContext2D,
      width: number,
      height: number,
      vp: Viewport,
      focusId: string | null,
    ) => {
      const isPaper = paperWhiteBg
      const bg = isPaper ? '#ffffff' : '#080e1c'
      const ink = isPaper ? '#181d27' : '#f1f5f9'
      const muted = isPaper ? '#5c6677' : '#94a3b8'

      ctx.clearRect(0, 0, width, height)
      ctx.fillStyle = bg
      ctx.fillRect(0, 0, width, height)

      // 1. Top-left Academic Title & Dynamic Subtitle (obeys title layer toggle & size)
      if (typo.masterVisible && typo.cooc.title.visible) {
        const titlePx = typo.cooc.title.size
        const subPx = Math.max(7.5, titlePx * 0.68)
        ctx.save()
        ctx.textAlign = 'left'
        ctx.textBaseline = 'top'
        ctx.font = `700 ${titlePx.toFixed(1)}px ${fontCss}`
        ctx.fillStyle = ink
        ctx.fillText(titleText, 24, 20)
        ctx.font = `500 ${subPx.toFixed(1)}px ${fontCss}`
        ctx.fillStyle = muted
        ctx.fillText(subtitleText, 24, 24 + titlePx * 1.25)
        ctx.restore()
      }

      if (!layout.placed.length) return

      const neighbors = focusId ? adjacency.get(focusId) || null : null
      const hasFocus = Boolean(focusId)
      const isLitNode = (id: string) => !hasFocus || id === focusId || Boolean(neighbors?.has(id))
      const isLitEdge = (e: CooccurrenceEdge) => !hasFocus || e.source === focusId || e.target === focusId

      ctx.save()
      ctx.translate(vp.x, vp.y)
      ctx.scale(vp.k, vp.k)

      // 2. Crisp 4-ring geometric concentric orbits + subtle translucent tier bands
      if (showOrbits) {
        ctx.save()
        // Subtle radial zone fills emphasizing the 4-tier concentric structure
        const bandSpecs: Array<{ tier: TierKey; r: number; fillAlpha: number; strokeAlpha: number }> = [
          { tier: 'periphery', r: layout.orbitRadii.periphery, fillAlpha: isPaper ? 0.025 : 0.04, strokeAlpha: 0.58 },
          { tier: 'semiperiphery', r: layout.orbitRadii.semiperiphery, fillAlpha: isPaper ? 0.032 : 0.05, strokeAlpha: 0.54 },
          { tier: 'semicore', r: layout.orbitRadii.semicore, fillAlpha: isPaper ? 0.04 : 0.06, strokeAlpha: 0.48 },
          { tier: 'core', r: layout.orbitRadii.core, fillAlpha: isPaper ? 0.055 : 0.08, strokeAlpha: 0.44 },
        ]
        for (const spec of bandSpecs) {
          const [r, g, b] = hexToRgb(palette[spec.tier])
          ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${spec.fillAlpha})`
          ctx.beginPath()
          ctx.arc(0, 0, spec.r, 0, Math.PI * 2)
          ctx.fill()
        }
        ctx.lineWidth = 1.25 / vp.k
        ctx.setLineDash([5 / vp.k, 5 / vp.k])
        for (const spec of bandSpecs) {
          const [r, g, b] = hexToRgb(palette[spec.tier])
          ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${spec.strokeAlpha})`
          ctx.beginPath()
          ctx.arc(0, 0, spec.r, 0, Math.PI * 2)
          ctx.stroke()
        }
        ctx.restore()
      }

      // 3. Co-occurrence chords tinted by higher-tier endpoint & scaled by co_count
      const maxCo = Math.max(1, ...filteredEdges.map((e) => e.co_count || 1))
      for (const edge of filteredEdges) {
        const src = layout.nodeMap.get(edge.source)
        const tgt = layout.nodeMap.get(edge.target)
        if (!src || !tgt) continue

        const lit = isLitEdge(edge)
        const higherTier = tierRank(src.tierKey) <= tierRank(tgt.tierKey) ? src.tierKey : tgt.tierKey
        const col = palette[higherTier]
        const [r, g, b] = hexToRgb(col)
        const normW = Math.sqrt((edge.co_count || 1) / maxCo)
        const lineW = (0.75 + normW * 3.1) / Math.sqrt(vp.k)
        const alpha = hasFocus ? (lit ? Math.min(0.88, edgeOpacity + 0.42) : 0.04) : edgeOpacity * (0.45 + normW * 0.65)

        ctx.save()
        ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${alpha.toFixed(3)})`
        ctx.lineWidth = lineW
        ctx.lineCap = 'round'
        ctx.beginPath()
        ctx.moveTo(src.x, src.y)
        ctx.lineTo(tgt.x, tgt.y)
        ctx.stroke()
        ctx.restore()
      }

      // 4. Concentric Tier Nodes (periphery -> core so core sits cleanly on top)
      const orderedNodes = [...layout.placed].sort(
        (a, b) => tierRank(b.tierKey) - tierRank(a.tierKey),
      )

      for (const node of orderedNodes) {
        const lit = isLitNode(node.id)
        const isSel = node.id === focusId
        const col = palette[node.tierKey]

        ctx.save()
        ctx.globalAlpha = hasFocus ? (lit ? 0.98 : 0.14) : 0.94

        ctx.fillStyle = col
        ctx.beginPath()
        ctx.arc(node.x, node.y, node.radius, 0, Math.PI * 2)
        ctx.fill()

        ctx.strokeStyle = isSel ? ink : isPaper ? '#ffffff' : '#080e1c'
        ctx.lineWidth = isSel ? 2.4 / Math.sqrt(vp.k) : 1.5 / Math.sqrt(vp.k)
        ctx.stroke()

        if (isSel) {
          ctx.strokeStyle = col
          ctx.lineWidth = 1.6 / Math.sqrt(vp.k)
          ctx.beginPath()
          ctx.arc(node.x, node.y, node.radius + 4, 0, Math.PI * 2)
          ctx.stroke()
        }
        ctx.restore()
      }

      // 5. Crisp hierarchical 2-line academic labels (independent per-tier visibility, size & halo)
      for (const node of orderedNodes) {
        const isSel = node.id === focusId
        if (!node.labelVisible && !isSel) continue
        const lit = isLitNode(node.id)
        const sizePx = node.labelFontSize + (isSel ? 1 : 0)
        const lineH = sizePx * 1.24

        ctx.save()
        ctx.globalAlpha = hasFocus ? (lit ? 1 : 0.12) : 0.96
        const labelWeight = node.tierKey === 'core' || isSel ? Math.max(600, weightNum) : weightNum
        ctx.font = `${labelWeight} ${sizePx.toFixed(1)}px ${fontCss}`
        ctx.textAlign = node.labelAlign
        ctx.textBaseline = 'middle'

        // Draw delicate hairline leader if anti-collision nudged this label away from its node
        if (Math.hypot(node.labelX - node.origLabelX, node.labelY - node.origLabelY) > 9) {
          ctx.save()
          ctx.strokeStyle = isPaper ? 'rgba(100, 116, 139, 0.42)' : 'rgba(148, 163, 184, 0.45)'
          ctx.lineWidth = 0.75 / Math.sqrt(vp.k)
          ctx.beginPath()
          ctx.moveTo(node.x + Math.cos(node.angle) * (node.radius + 1.5), node.y + Math.sin(node.angle) * (node.radius + 1.5))
          ctx.lineTo(node.labelX, node.labelY)
          ctx.stroke()
          ctx.restore()
        }

        const totalH = (node.labelLines.length - 1) * lineH
        if (typo.haloMode === 'pill' || isSel) {
          const maxW = Math.max(...node.labelLines.map((l) => ctx.measureText(l).width))
          const bw = maxW + Math.max(6, sizePx * 0.75)
          const bh = node.labelLines.length * lineH + Math.max(3, sizePx * 0.35)
          const bx =
            node.labelAlign === 'left'
              ? node.labelX - 3
              : node.labelAlign === 'right'
                ? node.labelX - bw + 3
                : node.labelX - bw * 0.5
          const by = node.labelY - bh * 0.5
          ctx.fillStyle = isPaper ? 'rgba(255, 255, 255, 0.92)' : 'rgba(8, 14, 28, 0.88)'
          ctx.strokeStyle = isSel ? palette[node.tierKey] : isPaper ? 'rgba(15, 23, 42, 0.14)' : 'rgba(255, 255, 255, 0.16)'
          ctx.lineWidth = (isSel ? 1.1 : 0.7) / Math.sqrt(vp.k)
          ctx.beginPath()
          ctx.roundRect(bx, by, bw, bh, Math.min(6, bh * 0.38))
          ctx.fill()
          ctx.stroke()
        }

        node.labelLines.forEach((line, idx) => {
          const ly = node.labelY - totalH * 0.5 + idx * lineH
          if (typo.haloMode !== 'none') {
            ctx.lineWidth = Math.max(1.5, sizePx * 0.28)
            ctx.strokeStyle = isPaper ? 'rgba(255, 255, 255, 0.94)' : 'rgba(8, 14, 28, 0.92)'
            ctx.strokeText(line, node.labelX, ly)
          }
          ctx.fillStyle = isSel ? palette[node.tierKey] : ink
          ctx.fillText(line, node.labelX, ly)
        })
        ctx.restore()
      }

      ctx.restore()

      // 6. Bottom-left 4-Tier Academic Legend (obeys title/legend toggle)
      if (typo.masterVisible && typo.cooc.title.visible) {
        const legendPx = Math.max(8, Math.min(14, typo.cooc.title.size * 0.72))
        ctx.save()
        const legendX = 24
        const legendTop = height - 118
        ctx.fillStyle = isPaper ? 'rgba(255, 255, 255, 0.9)' : 'rgba(13, 19, 34, 0.84)'
        ctx.strokeStyle = isPaper ? 'rgba(20, 24, 34, 0.12)' : 'rgba(255, 255, 255, 0.14)'
        ctx.lineWidth = 1
        ctx.beginPath()
        ctx.roundRect(legendX - 10, legendTop - 10, 142, 102, 10)
        ctx.fill()
        ctx.stroke()

        TIER_ORDER.forEach((tier, idx) => {
          const y = legendTop + 10 + idx * 21
          ctx.fillStyle = palette[tier]
          ctx.beginPath()
          ctx.arc(legendX + 6, y, 5.5, 0, Math.PI * 2)
          ctx.fill()
          ctx.fillStyle = ink
          ctx.font = `600 ${legendPx.toFixed(1)}px ${fontCss}`
          ctx.textAlign = 'left'
          ctx.textBaseline = 'middle'
          const cnt = data?.meta.tier_counts?.[tier]
          ctx.fillText(`${TIER_DISPLAY[tier]}${typeof cnt === 'number' ? ` (${cnt})` : ''}`, legendX + 18, y + 0.5)
        })
        ctx.restore()
      }
    },
    [
      adjacency,
      data?.meta.tier_counts,
      edgeOpacity,
      filteredEdges,
      fontCss,
      layout,
      palette,
      paperWhiteBg,
      showOrbits,
      subtitleText,
      titleText,
      typo.cooc.title.size,
      typo.cooc.title.visible,
      typo.haloMode,
      typo.masterVisible,
      weightNum,
    ],
  )

  // Paint live canvas whenever state/viewport changes
  useEffect(() => {
    const canvas = canvasRef.current
    if (!canvas || typeof window === 'undefined') return
    const ctx = canvas.getContext('2d')
    if (!ctx) return
    const { w, h } = sizeRef.current
    const dpr = Math.min(window.devicePixelRatio || 1, 2)
    canvas.width = Math.round(w * dpr)
    canvas.height = Math.round(h * dpr)
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
    paintPublicationCanvas(ctx, w, h, viewportRef.current, hoveredNodeId || selectedNodeId)
  }, [paintPublicationCanvas, hoveredNodeId, selectedNodeId, renderTick])

  function pointerToWorld(e: React.PointerEvent<HTMLCanvasElement> | React.WheelEvent<HTMLCanvasElement>) {
    const rect = canvasRef.current?.getBoundingClientRect()
    if (!rect) return { sx: 0, sy: 0, wx: 0, wy: 0 }
    const sx = e.clientX - rect.left
    const sy = e.clientY - rect.top
    const vp = viewportRef.current
    return { sx, sy, wx: (sx - vp.x) / vp.k, wy: (sy - vp.y) / vp.k }
  }

  function hitTestNode(wx: number, wy: number): PlacedNode | null {
    for (let i = layout.placed.length - 1; i >= 0; i -= 1) {
      const n = layout.placed[i]
      if (Math.hypot(wx - n.x, wy - n.y) <= n.radius + 5) return n
    }
    return null
  }

  function handlePointerDown(e: React.PointerEvent<HTMLCanvasElement>) {
    if (e.button === 2) return
    dragRef.current = {
      active: true,
      startX: e.clientX,
      startY: e.clientY,
      origX: viewportRef.current.x,
      origY: viewportRef.current.y,
      moved: false,
    }
    e.currentTarget.setPointerCapture(e.pointerId)
  }

  function handlePointerMove(e: React.PointerEvent<HTMLCanvasElement>) {
    const drag = dragRef.current
    if (drag.active) {
      const dx = e.clientX - drag.startX
      const dy = e.clientY - drag.startY
      if (Math.hypot(dx, dy) > 3) drag.moved = true
      viewportRef.current = { ...viewportRef.current, x: drag.origX + dx, y: drag.origY + dy }
      setRenderTick((t) => t + 1)
      return
    }
    const { wx, wy } = pointerToWorld(e)
    const hit = hitTestNode(wx, wy)
    const nextHover = hit?.id ?? null
    if (nextHover !== hoveredNodeId) setHoveredNodeId(nextHover)
    if (canvasRef.current) canvasRef.current.style.cursor = hit ? 'pointer' : 'grab'
  }

  function handlePointerUp(e: React.PointerEvent<HTMLCanvasElement>) {
    const wasMoved = dragRef.current.moved
    dragRef.current.active = false
    try {
      e.currentTarget.releasePointerCapture(e.pointerId)
    } catch {
      // ignore
    }
    if (!wasMoved) {
      const { wx, wy } = pointerToWorld(e)
      const hit = hitTestNode(wx, wy)
      setSelectedNodeId(hit?.id ?? null)
    }
  }

  function handleContextMenu(e: React.MouseEvent<HTMLCanvasElement>) {
    e.preventDefault()
    setSelectedNodeId(null)
    setHoveredNodeId(null)
    fitView()
  }

  function handleWheel(e: React.WheelEvent<HTMLCanvasElement>) {
    e.preventDefault()
    const { sx, sy } = pointerToWorld(e)
    const vp = viewportRef.current
    const factor = e.deltaY < 0 ? 1.12 : 0.89
    const nextK = Math.min(3.2, Math.max(0.38, vp.k * factor))
    const ratio = nextK / vp.k
    viewportRef.current = {
      x: sx - (sx - vp.x) * ratio,
      y: sy - (sy - vp.y) * ratio,
      k: nextK,
    }
    setRenderTick((t) => t + 1)
  }

  function zoomBy(factor: number) {
    const { w, h } = sizeRef.current
    const vp = viewportRef.current
    const nextK = Math.min(3.2, Math.max(0.38, vp.k * factor))
    const ratio = nextK / vp.k
    viewportRef.current = {
      x: w * 0.5 - (w * 0.5 - vp.x) * ratio,
      y: h * 0.5 - (h * 0.5 - vp.y) * ratio,
      k: nextK,
    }
    setRenderTick((t) => t + 1)
  }

  // Export 300DPI (3x) Publication PNG
  function handleExportPng3x() {
    if (!layout.placed.length) return
    const exportW = 1200
    const exportH = 860
    const scale = 3
    const offscreen = document.createElement('canvas')
    offscreen.width = exportW * scale
    offscreen.height = exportH * scale
    const ctx = offscreen.getContext('2d')
    if (!ctx) return
    ctx.setTransform(scale, 0, 0, scale, 0, 0)
    const outer = layout.orbitRadii.periphery + 95
    const k = Math.min((exportW - 120) / (outer * 2), (exportH - 140) / (outer * 2))
    paintPublicationCanvas(ctx, exportW, exportH, { x: exportW * 0.5, y: exportH * 0.54, k }, null)
    const url = offscreen.toDataURL('image/png')
    const a = document.createElement('a')
    a.href = url
    a.download = `cooccurrence-core-periphery-300dpi-${Date.now()}.png`
    a.click()
    onNotify({ type: 'success', message: '已导出 300DPI (3x) 高清期刊 PNG 图' })
  }

  // Export Standalone Vector SVG for Journal Submission
  function handleExportSvg() {
    if (!layout.placed.length) return
    const W = 1200
    const H = 860
    const outer = layout.orbitRadii.periphery + 95
    const k = Math.min((W - 120) / (outer * 2), (H - 140) / (outer * 2))
    const ox = W * 0.5
    const oy = H * 0.54
    const bg = paperWhiteBg ? '#ffffff' : '#080e1c'
    const ink = paperWhiteBg ? '#181d27' : '#f1f5f9'
    const muted = paperWhiteBg ? '#5c6677' : '#94a3b8'
    const maxCo = Math.max(1, ...filteredEdges.map((e) => e.co_count || 1))

    const showTitle = typo.masterVisible && typo.cooc.title.visible
    const svgTitlePx = typo.cooc.title.size
    const svgSubPx = Math.max(7.5, svgTitlePx * 0.68)
    const svg: string[] = [
      `<?xml version="1.0" encoding="UTF-8"?>`,
      `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">`,
      `<rect width="100%" height="100%" fill="${bg}"/>`,
      ...(showTitle
        ? [
            `<text x="28" y="${(18 + svgTitlePx).toFixed(1)}" font-family="${escapeXml(fontSvg)}" font-size="${svgTitlePx.toFixed(1)}" font-weight="700" fill="${ink}">${escapeXml(titleText)}</text>`,
            `<text x="28" y="${(24 + svgTitlePx + svgSubPx * 1.2).toFixed(1)}" font-family="${escapeXml(fontSvg)}" font-size="${svgSubPx.toFixed(1)}" fill="${muted}">${escapeXml(subtitleText)}</text>`,
          ]
        : []),
      `<g transform="translate(${ox.toFixed(1)}, ${oy.toFixed(1)}) scale(${k.toFixed(4)})">`,
    ]

    if (showOrbits) {
      for (const tier of [...TIER_ORDER].reverse()) {
        const r = layout.orbitRadii[tier]
        const col = palette[tier]
        svg.push(
          `<circle cx="0" cy="0" r="${r.toFixed(1)}" fill="${col}" fill-opacity="0.03" stroke="${col}" stroke-opacity="0.52" stroke-width="${(1.25 / k).toFixed(2)}" stroke-dasharray="${(5 / k).toFixed(1)} ${(5 / k).toFixed(1)}"/>`,
        )
      }
    }

    svg.push(`<g stroke-linecap="round">`)
    for (const edge of filteredEdges) {
      const src = layout.nodeMap.get(edge.source)
      const tgt = layout.nodeMap.get(edge.target)
      if (!src || !tgt) continue
      const higherTier = tierRank(src.tierKey) <= tierRank(tgt.tierKey) ? src.tierKey : tgt.tierKey
      const col = palette[higherTier]
      const normW = Math.sqrt((edge.co_count || 1) / maxCo)
      const sw = (0.75 + normW * 3.1) / Math.sqrt(k)
      const op = edgeOpacity * (0.45 + normW * 0.65)
      svg.push(
        `<line x1="${src.x.toFixed(1)}" y1="${src.y.toFixed(1)}" x2="${tgt.x.toFixed(1)}" y2="${tgt.y.toFixed(1)}" stroke="${col}" stroke-opacity="${op.toFixed(2)}" stroke-width="${sw.toFixed(2)}"/>`,
      )
    }
    svg.push(`</g><g>`)

    const ordered = [...layout.placed].sort((a, b) => tierRank(b.tierKey) - tierRank(a.tierKey))
    for (const node of ordered) {
      svg.push(
        `<circle cx="${node.x.toFixed(1)}" cy="${node.y.toFixed(1)}" r="${node.radius.toFixed(1)}" fill="${palette[node.tierKey]}" stroke="${bg}" stroke-width="${(1.5 / Math.sqrt(k)).toFixed(2)}"/>`,
      )
    }
    svg.push(`</g><g font-family="${escapeXml(fontSvg)}">`)
    for (const node of ordered) {
      if (!node.labelVisible) continue
      const fSize = node.labelFontSize
      const lineH = fSize * 1.24
      const totalH = (node.labelLines.length - 1) * lineH
      const anchor = node.labelAlign === 'left' ? 'start' : node.labelAlign === 'right' ? 'end' : 'middle'
      const fw = String(node.tierKey === 'core' ? Math.max(600, weightNum) : weightNum)
      if (Math.hypot(node.labelX - node.origLabelX, node.labelY - node.origLabelY) > 9) {
        const sx = node.x + Math.cos(node.angle) * (node.radius + 1.5)
        const sy = node.y + Math.sin(node.angle) * (node.radius + 1.5)
        svg.push(
          `<line x1="${sx.toFixed(1)}" y1="${sy.toFixed(1)}" x2="${node.labelX.toFixed(1)}" y2="${node.labelY.toFixed(1)}" stroke="${muted}" stroke-opacity="0.45" stroke-width="${(0.75 / Math.sqrt(k)).toFixed(2)}"/>`,
        )
      }
      const strokeAttr =
        typo.haloMode !== 'none'
          ? ` paint-order="stroke" stroke="${bg}" stroke-width="${Math.max(1.5, fSize * 0.28).toFixed(1)}"`
          : ''
      node.labelLines.forEach((line, idx) => {
        const ly = node.labelY - totalH * 0.5 + idx * lineH
        svg.push(
          `<text x="${node.labelX.toFixed(1)}" y="${ly.toFixed(1)}" text-anchor="${anchor}" dominant-baseline="central" font-size="${fSize.toFixed(1)}" font-weight="${fw}" fill="${ink}"${strokeAttr}>${escapeXml(line)}</text>`,
        )
      })
    }
    svg.push(`</g></g>`)

    // Bottom-left 4-tier legend in SVG
    if (showTitle) {
      const lx = 28
      const lyTop = H - 122
      const legPx = Math.max(8, Math.min(14, svgTitlePx * 0.72))
      svg.push(
        `<g>`,
        `<rect x="${lx - 10}" y="${lyTop - 10}" width="146" height="104" rx="10" fill="${bg}" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="1"/>`,
      )
      TIER_ORDER.forEach((tier, idx) => {
        const y = lyTop + 11 + idx * 21
        const cnt = data?.meta.tier_counts?.[tier]
        svg.push(
          `<circle cx="${lx + 6}" cy="${y}" r="5.5" fill="${palette[tier]}"/>`,
          `<text x="${lx + 18}" y="${y}" dominant-baseline="central" font-family="${escapeXml(fontSvg)}" font-size="${legPx.toFixed(1)}" font-weight="600" fill="${ink}">${TIER_DISPLAY[tier]}${typeof cnt === 'number' ? ` (${cnt})` : ''}</text>`,
        )
      })
      svg.push(`</g>`)
    }
    svg.push(`</svg>`)

    const blob = new Blob([svg.join('\n')], { type: 'image/svg+xml;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `cooccurrence-core-periphery-${Date.now()}.svg`
    a.click()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
    onNotify({ type: 'success', message: '已导出可编辑期刊矢量 SVG 图' })
  }

  async function copyMethodology() {
    if (!data?.meta.algorithm_summary) return
    try {
      await navigator.clipboard.writeText(data.meta.algorithm_summary)
      setCopiedMethod(true)
      window.setTimeout(() => setCopiedMethod(false), 1800)
      onNotify({ type: 'success', message: '已复制文献计量方法论说明' })
    } catch {
      onNotify({ type: 'error', message: '无法写入剪贴板' })
    }
  }

  const selectedNode = selectedNodeId ? layout.nodeMap.get(selectedNodeId) || null : null
  const cooccurringTopics = useMemo(() => {
    if (!selectedNode || !data) return []
    const items: Array<{ partner: PlacedNode; edge: CooccurrenceEdge }> = []
    for (const edge of data.edges) {
      if (edge.source === selectedNode.id) {
        const partner = layout.nodeMap.get(edge.target)
        if (partner) items.push({ partner, edge })
      } else if (edge.target === selectedNode.id) {
        const partner = layout.nodeMap.get(edge.source)
        if (partner) items.push({ partner, edge })
      }
    }
    return items.sort((a, b) => b.edge.co_count - a.edge.co_count).slice(0, 16)
  }, [data, layout.nodeMap, selectedNode])

  return (
    <div className="cooc-studio">
      {/* Left Scientific Control Sidebar */}
      <aside className="kg-sidebar cooc-sidebar">
        <div className="cooc-sidebar-head">
          <Orbit size={15} />
          <div>
            <b>词频共现 · 核心—边缘网络</b>
            <small>文献计量共词分析与期刊矢量出图</small>
          </div>
        </div>

        {/* Network Summary KPIs (with CiteSpace Q & Silhouette S) */}
        <div className="kg-sci-strip">
          <div>
            <b>{data?.meta.node_count ?? 0}</b>
            <span>主题</span>
          </div>
          <div>
            <b>{data?.meta.community_count ?? 0}</b>
            <span>聚类</span>
          </div>
          <div title="Louvain 模块度 Q（Q>0.3 结构显著）">
            <b>{data ? data.meta.modularity_q.toFixed(3) : '—'}</b>
            <span>模块度 Q</span>
          </div>
          <div title="CiteSpace 加权平均轮廓值 S（S>0.5 合理，S>0.7 高信度）">
            <b>{data?.meta.weighted_silhouette != null ? data.meta.weighted_silhouette.toFixed(3) : '—'}</b>
            <span>轮廓值 S</span>
          </div>
        </div>

        <SnapshotStatusBar
          snapshot={data?.snapshot}
          loading={loading}
          onRefresh={() => void fetchNetwork({ refresh: true })}
          refreshLabel="更新共现"
        />

        <div className="kg-sidebar-scroll">
          <GraphInsightPanel
            workspaceId={workspaceId}
            viewType="cooccurrence"
            projectId={filterProjectId}
            excludeDocIds={excludeDocIds}
            disabled={!data || data.nodes.length === 0}
            onNotify={onNotify}
          />

          {/* Literature Corpus & Per-Document Exclude Filter */}
          <CorpusFilterSection
            projects={projects}
            documents={documents}
            projectId={filterProjectId}
            excludeDocIds={excludeDocIds}
            onProjectChange={(pid) => {
              setFilterProjectId(pid)
              setSelectedNodeId(null)
            }}
            onExcludeChange={(ids) => {
              setExcludeDocIds(ids)
              setSelectedNodeId(null)
            }}
          />

          {/* Bibliometric Query Parameters */}
          <section className="kg-side-block">
            <div className="kg-side-block-head">
              <span>计量抽取参数</span>
              <button
                type="button"
                className="text-button"
                disabled={loading}
                onClick={() => void fetchNetwork({ refresh: true })}
              >
                <RefreshCw size={11} className={loading ? 'spin' : ''} /> 更新
              </button>
            </div>

            <div className="kg-tuning-body">
              <label className="kg-slider-row">
                <div>
                  <span>主题数量 Top-N</span>
                  <b>{topN}</b>
                </div>
                <input
                  type="range"
                  min={20}
                  max={100}
                  step={4}
                  value={topN}
                  onChange={(e) => setTopN(Number(e.target.value))}
                />
              </label>

              <label className="kg-slider-row">
                <div>
                  <span>最小词频</span>
                  <b>{minFreq}</b>
                </div>
                <input
                  type="range"
                  min={1}
                  max={10}
                  step={1}
                  value={minFreq}
                  onChange={(e) => setMinFreq(Number(e.target.value))}
                />
              </label>

              <label className="kg-slider-row">
                <div>
                  <span>最小共现次数</span>
                  <b>{minCooccurrence}</b>
                </div>
                <input
                  type="range"
                  min={1}
                  max={8}
                  step={1}
                  value={minCooccurrence}
                  onChange={(e) => setMinCooccurrence(Number(e.target.value))}
                />
              </label>
            </div>
          </section>

          {/* Dedicated Hierarchical Typography & Layer Visibility Panel */}
          <VizTypographyPanel
            scope="cooc"
            prefs={typo}
            onUpdate={updateTypo}
            onScaleBase={scaleBaseSize}
            onReset={resetTypo}
            defaultOpen={true}
          />

          {/* Visual Fine-Tuning */}
          <section className="kg-side-block">
            <div className="kg-side-block-head">
              <span>版面与视觉微调</span>
            </div>

            <div className="kg-tuning-body">
              <label className="kg-slider-row">
                <div>
                  <span>环间距缩放</span>
                  <b>{ringScale.toFixed(2)}x</b>
                </div>
                <input
                  type="range"
                  min={0.75}
                  max={1.35}
                  step={0.05}
                  value={ringScale}
                  onChange={(e) => setRingScale(Number(e.target.value))}
                />
              </label>

              <label className="kg-slider-row">
                <div>
                  <span>节点大小倍率</span>
                  <b>{nodeScale.toFixed(2)}x</b>
                </div>
                <input
                  type="range"
                  min={0.6}
                  max={1.6}
                  step={0.05}
                  value={nodeScale}
                  onChange={(e) => setNodeScale(Number(e.target.value))}
                />
              </label>

              <label className="kg-slider-row">
                <div>
                  <span>连线透明度</span>
                  <b>{Math.round(edgeOpacity * 100)}%</b>
                </div>
                <input
                  type="range"
                  min={0.08}
                  max={0.75}
                  step={0.02}
                  value={edgeOpacity}
                  onChange={(e) => setEdgeOpacity(Number(e.target.value))}
                />
              </label>

              {/* Color Palette Selector */}
              <div className="cooc-palette-group">
                <span>配色方案</span>
                {(['classic', 'ocean', 'champagne'] as const).map((key) => {
                  const item = PALETTES[key]
                  return (
                    <button
                      key={key}
                      type="button"
                      className={`cooc-palette-btn ${paletteKey === key ? 'active' : ''}`}
                      onClick={() => setPaletteKey(key)}
                    >
                      <span className="cooc-palette-swatches">
                        {TIER_ORDER.map((t) => (
                          <i key={t} style={{ background: item.colors[t] }} />
                        ))}
                      </span>
                      <b>{item.label}</b>
                    </button>
                  )
                })}
              </div>

              <label className="kg-toggle-line">
                <span>显示外圈虚线环轨</span>
                <input
                  type="checkbox"
                  checked={showOrbits}
                  onChange={(e) => setShowOrbits(e.target.checked)}
                />
              </label>

              <label className="kg-toggle-line">
                <span>隐藏低权重边</span>
                <input
                  type="checkbox"
                  checked={hideLowWeightEdges}
                  onChange={(e) => setHideLowWeightEdges(e.target.checked)}
                />
              </label>

              <label className="kg-toggle-line">
                <span>白色学术论文底图</span>
                <input
                  type="checkbox"
                  checked={paperWhiteBg}
                  onChange={(e) => setPaperWhiteBg(e.target.checked)}
                />
              </label>
            </div>
          </section>
        </div>

        {/* Publication Export Actions */}
        <div className="kg-sidebar-foot">
          <div className="kg-foot-row">
            <button
              type="button"
              className="primary-button"
              disabled={!layout.placed.length}
              onClick={handleExportPng3x}
            >
              <Download size={12} />
              300DPI PNG
            </button>
            <button
              type="button"
              className="secondary-button"
              disabled={!layout.placed.length}
              onClick={handleExportSvg}
            >
              <FileCode2 size={12} />
              矢量 SVG
            </button>
          </div>
          <button
            type="button"
            className="secondary-button kg-pause-btn"
            disabled={!data?.communities?.length}
            onClick={() => setShowClusterTable(true)}
            title="查看 CiteSpace 格式聚类统计表（含 Silhouette S、Mean Year、LLR 标签与三线表导出）"
          >
            <Table2 size={12} />
            CiteSpace 聚类统计表
          </button>
          <button type="button" className="secondary-button kg-pause-btn" onClick={fitView}>
            <RotateCcw size={12} />
            适配居中画布
          </button>
        </div>
      </aside>

      {/* Main Publication Canvas + Inspector + Collapsible Methodology Bar */}
      <div className="cooc-main">
        <div ref={stageRef} className="cooc-stage">
          <canvas
            ref={canvasRef}
            className="kg-canvas"
            onPointerDown={handlePointerDown}
            onPointerMove={handlePointerMove}
            onPointerUp={handlePointerUp}
            onPointerLeave={() => {
              if (!dragRef.current.active) setHoveredNodeId(null)
            }}
            onContextMenu={handleContextMenu}
            onWheel={handleWheel}
          />

          {layout.placed.length > 0 && (
            <div className="cooc-hint-pill">
              <span>左键查看主题计量详情 · 右键返回全局视角</span>
            </div>
          )}

          {loading && !data && (
            <div className="kg-empty-overlay">
              <div className="empty-state">
                <LoaderCircle className="spin" />
                <b>正在计算共词矩阵与 Core–Periphery 分层…</b>
              </div>
            </div>
          )}

          {!loading && (!data || !data.nodes.length) && (
            <div className="kg-empty-overlay">
              <div className="empty-state">
                <Orbit />
                <b>暂无可分析的主题共现数据</b>
                <span>请先在「文献库」上传并解析文献，或适当调低左侧「最小词频 / 最小共现次数」阈值</span>
              </div>
            </div>
          )}

          {/* Viewport Controls */}
          <div className="kg-viewport-controls">
            <button type="button" title="放大" onClick={() => zoomBy(1.22)}>
              <ZoomIn size={14} />
            </button>
            <button type="button" title="缩小" onClick={() => zoomBy(0.82)}>
              <ZoomOut size={14} />
            </button>
            <button type="button" title="适配全图" onClick={fitView}>
              <Maximize2 size={14} />
            </button>
          </div>

          {/* Right-side Topic Bibliometric Inspector Drawer */}
          {selectedNode && (
            <aside className="kg-inspector" aria-label="主题计量详情抽屉">
              <header className="kg-inspector-head">
                <div className="kg-inspector-title">
                  <div className="kg-inspector-badges">
                    <span
                      className="kg-type-badge"
                      style={{
                        background: `${palette[selectedNode.tierKey]}22`,
                        color: palette[selectedNode.tierKey],
                        borderColor: `${palette[selectedNode.tierKey]}55`,
                      }}
                    >
                      <i style={{ background: palette[selectedNode.tierKey] }} />
                      {TIER_CN[selectedNode.tierKey]}
                    </span>
                    <span className="kg-rel-chip">
                      {selectedNode.source === 'kg_entity' ? '知识图谱实体' : '术语抽取'}
                    </span>
                  </div>
                  <h4>{selectedNode.term}</h4>
                  <div className="kg-inspector-meta">
                    <span>社区 · {selectedNode.community_label || `社区 ${selectedNode.community_id + 1}`}</span>
                  </div>
                </div>
                <button
                  type="button"
                  className="kg-inspector-close"
                  onClick={() => setSelectedNodeId(null)}
                >
                  <X size={14} />
                </button>
              </header>

              <div className="kg-inspector-body">
                <section className="kg-inspector-section">
                  <h5>主题计量指标</h5>
                  <div className="kg-metrics-grid">
                    <div>
                      <small>频次 TF</small>
                      <b>{selectedNode.frequency}</b>
                    </div>
                    <div>
                      <small>文献数 DF</small>
                      <b>{selectedNode.doc_frequency}</b>
                    </div>
                    <div>
                      <small>TF-IDF</small>
                      <b>{selectedNode.tfidf.toFixed(3)}</b>
                    </div>
                    <div>
                      <small>PageRank</small>
                      <b>{selectedNode.pagerank.toFixed(4)}</b>
                    </div>
                    <div>
                      <small>介数</small>
                      <b>{selectedNode.betweenness.toFixed(4)}</b>
                    </div>
                    <div>
                      <small>k-core</small>
                      <b>{selectedNode.k_core}</b>
                    </div>
                  </div>
                </section>

                {cooccurringTopics.length > 0 && (
                  <section className="kg-inspector-section">
                    <h5>Top 共现主题（{cooccurringTopics.length}）</h5>
                    <div className="cooc-partner-list">
                      {cooccurringTopics.map(({ partner, edge }) => (
                        <button
                          key={partner.id}
                          type="button"
                          className="cooc-partner-row"
                          onClick={() => setSelectedNodeId(partner.id)}
                        >
                          <div className="cooc-partner-top">
                            <i style={{ background: palette[partner.tierKey] }} />
                            <b>{partner.term}</b>
                            <span>共现 {edge.co_count}</span>
                          </div>
                          <small>
                            Salton {edge.salton_cosine.toFixed(3)} · Jaccard {edge.jaccard.toFixed(3)}
                          </small>
                        </button>
                      ))}
                    </div>
                  </section>
                )}

                {selectedNode.sample_doc_ids?.length > 0 && (
                  <section className="kg-inspector-section">
                    <h5>关联代表文献</h5>
                    <div className="kg-doc-list">
                      {selectedNode.sample_doc_ids.map((did) => {
                        const doc = docMap.get(did)
                        if (!doc) return null
                        return (
                          <button
                            key={did}
                            type="button"
                            className="kg-doc-btn"
                            onClick={() => onOpenDocument(doc)}
                          >
                            <BookOpen size={12} />
                            <span>{doc.title}</span>
                          </button>
                        )
                      })}
                    </div>
                  </section>
                )}
              </div>
            </aside>
          )}
        </div>

        {/* Collapsible Bottom Scientific Methodology Bar */}
        {data?.meta.algorithm_summary && (
          <div className={`cooc-method-bar ${showMethodBar ? 'open' : ''}`}>
            <div className="cooc-method-head">
              <button
                type="button"
                className="cooc-method-toggle"
                onClick={() => setShowMethodBar((v) => !v)}
              >
                {showMethodBar ? <ChevronDown size={14} /> : <ChevronUp size={14} />}
                <b>科研方法论说明</b>
                <span>
                  Q={data.meta.modularity_q.toFixed(3)} · S={data.meta.weighted_silhouette?.toFixed(3) ?? '—'} · 覆盖{' '}
                  {data.meta.total_docs} 篇文献 / {data.meta.total_chunks} 切片
                </span>
              </button>
              <button type="button" className="small-button" onClick={() => void copyMethodology()}>
                {copiedMethod ? <Check size={12} /> : <Copy size={12} />}
                {copiedMethod ? '已复制' : '复制方法论'}
              </button>
            </div>
            {showMethodBar && <p className="cooc-method-text">{data.meta.algorithm_summary}</p>}
          </div>
        )}
      </div>

      {showClusterTable && data && (
        <CiteSpaceClusterTableModal
          title={`${workspaceName || '文献语料'} · 关键词共现聚类统计表`}
          subtitle={`Louvain 社区划分 + Dunning (1993) LLR 命名 · 覆盖 ${data.meta.total_docs} 篇文献 / ${data.meta.node_count} 主题`}
          rows={data.communities.map<CiteSpaceClusterRow>((c, idx) => ({
            clusterId: c.id,
            code: `(${String.fromCharCode(97 + idx)})`,
            size: c.size,
            silhouette: c.silhouette ?? null,
            meanYear: c.mean_year ?? null,
            llrLabel: c.llr_label || `#${c.id} ${c.hub_entity || c.label}`,
            displayLabel: c.label,
            topLlrTerms: c.top_llr_terms || [],
            fallbackTerms: c.top_entities || [],
          }))}
          modularityQ={data.meta.modularity_q}
          weightedSilhouette={data.meta.weighted_silhouette}
          totalDocs={data.meta.total_docs}
          onClose={() => setShowClusterTable(false)}
          onNotify={onNotify}
        />
      )}
    </div>
  )
}

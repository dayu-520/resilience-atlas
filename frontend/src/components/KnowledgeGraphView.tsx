import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowRight,
  BookOpen,
  ChevronDown,
  ChevronUp,
  Download,
  FileCode2,
  Focus,
  GitFork,
  Globe,
  Layers,
  LoaderCircle,
  Maximize2,
  Network,
  Orbit,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  Search,
  SlidersHorizontal,
  Sparkles,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react'
import { api } from '../lib/api'
import {
  useVizTypography,
  type VizTypographyPrefs,
} from '../lib/vizTypography'
import { useAppStore } from '../store'
import type {
  DocumentItem,
  KGBuildStatus,
  KGCommunity,
  KGEdge,
  KGNode,
  KGStats,
  KnowledgeGraphData,
  ResearchProject,
} from '../types'
import { CorpusFilterSection } from './CorpusFilterSection'
import { SnapshotStatusBar } from './SnapshotStatusBar'
import { GraphInsightPanel } from './GraphInsightPanel'
import { VizTypographyPanel } from './VizTypographyPanel'

interface Props {
  workspaceId: string
  documents: DocumentItem[]
  projects?: ResearchProject[]
  editable: boolean
  onOpenDocument: (doc: DocumentItem) => void
  onNotify: (item: { type: 'success' | 'error' | 'info'; message: string }) => void
  onStatsChange?: (stats: KGStats | null) => void
}

type ViewMode = '3d' | '2d'
type Layout2D = 'force' | 'louvain' | 'core_ring'
type LabelDensity = 'core' | 'balanced' | 'all'

const LEGACY_ENTITY_TYPE_COLORS: Record<string, string> = {
  '基础设施/设施装备': '#06b6d4',
  '应用场景/运行活动': '#14b8a6',
  '研究概念/理论': '#3b82f6',
  '评价指标': '#10b981',
  '研究方法/空间模型': '#a78bfa',
  '地理区域/案例地': '#f59e0b',
  '空间数据源': '#38bdf8',
  '政策/规划策略': '#f472b6',
  '灾害/风险因子': '#f43f5e',
}

const DYNAMIC_TYPE_PALETTE = [
  '#3b82f6', // royal blue
  '#10b981', // emerald
  '#a78bfa', // violet
  '#f59e0b', // amber
  '#06b6d4', // cyan
  '#f472b6', // pink
  '#f43f5e', // rose
  '#14b8a6', // teal
  '#6366f1', // indigo
  '#84cc16', // lime
  '#fb923c', // orange
  '#ec4899', // magenta
  '#38bdf8', // sky
  '#eab308', // gold
]

const COMMUNITY_PALETTE = [
  '#38bdf8', // luminous cyan
  '#f59e0b', // liquid amber gold
  '#10b981', // emerald
  '#a78bfa', // cosmic violet
  '#f43f5e', // coral rose
  '#6366f1', // indigo
  '#14b8a6', // teal
  '#ec4899', // magenta
  '#eab308', // warm gold
  '#06b6d4', // sky cyan
]

const TIER_LABELS: Record<string, { label: string; color: string }> = {
  core: { label: 'Core 核心', color: '#e05263' },
  semicore: { label: 'Semicore 次核心', color: '#d99b26' },
  semiperiphery: { label: 'Semiperiphery 半边缘', color: '#10b981' },
  periphery: { label: 'Periphery 边缘', color: '#3b82f6' },
}

function stableHashIndex(text: string, mod: number): number {
  let h = 0
  for (let i = 0; i < text.length; i += 1) {
    h = (h * 31 + text.charCodeAt(i)) >>> 0
  }
  return mod > 0 ? h % mod : 0
}

function colorForType(entityType: string, dynamicColorMap?: Map<string, string>): string {
  if (!entityType) return '#94a3b8'
  const mapped = dynamicColorMap?.get(entityType)
  if (mapped) return mapped
  if (LEGACY_ENTITY_TYPE_COLORS[entityType]) return LEGACY_ENTITY_TYPE_COLORS[entityType]
  return DYNAMIC_TYPE_PALETTE[stableHashIndex(entityType, DYNAMIC_TYPE_PALETTE.length)]
}

function colorForCommunity(communityId: number | undefined): string {
  const idx = Math.abs(communityId ?? 0) % COMMUNITY_PALETTE.length
  return COMMUNITY_PALETTE[idx]
}

function hexToRgb(hex: string): [number, number, number] {
  const clean = hex.replace('#', '')
  const full = clean.length === 3 ? clean.split('').map((c) => c + c).join('') : clean
  const num = parseInt(full, 16)
  if (!Number.isFinite(num)) return [148, 163, 184]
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

function readIsDark(): boolean {
  if (typeof document === 'undefined') return false
  return document.documentElement.dataset.theme === 'dark'
}

/** Word-safe label formatter: never slices inside an English word. */
function formatNodeLabelLines(raw: string): string[] {
  const clean = raw.trim()
  if (!clean) return ['']
  const hasAscii = /[A-Za-z]/.test(clean)
  if (hasAscii) {
    if (clean.length <= 15) return [clean]
    // Find space or hyphen closest to midpoint
    const mid = Math.floor(clean.length / 2)
    let splitIdx = -1
    let bestDist = Infinity
    for (let i = 2; i < clean.length - 2; i += 1) {
      if (clean[i] === ' ' || clean[i] === '-') {
        const d = Math.abs(i - mid)
        if (d < bestDist) {
          bestDist = d
          splitIdx = i
        }
      }
    }
    if (splitIdx > 0) {
      const keepHyphen = clean[splitIdx] === '-'
      const l1 = clean.slice(0, keepHyphen ? splitIdx + 1 : splitIdx).trim()
      const l2 = clean.slice(splitIdx + 1).trim()
      if (l1 && l2) return [l1, l2.length > 18 ? `${l2.slice(0, 17)}…` : l2]
    }
    return [clean]
  }
  // Pure CJK
  if (clean.length < 6) return [clean]
  if (clean.length <= 12) {
    const mid = Math.ceil(clean.length / 2)
    return [clean.slice(0, mid), clean.slice(mid)]
  }
  return [clean.slice(0, 6), `${clean.slice(6, 11)}…`]
}

function drawRoundedRect(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  r: number,
) {
  const rad = Math.min(r, w / 2, h / 2)
  ctx.beginPath()
  ctx.moveTo(x + rad, y)
  ctx.arcTo(x + w, y, x + w, y + h, rad)
  ctx.arcTo(x + w, y + h, x, y + h, rad)
  ctx.arcTo(x, y + h, x, y, rad)
  ctx.arcTo(x, y, x + w, y, rad)
  ctx.closePath()
}

interface GraphSimNode extends KGNode {
  // 2D coordinates
  x: number
  y: number
  vx: number
  vy: number
  tx: number
  ty: number
  pinned?: boolean
  // 3D base coordinates (normalized around origin)
  x3: number
  y3: number
  z3: number
  // Last projected screen coords (for hit-testing & export)
  sx: number
  sy: number
  sz: number
  screenR: number
  // Metrics
  baseRadius: number
  commId: number
  commLabel: string
  computedDegree: number
}

interface GraphSimEdge extends KGEdge {
  curveOffset: number
}

interface CommunityCentroid {
  id: number
  label: string
  size: number
  color: string
  x3: number
  y3: number
  z3: number
  r3: number
  x2: number
  y2: number
  r2: number
}

interface StarParticle {
  x: number
  y: number
  size: number
  alpha: number
  phase: number
  tint: string
}

interface Cam2D {
  x: number
  y: number
  k: number
}

interface Cam3D {
  yaw: number
  pitch: number
  zoom: number
  cx: number
  cy: number
  cz: number
}

interface LabelBox {
  x0: number
  y0: number
  x1: number
  y1: number
}

function boxesOverlap(a: LabelBox, b: LabelBox, pad = 2): boolean {
  return !(a.x1 + pad < b.x0 || a.x0 - pad > b.x1 || a.y1 + pad < b.y0 || a.y0 - pad > b.y1)
}

function findNodeLabelPlacement(
  cx: number,
  cy: number,
  rad: number,
  boxW: number,
  boxH: number,
  placed: LabelBox[],
  forceDraw: boolean,
): { box: LabelBox; anchorX: number; topY: number } | null {
  const gap = Math.max(4, rad + 5)
  const candidates = [
    // 1. Below node (default)
    { anchorX: cx, topY: cy + gap },
    // 2. Above node
    { anchorX: cx, topY: cy - gap - boxH },
    // 3. Right of node
    { anchorX: cx + gap + boxW * 0.5, topY: cy - boxH * 0.5 },
    // 4. Left of node
    { anchorX: cx - gap - boxW * 0.5, topY: cy - boxH * 0.5 },
  ]
  for (const cand of candidates) {
    const box: LabelBox = {
      x0: cand.anchorX - boxW * 0.5,
      y0: cand.topY,
      x1: cand.anchorX + boxW * 0.5,
      y1: cand.topY + boxH,
    }
    if (!placed.some((b) => boxesOverlap(box, b, 2))) {
      return { box, anchorX: cand.anchorX, topY: cand.topY }
    }
  }
  if (forceDraw) {
    const first = candidates[0]
    return {
      box: {
        x0: first.anchorX - boxW * 0.5,
        y0: first.topY,
        x1: first.anchorX + boxW * 0.5,
        y1: first.topY + boxH,
      },
      anchorX: first.anchorX,
      topY: first.topY,
    }
  }
  return null
}

function findEdgeLabelPlacement(
  sx: number,
  sy: number,
  cx: number,
  cy: number,
  tx: number,
  ty: number,
  boxW: number,
  boxH: number,
  placed: LabelBox[],
  forceDraw: boolean,
): { x: number; y: number; box: LabelBox } | null {
  const tSlots = [0.5, 0.36, 0.64, 0.26, 0.74]
  let fallback: { x: number; y: number; box: LabelBox } | null = null
  for (const t of tSlots) {
    const inv = 1 - t
    const px = inv * inv * sx + 2 * inv * t * cx + t * t * tx
    const py = inv * inv * sy + 2 * inv * t * cy + t * t * ty
    const box: LabelBox = {
      x0: px - boxW * 0.5,
      y0: py - boxH * 0.5,
      x1: px + boxW * 0.5,
      y1: py + boxH * 0.5,
    }
    if (!fallback) fallback = { x: px, y: py, box }
    if (!placed.some((b) => boxesOverlap(box, b, 2.5))) {
      return { x: px, y: py, box }
    }
  }
  return forceDraw ? fallback : null
}

function computeQuadraticControl(
  sx: number,
  sy: number,
  tx: number,
  ty: number,
  curveOffset: number,
) {
  const mx = (sx + tx) * 0.5
  const my = (sy + ty) * 0.5
  const dx = tx - sx
  const dy = ty - sy
  const len = Math.hypot(dx, dy) || 1
  const nx = -dy / len
  const ny = dx / len
  const lift = curveOffset * Math.min(48, Math.max(12, len * 0.14))
  return { cx: mx + nx * lift, cy: my + ny * lift }
}

function pointToQuadraticDistance(
  px: number,
  py: number,
  sx: number,
  sy: number,
  cx: number,
  cy: number,
  tx: number,
  ty: number,
): number {
  let minD = Infinity
  for (let i = 1; i < 10; i += 1) {
    const t = i / 10
    const inv = 1 - t
    const bx = inv * inv * sx + 2 * inv * t * cx + t * t * tx
    const by = inv * inv * sy + 2 * inv * t * cy + t * t * ty
    const d = Math.hypot(px - bx, py - by)
    if (d < minD) minD = d
  }
  return minD
}

export function KnowledgeGraphView({
  workspaceId,
  documents,
  projects = [],
  editable,
  onOpenDocument,
  onNotify,
  onStatsChange,
}: Props) {
  const viewerId = useAppStore((s) => s.user?.id)
  const workspaceRole = useAppStore((s) => s.workspace?.role)

  const [result, setResult] = useState<{ scope: string; value: KnowledgeGraphData } | null>(null)
  const [loading, setLoading] = useState(false)
  const [statusResult, setStatusResult] = useState<{ scope: string; value: KGBuildStatus } | null>(null)

  // Controls and filters
  const [viewMode, setViewMode] = useState<ViewMode>('3d')
  const [layout2D, setLayout2D] = useState<Layout2D>('louvain')
  const [selectedType, setSelectedType] = useState<string>('')
  const [activeCommunityId, setActiveCommunityId] = useState<number | null>(null)
  const [searchQuery, setSearchQuery] = useState('')
  const [maxNodes, setMaxNodes] = useState(90)
  const [filterProjectId, setFilterProjectId] = useState<string | null>(null)
  const [refining, setRefining] = useState(false)
  const [excludeDocIds, setExcludeDocIds] = useState<string[]>([])

  const sourceVersions = useMemo(
    () => documents.map((doc) => [doc.id, doc.updated_at, doc.status, doc.review_status, doc.project_id]).sort(),
    [documents],
  )
  const queryScope = JSON.stringify([workspaceId, viewerId, workspaceRole, sourceVersions, selectedType, searchQuery.trim(), maxNodes, filterProjectId, excludeDocIds])
  const graphData = result?.scope === queryScope ? result.value : null
  const buildStatus = statusResult?.scope === queryScope ? statusResult.value : null
  const activeScopeRef = useRef<string | null>(queryScope)
  const requestSeqRef = useRef(0)
  useLayoutEffect(() => {
    activeScopeRef.current = queryScope
    return () => {
      activeScopeRef.current = null
      requestSeqRef.current += 1
    }
  }, [queryScope])

  // Visual tuning sliders
  const [showVisualControls, setShowVisualControls] = useState(false)
  // Shared hierarchical typography synced across Chord / Co-occurrence / KG
  const {
    prefs: typo,
    updatePrefs: updateTypo,
    scaleBaseSize,
    resetPrefs: resetTypo,
    fontCss,
    fontSvg,
    weightNum,
  } = useVizTypography()
  const [spacingScale, setSpacingScale] = useState(1.0)
  const [nodeScale, setNodeScale] = useState(1.0)
  const [edgeOpacity, setEdgeOpacity] = useState(0.42)
  const [labelDensity, setLabelDensity] = useState<LabelDensity>('balanced')
  const [autoRotate, setAutoRotate] = useState(true)
  const [showClusterHalos, setShowClusterHalos] = useState(true)
  const [physicsPaused, setPhysicsPaused] = useState(false)

  // Selection
  const [selectedNodeState, setSelectedNode] = useState<GraphSimNode | null>(null)
  const [selectedEdgeState, setSelectedEdge] = useState<KGEdge | null>(null)
  const selectedNode = graphData ? selectedNodeState : null
  const selectedEdge = graphData ? selectedEdgeState : null

  const canvasRef = useRef<HTMLCanvasElement | null>(null)
  const stageRef = useRef<HTMLDivElement | null>(null)

  const nodesRef = useRef<GraphSimNode[]>([])
  const nodeMapRef = useRef<Map<string, GraphSimNode>>(new Map())
  const edgesRef = useRef<GraphSimEdge[]>([])
  const adjacencyRef = useRef<Map<string, Set<string>>>(new Map())
  const centroidsRef = useRef<CommunityCentroid[]>([])

  // Live refs synced with React state for 60fps loop
  const viewModeRef = useRef<ViewMode>(viewMode)
  viewModeRef.current = viewMode
  const layout2DRef = useRef<Layout2D>(layout2D)
  layout2DRef.current = layout2D
  const activeCommunityRef = useRef<number | null>(activeCommunityId)
  activeCommunityRef.current = activeCommunityId
  const spacingRef = useRef(spacingScale)
  spacingRef.current = spacingScale
  const nodeScaleRef = useRef(nodeScale)
  nodeScaleRef.current = nodeScale
  const typoRef = useRef<VizTypographyPrefs>(typo)
  typoRef.current = typo
  const fontCssRef = useRef(fontCss)
  fontCssRef.current = fontCss
  const fontWeightRef = useRef(weightNum)
  fontWeightRef.current = weightNum
  const edgeOpacityRef = useRef(edgeOpacity)
  edgeOpacityRef.current = edgeOpacity
  const labelDensityRef = useRef<LabelDensity>(labelDensity)
  labelDensityRef.current = labelDensity
  const autoRotateRef = useRef(autoRotate)
  autoRotateRef.current = autoRotate
  const showHalosRef = useRef(showClusterHalos)
  showHalosRef.current = showClusterHalos
  const physicsPausedRef = useRef(physicsPaused)
  physicsPausedRef.current = physicsPaused
  const selectedNodeIdRef = useRef<string | null>(null)
  selectedNodeIdRef.current = selectedNode?.id ?? null
  const selectedEdgeIdRef = useRef<string | null>(null)
  selectedEdgeIdRef.current = selectedEdge?.id ?? null
  const hoveredNodeIdRef = useRef<string | null>(null)
  const hoveredEdgeIdRef = useRef<string | null>(null)

  const alphaRef = useRef(0.6)
  const sizeRef = useRef({ w: 820, h: 560 })
  const isDarkRef = useRef(readIsDark())

  const cam2DRef = useRef<Cam2D>({ x: 410, y: 280, k: 1 })
  const targetCam2DRef = useRef<Cam2D | null>(null)

  const cam3DRef = useRef<Cam3D>({ yaw: 0.45, pitch: 0.22, zoom: 1.0, cx: 0, cy: 0, cz: 0 })
  const targetCam3DRef = useRef<Cam3D | null>(null)
  const vel3DRef = useRef({ dyaw: 0, dpitch: 0 })

  const dragRef = useRef<{
    kind: 'orbit' | 'pan' | 'node' | null
    nodeId?: string
    startX: number
    startY: number
    lastX: number
    lastY: number
    origX: number
    origY: number
    moved: boolean
  }>({ kind: null, startX: 0, startY: 0, lastX: 0, lastY: 0, origX: 0, origY: 0, moved: false })

  // Deterministic cosmic starfield
  const starsRef = useRef<StarParticle[]>(
    Array.from({ length: 165 }, (_, i) => ({
      x: ((i * 73.13 + 17) % 100) / 100,
      y: ((i * 41.77 + 29) % 100) / 100,
      size: 0.7 + (i % 4) * 0.45,
      alpha: 0.16 + (i % 6) * 0.11,
      phase: (i * 0.91) % (Math.PI * 2),
      tint: i % 5 === 0 ? '#7dd3fc' : i % 7 === 0 ? '#fde68a' : '#e2e8f0',
    })),
  )

  const docMap = useMemo(() => {
    const map = new Map<string, DocumentItem>()
    for (const d of documents) map.set(d.id, d)
    return map
  }, [documents])


  const inFlightRef = useRef(false)
  const hasDataRef = useRef(false)
  hasDataRef.current = Boolean(graphData)

  const fetchGraph = useCallback(
    async (options: { silent?: boolean; useSaved?: boolean; refresh?: boolean } = {}) => {
      if (!workspaceId || activeScopeRef.current !== queryScope) return
      const seq = ++requestSeqRef.current
      inFlightRef.current = true
      if (!options.silent) {
        setResult(null)
        onStatsChange?.(null)
        setLoading(true)
      }
      try {
        const isFilterQuery = Boolean(searchQuery.trim() || selectedType)
        const data = await api.knowledgeGraph(workspaceId, {
          entityType: selectedType || undefined,
          q: searchQuery.trim() || undefined,
          maxNodes,
          projectId: filterProjectId || undefined,
          excludeDocIds: excludeDocIds.length ? excludeDocIds : undefined,
          useSaved: !isFilterQuery && options.useSaved,
          refresh: options.refresh,
        })
        if (seq !== requestSeqRef.current) return
        if (!options.silent) {
          setSelectedNode(null)
          setSelectedEdge(null)
        }
        setResult({ scope: queryScope, value: data })
        onStatsChange?.(data.stats)
      } catch (error) {
        if (seq !== requestSeqRef.current) return
        if (!options.silent) {
          setResult(null)
          onStatsChange?.(null)
          onNotify({
            type: 'error',
            message: error instanceof Error ? error.message : '无法加载科研知识图谱',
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
      maxNodes,
      onNotify,
      onStatsChange,
      searchQuery,
      selectedType,
      queryScope,
      workspaceId,
    ],
  )

  const statusSeqRef = useRef(0)
  const fetchStatus = useCallback(async () => {
    const seq = ++statusSeqRef.current
    try {
      const st = await api.knowledgeGraphStatus(workspaceId)
      if (activeScopeRef.current !== queryScope || seq !== statusSeqRef.current) return null
      setStatusResult({ scope: queryScope, value: st })
      return st
    } catch {
      if (activeScopeRef.current === queryScope && seq === statusSeqRef.current) setStatusResult(null)
      return null
    }
  }, [queryScope, workspaceId])

  useEffect(() => {
    const timer = window.setTimeout(() => void fetchGraph({ useSaved: true }), 120)
    const onFocus = () => {
      if (inFlightRef.current) return
      void fetchGraph({ useSaved: true, silent: hasDataRef.current })
    }
    window.addEventListener('focus', onFocus)
    return () => {
      window.clearTimeout(timer)
      window.removeEventListener('focus', onFocus)
    }
    // The scope identifies the inputs to the current request.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [queryScope])

  useEffect(() => {
    void fetchStatus()
  }, [fetchStatus])

  // Poll build status & progressively refresh graph while running
  useEffect(() => {
    if (buildStatus?.status !== 'running') return
    let active = true
    let ticks = 0
    const timer = window.setInterval(async () => {
      ticks += 1
      const st = await fetchStatus()
      if (!active) return
      if (ticks % 3 === 0) void fetchGraph({ silent: true, refresh: true })
      if (st && st.status !== 'running') {
        window.clearInterval(timer)
        void fetchGraph({ refresh: true })
        if (st.status === 'completed') {
          onNotify({
            type: 'success',
            message: `知识图谱构建完成：新增 ${st.entities_created} 个实体、${st.relations_created} 条关系`,
          })
        } else if (st.status === 'failed' && st.error) {
          onNotify({ type: 'error', message: `图谱构建失败：${st.error}` })
        }
      }
    }, 1500)
    return () => {
      active = false
      window.clearInterval(timer)
    }
  }, [buildStatus?.status, fetchGraph, fetchStatus, onNotify])

  async function handleBuildGraph(force = false) {
    const seq = ++statusSeqRef.current
    try {
      const st = await api.buildKnowledgeGraph(workspaceId, {
        force,
        project_id: filterProjectId || null,
        auto_refine: true,
      })
      if (activeScopeRef.current !== queryScope || seq !== statusSeqRef.current) return
      setStatusResult({ scope: queryScope, value: st })
      onNotify({
        type: 'info',
        message: force ? '已启动知识图谱全量重构任务' : '已启动知识图谱增量抽取任务（完成后自动 AI 消歧）',
      })
    } catch (error) {
      if (activeScopeRef.current !== queryScope || seq !== statusSeqRef.current) return
      setStatusResult(null)
      onNotify({
        type: 'error',
        message: error instanceof Error ? error.message : '启动知识图谱构建失败',
      })
    }
  }

  async function handleRefineGraph() {
    setRefining(true)
    try {
      const res = await api.refineKnowledgeGraph(workspaceId, {
        project_id: filterProjectId || null,
        use_llm: true,
      })
      onNotify({
        type: 'success',
        message: `AI 精炼完成：实体 ${res.before_entities} → ${res.after_entities}（合并 ${res.entities_merged}，去噪 ${res.noise_removed}，纠错类型 ${res.types_corrected}）`,
      })
      await fetchGraph({ refresh: true })
    } catch (error) {
      onNotify({
        type: 'error',
        message: error instanceof Error ? error.message : 'AI 图谱精炼失败',
      })
    } finally {
      setRefining(false)
    }
  }

  // Dynamically derive corpus-induced entity types & collision-free colors from actual graph data
  const entityTypes: string[] = useMemo(() => {
    const counts = new Map<string, number>()
    if (graphData?.stats?.type_counts) {
      for (const [k, v] of Object.entries(graphData.stats.type_counts)) {
        if (k && v > 0) counts.set(k, v)
      }
    }
    if (graphData?.nodes) {
      for (const n of graphData.nodes) {
        if (n.entity_type && !counts.has(n.entity_type)) {
          counts.set(n.entity_type, 1)
        }
      }
    }
    if (selectedType && !counts.has(selectedType)) {
      counts.set(selectedType, 0)
    }
    return Array.from(counts.entries())
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0], 'zh-CN'))
      .map(([k]) => k)
  }, [graphData, selectedType])

  const entityTypeColorMap = useMemo(() => {
    const map = new Map<string, string>()
    const used = new Set<string>()
    let paletteCursor = 0
    for (const etype of entityTypes) {
      const legacy = LEGACY_ENTITY_TYPE_COLORS[etype]
      if (legacy && !used.has(legacy)) {
        map.set(etype, legacy)
        used.add(legacy)
        continue
      }
      while (paletteCursor < DYNAMIC_TYPE_PALETTE.length && used.has(DYNAMIC_TYPE_PALETTE[paletteCursor])) {
        paletteCursor += 1
      }
      const picked =
        paletteCursor < DYNAMIC_TYPE_PALETTE.length
          ? DYNAMIC_TYPE_PALETTE[paletteCursor++]
          : DYNAMIC_TYPE_PALETTE[map.size % DYNAMIC_TYPE_PALETTE.length]
      map.set(etype, picked)
      used.add(picked)
    }
    return map
  }, [entityTypes])

  // Derive Louvain communities list (prefer backend NetworkX Louvain communities)
  const communities: KGCommunity[] = useMemo(() => {
    if (!graphData) return []
    if (graphData.communities && graphData.communities.length > 0) {
      return [...graphData.communities].sort((a, b) => b.size - a.size)
    }
    const grouped = new Map<number, KGNode[]>()
    for (const n of graphData.nodes) {
      const cid = n.community_id ?? Math.max(0, entityTypes.indexOf(n.entity_type))
      const list = grouped.get(cid) || []
      list.push(n)
      grouped.set(cid, list)
    }
    return Array.from(grouped.entries())
      .map(([id, list]) => {
        const sorted = [...list].sort(
          (a, b) => (b.pagerank ?? b.mention_count) - (a.pagerank ?? a.mention_count),
        )
        const hub = sorted[0]
        return {
          id,
          label: hub?.community_label || hub?.name || `社区 ${id + 1}`,
          size: list.length,
          hub_entity: hub?.name || `社区 ${id + 1}`,
          dominant_type: hub?.entity_type,
          top_entities: sorted.slice(0, 5).map((n) => n.name),
        }
      })
      .sort((a, b) => b.size - a.size)
  }, [graphData, entityTypes])

  // Fit / Reset viewport smoothly (auto-calibrated to actual 3D & 2D spatial extent)
  const resetView = useCallback((immediate = false) => {
    const { w, h } = sizeRef.current
    const nodes = nodesRef.current
    if (viewModeRef.current === '3d') {
      const spread = spacingRef.current
      let maxExtent = 320
      if (nodes.length > 0) {
        let maxR = 160
        for (const n of nodes) {
          const r = Math.hypot(n.x3 * spread, n.y3 * spread, n.z3 * spread)
          if (r > maxR) maxR = r
        }
        maxExtent = maxR
      }
      const viewportRef = Math.min(w * 0.44, h * 0.46)
      const idealZoom = Math.min(1.22, Math.max(0.54, (viewportRef / Math.max(220, maxExtent)) * 0.92))
      const next3D: Cam3D = { yaw: 0.36, pitch: 0.16, zoom: idealZoom, cx: 0, cy: 0, cz: 0 }
      vel3DRef.current = { dyaw: 0, dpitch: 0 }
      if (immediate) {
        cam3DRef.current = next3D
        targetCam3DRef.current = null
      } else {
        targetCam3DRef.current = next3D
      }
      return
    }
    if (!nodes.length || w <= 0 || h <= 0) {
      cam2DRef.current = { x: w * 0.5, y: h * 0.5, k: 1 }
      targetCam2DRef.current = null
      return
    }
    let minX = Infinity
    let maxX = -Infinity
    let minY = Infinity
    let maxY = -Infinity
    for (const n of nodes) {
      if (n.x - n.baseRadius - 24 < minX) minX = n.x - n.baseRadius - 24
      if (n.x + n.baseRadius + 24 > maxX) maxX = n.x + n.baseRadius + 24
      if (n.y - n.baseRadius - 24 < minY) minY = n.y - n.baseRadius - 24
      if (n.y + n.baseRadius + 24 > maxY) maxY = n.y + n.baseRadius + 24
    }
    const pad = 82
    const spanX = Math.max(160, maxX - minX)
    const spanY = Math.max(160, maxY - minY)
    const k = Math.min(1.28, Math.max(0.26, Math.min((w - pad * 2) / spanX, (h - pad * 2) / spanY)))
    const cx = (minX + maxX) * 0.5
    const cy = (minY + maxY) * 0.5
    const next2D: Cam2D = { x: w * 0.5 - cx * k, y: h * 0.5 - cy * k, k }
    if (immediate) {
      cam2DRef.current = next2D
      targetCam2DRef.current = null
    } else {
      targetCam2DRef.current = next2D
    }
  }, [])

  // Fly camera to a specific node in either 3D or 2D mode
  const flyToNode = useCallback((nodeId: string) => {
    const node = nodeMapRef.current.get(nodeId)
    if (!node) return
    const { w, h } = sizeRef.current
    const spread = spacingRef.current
    if (viewModeRef.current === '3d') {
      const nx = node.x3 * spread
      const ny = node.y3 * spread
      const nz = node.z3 * spread
      const targetYaw = Math.atan2(nx, nz)
      const horiz = Math.hypot(nx, nz) || 1
      const targetPitch = Math.max(-0.9, Math.min(0.9, -Math.atan2(ny, horiz) * 0.55))
      targetCam3DRef.current = {
        yaw: targetYaw,
        pitch: targetPitch,
        zoom: 1.55,
        cx: nx * 0.72,
        cy: ny * 0.72,
        cz: nz * 0.72,
      }
    } else {
      const desiredK = Math.max(cam2DRef.current.k, 1.32)
      const offsetX = w > 640 ? w * 0.42 : w * 0.5
      targetCam2DRef.current = {
        x: offsetX - node.x * desiredK,
        y: h * 0.5 - node.y * desiredK,
        k: Math.min(2.4, desiredK),
      }
    }
  }, [])

  // Isolate & fly camera to a specific Louvain community
  const focusCommunity = useCallback(
    (communityId: number) => {
      if (activeCommunityRef.current === communityId) {
        setActiveCommunityId(null)
        resetView(false)
        return
      }
      setActiveCommunityId(communityId)
      const centroid = centroidsRef.current.find((c) => c.id === communityId)
      if (!centroid) return
      const spread = spacingRef.current
      if (viewModeRef.current === '3d') {
        const cx = centroid.x3 * spread
        const cy = centroid.y3 * spread
        const cz = centroid.z3 * spread
        const targetYaw = Math.atan2(cx, cz)
        const horiz = Math.hypot(cx, cz) || 1
        const targetPitch = Math.max(-0.8, Math.min(0.8, -Math.atan2(cy, horiz) * 0.5))
        targetCam3DRef.current = {
          yaw: targetYaw,
          pitch: targetPitch,
          zoom: 1.48,
          cx: cx * 0.78,
          cy: cy * 0.78,
          cz: cz * 0.78,
        }
      } else {
        const { w, h } = sizeRef.current
        const k = Math.min(1.65, Math.max(0.75, Math.min(w, h) / Math.max(240, centroid.r2 * 2.8)))
        targetCam2DRef.current = {
          x: w * 0.5 - centroid.x2 * k,
          y: h * 0.5 - centroid.y2 * k,
          k,
        }
      }
    },
    [resetView],
  )

  // Compute 2D target positions for the 3 academic layouts
  const apply2DTargets = useCallback(
    (nodes: GraphSimNode[], mode: Layout2D, resetPos: boolean) => {
      if (!nodes.length) return
      const spread = spacingRef.current
      const groups = new Map<number, GraphSimNode[]>()
      for (const n of nodes) {
        const list = groups.get(n.commId) || []
        list.push(n)
        groups.set(n.commId, list)
      }
      const orderedIds = Array.from(groups.keys()).sort(
        (a, b) => (groups.get(b)?.length || 0) - (groups.get(a)?.length || 0),
      )

      if (mode === 'core_ring') {
        const tiers: Array<string> = ['core', 'semicore', 'semiperiphery', 'periphery']
        const byTier = new Map<string, GraphSimNode[]>()
        for (const t of tiers) byTier.set(t, [])
        for (const n of nodes) {
          const t = n.tier && byTier.has(n.tier) ? n.tier : n.computedDegree >= 4 ? 'core' : n.computedDegree >= 2 ? 'semicore' : 'periphery'
          byTier.get(t)?.push(n)
        }
        const ringRadii = [56 * spread, 155 * spread, 255 * spread, 345 * spread]
        tiers.forEach((tier, tIdx) => {
          const list = byTier.get(tier) || []
          const r = ringRadii[tIdx]
          list.forEach((node, idx) => {
            const angle = (idx / Math.max(1, list.length)) * Math.PI * 2 - Math.PI * 0.5
            const jitter = tIdx === 0 && list.length > 1 ? 0.5 + (idx % 2) * 0.55 : 1
            node.tx = Math.cos(angle) * r * jitter
            node.ty = Math.sin(angle) * r * jitter
            node.pinned = false
            if (resetPos) {
              node.x = node.tx
              node.y = node.ty
              node.vx = 0
              node.vy = 0
            }
          })
        })
      } else {
        // Spacious Macro-Cluster Constellation: dynamically compute cluster radii & orbit so NO two halos collide!
        const groupCount = Math.max(1, orderedIds.length)
        const centroidMap = new Map<number, CommunityCentroid>()
        for (const c of centroidsRef.current) centroidMap.set(c.id, c)

        // Pre-estimate each cluster's comfortable inner disc radius based on member count
        const clusterDiscR = new Map<number, number>()
        for (const cid of orderedIds) {
          const cnt = groups.get(cid)?.length || 1
          clusterDiscR.set(cid, (46 + Math.sqrt(cnt) * 42) * spread)
        }
        const centerR = orderedIds.length >= 3 ? clusterDiscR.get(orderedIds[0]) || 120 : 0
        const maxSatR =
          orderedIds.length >= 3
            ? Math.max(...orderedIds.slice(1).map((id) => clusterDiscR.get(id) || 100))
            : Math.max(...orderedIds.map((id) => clusterDiscR.get(id) || 100))
        const satCountAll = groupCount >= 3 ? groupCount - 1 : groupCount
        // Guarantee non-overlapping clearance both radially (center + sat + gutter) and around the satellite circumference
        const radialOrbit = centerR + maxSatR + 96 * spread
        const circumOrbit =
          satCountAll > 1 ? ((maxSatR * 2 + 76 * spread) * satCountAll) / (Math.PI * 2) : 0
        const islandOrbit = groupCount <= 1 ? 0 : Math.max(radialOrbit, circumOrbit, 300 * spread)

        orderedIds.forEach((cid, gIdx) => {
          const list = groups.get(cid) || []
          list.sort((a, b) => (b.pagerank ?? b.mention_count) - (a.pagerank ?? a.mention_count))
          let gx = 0
          let gy = 0
          if (groupCount > 1) {
            if (gIdx === 0 && groupCount >= 3) {
              gx = 0
              gy = 0
            } else {
              const satCount = groupCount >= 3 ? groupCount - 1 : groupCount
              const satIdx = groupCount >= 3 ? gIdx - 1 : gIdx
              const angle = (satIdx / satCount) * Math.PI * 2 - Math.PI * 0.5
              // Gentle 1.18x horizontal aspect matches widescreen 16:9 canvas gracefully
              gx = Math.cos(angle) * islandOrbit * 1.16
              gy = Math.sin(angle) * islandOrbit * 0.88
            }
          }

          let maxLocalR = 72
          list.forEach((node, idx) => {
            if (idx === 0) {
              node.tx = gx
              node.ty = gy
            } else {
              const angle = idx * 2.399963
              const dist = (44 + Math.sqrt(idx) * 42) * spread
              node.tx = gx + Math.cos(angle) * dist
              node.ty = gy + Math.sin(angle) * dist
              maxLocalR = Math.max(maxLocalR, dist + node.baseRadius + 28)
            }
            node.pinned = false
          })

          const cObj = centroidMap.get(cid)
          if (cObj) {
            cObj.x2 = gx
            cObj.y2 = gy
            cObj.r2 = Math.max(76, maxLocalR)
          }
        })

        // 36 balanced intra/inter-cluster relaxation passes so every node has generous visual breathing room
        const nMapLocal = new Map<string, GraphSimNode>()
        for (const n of nodes) nMapLocal.set(n.id, n)
        for (let iter = 0; iter < 36; iter += 1) {
          for (let i = 0; i < nodes.length; i += 1) {
            const a = nodes[i]
            const cA = centroidMap.get(a.commId)
            if (cA) {
              a.tx += (cA.x2 - a.tx) * 0.028
              a.ty += (cA.y2 - a.ty) * 0.028
            }
            for (let j = i + 1; j < nodes.length; j += 1) {
              const b = nodes[j]
              const dx = a.tx - b.tx
              const dy = a.ty - b.ty
              const dist = Math.hypot(dx, dy) || 0.5
              const minD = (a.baseRadius + b.baseRadius + (a.commId === b.commId ? 44 : 74)) * spread
              if (dist < minD) {
                const push = ((minD - dist) / dist) * 0.28
                a.tx += dx * push
                a.ty += dy * push
                b.tx -= dx * push
                b.ty -= dy * push
              }
            }
          }
          for (const edge of edgesRef.current) {
            const s = nMapLocal.get(edge.source_entity_id)
            const t = nMapLocal.get(edge.target_entity_id)
            if (!s || !t) continue
            const dx = t.tx - s.tx
            const dy = t.ty - s.ty
            const dist = Math.hypot(dx, dy) || 1
            const pull = s.commId === t.commId ? 0.022 : 0.005
            const targetLen = (s.commId === t.commId ? 96 : 210) * spread
            const delta = ((dist - targetLen) / dist) * pull
            s.tx += dx * delta
            s.ty += dy * delta
            t.tx -= dx * delta
            t.ty -= dy * delta
          }
        }

        // Recompute actual visual centroids & radii after relaxation
        for (const cid of orderedIds) {
          const list = groups.get(cid) || []
          const cObj = centroidMap.get(cid)
          if (!cObj || !list.length) continue
          let sx = 0
          let sy = 0
          for (const n of list) {
            sx += n.tx
            sy += n.ty
          }
          cObj.x2 = sx / list.length
          cObj.y2 = sy / list.length
          let maxR = 64
          for (const n of list) {
            maxR = Math.max(maxR, Math.hypot(n.tx - cObj.x2, n.ty - cObj.y2) + n.baseRadius + 24)
          }
          cObj.r2 = maxR
        }

        if (resetPos) {
          for (const n of nodes) {
            n.x = n.tx
            n.y = n.ty
            n.vx = 0
            n.vy = 0
          }
        }

        if (mode === 'force') {
          alphaRef.current = 0.55
        }
      }
    },
    [],
  )

  // Build 3D Louvain Constellation + 2D structures when graphData changes
  useEffect(() => {
    if (!graphData || !graphData.nodes.length) {
      nodesRef.current = []
      nodeMapRef.current = new Map()
      edgesRef.current = []
      adjacencyRef.current = new Map()
      centroidsRef.current = []
      return
    }

    const capped = graphData.nodes.slice(0, 220)
    const idSet = new Set(capped.map((n) => n.id))
    const rawEdges = graphData.edges.filter(
      (e) => idSet.has(e.source_entity_id) && idSet.has(e.target_entity_id),
    )

    const degMap = new Map<string, number>()
    const adj = new Map<string, Set<string>>()
    for (const id of idSet) adj.set(id, new Set())
    for (const e of rawEdges) {
      degMap.set(e.source_entity_id, (degMap.get(e.source_entity_id) || 0) + 1)
      degMap.set(e.target_entity_id, (degMap.get(e.target_entity_id) || 0) + 1)
      adj.get(e.source_entity_id)?.add(e.target_entity_id)
      adj.get(e.target_entity_id)?.add(e.source_entity_id)
    }

    const pairTotals = new Map<string, number>()
    const pairSeen = new Map<string, number>()
    const pairKey = (a: string, b: string) => (a < b ? `${a}|${b}` : `${b}|${a}`)
    for (const e of rawEdges) {
      const k = pairKey(e.source_entity_id, e.target_entity_id)
      pairTotals.set(k, (pairTotals.get(k) || 0) + 1)
    }
    const simEdges: GraphSimEdge[] = rawEdges.map((e) => {
      const k = pairKey(e.source_entity_id, e.target_entity_id)
      const total = pairTotals.get(k) || 1
      const idx = pairSeen.get(k) || 0
      pairSeen.set(k, idx + 1)
      let curveOffset = 0.3
      if (total > 1) {
        const centered = idx - (total - 1) / 2
        const dir = e.source_entity_id < e.target_entity_id ? 1 : -1
        curveOffset = (centered === 0 ? 0.25 : centered * 1.1) * dir
      }
      return { ...e, curveOffset }
    })

    // Normalize pagerank for radius scaling
    const maxPR = Math.max(
      0.001,
      ...capped.map((n) => n.pagerank ?? 0),
    )

    const commLabelMap = new Map<number, string>()
    for (const c of communities) commLabelMap.set(c.id, c.label || c.hub_entity)

    const simNodes: GraphSimNode[] = capped.map((n) => {
      const computedDegree = n.degree ?? degMap.get(n.id) ?? 0
      const prNorm = n.pagerank ? n.pagerank / maxPR : 0
      // Smooth, visually balanced logarithmic radius range (6.2..15.5 px — avoids huge blobs crushing normal nodes)
      const baseRadius = Math.min(
        15.5,
        Math.max(
          6.2,
          6.2 + prNorm * 5.2 + Math.log1p(Math.max(1, n.mention_count || 1)) * 1.45 + Math.log1p(computedDegree) * 1.05,
        ),
      )
      const commId =
        n.community_id ?? Math.max(0, entityTypes.indexOf(n.entity_type))
      const commLabel = n.community_label || commLabelMap.get(commId) || n.entity_type
      return {
        ...n,
        x: 0,
        y: 0,
        vx: 0,
        vy: 0,
        tx: 0,
        ty: 0,
        x3: 0,
        y3: 0,
        z3: 0,
        sx: 0,
        sy: 0,
        sz: 0,
        screenR: baseRadius,
        baseRadius,
        commId,
        commLabel,
        computedDegree,
      }
    })

    // Position Louvain community centroids evenly across a wide panoramic 3D ellipsoid (16:9 widescreen balance!)
    const byComm = new Map<number, GraphSimNode[]>()
    for (const n of simNodes) {
      const list = byComm.get(n.commId) || []
      list.push(n)
      byComm.set(n.commId, list)
    }
    const orderedCommIds = Array.from(byComm.keys()).sort(
      (a, b) => (byComm.get(b)?.length || 0) - (byComm.get(a)?.length || 0),
    )
    const commCount = Math.max(1, orderedCommIds.length)
    const goldenAngle = Math.PI * (3 - Math.sqrt(5))
    const macroRx = commCount === 1 ? 0 : 345
    const macroRy = commCount === 1 ? 0 : 215
    const macroRz = commCount === 1 ? 0 : 255

    const centroids: CommunityCentroid[] = []
    orderedCommIds.forEach((cid, cIdx) => {
      const list = byComm.get(cid) || []
      list.sort((a, b) => (b.pagerank ?? b.mention_count) - (a.pagerank ?? a.mention_count))

      let cx3 = 0
      let cy3 = 0
      let cz3 = 0
      if (commCount > 1) {
        if (cIdx === 0 && commCount >= 4) {
          cx3 = 0
          cy3 = 0
          cz3 = 0
        } else {
          const satCount = commCount >= 4 ? commCount - 1 : commCount
          const satIdx = commCount >= 4 ? cIdx - 1 : cIdx
          const theta = (satIdx / satCount) * Math.PI * 2 + 0.35
          const elev = ((satIdx % 3) - 1) * 0.48
          const cosE = Math.cos(elev)
          cx3 = Math.cos(theta) * cosE * macroRx
          cy3 = Math.sin(elev) * macroRy
          cz3 = Math.sin(theta) * cosE * macroRz
        }
      }

      const localSpan = Math.min(185, 68 + Math.sqrt(list.length) * 32)
      list.forEach((node, idx) => {
        if (idx === 0) {
          node.x3 = cx3
          node.y3 = cy3
          node.z3 = cz3
        } else {
          const frac = idx / Math.max(1, list.length)
          const shellR = localSpan * (0.42 + 0.58 * Math.cbrt(frac))
          const yL = 1 - ((idx + 0.5) / Math.max(1, list.length)) * 2
          const rL = Math.sqrt(Math.max(0.06, 1 - yL * yL))
          const th = goldenAngle * idx
          node.x3 = cx3 + Math.cos(th) * rL * shellR
          node.y3 = cy3 + yL * shellR * 0.85
          node.z3 = cz3 + Math.sin(th) * rL * shellR
        }
      })

      const info = communities.find((c) => c.id === cid)
      centroids.push({
        id: cid,
        label: info?.label || info?.hub_entity || list[0]?.commLabel || `社区 ${cid + 1}`,
        size: list.length,
        color: colorForCommunity(cid),
        x3: cx3,
        y3: cy3,
        z3: cz3,
        r3: localSpan * 1.15,
        x2: 0,
        y2: 0,
        r2: 80,
      })
    })

    // 28 iterations of 3D node-to-node repulsion relaxation so clusters NEVER clump into a tangled ball!
    const centroid3DMap = new Map<number, CommunityCentroid>()
    for (const c of centroids) centroid3DMap.set(c.id, c)
    for (let iter = 0; iter < 28; iter += 1) {
      for (let i = 0; i < simNodes.length; i += 1) {
        const a = simNodes[i]
        const cA = centroid3DMap.get(a.commId)
        if (cA) {
          a.x3 += (cA.x3 - a.x3) * 0.022
          a.y3 += (cA.y3 - a.y3) * 0.022
          a.z3 += (cA.z3 - a.z3) * 0.022
        }
        for (let j = i + 1; j < simNodes.length; j += 1) {
          const b = simNodes[j]
          const dx = a.x3 - b.x3
          const dy = a.y3 - b.y3
          const dz = a.z3 - b.z3
          const dist = Math.hypot(dx, dy, dz) || 0.8
          const minDist = (a.baseRadius + b.baseRadius) * 2.85 + (a.commId === b.commId ? 28 : 48)
          if (dist < minDist) {
            const push = ((minDist - dist) / dist) * 0.26
            a.x3 += dx * push
            a.y3 += dy * push
            a.z3 += dz * push
            b.x3 -= dx * push
            b.y3 -= dy * push
            b.z3 -= dz * push
          }
        }
      }
    }
    // Recompute true 3D centroids & radii after relaxation
    for (const c of centroids) {
      const members = byComm.get(c.id) || []
      if (!members.length) continue
      let sx = 0
      let sy = 0
      let sz = 0
      for (const n of members) {
        sx += n.x3
        sy += n.y3
        sz += n.z3
      }
      c.x3 = sx / members.length
      c.y3 = sy / members.length
      c.z3 = sz / members.length
      let maxR = 72
      for (const n of members) {
        maxR = Math.max(maxR, Math.hypot(n.x3 - c.x3, n.y3 - c.y3, n.z3 - c.z3) + n.baseRadius * 2)
      }
      c.r3 = maxR
    }

    const nextMap = new Map<string, GraphSimNode>()
    for (const n of simNodes) nextMap.set(n.id, n)

    nodesRef.current = simNodes
    nodeMapRef.current = nextMap
    edgesRef.current = simEdges
    adjacencyRef.current = adj
    centroidsRef.current = centroids

    apply2DTargets(simNodes, layout2DRef.current, true)
    resetView(true)
  }, [graphData, communities, entityTypes, apply2DTargets, resetView])

  // Update 2D layout when layout2D or spacing changes
  useEffect(() => {
    const nodes = nodesRef.current
    if (!nodes.length) return
    apply2DTargets(nodes, layout2D, false)
    if (viewMode === '2d') {
      const timer = window.setTimeout(() => resetView(false), 180)
      return () => window.clearTimeout(timer)
    }
  }, [layout2D, spacingScale, viewMode, apply2DTargets, resetView])

  // Main 60fps Canvas Render Loop (3D Cosmic Nebula + 2D Academic)
  useEffect(() => {
    const canvas = canvasRef.current
    const stage = stageRef.current
    if (!canvas || !stage || typeof window === 'undefined') return
    const ctx = canvas.getContext('2d')
    if (!ctx) return

    const observer = new MutationObserver(() => {
      isDarkRef.current = readIsDark()
    })
    observer.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['data-theme'],
    })

    let dpr = 1
    const resize = () => {
      const rect = stage.getBoundingClientRect()
      const w = Math.max(300, rect.width)
      const h = Math.max(320, rect.height)
      const prevW = sizeRef.current.w
      const prevH = sizeRef.current.h
      sizeRef.current = { w, h }
      dpr = Math.min(window.devicePixelRatio || 1, 2)
      canvas.width = Math.round(w * dpr)
      canvas.height = Math.round(h * dpr)
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      if (Math.abs(prevW - w) > 24 || Math.abs(prevH - h) > 24) {
        resetView(true)
      }
    }
    resize()
    const ro = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(resize) : null
    ro?.observe(stage)

    let rafId = 0
    const render = (now: number) => {
      const t = now * 0.001
      const { w, h } = sizeRef.current
      const mode = viewModeRef.current
      const isDark = isDarkRef.current
      const nodes = nodesRef.current
      const edges = edgesRef.current
      const nMap = nodeMapRef.current
      const centroids = centroidsRef.current
      const spread = spacingRef.current
      const nScale = nodeScaleRef.current
      const curTypo = typoRef.current
      const kgTypo = curTypo.kg
      const labelsOn = curTypo.masterVisible
      const haloMode = curTypo.haloMode
      const eAlphaBase = edgeOpacityRef.current
      const density = labelDensityRef.current
      const activeComm = activeCommunityRef.current
      const showHalos = showHalosRef.current

      // Determine active spotlight (node hover/select, edge hover/select, or community isolation)
      const focusNodeId = hoveredNodeIdRef.current || selectedNodeIdRef.current
      const focusEdgeId = hoveredEdgeIdRef.current || selectedEdgeIdRef.current
      const focusNeighbors = focusNodeId ? adjacencyRef.current.get(focusNodeId) || null : null
      const focusEdgeObj = focusEdgeId ? edges.find((e) => e.id === focusEdgeId) || null : null
      const hasEgoFocus = Boolean(focusNodeId || focusEdgeObj)
      const hasAnyFocus = hasEgoFocus || activeComm !== null

      const isNodeLit = (node: GraphSimNode) => {
        if (hasEgoFocus) {
          if (focusNodeId) return node.id === focusNodeId || Boolean(focusNeighbors?.has(node.id))
          if (focusEdgeObj) {
            return node.id === focusEdgeObj.source_entity_id || node.id === focusEdgeObj.target_entity_id
          }
        }
        if (activeComm !== null) return node.commId === activeComm
        return true
      }

      const isEdgeLit = (edge: GraphSimEdge, src: GraphSimNode, tgt: GraphSimNode) => {
        if (hasEgoFocus) {
          if (focusNodeId) return edge.source_entity_id === focusNodeId || edge.target_entity_id === focusNodeId
          if (focusEdgeObj) return edge.id === focusEdgeObj.id
        }
        if (activeComm !== null) return src.commId === activeComm && tgt.commId === activeComm
        return true
      }

      ctx.clearRect(0, 0, w, h)

      if (mode === '3d') {
        // ============================================================
        // 3D COSMIC NEBULA MODE
        // ============================================================
        // 1. Deep cosmic obsidian gradient + twinkling starfield
        const bg = ctx.createRadialGradient(w * 0.48, h * 0.46, 24, w * 0.5, h * 0.5, Math.max(w, h) * 0.8)
        bg.addColorStop(0, '#0d1730')
        bg.addColorStop(0.48, '#070c1b')
        bg.addColorStop(1, '#040711')
        ctx.fillStyle = bg
        ctx.fillRect(0, 0, w, h)

        for (const star of starsRef.current) {
          const twinkle = 0.5 + 0.5 * Math.sin(t * 1.4 + star.phase)
          ctx.fillStyle = star.tint
          ctx.globalAlpha = star.alpha * twinkle
          ctx.beginPath()
          ctx.arc(star.x * w, star.y * h, star.size, 0, Math.PI * 2)
          ctx.fill()
        }
        ctx.globalAlpha = 1

        // 2. Smooth 3D camera update + inertia + gentle auto-orbit
        const cam = cam3DRef.current
        const target = targetCam3DRef.current
        if (target) {
          cam.yaw += (target.yaw - cam.yaw) * 0.1
          cam.pitch += (target.pitch - cam.pitch) * 0.1
          cam.zoom += (target.zoom - cam.zoom) * 0.1
          cam.cx += (target.cx - cam.cx) * 0.1
          cam.cy += (target.cy - cam.cy) * 0.1
          cam.cz += (target.cz - cam.cz) * 0.1
          if (
            Math.abs(target.yaw - cam.yaw) < 0.004 &&
            Math.abs(target.pitch - cam.pitch) < 0.004 &&
            Math.abs(target.zoom - cam.zoom) < 0.006 &&
            Math.abs(target.cx - cam.cx) < 0.6 &&
            Math.abs(target.cy - cam.cy) < 0.6
          ) {
            cam3DRef.current = { ...target }
            targetCam3DRef.current = null
          }
        } else if (!dragRef.current.kind) {
          cam.yaw += vel3DRef.current.dyaw
          cam.pitch = Math.max(-1.28, Math.min(1.28, cam.pitch + vel3DRef.current.dpitch))
          vel3DRef.current.dyaw *= 0.92
          vel3DRef.current.dpitch *= 0.92
          if (autoRotateRef.current && Math.abs(vel3DRef.current.dyaw) < 0.0005 && !hoveredNodeIdRef.current) {
            cam.yaw += 0.0022
          }
        }

        if (!nodes.length) {
          rafId = window.requestAnimationFrame(render)
          return
        }

        const cosY = Math.cos(cam.yaw)
        const sinY = Math.sin(cam.yaw)
        const cosX = Math.cos(cam.pitch)
        const sinX = Math.sin(cam.pitch)
        const fov = 920
        const baseDist = 880 / Math.max(0.28, cam.zoom)

        const project3D = (wx: number, wy: number, wz: number) => {
          const rx = wx - cam.cx
          const ry = wy - cam.cy
          const rz = wz - cam.cz
          const x1 = rx * cosY - rz * sinY
          const z1 = rx * sinY + rz * cosY
          const y2 = ry * cosX - z1 * sinX
          const z2 = ry * sinX + z1 * cosX
          const depth = baseDist - z2
          const persp = fov / Math.max(120, depth)
          return {
            sx: w * 0.5 + x1 * persp,
            sy: h * 0.5 + y2 * persp,
            sz: z2,
            persp,
          }
        }

        // 3. Project & render volumetric radial nebula clouds behind Louvain communities
        const projectedCentroids = centroids.map((c) => {
          const p = project3D(c.x3 * spread, c.y3 * spread, c.z3 * spread)
          return { c, ...p }
        })
        projectedCentroids.sort((a, b) => a.sz - b.sz)

        if (showHalos) {
          const showAllClusters = projectedCentroids.length <= 3
          for (const item of projectedCentroids) {
            const { c, sx, sy, persp } = item
            if (!showAllClusters && c.size < 2) continue
            const dimComm = activeComm !== null && activeComm !== c.id
            const [r, g, b] = hexToRgb(c.color)
            const haloR = Math.max(54, c.r3 * spread * persp * 1.18)
            const grad = ctx.createRadialGradient(sx, sy, haloR * 0.05, sx, sy, haloR)
            grad.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${dimComm ? 0.03 : 0.22})`)
            grad.addColorStop(0.48, `rgba(${r}, ${g}, ${b}, ${dimComm ? 0.012 : 0.09})`)
            grad.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`)
            ctx.fillStyle = grad
            ctx.beginPath()
            ctx.arc(sx, sy, haloR, 0, Math.PI * 2)
            ctx.fill()
          }
        }

        // 4. Project all 3D nodes (gentler perspective compression for visual balance)
        for (const node of nodes) {
          const p = project3D(node.x3 * spread, node.y3 * spread, node.z3 * spread)
          node.sx = p.sx
          node.sy = p.sy
          node.sz = p.sz
          node.screenR = Math.min(18.5, Math.max(3.8, node.baseRadius * nScale * Math.pow(p.persp, 0.72) * 0.78))
        }

        // 5. Render glowing curved 3D filaments
        for (const edge of edges) {
          const src = nMap.get(edge.source_entity_id)
          const tgt = nMap.get(edge.target_entity_id)
          if (!src || !tgt) continue

          const lit = isEdgeLit(edge, src, tgt)
          const isSel = edge.id === selectedEdgeIdRef.current
          const isHov = edge.id === hoveredEdgeIdRef.current
          const depthFactor = Math.max(0.22, Math.min(1, ((src.sz + tgt.sz) * 0.5 + 340) / 620))
          const alpha = hasAnyFocus
            ? lit
              ? Math.min(0.95, 0.48 + eAlphaBase * 0.5)
              : 0.055
            : eAlphaBase * depthFactor * 0.72

          const { cx, cy } = computeQuadraticControl(src.sx, src.sy, tgt.sx, tgt.sy, edge.curveOffset)
          const commColor = colorForCommunity(src.commId)
          const [er, eg, eb] = hexToRgb(commColor)

          const isBridge = edge.relation_type === '跨语言语义桥接'
          ctx.save()
          ctx.globalAlpha = isBridge ? Math.max(alpha, hasAnyFocus ? (lit ? 0.96 : 0.14) : 0.82) : alpha
          ctx.beginPath()
          ctx.moveTo(src.sx, src.sy)
          ctx.quadraticCurveTo(cx, cy, tgt.sx, tgt.sy)

          if (isBridge) {
            const bridgeGrad = ctx.createLinearGradient(src.sx, src.sy, tgt.sx, tgt.sy)
            bridgeGrad.addColorStop(0, '#38bdf8')
            bridgeGrad.addColorStop(0.5, '#fde68a')
            bridgeGrad.addColorStop(1, '#f59e0b')
            ctx.strokeStyle = bridgeGrad
            ctx.lineWidth = isSel || isHov ? 2.8 : 1.9
            ctx.setLineDash([6, 4])
            ctx.shadowColor = 'rgba(56, 189, 248, 0.55)'
            ctx.shadowBlur = 7
          } else if (isSel || isHov) {
            ctx.strokeStyle = '#fde68a'
            ctx.lineWidth = 2.4
            ctx.shadowColor = 'rgba(253, 230, 138, 0.7)'
            ctx.shadowBlur = 10
          } else if (lit && hasAnyFocus) {
            ctx.strokeStyle = `rgba(${er}, ${eg}, ${eb}, 0.92)`
            ctx.lineWidth = Math.min(2.4, 1.15 + (edge.weight || 1) * 0.22)
          } else {
            ctx.strokeStyle = `rgba(${er}, ${eg}, ${eb}, 0.52)`
            ctx.lineWidth = Math.min(1.8, 0.72 + (edge.weight || 1) * 0.16)
          }
          ctx.stroke()
          ctx.setLineDash([])

          // Animated light pulse along highlighted edges
          if (lit && (hasEgoFocus || isSel)) {
            const u = (t * 0.46 + (edge.weight || 1) * 0.19) % 1
            const inv = 1 - u
            const px = inv * inv * src.sx + 2 * inv * u * cx + u * u * tgt.sx
            const py = inv * inv * src.sy + 2 * inv * u * cy + u * u * tgt.sy
            ctx.shadowBlur = 8
            ctx.shadowColor = '#fde68a'
            ctx.fillStyle = '#fef3c7'
            ctx.beginPath()
            ctx.arc(px, py, 2.3, 0, Math.PI * 2)
            ctx.fill()
          }
          ctx.restore()
        }

        // 6. Depth-sorted luminous 3D nodes (back to front)
        const sortedNodes = [...nodes].sort((a, b) => a.sz - b.sz)
        for (const node of sortedNodes) {
          const lit = isNodeLit(node)
          const isSel = node.id === selectedNodeIdRef.current
          const isHov = node.id === hoveredNodeIdRef.current
          const depthNorm = Math.max(0.28, Math.min(1, (node.sz + 360) / 680))
          const alpha = hasAnyFocus ? (lit ? 0.98 : 0.11) : 0.44 + depthNorm * 0.56
          const color = colorForCommunity(node.commId)
          const [r, g, b] = hexToRgb(color)
          const rad = node.screenR

          ctx.save()
          ctx.globalAlpha = alpha

          // Volumetric bloom aura
          if (lit && (isSel || isHov || node.baseRadius >= 10.5 || depthNorm > 0.54)) {
            const auraR = rad * (isSel || isHov ? 3.2 : 2.2)
            const aura = ctx.createRadialGradient(node.sx, node.sy, rad * 0.15, node.sx, node.sy, auraR)
            aura.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${isSel || isHov ? 0.6 : 0.3})`)
            aura.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`)
            ctx.fillStyle = aura
            ctx.beginPath()
            ctx.arc(node.sx, node.sy, auraR, 0, Math.PI * 2)
            ctx.fill()
          }

          // Glowing star orb core
          const orb = ctx.createRadialGradient(
            node.sx - rad * 0.3,
            node.sy - rad * 0.3,
            rad * 0.08,
            node.sx,
            node.sy,
            rad,
          )
          orb.addColorStop(0, '#ffffff')
          orb.addColorStop(0.35, `rgba(${Math.min(255, r + 65)}, ${Math.min(255, g + 65)}, ${Math.min(255, b + 65)}, 1)`)
          orb.addColorStop(1, color)
          ctx.fillStyle = orb
          ctx.beginPath()
          ctx.arc(node.sx, node.sy, rad, 0, Math.PI * 2)
          ctx.fill()

          if (isSel || isHov) {
            ctx.strokeStyle = isSel ? '#fde68a' : '#ffffff'
            ctx.lineWidth = isSel ? 2.4 : 1.6
            ctx.stroke()
          }
          ctx.restore()
        }

        // 6b. Unified 3D label collision registry: Cluster Titles -> Hub/Leaf Nodes -> Edge Relations
        const placed3DBoxes: LabelBox[] = []
        // Register foreground node discs lightly so labels avoid covering neighboring hubs
        for (const node of nodes) {
          if (node.screenR >= 7 && isNodeLit(node)) {
            placed3DBoxes.push({
              x0: node.sx - node.screenR * 0.72,
              y0: node.sy - node.screenR * 0.72,
              x1: node.sx + node.screenR * 0.72,
              y1: node.sy + node.screenR * 0.72,
            })
          }
        }

        // 7a. Floating 3D glass Louvain macro-community title badges (highest priority, never covered)
        if (labelsOn && showHalos && kgTypo.cluster.visible) {
          const showAllClusters = projectedCentroids.length <= 3
          const clusterFontPx = kgTypo.cluster.size
          const badgeH = Math.max(14, clusterFontPx + 8)
          for (const item of projectedCentroids) {
            const { c, sx, sy, sz } = item
            if (sz < -320 || (!showAllClusters && c.size < 2)) continue
            const dimComm = activeComm !== null && activeComm !== c.id
            if (dimComm) continue
            const badgeText = `${c.label.length > 13 ? `${c.label.slice(0, 12)}…` : c.label} · ${c.size}`
            ctx.save()
            ctx.font = `${Math.max(600, fontWeightRef.current)} ${clusterFontPx.toFixed(1)}px ${fontCssRef.current}`
            const tw = ctx.measureText(badgeText).width
            const [r, g, b] = hexToRgb(c.color)
            const bx = sx - tw * 0.5 - 10
            const by = sy - Math.min(72, c.r3 * 0.42) - badgeH * 0.5 - 4
            const cBox: LabelBox = { x0: bx, y0: by - badgeH * 0.5, x1: bx + tw + 20, y1: by + badgeH * 0.5 }
            placed3DBoxes.push(cBox)
            if (haloMode !== 'none') {
              ctx.fillStyle = 'rgba(8, 14, 28, 0.8)'
              ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, 0.58)`
              ctx.lineWidth = 1
              drawRoundedRect(ctx, cBox.x0, cBox.y0, tw + 20, badgeH, badgeH * 0.5)
              ctx.fill()
              ctx.stroke()
            }
            ctx.fillStyle = c.color
            ctx.beginPath()
            ctx.arc(bx + 8, by, Math.min(3.2, clusterFontPx * 0.28), 0, Math.PI * 2)
            ctx.fill()
            ctx.fillStyle = '#e2e8f0'
            ctx.textAlign = 'left'
            ctx.textBaseline = 'middle'
            ctx.fillText(badgeText, bx + 15, by + 0.5)
            ctx.restore()
          }
        }

        // 7b. Priority-ordered, 4-slot collision-free 3D node labels (Hub vs Leaf independent control)
        if (labelsOn && (kgTypo.hubNode.visible || kgTypo.leafNode.visible)) {
          const labelCandidates3D = [...nodes].sort((a, b) => {
            const prio = (n: GraphSimNode) => {
              if (n.id === selectedNodeIdRef.current || n.id === hoveredNodeIdRef.current) return 10000
              if (hasEgoFocus && isNodeLit(n)) return 5000 + n.baseRadius * 20
              return (n.tier === 'core' ? 400 : n.tier === 'semicore' ? 200 : 0) + n.baseRadius * 25 + n.sz * 0.25
            }
            return prio(b) - prio(a)
          })

          for (const node of labelCandidates3D) {
            const lit = isNodeLit(node)
            if (!lit) continue
            const isSel = node.id === selectedNodeIdRef.current
            const isHov = node.id === hoveredNodeIdRef.current
            const depthNorm = Math.max(0.28, Math.min(1, (node.sz + 360) / 680))
            const isHub = isSel || isHov || node.tier === 'core' || node.baseRadius >= 11.2
            const layerStyle = isHub ? kgTypo.hubNode : kgTypo.leafNode
            if (!layerStyle.visible) continue

            const wantsLabel =
              isSel ||
              isHov ||
              hasEgoFocus ||
              (activeComm !== null && (density !== 'core' || isHub)) ||
              (density === 'all' && depthNorm > 0.3) ||
              (density === 'balanced' && (isHub || (depthNorm > 0.48 && node.computedDegree >= 2))) ||
              (density === 'core' && isHub)
            if (!wantsLabel) continue

            const labelLines = formatNodeLabelLines(node.name)
            const fSize = layerStyle.size + (isSel || isHov ? 1 : 0)
            ctx.save()
            ctx.font = `${isSel || isHov || isHub ? Math.max(600, fontWeightRef.current) : fontWeightRef.current} ${fSize.toFixed(1)}px ${fontCssRef.current}`
            const maxW = Math.max(...labelLines.map((l) => ctx.measureText(l).width))
            const lineH = fSize * 1.22
            const boxW = maxW + (haloMode === 'pill' || isSel || isHov ? 10 : 4)
            const boxH = labelLines.length * lineH + (haloMode === 'pill' || isSel || isHov ? 5 : 2)
            const forceDraw = isSel || isHov
            const spot = findNodeLabelPlacement(node.sx, node.sy, node.screenR, boxW, boxH, placed3DBoxes, forceDraw)
            if (!spot) {
              ctx.restore()
              continue
            }
            placed3DBoxes.push(spot.box)

            const color = colorForCommunity(node.commId)
            const [r, g, b] = hexToRgb(color)
            ctx.globalAlpha = forceDraw ? 1 : 0.68 + depthNorm * 0.32
            if (haloMode === 'pill' || isSel || isHov || hasEgoFocus) {
              ctx.fillStyle = 'rgba(7, 12, 26, 0.86)'
              ctx.strokeStyle = isSel ? 'rgba(253, 230, 138, 0.8)' : `rgba(${r}, ${g}, ${b}, 0.55)`
              ctx.lineWidth = 0.9
              drawRoundedRect(ctx, spot.box.x0, spot.box.y0, boxW, boxH, Math.min(8, boxH * 0.4))
              ctx.fill()
              ctx.stroke()
            }
            ctx.textAlign = 'center'
            ctx.textBaseline = 'middle'
            const padTop = (boxH - labelLines.length * lineH) * 0.5
            labelLines.forEach((line, idx) => {
              const ty = spot.topY + padTop + lineH * (idx + 0.5)
              if (haloMode !== 'none') {
                ctx.lineWidth = Math.max(1.8, fSize * 0.26)
                ctx.strokeStyle = 'rgba(5, 9, 20, 0.9)'
                ctx.strokeText(line, spot.anchorX, ty)
              }
              ctx.fillStyle = isSel ? '#fef3c7' : '#f1f5f9'
              ctx.fillText(line, spot.anchorX, ty)
            })
            ctx.restore()
          }
        }

        // 7c. Collision-free 3D edge relation labels
        if (labelsOn && kgTypo.edge.visible && kgTypo.edgeMode !== 'off') {
          const edgeFontPx = kgTypo.edge.size
          const ranked3DEdges = [...edges].sort((a, b) => {
            const p = (e: GraphSimEdge) =>
              (e.id === selectedEdgeIdRef.current || e.id === hoveredEdgeIdRef.current ? 10000 : 0) +
              (e.weight || 1) * 10
            return p(b) - p(a)
          })
          for (const edge of ranked3DEdges) {
            const src = nMap.get(edge.source_entity_id)
            const tgt = nMap.get(edge.target_entity_id)
            if (!src || !tgt) continue
            const lit = isEdgeLit(edge, src, tgt)
            const isSel = edge.id === selectedEdgeIdRef.current
            const isHov = edge.id === hoveredEdgeIdRef.current
            const showEdge =
              isSel ||
              isHov ||
              (kgTypo.edgeMode === 'always' && (!hasAnyFocus || lit)) ||
              (kgTypo.edgeMode === 'auto' && hasEgoFocus && lit)
            if (!showEdge) continue

            const { cx, cy } = computeQuadraticControl(src.sx, src.sy, tgt.sx, tgt.sy, edge.curveOffset)
            const rel = edge.relation_type.length > 10 ? `${edge.relation_type.slice(0, 9)}…` : edge.relation_type
            ctx.save()
            ctx.font = `${Math.max(500, fontWeightRef.current)} ${edgeFontPx.toFixed(1)}px ${fontCssRef.current}`
            const rw = ctx.measureText(rel).width
            const bw = rw + 8
            const bh = Math.max(10, edgeFontPx + 5)
            const spot = findEdgeLabelPlacement(
              src.sx,
              src.sy,
              cx,
              cy,
              tgt.sx,
              tgt.sy,
              bw,
              bh,
              placed3DBoxes,
              isSel || isHov,
            )
            if (!spot) {
              ctx.restore()
              continue
            }
            placed3DBoxes.push(spot.box)
            if (haloMode !== 'none') {
              ctx.fillStyle = 'rgba(7, 12, 26, 0.86)'
              ctx.strokeStyle = isSel || isHov ? 'rgba(253, 230, 138, 0.7)' : 'rgba(148, 163, 184, 0.32)'
              ctx.lineWidth = 0.75
              drawRoundedRect(ctx, spot.box.x0, spot.box.y0, bw, bh, bh * 0.45)
              ctx.fill()
              ctx.stroke()
            }
            ctx.fillStyle = isSel || isHov ? '#fde68a' : '#cbd5e1'
            ctx.textAlign = 'center'
            ctx.textBaseline = 'middle'
            ctx.fillText(rel, spot.x, spot.y + 0.5)
            ctx.restore()
          }
        }
      } else {
        // ============================================================
        // 2D ACADEMIC MODE
        // ============================================================
        const cam = cam2DRef.current
        const target = targetCam2DRef.current
        if (target) {
          cam.x += (target.x - cam.x) * 0.14
          cam.y += (target.y - cam.y) * 0.14
          cam.k += (target.k - cam.k) * 0.14
          if (
            Math.abs(target.x - cam.x) < 0.4 &&
            Math.abs(target.y - cam.y) < 0.4 &&
            Math.abs(target.k - cam.k) < 0.003
          ) {
            cam2DRef.current = { ...target }
            targetCam2DRef.current = null
          }
        }

        // Step 2D physics or glide
        if (nodes.length > 0 && !physicsPausedRef.current) {
          if (layout2DRef.current === 'force') {
            if (alphaRef.current > 0.004) {
              const alpha = alphaRef.current
              const repulseK = 2400 * spread * spread
              const springLen = 112 * spread
              for (let i = 0; i < nodes.length; i += 1) {
                const a = nodes[i]
                if (!a.pinned) {
                  a.vx += -a.x * 0.009 * alpha
                  a.vy += -a.y * 0.009 * alpha
                }
                for (let j = i + 1; j < nodes.length; j += 1) {
                  const b = nodes[j]
                  let dx = a.x - b.x
                  let dy = a.y - b.y
                  const distSq = dx * dx + dy * dy + 0.3
                  const dist = Math.sqrt(distSq)
                  const minDist = (a.baseRadius + b.baseRadius + 34) * spread
                  const repulse = (repulseK / distSq) * alpha
                  if (dist < minDist) {
                    const push = ((minDist - dist) / dist) * 0.24
                    if (!a.pinned) {
                      a.vx += dx * push
                      a.vy += dy * push
                    }
                    if (!b.pinned) {
                      b.vx -= dx * push
                      b.vy -= dy * push
                    }
                  }
                  dx /= dist
                  dy /= dist
                  if (!a.pinned) {
                    a.vx += dx * repulse
                    a.vy += dy * repulse
                  }
                  if (!b.pinned) {
                    b.vx -= dx * repulse
                    b.vy -= dy * repulse
                  }
                }
              }
              for (const edge of edges) {
                const src = nMap.get(edge.source_entity_id)
                const tgt = nMap.get(edge.target_entity_id)
                if (!src || !tgt) continue
                const dx = tgt.x - src.x
                const dy = tgt.y - src.y
                const dist = Math.sqrt(dx * dx + dy * dy) || 1
                const force = ((dist - springLen) / dist) * 0.095 * alpha
                if (!src.pinned) {
                  src.vx += dx * force
                  src.vy += dy * force
                }
                if (!tgt.pinned) {
                  tgt.vx -= dx * force
                  tgt.vy -= dy * force
                }
              }
              for (const n of nodes) {
                if (n.pinned) continue
                n.vx *= 0.78
                n.vy *= 0.78
                n.x += n.vx
                n.y += n.vy
              }
              alphaRef.current *= 0.98
            }
          } else {
            for (const n of nodes) {
              if (n.pinned) continue
              n.x += (n.tx - n.x) * 0.13
              n.y += (n.ty - n.y) * 0.13
            }
          }
        }

        // Academic clean paper or obsidian canvas
        ctx.fillStyle = isDark ? '#080d1a' : '#faf9f6'
        ctx.fillRect(0, 0, w, h)

        const gridStep = Math.max(20, 32 * cam.k)
        const offX = ((cam.x % gridStep) + gridStep) % gridStep
        const offY = ((cam.y % gridStep) + gridStep) % gridStep
        ctx.fillStyle = isDark ? 'rgba(148, 163, 184, 0.1)' : 'rgba(148, 125, 88, 0.13)'
        for (let gx = offX; gx < w; gx += gridStep) {
          for (let gy = offY; gy < h; gy += gridStep) {
            ctx.fillRect(gx, gy, 1.2, 1.2)
          }
        }

        if (!nodes.length) {
          rafId = window.requestAnimationFrame(render)
          return
        }

        // Project 2D screen positions for hit testing
        for (const n of nodes) {
          n.sx = n.x * cam.k + cam.x
          n.sy = n.y * cam.k + cam.y
          n.sz = 0
          n.screenR = n.baseRadius * nScale * cam.k
        }

        ctx.save()
        ctx.translate(cam.x, cam.y)
        ctx.scale(cam.k, cam.k)

        // Concentric guide rings in core_ring mode or Louvain cluster halos
        if (layout2DRef.current === 'core_ring') {
          ctx.save()
          ctx.strokeStyle = isDark ? 'rgba(229, 179, 90, 0.16)' : 'rgba(180, 123, 43, 0.22)'
          ctx.lineWidth = 1 / cam.k
          ctx.setLineDash([5 / cam.k, 5 / cam.k])
          for (const rr of [56 * spread, 155 * spread, 255 * spread, 345 * spread]) {
            ctx.beginPath()
            ctx.arc(0, 0, rr, 0, Math.PI * 2)
            ctx.stroke()
          }
          ctx.restore()
        } else if (showHalos && layout2DRef.current === 'louvain') {
          const showAllClusters = centroids.length <= 3
          for (const c of centroids) {
            if (!showAllClusters && c.size < 2) continue
            const dimComm = activeComm !== null && activeComm !== c.id
            const [r, g, b] = hexToRgb(c.color)
            const grad = ctx.createRadialGradient(c.x2, c.y2, c.r2 * 0.08, c.x2, c.y2, c.r2)
            grad.addColorStop(0, `rgba(${r}, ${g}, ${b}, ${dimComm ? 0.02 : isDark ? 0.16 : 0.12})`)
            grad.addColorStop(0.6, `rgba(${r}, ${g}, ${b}, ${dimComm ? 0.008 : isDark ? 0.06 : 0.045})`)
            grad.addColorStop(1, `rgba(${r}, ${g}, ${b}, 0)`)
            ctx.fillStyle = grad
            ctx.beginPath()
            ctx.arc(c.x2, c.y2, c.r2, 0, Math.PI * 2)
            ctx.fill()
            ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, ${dimComm ? 0.07 : 0.28})`
            ctx.lineWidth = 1.2 / cam.k
            ctx.setLineDash([6 / cam.k, 5 / cam.k])
            ctx.stroke()
            ctx.setLineDash([])
          }
        }

        // 2D Curved Bezier edges (with distinctive luminous cyan-gold dashed bilingual bridges)
        for (const edge of edges) {
          const src = nMap.get(edge.source_entity_id)
          const tgt = nMap.get(edge.target_entity_id)
          if (!src || !tgt) continue
          const lit = isEdgeLit(edge, src, tgt)
          const isSel = edge.id === selectedEdgeIdRef.current
          const isHov = edge.id === hoveredEdgeIdRef.current
          const isBridge = edge.relation_type === '跨语言语义桥接'
          const { cx, cy } = computeQuadraticControl(src.x, src.y, tgt.x, tgt.y, edge.curveOffset)

          ctx.save()
          ctx.globalAlpha = isBridge
            ? hasAnyFocus
              ? lit
                ? 0.96
                : 0.14
              : 0.88
            : hasAnyFocus
              ? lit
                ? 0.9
                : 0.09
              : eAlphaBase
          ctx.beginPath()
          ctx.moveTo(src.x, src.y)
          ctx.quadraticCurveTo(cx, cy, tgt.x, tgt.y)
          if (isBridge) {
            const bGrad = ctx.createLinearGradient(src.x, src.y, tgt.x, tgt.y)
            bGrad.addColorStop(0, '#0ea5e9')
            bGrad.addColorStop(0.5, '#d98a2b')
            bGrad.addColorStop(1, '#0ea5e9')
            ctx.strokeStyle = bGrad
            ctx.lineWidth = (isSel || isHov ? 2.8 : 2.1) / Math.sqrt(cam.k)
            ctx.setLineDash([7 / Math.sqrt(cam.k), 4 / Math.sqrt(cam.k)])
          } else if (isSel || isHov) {
            ctx.strokeStyle = isDark ? '#f0c472' : '#b47b2b'
            ctx.lineWidth = 2.5 / Math.sqrt(cam.k)
          } else if (lit && hasAnyFocus) {
            ctx.strokeStyle = colorForCommunity(src.commId)
            ctx.lineWidth = Math.min(2.6, 1.3 + (edge.weight || 1) * 0.25) / Math.sqrt(cam.k)
          } else {
            ctx.strokeStyle = isDark ? 'rgba(148, 163, 184, 0.44)' : 'rgba(100, 116, 139, 0.36)'
            ctx.lineWidth = Math.min(2.1, 0.85 + (edge.weight || 1) * 0.2) / Math.sqrt(cam.k)
          }
          ctx.stroke()
          ctx.setLineDash([])

          // Arrowhead
          const endAngle = Math.atan2(tgt.y - cy, tgt.x - cx)
          const rTgt = tgt.baseRadius * nScale
          const tipX = tgt.x - Math.cos(endAngle) * (rTgt + 3)
          const tipY = tgt.y - Math.sin(endAngle) * (rTgt + 3)
          const aSize = isSel || isHov ? 7 : 5.5
          ctx.fillStyle = ctx.strokeStyle
          ctx.beginPath()
          ctx.moveTo(tipX, tipY)
          ctx.lineTo(tipX - Math.cos(endAngle - 0.42) * aSize, tipY - Math.sin(endAngle - 0.42) * aSize)
          ctx.lineTo(tipX - Math.cos(endAngle + 0.42) * aSize, tipY - Math.sin(endAngle + 0.42) * aSize)
          ctx.closePath()
          ctx.fill()
          ctx.restore()
        }

        // 2D Academic nodes
        const ordered = hasAnyFocus
          ? [...nodes].sort((a, b) => Number(isNodeLit(a)) - Number(isNodeLit(b)))
          : nodes
        for (const node of ordered) {
          const lit = isNodeLit(node)
          const isSel = node.id === selectedNodeIdRef.current
          const isHov = node.id === hoveredNodeIdRef.current
          const color = colorForCommunity(node.commId)
          const [r, g, b] = hexToRgb(color)
          const rad = node.baseRadius * nScale

          ctx.save()
          ctx.globalAlpha = hasAnyFocus ? (lit ? 1 : 0.14) : 0.96

          const grad = ctx.createRadialGradient(
            node.x - rad * 0.3,
            node.y - rad * 0.3,
            rad * 0.1,
            node.x,
            node.y,
            rad,
          )
          grad.addColorStop(0, `rgba(${Math.min(255, r + 60)}, ${Math.min(255, g + 60)}, ${Math.min(255, b + 60)}, 1)`)
          grad.addColorStop(1, color)
          ctx.fillStyle = grad
          ctx.beginPath()
          ctx.arc(node.x, node.y, rad, 0, Math.PI * 2)
          ctx.fill()

          ctx.strokeStyle = isSel
            ? isDark
              ? '#fde68a'
              : '#161a24'
            : isHov
              ? isDark
                ? '#ffffff'
                : '#b47b2b'
              : isDark
                ? 'rgba(255,255,255,0.35)'
                : '#ffffff'
          ctx.lineWidth = isSel ? 2.6 : isHov ? 2.1 : 1.5
          ctx.stroke()

          if (node.pinned) {
            ctx.strokeStyle = isDark ? '#f0c472' : '#c28b37'
            ctx.lineWidth = 1.4
            ctx.setLineDash([3, 3])
            ctx.beginPath()
            ctx.arc(node.x, node.y, rad + 4, 0, Math.PI * 2)
            ctx.stroke()
            ctx.setLineDash([])
          }
          ctx.restore()
        }

        // 2D Unified Priority Label Pass: Cluster Titles -> Hub/Leaf Nodes -> Edge Relations (Zero Overlap!)
        const placed2DBoxes: LabelBox[] = []
        const zoomInvScale = 1 / Math.pow(Math.max(0.45, cam.k), 0.38)
        for (const node of nodes) {
          if (!hasAnyFocus || isNodeLit(node)) {
            const r = node.baseRadius * nScale * 0.72
            placed2DBoxes.push({ x0: node.x - r, y0: node.y - r, x1: node.x + r, y1: node.y + r })
          }
        }

        // 2D-A: Louvain Cluster Title Badges (rendered ABOVE edges/nodes & protected in placed2DBoxes)
        if (labelsOn && showHalos && layout2DRef.current === 'louvain' && kgTypo.cluster.visible) {
          const showAllClusters = centroids.length <= 3
          const clusterFontPx = kgTypo.cluster.size * zoomInvScale
          const padH = Math.max(11, clusterFontPx + 7)
          for (const c of centroids) {
            if (!showAllClusters && c.size < 2) continue
            const dimComm = activeComm !== null && activeComm !== c.id
            if (dimComm) continue
            const [r, g, b] = hexToRgb(c.color)
            const title = `${c.label} · ${c.size}`
            ctx.save()
            ctx.font = `${Math.max(600, fontWeightRef.current)} ${clusterFontPx.toFixed(1)}px ${fontCssRef.current}`
            const tw = ctx.measureText(title).width
            const bw = tw + Math.max(12, clusterFontPx * 1.4)
            const by = c.y2 - c.r2 - padH * 0.5 - 5
            const cBox: LabelBox = {
              x0: c.x2 - bw * 0.5,
              y0: by - padH * 0.5,
              x1: c.x2 + bw * 0.5,
              y1: by + padH * 0.5,
            }
            placed2DBoxes.push(cBox)
            if (haloMode !== 'none') {
              ctx.fillStyle = isDark ? 'rgba(13, 19, 34, 0.92)' : 'rgba(255, 255, 255, 0.96)'
              ctx.strokeStyle = `rgba(${r}, ${g}, ${b}, 0.52)`
              ctx.lineWidth = 1 / cam.k
              drawRoundedRect(ctx, cBox.x0, cBox.y0, bw, padH, padH * 0.5)
              ctx.fill()
              ctx.stroke()
            }
            ctx.fillStyle = c.color
            ctx.textAlign = 'center'
            ctx.textBaseline = 'middle'
            ctx.fillText(title, c.x2, by + 0.5)
            ctx.restore()
          }
        }

        // 2D-B: Priority-ordered, 4-slot collision-free Hub/Leaf node labels
        if (labelsOn && (kgTypo.hubNode.visible || kgTypo.leafNode.visible)) {
          const labelCandidates2D = [...nodes].sort((a, b) => {
            const prio = (n: GraphSimNode) => {
              if (n.id === selectedNodeIdRef.current || n.id === hoveredNodeIdRef.current) return 10000
              if (hasEgoFocus && isNodeLit(n)) return 5000 + n.baseRadius * 20
              return (n.tier === 'core' ? 400 : n.tier === 'semicore' ? 200 : 0) + n.baseRadius * 25
            }
            return prio(b) - prio(a)
          })

          for (const node of labelCandidates2D) {
            const lit = isNodeLit(node)
            if (hasAnyFocus && !lit) continue
            const isSel = node.id === selectedNodeIdRef.current
            const isHov = node.id === hoveredNodeIdRef.current
            const isHub = isSel || isHov || node.tier === 'core' || node.baseRadius >= 11.2
            const layerStyle = isHub ? kgTypo.hubNode : kgTypo.leafNode
            if (!layerStyle.visible) continue

            const wantsLabel =
              isSel ||
              isHov ||
              (hasEgoFocus && lit) ||
              density === 'all' ||
              (density === 'balanced' && (cam.k >= 0.45 || isHub)) ||
              (density === 'core' && isHub)
            if (!wantsLabel) continue

            const rad = node.baseRadius * nScale
            const labelLines = formatNodeLabelLines(node.name)
            const fSize = Math.max(3.8, (layerStyle.size + (isSel || isHov ? 1 : 0)) * zoomInvScale)
            ctx.save()
            ctx.font = `${isSel || isHov || isHub ? Math.max(600, fontWeightRef.current) : fontWeightRef.current} ${fSize.toFixed(1)}px ${fontCssRef.current}`
            const maxW = Math.max(...labelLines.map((l) => ctx.measureText(l).width))
            const lineH = fSize * 1.22
            const showPill = haloMode === 'pill' || isSel || isHov || (hasEgoFocus && lit)
            const boxW = maxW + (showPill ? Math.max(8, fSize * 0.9) : 3)
            const boxH = labelLines.length * lineH + (showPill ? Math.max(4, fSize * 0.45) : 2)
            const forceDraw = isSel || isHov
            const spot = findNodeLabelPlacement(node.x, node.y, rad, boxW, boxH, placed2DBoxes, forceDraw)
            if (!spot) {
              ctx.restore()
              continue
            }
            placed2DBoxes.push(spot.box)

            const color = colorForCommunity(node.commId)
            const [r, g, b] = hexToRgb(color)
            ctx.globalAlpha = hasAnyFocus ? (lit ? 1 : 0.14) : 0.96
            if (showPill) {
              ctx.fillStyle = isDark ? 'rgba(10,16,30,0.9)' : 'rgba(255,255,255,0.96)'
              ctx.strokeStyle = `rgba(${r},${g},${b},0.48)`
              ctx.lineWidth = 0.85 / Math.sqrt(Math.max(0.5, cam.k))
              drawRoundedRect(ctx, spot.box.x0, spot.box.y0, boxW, boxH, Math.min(7, boxH * 0.38))
              ctx.fill()
              ctx.stroke()
            }
            ctx.textAlign = 'center'
            ctx.textBaseline = 'middle'
            const padTop = (boxH - labelLines.length * lineH) * 0.5
            labelLines.forEach((line, idx) => {
              const ty = spot.topY + padTop + lineH * (idx + 0.5)
              if (haloMode !== 'none') {
                ctx.lineWidth = Math.max(1.4, (fSize * 0.26) / Math.sqrt(Math.max(0.6, cam.k)))
                ctx.strokeStyle = isDark ? 'rgba(8, 13, 26, 0.92)' : 'rgba(250, 249, 246, 0.96)'
                ctx.strokeText(line, spot.anchorX, ty)
              }
              ctx.fillStyle = isDark ? '#f1f5f9' : '#1b2130'
              ctx.fillText(line, spot.anchorX, ty)
            })
            ctx.restore()
          }
        }

        // 2D-C: Collision-free Edge Relation Labels (5-slot Bezier placement, never collides or piles up!)
        if (labelsOn && kgTypo.edge.visible && kgTypo.edgeMode !== 'off') {
          const edgeFontPx = Math.max(3.8, kgTypo.edge.size * zoomInvScale)
          const ranked2DEdges = [...edges].sort((a, b) => {
            const p = (e: GraphSimEdge) =>
              (e.id === selectedEdgeIdRef.current || e.id === hoveredEdgeIdRef.current ? 10000 : 0) +
              (e.relation_type === '跨语言语义桥接' ? -2 : 4) +
              (e.weight || 1) * 10
            return p(b) - p(a)
          })
          for (const edge of ranked2DEdges) {
            const src = nMap.get(edge.source_entity_id)
            const tgt = nMap.get(edge.target_entity_id)
            if (!src || !tgt) continue
            const lit = isEdgeLit(edge, src, tgt)
            const isSel = edge.id === selectedEdgeIdRef.current
            const isHov = edge.id === hoveredEdgeIdRef.current
            const showEdge =
              isSel ||
              isHov ||
              (kgTypo.edgeMode === 'always' && (!hasAnyFocus || lit)) ||
              (kgTypo.edgeMode === 'auto' && ((hasEgoFocus && lit) || (!hasAnyFocus && cam.k >= 1.45)))
            if (!showEdge) continue

            const { cx, cy } = computeQuadraticControl(src.x, src.y, tgt.x, tgt.y, edge.curveOffset)
            const rel = edge.relation_type.length > 10 ? `${edge.relation_type.slice(0, 9)}…` : edge.relation_type
            ctx.save()
            ctx.font = `${Math.max(500, fontWeightRef.current)} ${edgeFontPx.toFixed(1)}px ${fontCssRef.current}`
            const rw = ctx.measureText(rel).width
            const bw = rw + Math.max(6, edgeFontPx * 0.9)
            const bh = Math.max(8, edgeFontPx + 4.5)
            const spot = findEdgeLabelPlacement(
              src.x,
              src.y,
              cx,
              cy,
              tgt.x,
              tgt.y,
              bw,
              bh,
              placed2DBoxes,
              isSel || isHov,
            )
            if (!spot) {
              ctx.restore()
              continue
            }
            placed2DBoxes.push(spot.box)
            if (haloMode !== 'none') {
              ctx.fillStyle = isDark ? 'rgba(10, 16, 30, 0.9)' : 'rgba(255, 255, 255, 0.95)'
              ctx.strokeStyle = isSel || isHov
                ? isDark
                  ? 'rgba(240, 196, 114, 0.78)'
                  : 'rgba(180, 123, 43, 0.65)'
                : isDark
                  ? 'rgba(255,255,255,0.16)'
                  : 'rgba(18,22,34,0.14)'
              ctx.lineWidth = 0.8 / Math.sqrt(Math.max(0.5, cam.k))
              drawRoundedRect(ctx, spot.box.x0, spot.box.y0, bw, bh, bh * 0.45)
              ctx.fill()
              ctx.stroke()
            }
            ctx.fillStyle = isSel || isHov
              ? isDark
                ? '#fde68a'
                : '#9a651d'
              : isDark
                ? '#cbd5e1'
                : '#475569'
            ctx.textAlign = 'center'
            ctx.textBaseline = 'middle'
            ctx.fillText(rel, spot.x, spot.y + 0.5)
            ctx.restore()
          }
        }

        ctx.restore()
      }

      rafId = window.requestAnimationFrame(render)
    }

    rafId = window.requestAnimationFrame(render)
    return () => {
      window.cancelAnimationFrame(rafId)
      observer.disconnect()
      ro?.disconnect()
    }
  }, [resetView])

  // Pointer hit testing (works seamlessly in BOTH 3D projected coords and 2D screen coords!)
  function getLocalPointer(e: React.PointerEvent<HTMLCanvasElement> | React.WheelEvent<HTMLCanvasElement>) {
    const rect = canvasRef.current?.getBoundingClientRect()
    if (!rect) return { sx: 0, sy: 0 }
    return { sx: e.clientX - rect.left, sy: e.clientY - rect.top }
  }

  function hitTestScreenNode(sx: number, sy: number): GraphSimNode | null {
    const nodes = nodesRef.current
    // Sort front-to-back in 3D so foreground node wins
    const ordered = viewModeRef.current === '3d' ? [...nodes].sort((a, b) => b.sz - a.sz) : [...nodes].reverse()
    for (const n of ordered) {
      if (Math.hypot(sx - n.sx, sy - n.sy) <= Math.max(8, n.screenR + 5)) return n
    }
    return null
  }

  function hitTestScreenEdge(sx: number, sy: number): GraphSimEdge | null {
    const nMap = nodeMapRef.current
    let best: GraphSimEdge | null = null
    let bestD = 7
    for (const edge of edgesRef.current) {
      const src = nMap.get(edge.source_entity_id)
      const tgt = nMap.get(edge.target_entity_id)
      if (!src || !tgt) continue
      const { cx, cy } = computeQuadraticControl(src.sx, src.sy, tgt.sx, tgt.sy, edge.curveOffset)
      const d = pointToQuadraticDistance(sx, sy, src.sx, src.sy, cx, cy, tgt.sx, tgt.sy)
      if (d < bestD) {
        bestD = d
        best = edge
      }
    }
    return best
  }

  function handlePointerDown(e: React.PointerEvent<HTMLCanvasElement>) {
    if (e.button === 2) return
    targetCam2DRef.current = null
    targetCam3DRef.current = null
    const { sx, sy } = getLocalPointer(e)
    const hitNode = hitTestScreenNode(sx, sy)

    if (viewModeRef.current === '3d') {
      vel3DRef.current = { dyaw: 0, dpitch: 0 }
      dragRef.current = {
        kind: 'orbit',
        nodeId: hitNode?.id,
        startX: e.clientX,
        startY: e.clientY,
        lastX: e.clientX,
        lastY: e.clientY,
        origX: cam3DRef.current.yaw,
        origY: cam3DRef.current.pitch,
        moved: false,
      }
    } else if (hitNode) {
      hitNode.pinned = true
      dragRef.current = {
        kind: 'node',
        nodeId: hitNode.id,
        startX: e.clientX,
        startY: e.clientY,
        lastX: e.clientX,
        lastY: e.clientY,
        origX: hitNode.x,
        origY: hitNode.y,
        moved: false,
      }
    } else {
      dragRef.current = {
        kind: 'pan',
        startX: e.clientX,
        startY: e.clientY,
        lastX: e.clientX,
        lastY: e.clientY,
        origX: cam2DRef.current.x,
        origY: cam2DRef.current.y,
        moved: false,
      }
    }
    e.currentTarget.setPointerCapture(e.pointerId)
  }

  function handlePointerMove(e: React.PointerEvent<HTMLCanvasElement>) {
    const drag = dragRef.current
    const canvas = canvasRef.current
    if (drag.kind) {
      const dx = e.clientX - drag.startX
      const dy = e.clientY - drag.startY
      const stepX = e.clientX - drag.lastX
      const stepY = e.clientY - drag.lastY
      drag.lastX = e.clientX
      drag.lastY = e.clientY
      if (Math.hypot(dx, dy) > 3) drag.moved = true

      if (drag.kind === 'orbit') {
        const dyaw = stepX * 0.0062
        const dpitch = stepY * 0.0062
        cam3DRef.current.yaw += dyaw
        cam3DRef.current.pitch = Math.max(-1.28, Math.min(1.28, cam3DRef.current.pitch + dpitch))
        vel3DRef.current = { dyaw: dyaw * 0.75, dpitch: dpitch * 0.75 }
      } else if (drag.kind === 'pan') {
        cam2DRef.current = { ...cam2DRef.current, x: drag.origX + dx, y: drag.origY + dy }
      } else if (drag.kind === 'node' && drag.nodeId) {
        const node = nodeMapRef.current.get(drag.nodeId)
        if (node) {
          node.x = drag.origX + dx / cam2DRef.current.k
          node.y = drag.origY + dy / cam2DRef.current.k
          node.tx = node.x
          node.ty = node.y
          node.vx = 0
          node.vy = 0
          if (layout2DRef.current === 'force') alphaRef.current = Math.max(alphaRef.current, 0.22)
        }
      }
      return
    }

    const { sx, sy } = getLocalPointer(e)
    const hitNode = hitTestScreenNode(sx, sy)
    if (hitNode) {
      hoveredNodeIdRef.current = hitNode.id
      hoveredEdgeIdRef.current = null
      if (canvas) canvas.style.cursor = 'pointer'
      return
    }
    const hitEdge = hitTestScreenEdge(sx, sy)
    hoveredNodeIdRef.current = null
    hoveredEdgeIdRef.current = hitEdge?.id ?? null
    if (canvas) canvas.style.cursor = hitEdge ? 'pointer' : 'grab'
  }

  function handlePointerUp(e: React.PointerEvent<HTMLCanvasElement>) {
    const drag = dragRef.current
    const wasMoved = drag.moved
    const draggedNodeId = drag.nodeId
    if (drag.kind) {
      drag.kind = null
      try {
        e.currentTarget.releasePointerCapture(e.pointerId)
      } catch {
        // ignore
      }
    }
    if (!wasMoved) {
      const { sx, sy } = getLocalPointer(e)
      const hitNode = draggedNodeId ? nodeMapRef.current.get(draggedNodeId) || null : hitTestScreenNode(sx, sy)
      if (hitNode) {
        setSelectedEdge(null)
        setSelectedNode(hitNode)
        return
      }
      const hitEdge = hitTestScreenEdge(sx, sy)
      if (hitEdge) {
        setSelectedNode(null)
        setSelectedEdge(hitEdge)
        return
      }
      setSelectedNode(null)
      setSelectedEdge(null)
    }
  }

  function handleDoubleClick(e: React.MouseEvent<HTMLCanvasElement>) {
    if (viewModeRef.current !== '2d') return
    const rect = canvasRef.current?.getBoundingClientRect()
    if (!rect) return
    const hit = hitTestScreenNode(e.clientX - rect.left, e.clientY - rect.top)
    if (hit) {
      hit.pinned = !hit.pinned
      alphaRef.current = Math.max(alphaRef.current, 0.25)
    }
  }

  function handleContextMenu(e: React.MouseEvent<HTMLCanvasElement>) {
    e.preventDefault()
    setSelectedNode(null)
    setSelectedEdge(null)
    setActiveCommunityId(null)
    resetView(false)
  }

  function handleWheel(e: React.WheelEvent<HTMLCanvasElement>) {
    e.preventDefault()
    if (viewModeRef.current === '3d') {
      targetCam3DRef.current = null
      const factor = e.deltaY < 0 ? 1.1 : 0.91
      cam3DRef.current.zoom = Math.min(3.2, Math.max(0.35, cam3DRef.current.zoom * factor))
      return
    }
    targetCam2DRef.current = null
    const { sx, sy } = getLocalPointer(e)
    const cam = cam2DRef.current
    const factor = e.deltaY < 0 ? 1.14 : 0.88
    const nextK = Math.min(3.6, Math.max(0.26, cam.k * factor))
    const ratio = nextK / cam.k
    cam2DRef.current = {
      x: sx - (sx - cam.x) * ratio,
      y: sy - (sy - cam.y) * ratio,
      k: nextK,
    }
  }

  function zoomBy(factor: number) {
    if (viewModeRef.current === '3d') {
      const cur = targetCam3DRef.current || cam3DRef.current
      targetCam3DRef.current = {
        ...cur,
        zoom: Math.min(3.2, Math.max(0.35, cur.zoom * factor)),
      }
      return
    }
    const { w, h } = sizeRef.current
    const cur = targetCam2DRef.current || cam2DRef.current
    const nextK = Math.min(3.6, Math.max(0.26, cur.k * factor))
    const ratio = nextK / cur.k
    targetCam2DRef.current = {
      x: w * 0.5 - (w * 0.5 - cur.x) * ratio,
      y: h * 0.5 - (h * 0.5 - cur.y) * ratio,
      k: nextK,
    }
  }

  function handleSearchFocus() {
    const q = searchQuery.trim().toLowerCase()
    if (q) {
      const match = nodesRef.current.find(
        (n) => n.name.toLowerCase().includes(q) || (n.description || '').toLowerCase().includes(q),
      )
      if (match) {
        setSelectedEdge(null)
        setSelectedNode(match)
        flyToNode(match.id)
        return
      }
    }
    void fetchGraph()
  }

  function selectAndFocusNode(nodeId: string) {
    const found = nodeMapRef.current.get(nodeId)
    if (!found) return
    setSelectedEdge(null)
    setSelectedNode(found)
    flyToNode(found.id)
  }

  // Export 2x high-DPI PNG
  function handleExportPng() {
    const canvas = canvasRef.current
    if (!canvas) return
    try {
      const url = canvas.toDataURL('image/png')
      const a = document.createElement('a')
      a.href = url
      a.download = `knowledge-graph-${viewMode}-${Date.now()}.png`
      a.click()
      onNotify({ type: 'success', message: '已导出高清知识图谱 PNG' })
    } catch {
      onNotify({ type: 'error', message: 'PNG 导出失败' })
    }
  }

  // Export clean standalone SVG from current projected coordinates
  function handleExportSvg() {
    const nodes = nodesRef.current
    const edges = edgesRef.current
    const nMap = nodeMapRef.current
    const { w, h } = sizeRef.current
    if (!nodes.length) return

    const bg = viewMode === '3d' ? '#060a16' : isDarkRef.current ? '#080d1a' : '#faf9f6'
    const textColor = viewMode === '3d' || isDarkRef.current ? '#f1f5f9' : '#1b2130'
    const lines: string[] = [
      `<?xml version="1.0" encoding="UTF-8"?>`,
      `<svg xmlns="http://www.w3.org/2000/svg" width="${Math.round(w)}" height="${Math.round(h)}" viewBox="0 0 ${Math.round(w)} ${Math.round(h)}">`,
      `<rect width="100%" height="100%" fill="${bg}"/>`,
      `<g fill="none" stroke-linecap="round">`,
    ]

    for (const edge of edges) {
      const src = nMap.get(edge.source_entity_id)
      const tgt = nMap.get(edge.target_entity_id)
      if (!src || !tgt) continue
      const { cx, cy } = computeQuadraticControl(src.sx, src.sy, tgt.sx, tgt.sy, edge.curveOffset)
      const col = colorForCommunity(src.commId)
      lines.push(
        `<path d="M ${src.sx.toFixed(1)} ${src.sy.toFixed(1)} Q ${cx.toFixed(1)} ${cy.toFixed(1)} ${tgt.sx.toFixed(1)} ${tgt.sy.toFixed(1)}" stroke="${col}" stroke-opacity="${(edgeOpacity * 0.55).toFixed(2)}" stroke-width="${Math.min(2.2, 0.8 + (edge.weight || 1) * 0.18).toFixed(1)}"/>`,
      )
    }
    lines.push(`</g><g>`)

    for (const n of nodes) {
      const col = colorForCommunity(n.commId)
      const r = Math.max(3.5, n.screenR)
      lines.push(
        `<circle cx="${n.sx.toFixed(1)}" cy="${n.sy.toFixed(1)}" r="${r.toFixed(1)}" fill="${col}" stroke="${bg}" stroke-width="1.2"/>`,
      )
    }
    lines.push(`</g><g font-family="${escapeXml(fontSvg)}">`)

    if (typo.masterVisible) {
      const svgPlaced: LabelBox[] = nodes.map((n) => ({
        x0: n.sx - n.screenR * 0.7,
        y0: n.sy - n.screenR * 0.7,
        x1: n.sx + n.screenR * 0.7,
        y1: n.sy + n.screenR * 0.7,
      }))
      const estW = (txt: string, sz: number) =>
        [...txt].reduce((s, ch) => s + (/[\u4e00-\u9fff]/.test(ch) ? 1 : 0.6), 0) * sz

      // Cluster titles in SVG
      if (showClusterHalos && typo.kg.cluster.visible && viewMode === '2d' && layout2D === 'louvain') {
        const cam = cam2DRef.current
        const cs = typo.kg.cluster.size
        for (const c of centroidsRef.current) {
          if (centroidsRef.current.length > 3 && c.size < 2) continue
          const sx = c.x2 * cam.k + cam.x
          const sy = (c.y2 - c.r2) * cam.k + cam.y - cs - 4
          const title = `${c.label} · ${c.size}`
          const tw = estW(title, cs) + 14
          const th = cs + 8
          svgPlaced.push({ x0: sx - tw * 0.5, y0: sy - th * 0.5, x1: sx + tw * 0.5, y1: sy + th * 0.5 })
          if (typo.haloMode !== 'none') {
            lines.push(
              `<rect x="${(sx - tw * 0.5).toFixed(1)}" y="${(sy - th * 0.5).toFixed(1)}" width="${tw.toFixed(1)}" height="${th.toFixed(1)}" rx="${(th * 0.5).toFixed(1)}" fill="${bg}" fill-opacity="0.92" stroke="${c.color}" stroke-opacity="0.55" stroke-width="1"/>`,
            )
          }
          lines.push(
            `<text x="${sx.toFixed(1)}" y="${sy.toFixed(1)}" text-anchor="middle" dominant-baseline="central" font-size="${cs.toFixed(1)}" font-weight="${Math.max(600, weightNum)}" fill="${c.color}">${escapeXml(title)}</text>`,
          )
        }
      }

      // Node labels (Hub vs Leaf) in SVG
      if (typo.kg.hubNode.visible || typo.kg.leafNode.visible) {
        const sortedSvgNodes = [...nodes].sort((a, b) => b.baseRadius - a.baseRadius)
        for (const n of sortedSvgNodes) {
          const isHub = n.tier === 'core' || n.baseRadius >= 11.2
          const layer = isHub ? typo.kg.hubNode : typo.kg.leafNode
          if (!layer.visible) continue
          if (labelDensity === 'core' && !isHub) continue
          const r = Math.max(3.5, n.screenR)
          const bw = estW(n.name, layer.size) + 6
          const bh = layer.size + 4
          const spot = findNodeLabelPlacement(n.sx, n.sy, r, bw, bh, svgPlaced, false)
          if (!spot) continue
          svgPlaced.push(spot.box)
          const haloAttr =
            typo.haloMode !== 'none'
              ? ` paint-order="stroke" stroke="${bg}" stroke-width="${Math.max(1.5, layer.size * 0.25).toFixed(1)}"`
              : ''
          lines.push(
            `<text x="${spot.anchorX.toFixed(1)}" y="${(spot.topY + bh * 0.5).toFixed(1)}" text-anchor="middle" dominant-baseline="central" font-size="${layer.size.toFixed(1)}" font-weight="${isHub ? Math.max(600, weightNum) : weightNum}" fill="${textColor}"${haloAttr}>${escapeXml(n.name)}</text>`,
          )
        }
      }

      // Edge labels in SVG
      if (typo.kg.edge.visible && typo.kg.edgeMode === 'always') {
        const es = typo.kg.edge.size
        for (const edge of edges) {
          const src = nMap.get(edge.source_entity_id)
          const tgt = nMap.get(edge.target_entity_id)
          if (!src || !tgt) continue
          const { cx, cy } = computeQuadraticControl(src.sx, src.sy, tgt.sx, tgt.sy, edge.curveOffset)
          const rel = edge.relation_type.length > 10 ? `${edge.relation_type.slice(0, 9)}…` : edge.relation_type
          const bw = estW(rel, es) + 8
          const bh = es + 5
          const spot = findEdgeLabelPlacement(src.sx, src.sy, cx, cy, tgt.sx, tgt.sy, bw, bh, svgPlaced, false)
          if (!spot) continue
          svgPlaced.push(spot.box)
          if (typo.haloMode !== 'none') {
            lines.push(
              `<rect x="${spot.box.x0.toFixed(1)}" y="${spot.box.y0.toFixed(1)}" width="${bw.toFixed(1)}" height="${bh.toFixed(1)}" rx="${(bh * 0.45).toFixed(1)}" fill="${bg}" fill-opacity="0.92" stroke="#94a3b8" stroke-opacity="0.35" stroke-width="0.7"/>`,
            )
          }
          lines.push(
            `<text x="${spot.x.toFixed(1)}" y="${spot.y.toFixed(1)}" text-anchor="middle" dominant-baseline="central" font-size="${es.toFixed(1)}" font-weight="${weightNum}" fill="${textColor}" fill-opacity="0.82">${escapeXml(rel)}</text>`,
          )
        }
      }
    }
    lines.push(`</g></svg>`)

    const blob = new Blob([lines.join('\n')], { type: 'image/svg+xml;charset=utf-8' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `knowledge-graph-${viewMode}-${Date.now()}.svg`
    a.click()
    window.setTimeout(() => URL.revokeObjectURL(url), 1000)
    onNotify({ type: 'success', message: '已导出矢量知识图谱 SVG' })
  }

  const selectedNodeRelations = useMemo(() => {
    if (!selectedNode || !graphData) return { outgoing: [] as KGEdge[], incoming: [] as KGEdge[] }
    const outgoing = graphData.edges.filter((e) => e.source_entity_id === selectedNode.id)
    const incoming = graphData.edges.filter((e) => e.target_entity_id === selectedNode.id)
    return { outgoing, incoming }
  }, [graphData, selectedNode])

  const isBuilding = buildStatus?.status === 'running'
  const activeDocIds = selectedNode?.source_doc_ids || selectedEdge?.source_doc_ids || []
  const nodeCount = graphData?.nodes.length ?? 0
  const modularity = graphData?.stats.modularity_q
  const commCount = graphData?.stats.community_count ?? communities.length

  return (
    <div className="kg-studio">
      {/* Left Control & Louvain Community Sidebar */}
      <aside className="kg-sidebar">
        {/* 3D Cosmic vs 2D Academic Mode Switcher */}
        <div className="kg-mode-pill" role="tablist" aria-label="图谱渲染模式">
          <button
            type="button"
            role="tab"
            aria-selected={viewMode === '3d'}
            className={viewMode === '3d' ? 'active' : ''}
            onClick={() => setViewMode('3d')}
          >
            <Globe size={13} />
            3D 星云
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={viewMode === '2d'}
            className={viewMode === '2d' ? 'active' : ''}
            onClick={() => setViewMode('2d')}
          >
            <Layers size={13} />
            2D 学术
          </button>
        </div>

        {/* 4-Stat Scientific Strip */}
        <div className="kg-sci-strip">
          <div>
            <b>{graphData?.stats.entity_count ?? 0}</b>
            <span>节点</span>
          </div>
          <div>
            <b>{graphData?.stats.relation_count ?? 0}</b>
            <span>关系</span>
          </div>
          <div>
            <b>{commCount}</b>
            <span>社区数</span>
          </div>
          <div>
            <b>{typeof modularity === 'number' ? modularity.toFixed(3) : '—'}</b>
            <span>模块度 Q</span>
          </div>
        </div>

        <SnapshotStatusBar
          snapshot={graphData?.snapshot}
          loading={loading}
          onRefresh={() => void fetchGraph({ refresh: true })}
          refreshLabel="更新图谱"
        />

        {/* Scrollable Sidebar Body: Coverage + AI Insight + Search + Corpus Filter + Communities + Type Filters + Visual Sliders */}
        <div className="kg-sidebar-scroll">
          {graphData && typeof graphData.stats.total_docs === 'number' && graphData.stats.total_docs > 0 && (
            <div
              style={{
                fontSize: '12px',
                padding: '6px 10px',
                borderRadius: '6px',
                flexShrink: 0,
                background:
                  (graphData.stats.uncovered_docs ?? 0) > 0
                    ? 'rgba(245, 158, 11, 0.12)'
                    : 'rgba(16, 185, 129, 0.10)',
                color: (graphData.stats.uncovered_docs ?? 0) > 0 ? '#b45309' : '#047857',
              }}
            >
              文献入图覆盖：{graphData.stats.doc_coverage} / {graphData.stats.total_docs} 篇
              {(graphData.stats.uncovered_docs ?? 0) > 0
                ? `（尚有 ${graphData.stats.uncovered_docs} 篇未抽取，请点击构建图谱增量补齐）`
                : '（已全量覆盖）'}
            </div>
          )}

          <GraphInsightPanel
            workspaceId={workspaceId}
            viewType="kg"
            projectId={filterProjectId}
            excludeDocIds={excludeDocIds}
            disabled={!nodeCount}
            onNotify={onNotify}
          />

          {/* Search Input + Core Node Density Slider */}
          <div className="search-box kg-side-search" style={{ flexShrink: 0 }}>
            <Search size={13} />
            <input
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              onKeyDown={(e) => e.key === 'Enter' && handleSearchFocus()}
              placeholder="搜索实体定位并聚焦…"
            />
            {searchQuery && (
              <button type="button" className="kg-search-clear" onClick={() => setSearchQuery('')}>
                <X size={12} />
              </button>
            )}
          </div>

          <label className="kg-slider-row kg-core-slider" style={{ flexShrink: 0 }}>
            <div>
              <span>核心节点数</span>
              <b>{maxNodes}</b>
            </div>
            <input
              type="range"
              min={50}
              max={220}
              step={10}
              value={maxNodes}
              onChange={(e) => setMaxNodes(Number(e.target.value))}
            />
          </label>

          {/* Live Build Progress HUD */}
          {isBuilding && buildStatus && (
            <div className="kg-build-hud" role="status" style={{ flexShrink: 0 }}>
              <div className="kg-build-hud-head">
                <span className="kg-build-title">
                  <LoaderCircle size={13} className="spin" />
                  <b>
                    抽取中 ({buildStatus.processed_docs}/{buildStatus.total_docs})
                  </b>
                </span>
                <b>{Math.round(buildStatus.progress)}%</b>
              </div>
              <small className="kg-build-doc">{buildStatus.current_doc_title || '初始化抽取管线…'}</small>
              <div className="kg-build-track">
                <div
                  className="kg-build-fill"
                  style={{ width: `${Math.min(100, Math.max(4, buildStatus.progress))}%` }}
                />
              </div>
              <div className="kg-build-counters">
                <span>+{buildStatus.entities_created} 实体</span>
                <span>+{buildStatus.relations_created} 关系</span>
              </div>
            </div>
          )}

          <CorpusFilterSection
            projects={projects}
            documents={documents}
            projectId={filterProjectId}
            excludeDocIds={excludeDocIds}
            onProjectChange={(pid) => {
              setFilterProjectId(pid)
              setActiveCommunityId(null)
            }}
            onExcludeChange={(ids) => {
              setExcludeDocIds(ids)
              setActiveCommunityId(null)
            }}
          />

          {/* Louvain Community Navigation */}
          <section className="kg-side-block">
            <div className="kg-side-block-head">
              <span>Louvain 社区聚类</span>
              {activeCommunityId !== null && (
                <button
                  type="button"
                  className="text-button"
                  onClick={() => {
                    setActiveCommunityId(null)
                    resetView(false)
                  }}
                >
                  显示全部
                </button>
              )}
            </div>
            {communities.length === 0 ? (
              <p className="kg-side-empty">构图后将自动运行 Louvain 社区发现</p>
            ) : (
              <div className="kg-comm-list">
                {communities.map((comm) => {
                  const col = colorForCommunity(comm.id)
                  const isActive = activeCommunityId === comm.id
                  return (
                    <button
                      key={comm.id}
                      type="button"
                      className={`kg-comm-row ${isActive ? 'active' : ''}`}
                      onClick={() => focusCommunity(comm.id)}
                      title={`点击聚焦「${comm.label}」社区（${comm.top_entities.join('、')}）`}
                    >
                      <i style={{ background: col, boxShadow: `0 0 9px ${col}` }} />
                      <span className="kg-comm-name">{comm.label || comm.hub_entity}</span>
                      <em>{comm.size}</em>
                    </button>
                  )
                })}
              </div>
            )}
          </section>

          {/* Dynamic Corpus-Induced Entity Category Filter Pills */}
          <section className="kg-side-block">
            <div className="kg-side-block-head">
              <span>
                语义类别筛选
                {entityTypes.length > 0 && (
                  <small style={{ marginLeft: '6px', opacity: 0.65, fontWeight: 400 }}>
                    自动归纳 · {entityTypes.length}类
                  </small>
                )}
              </span>
              {selectedType && (
                <button type="button" className="text-button" onClick={() => setSelectedType('')}>
                  重置
                </button>
              )}
            </div>
            <div className="kg-chip-strip">
              {entityTypes.length > 0 ? (
                entityTypes.map((etype) => {
                  const color = colorForType(etype, entityTypeColorMap)
                  const count = graphData?.stats.type_counts?.[etype] || 0
                  const active = selectedType === etype
                  return (
                    <button
                      key={etype}
                      type="button"
                      className={`kg-cat-chip ${active ? 'active' : ''}`}
                      style={active ? { borderColor: color, background: `${color}22`, color } : undefined}
                      onClick={() => setSelectedType(active ? '' : etype)}
                    >
                      <i style={{ background: color }} />
                      <span>{etype}</span>
                      {count > 0 && <em>{count}</em>}
                    </button>
                  )
                })
              ) : (
                <span style={{ fontSize: '11px', opacity: 0.65 }}>
                  构建图谱后将依据文献内容自动归纳实体类别
                </span>
              )}
            </div>
          </section>

          {/* Dedicated Hierarchical Typography & Layer Visibility Panel */}
          <VizTypographyPanel
            scope="kg"
            prefs={typo}
            onUpdate={updateTypo}
            onScaleBase={scaleBaseSize}
            onReset={resetTypo}
            defaultOpen={true}
          />

          {/* Collapsible Visual & Layout Tuning */}
          <section className="kg-side-block">
            <button
              type="button"
              className="kg-collapse-head"
              onClick={() => setShowVisualControls((v) => !v)}
            >
              <span>
                <SlidersHorizontal size={12} />
                形态与视效调节
              </span>
              {showVisualControls ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
            </button>

            {showVisualControls && (
              <div className="kg-tuning-body">
                {viewMode === '2d' && (
                  <div className="kg-2d-layouts">
                    <button
                      type="button"
                      className={layout2D === 'force' ? 'active' : ''}
                      onClick={() => setLayout2D('force')}
                    >
                      <GitFork size={11} />
                      力导向
                    </button>
                    <button
                      type="button"
                      className={layout2D === 'louvain' ? 'active' : ''}
                      onClick={() => setLayout2D('louvain')}
                    >
                      <Network size={11} />
                      Louvain 社区
                    </button>
                    <button
                      type="button"
                      className={layout2D === 'core_ring' ? 'active' : ''}
                      onClick={() => setLayout2D('core_ring')}
                    >
                      <Orbit size={11} />
                      核心-边缘环
                    </button>
                  </div>
                )}

                <label className="kg-slider-row">
                  <div>
                    <span>节点间距/斥力</span>
                    <b>{spacingScale.toFixed(2)}x</b>
                  </div>
                  <input
                    type="range"
                    min={0.4}
                    max={2.2}
                    step={0.05}
                    value={spacingScale}
                    onChange={(e) => setSpacingScale(Number(e.target.value))}
                  />
                </label>

                <label className="kg-slider-row">
                  <div>
                    <span>节点大小</span>
                    <b>{nodeScale.toFixed(2)}x</b>
                  </div>
                  <input
                    type="range"
                    min={0.6}
                    max={1.8}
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
                    min={0.1}
                    max={1.0}
                    step={0.05}
                    value={edgeOpacity}
                    onChange={(e) => setEdgeOpacity(Number(e.target.value))}
                  />
                </label>

                <div className="kg-density-row">
                  <span>标签密度</span>
                  <div className="kg-density-pills">
                    {(['core', 'balanced', 'all'] as const).map((d) => (
                      <button
                        key={d}
                        type="button"
                        className={labelDensity === d ? 'active' : ''}
                        onClick={() => setLabelDensity(d)}
                      >
                        {d === 'core' ? '仅核心' : d === 'balanced' ? '均衡' : '全部'}
                      </button>
                    ))}
                  </div>
                </div>

                <label className="kg-toggle-line">
                  <span>社区星云光晕与标题</span>
                  <input
                    type="checkbox"
                    checked={showClusterHalos}
                    onChange={(e) => setShowClusterHalos(e.target.checked)}
                  />
                </label>

                {viewMode === '3d' ? (
                  <label className="kg-toggle-line">
                    <span>3D 自动缓转</span>
                    <input
                      type="checkbox"
                      checked={autoRotate}
                      onChange={(e) => setAutoRotate(e.target.checked)}
                    />
                  </label>
                ) : (
                  <button
                    type="button"
                    className="secondary-button kg-pause-btn"
                    onClick={() => setPhysicsPaused((p) => !p)}
                  >
                    {physicsPaused ? <Play size={12} /> : <Pause size={12} />}
                    {physicsPaused ? '恢复物理模拟' : '暂停物理模拟'}
                  </button>
                )}
              </div>
            )}
          </section>
        </div>

        {/* Footer Actions: Reset, Export, Incremental/Full Build */}
        <div className="kg-sidebar-foot">
          <div className="kg-foot-row">
            <button type="button" className="secondary-button" onClick={() => resetView(false)}>
              <RotateCcw size={12} />
              重置视角
            </button>
            <button type="button" className="secondary-button" onClick={() => void fetchGraph({ refresh: true })} disabled={loading}>
              <RefreshCw size={12} className={loading ? 'spin' : ''} />
              刷新
            </button>
          </div>
          <div className="kg-foot-row">
            <button type="button" className="secondary-button" onClick={handleExportPng} disabled={!nodeCount}>
              <Download size={12} />
              PNG (2x)
            </button>
            <button type="button" className="secondary-button" onClick={handleExportSvg} disabled={!nodeCount}>
              <FileCode2 size={12} />
              矢量 SVG
            </button>
          </div>
          {editable && (
            <div className="kg-foot-row">
              <button
                type="button"
                className="primary-button"
                disabled={isBuilding || documents.length === 0}
                onClick={() => void handleBuildGraph(false)}
              >
                {isBuilding ? <LoaderCircle size={12} className="spin" /> : <Sparkles size={12} />}
                增量构图
              </button>
              <button
                type="button"
                className="secondary-button"
                disabled={isBuilding || refining || documents.length === 0}
                onClick={() => void handleRefineGraph()}
                title="基于跨语种向量聚类与 LLM 裁决合并同义实体、清除噪音节点并归并冗余关系"
              >
                {refining ? <LoaderCircle size={12} className="spin" /> : <Sparkles size={12} />}
                AI 消歧精炼
              </button>
              <button
                type="button"
                className="secondary-button"
                disabled={isBuilding || refining || documents.length === 0}
                onClick={() => void handleBuildGraph(true)}
                title="清空并重新抽取全部文献实体关系"
              >
                全量重构
              </button>
            </div>
          )}
        </div>
      </aside>

      {/* Main Widescreen Interactive Canvas Stage */}
      <div ref={stageRef} className={`kg-stage ${viewMode === '3d' ? 'is-cosmic' : 'is-academic'}`}>
        <canvas
          ref={canvasRef}
          className="kg-canvas"
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={handlePointerUp}
          onPointerLeave={() => {
            if (!dragRef.current.kind) {
              hoveredNodeIdRef.current = null
              hoveredEdgeIdRef.current = null
            }
          }}
          onDoubleClick={handleDoubleClick}
          onContextMenu={handleContextMenu}
          onWheel={handleWheel}
        />

        {nodeCount === 0 && !loading && (
          <div className="kg-empty-overlay">
            <div className="empty-state">
              <Network />
              <b>暂无知识图谱节点</b>
              <span>
                {documents.length > 0
                  ? '点击左下角「增量构图」，自动从文献章节抽取 7 类科研实体与 Louvain 社区结构'
                  : '请先在左侧「文献库」中导入科研文献'}
              </span>
            </div>
          </div>
        )}

        {/* Bottom-left crisp interaction hint + Top-left isolation exit pill */}
        {nodeCount > 0 && activeCommunityId !== null && (
          <div className="kg-canvas-hud-top">
            <span>已聚焦社区视图</span>
            <button
              type="button"
              className="kg-clear-comm-pill"
              onClick={() => {
                setActiveCommunityId(null)
                resetView(false)
              }}
            >
              右键或点此返回全局
              <X size={11} />
            </button>
          </div>
        )}

        {nodeCount > 0 && (
          <div className="kg-hint-pill">
            <span>左键聚焦节点/社区 · 拖拽旋转/平移 · 右键返回全局视角</span>
          </div>
        )}

        {/* Bottom-right Viewport Controls */}
        <div className="kg-viewport-controls">
          <button type="button" title="放大视角" onClick={() => zoomBy(1.24)}>
            <ZoomIn size={14} />
          </button>
          <button type="button" title="缩小视角" onClick={() => zoomBy(0.8)}>
            <ZoomOut size={14} />
          </button>
          <button type="button" title="重置适配全图" onClick={() => resetView(false)}>
            <Maximize2 size={14} />
          </button>
        </div>

        {/* Right Floating Glass Inspector Drawer */}
        {(selectedNode || selectedEdge) && (
          <aside className="kg-inspector" aria-label="图谱实体与关系详情">
            <header className="kg-inspector-head">
              {selectedNode ? (
                <div className="kg-inspector-title">
                  <div className="kg-inspector-badges">
                    <span
                      className="kg-type-badge"
                      style={{
                        background: `${colorForType(selectedNode.entity_type, entityTypeColorMap)}22`,
                        color: colorForType(selectedNode.entity_type, entityTypeColorMap),
                        borderColor: `${colorForType(selectedNode.entity_type, entityTypeColorMap)}55`,
                      }}
                    >
                      <i style={{ background: colorForType(selectedNode.entity_type, entityTypeColorMap) }} />
                      {selectedNode.entity_type}
                    </span>
                    {selectedNode.tier && TIER_LABELS[selectedNode.tier] && (
                      <span
                        className="kg-type-badge"
                        style={{
                          background: `${TIER_LABELS[selectedNode.tier].color}1c`,
                          color: TIER_LABELS[selectedNode.tier].color,
                          borderColor: `${TIER_LABELS[selectedNode.tier].color}48`,
                        }}
                      >
                        {TIER_LABELS[selectedNode.tier].label}
                      </span>
                    )}
                  </div>
                  <h4>{selectedNode.name}</h4>
                  <div className="kg-inspector-meta">
                    <span
                      className="kg-rel-chip"
                      style={{
                        borderColor: `${colorForCommunity(selectedNode.commId)}55`,
                        color: colorForCommunity(selectedNode.commId),
                      }}
                    >
                      社区 · {selectedNode.commLabel}
                    </span>
                    <button
                      type="button"
                      className="kg-focus-mini"
                      onClick={() => flyToNode(selectedNode.id)}
                      title="镜头居中聚焦"
                    >
                      <Focus size={11} />
                      聚焦
                    </button>
                  </div>
                </div>
              ) : selectedEdge ? (
                <div className="kg-inspector-title">
                  <span className="kg-type-badge kg-edge-badge">关系三元组</span>
                  <div className="kg-edge-endpoints">
                    <button type="button" onClick={() => selectAndFocusNode(selectedEdge.source_entity_id)}>
                      {selectedEdge.source_name}
                    </button>
                    <ArrowRight size={12} />
                    <button type="button" onClick={() => selectAndFocusNode(selectedEdge.target_entity_id)}>
                      {selectedEdge.target_name}
                    </button>
                  </div>
                  <div className="kg-inspector-meta">
                    <span className="kg-rel-chip">{selectedEdge.relation_type}</span>
                    <span>权重 {selectedEdge.weight.toFixed(1)}</span>
                  </div>
                </div>
              ) : null}

              <button
                type="button"
                className="kg-inspector-close"
                onClick={() => {
                  setSelectedNode(null)
                  setSelectedEdge(null)
                }}
              >
                <X size={14} />
              </button>
            </header>

            <div className="kg-inspector-body">
              {/* Scientific Metrics Grid */}
              {selectedNode && (
                <section className="kg-inspector-section">
                  <h5>网络计量指标</h5>
                  <div className="kg-metrics-grid">
                    <div>
                      <small>频次</small>
                      <b>{selectedNode.mention_count}</b>
                    </div>
                    <div>
                      <small>度 (Degree)</small>
                      <b>{selectedNode.degree ?? selectedNode.computedDegree}</b>
                    </div>
                    <div>
                      <small>加权度</small>
                      <b>
                        {typeof selectedNode.weighted_degree === 'number'
                          ? selectedNode.weighted_degree.toFixed(1)
                          : selectedNode.computedDegree}
                      </b>
                    </div>
                    <div>
                      <small>PageRank</small>
                      <b>
                        {typeof selectedNode.pagerank === 'number'
                          ? selectedNode.pagerank.toFixed(4)
                          : '—'}
                      </b>
                    </div>
                    <div>
                      <small>介数中心性</small>
                      <b>
                        {typeof selectedNode.betweenness === 'number'
                          ? selectedNode.betweenness.toFixed(4)
                          : '—'}
                      </b>
                    </div>
                    <div>
                      <small>k-core</small>
                      <b>{selectedNode.k_core ?? '—'}</b>
                    </div>
                  </div>
                </section>
              )}

              {(selectedNode?.description || selectedEdge?.description) && (
                <section className="kg-inspector-section">
                  <h5>语义摘要</h5>
                  <p>{selectedNode?.description || selectedEdge?.description}</p>
                </section>
              )}

              {selectedNode &&
                (selectedNodeRelations.outgoing.length > 0 || selectedNodeRelations.incoming.length > 0) && (
                  <section className="kg-inspector-section">
                    <h5>
                      关联三元组（
                      {selectedNodeRelations.outgoing.length + selectedNodeRelations.incoming.length}）
                    </h5>
                    <div className="kg-triple-list">
                      {selectedNodeRelations.outgoing.slice(0, 18).map((edge) => (
                        <button
                          key={`out-${edge.id}`}
                          type="button"
                          className="kg-triple-item"
                          onClick={() => selectAndFocusNode(edge.target_entity_id)}
                        >
                          <span className="kg-triple-rel">{edge.relation_type}</span>
                          <ArrowRight size={11} />
                          <b>{edge.target_name}</b>
                        </button>
                      ))}
                      {selectedNodeRelations.incoming.slice(0, 18).map((edge) => (
                        <button
                          key={`in-${edge.id}`}
                          type="button"
                          className="kg-triple-item incoming"
                          onClick={() => selectAndFocusNode(edge.source_entity_id)}
                        >
                          <b>{edge.source_name}</b>
                          <ArrowRight size={11} />
                          <span className="kg-triple-rel">{edge.relation_type}</span>
                        </button>
                      ))}
                    </div>
                  </section>
                )}

              {activeDocIds.length > 0 && (
                <section className="kg-inspector-section">
                  <h5>溯源文献（{activeDocIds.length}）</h5>
                  <div className="kg-doc-list">
                    {activeDocIds.map((did) => {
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
    </div>
  )
}

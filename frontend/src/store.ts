import { create } from 'zustand'
import { DEFAULT_CATEGORY_PALETTE, galleryLayerColors, pickDefaultUniqueField } from './lib/ramps'
import type {
  CooccurrenceNetworkData,
  DataMode,
  Dataset,
  DocumentItem,
  IdentifyResult,
  KnowledgeGraphData,
  LayerStyle,
  LoadedLayer,
  ResearchProject,
  TopicChordDiagramData,
  User,
  Workspace,
} from './types'

export function defaultStyle(dataset: Dataset, layerIndex = 0): LayerStyle {
  const numeric = dataset.fields.find((field) => field.type === 'number')?.name || null
  const uniqueField = dataset.type === 'vector' ? pickDefaultUniqueField(dataset.fields) : null
  const stats = dataset.statistics || {}
  const min = Number((stats as { min?: number }).min ?? 0)
  const max = Number((stats as { max?: number }).max ?? 100)
  const geom = (dataset.geometry_type || '').toLowerCase()
  const isLine = geom.includes('line')
  const isPoint = geom.includes('point')
  const sourceLower = (dataset.source_filename || '').toLowerCase()
  const isShapefile = sourceLower.endsWith('.shp') || sourceLower.endsWith('.zip')
  const palette = galleryLayerColors(dataset.id || dataset.name || 'layer', layerIndex)
  return {
    opacity: 1,
    field: dataset.type === 'raster' ? numeric : uniqueField,
    vectorMode: dataset.type === 'vector' && uniqueField ? 'unique' : 'single',
    vectorClassify: 'quantile',
    vectorManualBreaks: '',
    rampName: dataset.type === 'raster' ? 'AtlasOcean' : 'AtlasOcean',
    reverseRamp: false,
    classes: 5,
    singleColor: isLine ? palette.line : palette.fill,
    outlineColor: isPoint ? '#ffffff' : palette.stroke,
    outlineWeight: isPoint && !isShapefile ? 1.5 : 0,
    fillOpacity: 1,
    hollowFill: false,
    weight: isLine ? 0.5 : 1,
    dashStyle: 'solid',
    lineCap: 'round',
    roadCasing: false,
    casingColor: '#0b1220',
    casingWidth: 2,
    graduatedSize: false,
    minSize: isLine ? 0.5 : 4,
    maxSize: isLine ? 5 : 14,
    categoryPalette: DEFAULT_CATEGORY_PALETTE,
    categoryColors: {},
    radius: 5.5,
    rasterMode: 'classified',
    classify: 'quantile',
    manualBreaks: '',
    min: Number.isFinite(min) ? min : 0,
    max: Number.isFinite(max) ? max : 100,
    breaks: [],
    ...dataset.style,
  }
}

export type WorkbenchPanel = 'layers' | 'data' | 'style' | 'literature' | 'review' | 'team' | 'settings' | null

export type FloatingWindowId = 'toc' | 'identify' | 'legend' | 'drawer'

export interface FloatingWindowLayout {
  x: number
  y: number
  width: number
  height: number
  collapsed: boolean
  zIndex: number
  mode?: 'docked' | 'floating'
}

export type WindowLayoutsMap = Record<FloatingWindowId, FloatingWindowLayout>

export interface BasemapInfo {
  name: string
  crs: 'wgs84' | 'gcj02'
}

const WINDOW_LAYOUTS_STORAGE_KEY = 'resilience_atlas_window_layouts_v5'

export function createDefaultWindowLayouts(): WindowLayoutsMap {
  const vw = typeof window !== 'undefined' ? window.innerWidth : 1360
  const vh = typeof window !== 'undefined' ? window.innerHeight : 860
  const drawerWidth = Math.min(440, Math.max(360, Math.round(vw * 0.31)))
  return {
    toc: {
      x: 24,
      y: 24,
      width: 262,
      height: Math.min(260, Math.max(140, Math.round(vh * 0.30))),
      collapsed: false,
      zIndex: 700,
    },
    legend: {
      x: 24,
      y: 40 + Math.min(260, Math.max(140, Math.round(vh * 0.30))),
      width: 262,
      height: Math.min(230, Math.max(150, Math.round(vh * 0.28))),
      collapsed: false,
      zIndex: 710,
    },
    identify: {
      x: 302,
      y: Math.max(24, vh - 430),
      width: 328,
      height: 336,
      collapsed: false,
      zIndex: 730,
    },
    drawer: {
      x: Math.max(300, vw - drawerWidth - 36),
      y: 14,
      width: drawerWidth,
      height: Math.max(460, vh - 104),
      collapsed: false,
      zIndex: 800,
      mode: 'docked',
    },
  }
}

function loadWindowLayouts(): WindowLayoutsMap {
  const defaults = createDefaultWindowLayouts()
  if (typeof window === 'undefined') return defaults
  try {
    const raw = window.localStorage.getItem(WINDOW_LAYOUTS_STORAGE_KEY)
    if (!raw) return defaults
    const parsed = JSON.parse(raw) as Partial<Record<FloatingWindowId, Partial<FloatingWindowLayout>>>
    const ids: FloatingWindowId[] = ['toc', 'identify', 'legend', 'drawer']
    const merged = { ...defaults }
    for (const id of ids) {
      if (parsed[id] && typeof parsed[id] === 'object') {
        merged[id] = {
          ...defaults[id],
          ...parsed[id],
        }
      }
    }
    return merged
  } catch {
    return defaults
  }
}

function persistWindowLayouts(layouts: WindowLayoutsMap) {
  if (typeof window === 'undefined') return
  try {
    window.localStorage.setItem(WINDOW_LAYOUTS_STORAGE_KEY, JSON.stringify(layouts))
  } catch {
    // ignore storage quota errors
  }
}

function inferBasemapCrs(name: string, explicit?: string): 'wgs84' | 'gcj02' {
  if (explicit === 'gcj02' || explicit === 'wgs84') return explicit
  const lower = name.toLowerCase()
  if (name.includes('高德') || lower.includes('gaode') || lower.includes('amap') || lower.includes('gcj')) {
    return 'gcj02'
  }
  return 'wgs84'
}

export interface AnalysisCacheState {
  workspaceId: string | null
  kg: KnowledgeGraphData | null
  cooccurrence: CooccurrenceNetworkData | null
  topicChord: TopicChordDiagramData | null
}

interface AppState {
  user: User | null
  workspaces: Workspace[]
  workspace: Workspace | null
  mode: DataMode
  projects: ResearchProject[]
  activeDataProjectId: string | null
  activeLiteratureProjectId: string | null
  datasets: Dataset[]
  documents: DocumentItem[]
  analysisCache: AnalysisCacheState
  layers: LoadedLayer[]
  activeLayerId: string | null
  activePanel: WorkbenchPanel
  pendingReviewCount: number
  identify: IdentifyResult | null
  busy: string | null
  notice: { type: 'success' | 'error' | 'info'; message: string } | null
  windowLayouts: WindowLayoutsMap
  basemapInfo: BasemapInfo
  setUser: (user: User | null) => void
  setWorkspaces: (workspaces: Workspace[]) => void
  setWorkspace: (workspace: Workspace | null) => void
  setMode: (mode: DataMode) => void
  setProjects: (projects: ResearchProject[]) => void
  setActiveDataProjectId: (projectId: string | null) => void
  setActiveLiteratureProjectId: (projectId: string | null) => void
  setDatasets: (datasets: Dataset[]) => void
  upsertDataset: (dataset: Dataset) => void
  removeDataset: (id: string) => void
  setDocuments: (documents: DocumentItem[]) => void
  upsertDocument: (document: DocumentItem) => void
  removeDocument: (id: string) => void
  setAnalysisCache: (
    workspaceId: string,
    key: 'kg' | 'cooccurrence' | 'topicChord',
    value: KnowledgeGraphData | CooccurrenceNetworkData | TopicChordDiagramData | null,
  ) => void
  loadLayer: (dataset: Dataset, options?: { openStyle?: boolean; styleOverride?: Partial<LayerStyle> }) => void
  unloadLayer: (id: string) => void
  clearLayers: () => void
  toggleLayer: (id: string, visible?: boolean) => void
  reorderLayer: (id: string, direction: -1 | 1) => void
  updateLayerStyle: (id: string, patch: Partial<LayerStyle>) => void
  setLayerRuntimeState: (
    id: string,
    patch: Partial<Pick<LoadedLayer, 'loading' | 'error' | 'detectedKind' | 'categoryValues'>>,
  ) => void
  setActiveLayer: (id: string | null) => void
  setPanel: (panel: WorkbenchPanel) => void
  setPendingReviewCount: (count: number) => void
  setIdentify: (result: IdentifyResult | null) => void
  setBusy: (busy: string | null) => void
  notify: (notice: AppState['notice']) => void
  updateWindowLayout: (id: FloatingWindowId, patch: Partial<FloatingWindowLayout>) => void
  bringWindowToFront: (id: FloatingWindowId) => void
  resetWindowLayouts: () => void
  setBasemapInfo: (info: BasemapInfo) => void
}

export const useAppStore = create<AppState>((set) => ({
  user: null,
  workspaces: [],
  workspace: null,
  mode: 'shared',
  projects: [],
  activeDataProjectId: null,
  activeLiteratureProjectId: null,
  datasets: [],
  documents: [],
  analysisCache: { workspaceId: null, kg: null, cooccurrence: null, topicChord: null },
  layers: [],
  activeLayerId: null,
  activePanel: 'data',
  pendingReviewCount: 0,
  identify: null,
  busy: null,
  notice: null,
  windowLayouts: loadWindowLayouts(),
  basemapInfo: { name: '高德路网', crs: 'gcj02' },
  setUser: (user) => set({ user }),
  setWorkspaces: (workspaces) => set({ workspaces }),
  setWorkspace: (workspace) =>
    set({
      workspace,
      identify: null,
      activePanel: 'data',
      projects: [],
      activeDataProjectId: null,
      activeLiteratureProjectId: null,
      datasets: [],
      documents: [],
      analysisCache: { workspaceId: workspace?.id || null, kg: null, cooccurrence: null, topicChord: null },
      layers: [],
      activeLayerId: null,
      pendingReviewCount: 0,
    }),
  setMode: (mode) => set(state => state.mode === mode ? state : { mode, datasets: [], documents: [], projects: [], activeDataProjectId: null, activeLiteratureProjectId: null, analysisCache: { workspaceId: null, kg: null, cooccurrence: null, topicChord: null }, layers: [], activeLayerId: null, identify: null, pendingReviewCount: 0 }),
  setProjects: (projects) => set({ projects }),
  setActiveDataProjectId: (activeDataProjectId) => set({ activeDataProjectId }),
  setActiveLiteratureProjectId: (activeLiteratureProjectId) => set({ activeLiteratureProjectId }),
  setDatasets: (datasets) => set({ datasets }),
  upsertDataset: (dataset) =>
    set((state) => ({ datasets: [dataset, ...state.datasets.filter((item) => item.id !== dataset.id)] })),
  removeDataset: (id) =>
    set((state) => ({
      datasets: state.datasets.filter((item) => item.id !== id),
      layers: state.layers.filter((item) => item.dataset.id !== id),
    })),
  setDocuments: (documents) => set({ documents }),
  upsertDocument: (document) =>
    set((state) => ({ documents: [document, ...state.documents.filter((item) => item.id !== document.id)] })),
  removeDocument: (id) =>
    set((state) => ({ documents: state.documents.filter((item) => item.id !== id) })),
  setAnalysisCache: (workspaceId, key, value) =>
    set((state) => {
      const base =
        state.analysisCache.workspaceId === workspaceId
          ? state.analysisCache
          : { workspaceId, kg: null, cooccurrence: null, topicChord: null }
      return {
        analysisCache: {
          ...base,
          workspaceId,
          [key]: value,
        },
      }
    }),
  loadLayer: (dataset, options) =>
    set((state) => {
      const openStyle = options?.openStyle ?? true
      const existing = state.layers.find((layer) => layer.dataset.id === dataset.id)
      if (existing) {
        return {
          layers: options?.styleOverride
            ? state.layers.map((layer) =>
                layer.dataset.id === dataset.id
                  ? { ...layer, visible: true, style: { ...layer.style, ...options.styleOverride } }
                  : layer,
              )
            : state.layers.map((layer) => (layer.dataset.id === dataset.id ? { ...layer, visible: true } : layer)),
          activeLayerId: dataset.id,
          ...(openStyle ? { activePanel: 'style' as const } : {}),
        }
      }
      return {
        layers: [
          {
            dataset,
            style: { ...defaultStyle(dataset, state.layers.length), ...(options?.styleOverride || {}) },
            visible: true,
            loading: true,
          },
          ...state.layers,
        ],
        activeLayerId: dataset.id,
        ...(openStyle ? { activePanel: 'style' as const } : {}),
      }
    }),
  unloadLayer: (id) =>
    set((state) => ({
      layers: state.layers.filter((layer) => layer.dataset.id !== id),
      activeLayerId: state.activeLayerId === id ? null : state.activeLayerId,
    })),
  clearLayers: () => set({ layers: [], activeLayerId: null }),
  toggleLayer: (id, visible) =>
    set((state) => ({
      layers: state.layers.map((layer) =>
        layer.dataset.id === id ? { ...layer, visible: visible ?? !layer.visible } : layer,
      ),
    })),
  reorderLayer: (id, direction) =>
    set((state) => {
      const layers = [...state.layers]
      const index = layers.findIndex((layer) => layer.dataset.id === id)
      const target = index + direction
      if (index < 0 || target < 0 || target >= layers.length) return state
      ;[layers[index], layers[target]] = [layers[target], layers[index]]
      return { layers }
    }),
  updateLayerStyle: (id, patch) =>
    set((state) => ({
      layers: state.layers.map((layer) =>
        layer.dataset.id === id ? { ...layer, style: { ...layer.style, ...patch } } : layer,
      ),
    })),
  setLayerRuntimeState: (id, patch) =>
    set((state) => ({
      layers: state.layers.map((layer) => (layer.dataset.id === id ? { ...layer, ...patch } : layer)),
    })),
  setActiveLayer: (activeLayerId) => set({ activeLayerId }),
  setPanel: (activePanel) => set({ activePanel }),
  setPendingReviewCount: (pendingReviewCount) => set({ pendingReviewCount }),
  setIdentify: (identify) => set({ identify }),
  setBusy: (busy) => set({ busy }),
  notify: (notice) => set({ notice }),
  updateWindowLayout: (id, patch) =>
    set((state) => {
      const next: WindowLayoutsMap = {
        ...state.windowLayouts,
        [id]: {
          ...state.windowLayouts[id],
          ...patch,
        },
      }
      persistWindowLayouts(next)
      return { windowLayouts: next }
    }),
  bringWindowToFront: (id) =>
    set((state) => {
      const entries = Object.values(state.windowLayouts)
      const maxZ = entries.reduce((acc, item) => Math.max(acc, item.zIndex || 700), 700)
      const current = state.windowLayouts[id]
      if (!current || current.zIndex === maxZ) return state
      const nextZ = maxZ + 1
      const next: WindowLayoutsMap = {
        ...state.windowLayouts,
        [id]: {
          ...current,
          zIndex: nextZ,
        },
      }
      persistWindowLayouts(next)
      return { windowLayouts: next }
    }),
  resetWindowLayouts: () =>
    set(() => {
      const next = createDefaultWindowLayouts()
      persistWindowLayouts(next)
      return { windowLayouts: next }
    }),
  setBasemapInfo: (basemapInfo) => set({ basemapInfo }),
}))

if (typeof window !== 'undefined') {
  window.addEventListener('atlas:basemap-change', (event: Event) => {
    const detail = (event as CustomEvent<{ name?: string; crs?: string }>).detail
    if (!detail || !detail.name) return
    const name = String(detail.name)
    const crs = inferBasemapCrs(name, detail.crs)
    useAppStore.getState().setBasemapInfo({ name, crs })
  })
}

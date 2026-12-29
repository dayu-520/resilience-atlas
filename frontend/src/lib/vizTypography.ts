import { useCallback, useEffect, useState } from 'react'

export type VizFontFamilyKey = 'sans' | 'journal_serif' | 'simhei' | 'fangsong' | 'mono'
export type VizFontWeightKey = 'light' | 'normal' | 'medium' | 'semibold' | 'bold'
export type VizHaloMode = 'none' | 'soft' | 'pill'
export type KGEdgeLabelMode = 'auto' | 'always' | 'off'

export interface VizLabelLayerStyle {
  visible: boolean
  size: number
}

export interface VizKGLayers {
  cluster: VizLabelLayerStyle
  hubNode: VizLabelLayerStyle
  leafNode: VizLabelLayerStyle
  edge: VizLabelLayerStyle
  edgeMode: KGEdgeLabelMode
}

export interface VizCoocLayers {
  title: VizLabelLayerStyle
  core: VizLabelLayerStyle
  semicore: VizLabelLayerStyle
  semiperiphery: VizLabelLayerStyle
  periphery: VizLabelLayerStyle
}

export interface VizChordLayers {
  topicTitle: VizLabelLayerStyle
  coreTerm: VizLabelLayerStyle
  minorTerm: VizLabelLayerStyle
  ribbonMetric: VizLabelLayerStyle
}

export interface VizTypographyPrefs {
  fontFamily: VizFontFamilyKey
  /** Global base font size (4.5 - 20 px), kept for quick scaling and legacy callers */
  fontSize: number
  fontWeight: VizFontWeightKey
  /** Master switch to show or completely hide all visualization text labels */
  masterVisible: boolean
  /** Text readability halo / backdrop style */
  haloMode: VizHaloMode
  kg: VizKGLayers
  cooc: VizCoocLayers
  chord: VizChordLayers
}

export const VIZ_FONT_MIN_PX = 4.5
export const VIZ_FONT_MAX_PX = 22

export const VIZ_FONT_FAMILIES: Record<
  VizFontFamilyKey,
  { label: string; css: string; svg: string }
> = {
  sans: {
    label: '现代无衬线（微软雅黑 / Inter）',
    css: '"PingFang SC", "Microsoft YaHei", "Noto Sans SC", "Inter", sans-serif',
    svg: 'PingFang SC, Microsoft YaHei, Noto Sans SC, Inter, sans-serif',
  },
  journal_serif: {
    label: '学术期刊体（Times + 宋体）',
    css: '"Times New Roman", "SimSun", "Songti SC", "Noto Serif SC", serif',
    svg: 'Times New Roman, SimSun, Songti SC, Noto Serif SC, serif',
  },
  simhei: {
    label: '标准黑体（SimHei / 清晰印刷）',
    css: '"SimHei", "Heiti SC", "Microsoft YaHei", sans-serif',
    svg: 'SimHei, Heiti SC, Microsoft YaHei, sans-serif',
  },
  fangsong: {
    label: '仿宋 / 楷体（政策公文体）',
    css: '"FangSong", "STFangsong", "KaiTi", "Noto Serif SC", serif',
    svg: 'FangSong, STFangsong, KaiTi, Noto Serif SC, serif',
  },
  mono: {
    label: '等宽数据体（Consolas / 雅黑）',
    css: '"JetBrains Mono", "Consolas", "Microsoft YaHei", monospace',
    svg: 'JetBrains Mono, Consolas, Microsoft YaHei, monospace',
  },
}

export const VIZ_FONT_WEIGHT_NUM: Record<VizFontWeightKey, number> = {
  light: 300,
  normal: 400,
  medium: 500,
  semibold: 600,
  bold: 700,
}

const STORAGE_KEY = 'resilience_viz_typography_v2'
const LEGACY_STORAGE_KEY = 'resilience_viz_typography_v1'
const SYNC_EVENT = 'resilience:viz-typography-change'

export const DEFAULT_VIZ_TYPOGRAPHY_PREFS: VizTypographyPrefs = {
  fontFamily: 'sans',
  fontSize: 10.5,
  fontWeight: 'medium',
  masterVisible: true,
  haloMode: 'soft',
  kg: {
    cluster: { visible: true, size: 11 },
    hubNode: { visible: true, size: 10.5 },
    leafNode: { visible: true, size: 8.5 },
    edge: { visible: true, size: 7.5 },
    edgeMode: 'auto',
  },
  cooc: {
    title: { visible: true, size: 16 },
    core: { visible: true, size: 11.5 },
    semicore: { visible: true, size: 10 },
    semiperiphery: { visible: true, size: 9 },
    periphery: { visible: true, size: 8 },
  },
  chord: {
    topicTitle: { visible: true, size: 12.5 },
    coreTerm: { visible: true, size: 10.5 },
    minorTerm: { visible: true, size: 8.5 },
    ribbonMetric: { visible: false, size: 7 },
  },
}

export function clampVizFontSize(
  val: unknown,
  fallback: number,
  min = VIZ_FONT_MIN_PX,
  max = VIZ_FONT_MAX_PX,
): number {
  if (typeof val !== 'number' || !Number.isFinite(val)) return fallback
  const snapped = Math.round(val * 2) / 2
  return Math.min(max, Math.max(min, snapped))
}

function mergeLayer(
  raw: Partial<VizLabelLayerStyle> | undefined,
  fallback: VizLabelLayerStyle,
  min = VIZ_FONT_MIN_PX,
  max = VIZ_FONT_MAX_PX,
): VizLabelLayerStyle {
  return {
    visible: typeof raw?.visible === 'boolean' ? raw.visible : fallback.visible,
    size: clampVizFontSize(raw?.size, fallback.size, min, max),
  }
}

function normalizePrefs(parsed: Partial<VizTypographyPrefs> | null | undefined): VizTypographyPrefs {
  const def = DEFAULT_VIZ_TYPOGRAPHY_PREFS
  if (!parsed || typeof parsed !== 'object') return def

  const fontFamily: VizFontFamilyKey =
    parsed.fontFamily && parsed.fontFamily in VIZ_FONT_FAMILIES ? parsed.fontFamily : def.fontFamily
  const fontWeight: VizFontWeightKey =
    parsed.fontWeight && parsed.fontWeight in VIZ_FONT_WEIGHT_NUM ? parsed.fontWeight : def.fontWeight
  const fontSize = clampVizFontSize(parsed.fontSize, def.fontSize, VIZ_FONT_MIN_PX, 20)
  const masterVisible = typeof parsed.masterVisible === 'boolean' ? parsed.masterVisible : def.masterVisible
  const haloMode: VizHaloMode =
    parsed.haloMode === 'none' || parsed.haloMode === 'soft' || parsed.haloMode === 'pill'
      ? parsed.haloMode
      : def.haloMode

  const rawKg = parsed.kg
  const edgeMode: KGEdgeLabelMode =
    rawKg?.edgeMode === 'auto' || rawKg?.edgeMode === 'always' || rawKg?.edgeMode === 'off'
      ? rawKg.edgeMode
      : def.kg.edgeMode

  return {
    fontFamily,
    fontSize,
    fontWeight,
    masterVisible,
    haloMode,
    kg: {
      cluster: mergeLayer(rawKg?.cluster, def.kg.cluster),
      hubNode: mergeLayer(rawKg?.hubNode, def.kg.hubNode),
      leafNode: mergeLayer(rawKg?.leafNode, def.kg.leafNode),
      edge: mergeLayer(rawKg?.edge, def.kg.edge),
      edgeMode,
    },
    cooc: {
      title: mergeLayer(parsed.cooc?.title, def.cooc.title, 7, 24),
      core: mergeLayer(parsed.cooc?.core, def.cooc.core),
      semicore: mergeLayer(parsed.cooc?.semicore, def.cooc.semicore),
      semiperiphery: mergeLayer(parsed.cooc?.semiperiphery, def.cooc.semiperiphery),
      periphery: mergeLayer(parsed.cooc?.periphery, def.cooc.periphery),
    },
    chord: {
      topicTitle: mergeLayer(parsed.chord?.topicTitle, def.chord.topicTitle, 6, 22),
      coreTerm: mergeLayer(parsed.chord?.coreTerm, def.chord.coreTerm),
      minorTerm: mergeLayer(parsed.chord?.minorTerm, def.chord.minorTerm),
      ribbonMetric: mergeLayer(parsed.chord?.ribbonMetric, def.chord.ribbonMetric),
    },
  }
}

function readStoredPrefs(): VizTypographyPrefs {
  if (typeof window === 'undefined') return DEFAULT_VIZ_TYPOGRAPHY_PREFS
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY) || window.localStorage.getItem(LEGACY_STORAGE_KEY)
    if (!raw) return DEFAULT_VIZ_TYPOGRAPHY_PREFS
    return normalizePrefs(JSON.parse(raw) as Partial<VizTypographyPrefs>)
  } catch {
    return DEFAULT_VIZ_TYPOGRAPHY_PREFS
  }
}

function persistPrefs(next: VizTypographyPrefs) {
  if (typeof window === 'undefined') return
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next))
    window.dispatchEvent(new CustomEvent(SYNC_EVENT))
  } catch {
    /* ignore storage quota errors */
  }
}

export function scaleAllLayers(prev: VizTypographyPrefs, nextBaseSize: number): VizTypographyPrefs {
  const clamped = clampVizFontSize(nextBaseSize, prev.fontSize, VIZ_FONT_MIN_PX, 20)
  const delta = clamped - prev.fontSize
  const shift = (layer: VizLabelLayerStyle, min = VIZ_FONT_MIN_PX, max = VIZ_FONT_MAX_PX): VizLabelLayerStyle => ({
    ...layer,
    size: clampVizFontSize(layer.size + delta, layer.size, min, max),
  })
  return {
    ...prev,
    fontSize: clamped,
    kg: {
      ...prev.kg,
      cluster: shift(prev.kg.cluster),
      hubNode: shift(prev.kg.hubNode),
      leafNode: shift(prev.kg.leafNode),
      edge: shift(prev.kg.edge),
    },
    cooc: {
      title: shift(prev.cooc.title, 7, 24),
      core: shift(prev.cooc.core),
      semicore: shift(prev.cooc.semicore),
      semiperiphery: shift(prev.cooc.semiperiphery),
      periphery: shift(prev.cooc.periphery),
    },
    chord: {
      topicTitle: shift(prev.chord.topicTitle, 6, 22),
      coreTerm: shift(prev.chord.coreTerm),
      minorTerm: shift(prev.chord.minorTerm),
      ribbonMetric: shift(prev.chord.ribbonMetric),
    },
  }
}

export function useVizTypography() {
  const [prefs, setPrefs] = useState<VizTypographyPrefs>(() => readStoredPrefs())

  useEffect(() => {
    if (typeof window === 'undefined') return
    const onSync = () => setPrefs(readStoredPrefs())
    window.addEventListener(SYNC_EVENT, onSync)
    window.addEventListener('storage', onSync)
    return () => {
      window.removeEventListener(SYNC_EVENT, onSync)
      window.removeEventListener('storage', onSync)
    }
  }, [])

  const updatePrefs = useCallback(
    (
      patch:
        | Partial<VizTypographyPrefs>
        | ((prev: VizTypographyPrefs) => VizTypographyPrefs),
    ) => {
      setPrefs((prev) => {
        const next =
          typeof patch === 'function'
            ? normalizePrefs(patch(prev))
            : normalizePrefs({
                ...prev,
                ...patch,
                kg: patch.kg ? { ...prev.kg, ...patch.kg } : prev.kg,
                cooc: patch.cooc ? { ...prev.cooc, ...patch.cooc } : prev.cooc,
                chord: patch.chord ? { ...prev.chord, ...patch.chord } : prev.chord,
              })
        persistPrefs(next)
        return next
      })
    },
    [],
  )

  const scaleBaseSize = useCallback((nextBaseSize: number) => {
    setPrefs((prev) => {
      const next = scaleAllLayers(prev, nextBaseSize)
      persistPrefs(next)
      return next
    })
  }, [])

  const resetPrefs = useCallback(() => {
    persistPrefs(DEFAULT_VIZ_TYPOGRAPHY_PREFS)
    setPrefs(DEFAULT_VIZ_TYPOGRAPHY_PREFS)
  }, [])

  const fontCss = VIZ_FONT_FAMILIES[prefs.fontFamily].css
  const fontSvg = VIZ_FONT_FAMILIES[prefs.fontFamily].svg
  const weightNum = VIZ_FONT_WEIGHT_NUM[prefs.fontWeight]

  return {
    prefs,
    updatePrefs,
    scaleBaseSize,
    resetPrefs,
    fontCss,
    fontSvg,
    weightNum,
  }
}

import { useCallback, useEffect, useState } from 'react'

export type VizFontFamilyKey = 'sans' | 'journal_serif' | 'simhei' | 'fangsong' | 'mono'
export type VizFontWeightKey = 'normal' | 'medium' | 'bold'

export interface VizTypographyPrefs {
  fontFamily: VizFontFamilyKey
  fontSize: number
  fontWeight: VizFontWeightKey
}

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
  normal: 400,
  medium: 500,
  bold: 700,
}

const STORAGE_KEY = 'resilience_viz_typography_v1'
const SYNC_EVENT = 'resilience:viz-typography-change'

const DEFAULT_PREFS: VizTypographyPrefs = {
  fontFamily: 'sans',
  fontSize: 11.5,
  fontWeight: 'medium',
}

function readStoredPrefs(): VizTypographyPrefs {
  if (typeof window === 'undefined') return DEFAULT_PREFS
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    if (!raw) return DEFAULT_PREFS
    const parsed = JSON.parse(raw) as Partial<VizTypographyPrefs>
    const fontFamily: VizFontFamilyKey =
      parsed.fontFamily && parsed.fontFamily in VIZ_FONT_FAMILIES
        ? parsed.fontFamily
        : DEFAULT_PREFS.fontFamily
    const fontSize =
      typeof parsed.fontSize === 'number' && Number.isFinite(parsed.fontSize)
        ? Math.min(18, Math.max(8, parsed.fontSize))
        : DEFAULT_PREFS.fontSize
    const fontWeight: VizFontWeightKey =
      parsed.fontWeight && parsed.fontWeight in VIZ_FONT_WEIGHT_NUM
        ? parsed.fontWeight
        : DEFAULT_PREFS.fontWeight
    return { fontFamily, fontSize, fontWeight }
  } catch {
    return DEFAULT_PREFS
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

  const updatePrefs = useCallback((patch: Partial<VizTypographyPrefs>) => {
    setPrefs((prev) => {
      const next: VizTypographyPrefs = {
        ...prev,
        ...patch,
        fontSize:
          typeof patch.fontSize === 'number'
            ? Math.min(18, Math.max(8, Math.round(patch.fontSize * 2) / 2))
            : prev.fontSize,
      }
      if (typeof window !== 'undefined') {
        try {
          window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next))
          window.dispatchEvent(new CustomEvent(SYNC_EVENT))
        } catch {
          /* ignore storage quota errors */
        }
      }
      return next
    })
  }, [])

  const fontCss = VIZ_FONT_FAMILIES[prefs.fontFamily].css
  const fontSvg = VIZ_FONT_FAMILIES[prefs.fontFamily].svg
  const weightNum = VIZ_FONT_WEIGHT_NUM[prefs.fontWeight]

  return {
    prefs,
    updatePrefs,
    fontCss,
    fontSvg,
    weightNum,
  }
}

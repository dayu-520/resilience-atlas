import chroma from 'chroma-js'
import type { FieldInfo } from '../types'

export const RAMPS = [
  { name: 'Viridis', colors: ['#440154', '#31688e', '#35b779', '#fde725'] },
  { name: 'ChampagneGold', colors: ['#faf6ee', '#ebd5ab', '#d4a353', '#a96e21', '#5c340b'] },
  { name: 'ObsidianAurora', colors: ['#0f172a', '#1d4ed8', '#0ea5e9', '#34d399', '#fde047'] },
  { name: 'Magma', colors: ['#000004', '#51127c', '#b73779', '#fc8961', '#fcfdbf'] },
  { name: 'Blues', colors: ['#eff6ff', '#93c5fd', '#2563eb', '#172554'] },
  { name: 'Spectral', colors: ['#9e0142', '#f46d43', '#ffffbf', '#66c2a5', '#5e4fa2'] },
  { name: 'RdYlBu', colors: ['#a50026', '#fdae61', '#ffffbf', '#74add1', '#313695'] },
  { name: 'Reds', colors: ['#fff5f0', '#fcae91', '#fb6a4a', '#a50f15'] },
  { name: 'Greens', colors: ['#f7fcf5', '#a1d99b', '#41ab5d', '#00441b'] },
  { name: 'AtlasEmber', colors: ['#fff5eb', '#fdd0a2', '#fd8d3c', '#d94801', '#7f2704'] },
  { name: 'AtlasOcean', colors: ['#f0f9ff', '#bae6fd', '#38bdf8', '#0369a1', '#0c2d48'] },
  { name: 'AtlasMoss', colors: ['#f7fcf5', '#c7e9c0', '#74c476', '#238b45', '#00441b'] },
  { name: 'AtlasDusk', colors: ['#f4f3fa', '#c8c5e3', '#7c85c6', '#3b528b', '#1b2845'] },
  { name: 'AtlasBalance', colors: ['#2b5c8a', '#8fb3d9', '#f2f0eb', '#e8a07a', '#b2432f'] },
  { name: 'AtlasHotspot', colors: ['#2166ac', '#92c5de', '#e2e8f0', '#f4a582', '#b2182b'] },
  {
    name: 'AtlasMuted',
    colors: ['#d98a2b', '#0f9d8a', '#4f6df5', '#e05263', '#8b5cf6', '#0891b2', '#ea580c', '#10b981'],
  },
] as const

export interface CategoryPaletteOption {
  name: string
  label: string
  colors: readonly string[]
}

export const DEFAULT_CATEGORY_PALETTE = 'AtlasOcean'

/** Curated gradient ramps migrated from graduated classification for harmonious unique-value styling. */
export const CATEGORY_GRADIENT_RAMPS: readonly { name: string; label: string }[] = [
  { name: 'AtlasOcean', label: '深海青蓝' },
  { name: 'ChampagneGold', label: '香槟金渐' },
  { name: 'Spectral', label: '光谱过渡' },
  { name: 'RdYlBu', label: '红黄蓝渐' },
  { name: 'Blues', label: '冰蓝学术' },
  { name: 'Viridis', label: '翠紫科研' },
  { name: 'AtlasEmber', label: '暖琥珀渐' },
  { name: 'AtlasMoss', label: '林苔青绿' },
  { name: 'AtlasDusk', label: '暮蓝紫韵' },
  { name: 'AtlasBalance', label: '冷暖平衡' },
  { name: 'ObsidianAurora', label: '极光暗夜' },
] as const

/** Auxiliary curated discrete palettes (kept compact to complement the primary gradient ramps). */
export const CATEGORY_PALETTES: readonly CategoryPaletteOption[] = [
  {
    name: 'MorandiAtlas',
    label: '莫兰迪雅致',
    colors: [
      '#c9a27e',
      '#7fa69b',
      '#8798b8',
      '#d49a89',
      '#a696b8',
      '#b8b28a',
      '#7c9eb2',
      '#c88c94',
      '#93a889',
      '#bfa07a',
      '#8c8ea8',
      '#d6b88e',
      '#74968c',
      '#b68f84',
      '#9aa6b2',
      '#b59eb8',
    ],
  },
  {
    name: 'UrbanLanduse',
    label: '规划用地',
    colors: [
      '#e8c574',
      '#d98982',
      '#8bbd8b',
      '#7fb3d5',
      '#b39ddb',
      '#bfa58a',
      '#e3a576',
      '#76b5a5',
      '#9fa8da',
      '#c5b878',
      '#d49db2',
      '#8aa8b8',
      '#a8c686',
      '#cf9c82',
      '#9eb4c0',
      '#b8a99a',
    ],
  },
  {
    name: 'ObsidianGlow',
    label: '暗夜流光',
    colors: [
      '#e5b35a',
      '#38bdf8',
      '#a78bfa',
      '#34d399',
      '#fb7185',
      '#f59e0b',
      '#22d3ee',
      '#c084fc',
      '#4ade80',
      '#f472b6',
      '#60a5fa',
      '#facc15',
      '#2dd4bf',
      '#818cf8',
      '#fb923c',
      '#94a3b8',
    ],
  },
] as const

export function categoryPaletteColors(
  name?: string,
  count = 8,
  reverse = false,
): readonly string[] {
  const key = name || DEFAULT_CATEGORY_PALETTE
  const discrete = CATEGORY_PALETTES.find((item) => item.name === key)
  if (discrete) {
    return reverse ? [...discrete.colors].reverse() : discrete.colors
  }
  const rampDef =
    RAMPS.find((item) => item.name === key) ||
    RAMPS.find((item) => item.name === DEFAULT_CATEGORY_PALETTE) ||
    RAMPS[0]
  const stops = reverse ? [...rampDef.colors].reverse() : [...rampDef.colors]
  const scale = chroma.scale(stops).mode('lab')
  const n = Math.max(2, Math.min(24, count))
  // Keep gentle visual breathing room at extremes (0.08..0.92) so lightest/darkest classes stay crisp on basemaps
  return Array.from({ length: n }, (_, idx) => {
    const t = n <= 1 ? 0.5 : 0.08 + (idx / (n - 1)) * 0.84
    return scale(t).hex()
  })
}

export function categoryPaletteLabel(name?: string): string {
  const key = name || DEFAULT_CATEGORY_PALETTE
  const grad = CATEGORY_GRADIENT_RAMPS.find((item) => item.name === key)
  if (grad) return `${grad.label} (${grad.name})`
  const discrete = CATEGORY_PALETTES.find((item) => item.name === key)
  if (discrete) return discrete.label
  return `${CATEGORY_GRADIENT_RAMPS[0].label} (${CATEGORY_GRADIENT_RAMPS[0].name})`
}

export const OTHER_CATEGORY_LABEL = '其他'
export const OTHER_CATEGORY_COLOR = '#94a3b8'

export function categoryColorFor(
  category: string,
  index: number,
  overrides?: Record<string, string>,
  paletteName?: string,
  totalCategories?: number,
  reverse = false,
): string {
  if (overrides?.[category]) return overrides[category]
  if (category === OTHER_CATEGORY_LABEL) return OTHER_CATEGORY_COLOR
  const colors = categoryPaletteColors(
    paletteName || DEFAULT_CATEGORY_PALETTE,
    Math.max(2, totalCategories || 8),
    reverse,
  )
  return colors[index % colors.length]
}

const PREFERRED_CATEGORY_FIELDS = [
  'fclass_cn',
  'fclass',
  'type',
  'category',
  'class',
  'landuse',
  'lu_type',
  'dlmc',
  'yddm',
  'ydxz',
  'road_class',
  'highway',
  'level',
  'grade',
  'kind',
  'zone',
  'sub_type',
  'district',
  'county',
  'city',
  'province',
  'xzqh',
  'name_cn',
  'name',
  'mc',
  'label',
  '类型',
  '分类',
  '类别',
  '用地性质',
  '用地类型',
  '地类名称',
  '道路等级',
  '功能区',
  '名称',
  '区县',
  '街道',
]

const LOW_PRIORITY_UNIQUE_FIELDS = new Set([
  'id',
  'fid',
  'gid',
  'objectid',
  'objectid_1',
  'ogc_fid',
  'osm_id',
  'uid',
  'uuid',
  'guid',
  'shape_leng',
  'shape_len',
  'shape_area',
  'area',
  'length',
  'perimeter',
  'lon',
  'lat',
  'lng',
  'x',
  'y',
  'wkt',
  'geom',
])

export function sortFieldsForUnique(fields: FieldInfo[]): FieldInfo[] {
  const rank = (field: FieldInfo) => {
    const lower = field.name.trim().toLowerCase()
    const preferredIdx = PREFERRED_CATEGORY_FIELDS.indexOf(lower)
    if (preferredIdx >= 0) return preferredIdx
    if (LOW_PRIORITY_UNIQUE_FIELDS.has(lower)) return 500
    if (field.type === 'text') return 100
    if (field.type === 'date') return 200
    return 300
  }
  return [...fields].sort((a, b) => rank(a) - rank(b))
}

export function pickDefaultUniqueField(fields: FieldInfo[]): string | null {
  if (!fields.length) return null
  return sortFieldsForUnique(fields)[0]?.name || null
}

export interface GalleryLayerColorPair {
  fill: string
  stroke: string
  line: string
}

/** Curated publication-grade cartographic color pairs (fill + harmonized contour + crisp line). */
export const GALLERY_LAYER_PALETTE: readonly GalleryLayerColorPair[] = [
  { fill: '#d98a2b', stroke: '#9a5d14', line: '#c97b1e' }, // Champagne Amber
  { fill: '#0f9d8a', stroke: '#0a6c5f', line: '#0d8c7a' }, // Emerald Teal
  { fill: '#4f6df5', stroke: '#2f49c4', line: '#405de6' }, // Royal Indigo
  { fill: '#e05263', stroke: '#a82d3e', line: '#d44254' }, // Coral Crimson
  { fill: '#8b5cf6', stroke: '#6334cc', line: '#7c4ceb' }, // Violet Plum
  { fill: '#0891b2', stroke: '#0b657d', line: '#0a7f9c' }, // Ocean Cyan
  { fill: '#ea580c', stroke: '#ad3c05', line: '#d94f08' }, // Terracotta
] as const

export function galleryLayerColors(datasetId: string, layerIndex = 0): GalleryLayerColorPair {
  let hash = 0
  for (let i = 0; i < datasetId.length; i += 1) {
    hash = (hash * 31 + datasetId.charCodeAt(i)) >>> 0
  }
  const idx = (hash + Math.max(0, layerIndex)) % GALLERY_LAYER_PALETTE.length
  return GALLERY_LAYER_PALETTE[idx]
}

export function ramp(name: string, reverse = false) {
  const selected = RAMPS.find((item) => item.name === name) || RAMPS[0]
  const colors = reverse ? [...selected.colors].reverse() : [...selected.colors]
  return chroma.scale(colors)
}

export function rampCss(name: string, reverse = false) {
  const selected = RAMPS.find((item) => item.name === name) || RAMPS[0]
  const colors = reverse ? [...selected.colors].reverse() : [...selected.colors]
  return `linear-gradient(90deg, ${colors.join(',')})`
}

export function equalBreaks(min: number, max: number, classes: number) {
  return Array.from({ length: classes }, (_, index) => min + ((index + 1) / classes) * (max - min))
}

export function quantileBreaks(values: number[], classes: number, min?: number, max?: number) {
  const sorted = values
    .filter(Number.isFinite)
    .filter((value) => (min == null || value >= min) && (max == null || value <= max))
    .sort((a, b) => a - b)
  if (!sorted.length) return equalBreaks(min || 0, max || 1, classes)
  return Array.from(
    { length: classes },
    (_, index) => sorted[Math.min(sorted.length - 1, Math.floor(((index + 1) / classes) * (sorted.length - 1)))],
  )
}

export function manualBreaks(value: string, classes: number) {
  const values = value
    .split(/[\s,;]+/)
    .map(Number)
    .filter(Number.isFinite)
    .sort((a, b) => a - b)
  return values.length === classes + 1 ? values.slice(1) : values.length === classes ? values : []
}

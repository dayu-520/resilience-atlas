import type { Feature, FeatureCollection, Geometry } from 'geojson'
import L from 'leaflet'
import type { LayerStyle, LineDashStyle, VectorRenderMode } from '../types'
import {
  CATEGORY_PALETTES,
  OTHER_CATEGORY_COLOR,
  OTHER_CATEGORY_LABEL,
  categoryColorFor,
  equalBreaks,
  manualBreaks,
  quantileBreaks,
  ramp,
} from './ramps'

export interface BrowserRaster {
  width: number
  height: number
  noDataValue?: number
  values: Array<ArrayLike<ArrayLike<number>>>
}

export type GeometryKind = 'point' | 'line' | 'polygon'

export {
  CATEGORY_GRADIENT_RAMPS,
  CATEGORY_PALETTES,
  DEFAULT_CATEGORY_PALETTE,
  GALLERY_LAYER_PALETTE,
  OTHER_CATEGORY_COLOR,
  OTHER_CATEGORY_LABEL,
  categoryColorFor,
  categoryPaletteColors,
  categoryPaletteLabel,
  galleryLayerColors,
  pickDefaultUniqueField,
  sortFieldsForUnique,
  type CategoryPaletteOption,
  type GalleryLayerColorPair,
} from './ramps'

export const CATEGORY_PALETTE = CATEGORY_PALETTES[0].colors

export interface VectorStyleResult {
  kind: GeometryKind
  breaks: number[]
  categories: string[]
  categoryColors: Record<string, string>
  styleFn: L.StyleFunction
}

function accumulateGeometry(geometry: Geometry | null | undefined, counts: Record<GeometryKind, number>) {
  if (!geometry) return
  if (geometry.type === 'GeometryCollection') {
    for (const item of geometry.geometries) accumulateGeometry(item, counts)
    return
  }
  if (geometry.type === 'LineString' || geometry.type === 'MultiLineString') {
    counts.line += 1
  } else if (geometry.type === 'Point' || geometry.type === 'MultiPoint') {
    counts.point += 1
  } else if (geometry.type === 'Polygon' || geometry.type === 'MultiPolygon') {
    counts.polygon += 1
  }
}

export function geometryKind(collection: FeatureCollection): GeometryKind {
  const counts: Record<GeometryKind, number> = { line: 0, point: 0, polygon: 0 }
  for (const feature of collection.features) {
    accumulateGeometry(feature?.geometry, counts)
  }
  if (counts.line >= counts.point && counts.line >= counts.polygon && counts.line > 0) return 'line'
  if (counts.point >= counts.line && counts.point >= counts.polygon && counts.point > 0) return 'point'
  return 'polygon'
}

export function dashArrayFor(dashStyle?: LineDashStyle): string | undefined {
  switch (dashStyle) {
    case 'dashed':
      return '10 6'
    case 'dotted':
      return '2 6'
    case 'dashdot':
      return '12 5 2 5'
    default:
      return undefined
  }
}

export function resolveVectorMode(style: LayerStyle): VectorRenderMode {
  if (style.vectorMode) return style.vectorMode
  return style.field ? 'graduated' : 'single'
}

function parseNumeric(raw: unknown): number | null {
  if (raw === null || raw === undefined || raw === '' || typeof raw === 'boolean') return null
  const num = Number(raw)
  return Number.isFinite(num) ? num : null
}

function parseFlexibleManualBreaks(raw: string | undefined, classes: number): number[] {
  if (!raw?.trim()) return []
  const strict = manualBreaks(raw, classes)
  if (strict.length) return strict
  const values = Array.from(
    new Set(
      raw
        .split(/[\s,;]+/)
        .map(Number)
        .filter(Number.isFinite),
    ),
  ).sort((a, b) => a - b)
  return values.length >= 2 ? values : []
}

function computeGraduatedBreaks(values: number[], style: LayerStyle): number[] {
  if (!values.length) return []
  const classes = Math.max(2, Math.min(12, Math.round(style.classes || 5)))
  const method = style.vectorClassify || 'quantile'
  if (method === 'manual') {
    const parsed = parseFlexibleManualBreaks(style.vectorManualBreaks, classes)
    if (parsed.length) return parsed
  }
  if (method === 'equal') {
    let minVal = Infinity
    let maxVal = -Infinity
    for (const v of values) {
      if (v < minVal) minVal = v
      if (v > maxVal) maxVal = v
    }
    if (Number.isFinite(minVal) && Number.isFinite(maxVal)) {
      return equalBreaks(minVal, maxVal, classes)
    }
  }
  return quantileBreaks(values, classes)
}

export function styleVector(
  layer: L.GeoJSON,
  collection: FeatureCollection,
  style: LayerStyle,
  casingLayer?: L.GeoJSON | null,
): VectorStyleResult {
  const kind = geometryKind(collection)
  const mode = resolveVectorMode(style)
  const dashArray = dashArrayFor(style.dashStyle)
  const lineCap = style.lineCap || 'round'

  let breaks: number[] = []
  let categories: string[] = []
  const categoryColors: Record<string, string> = {}
  const topCategorySet = new Set<string>()
  let hasCategoryOverflow = false

  if (mode === 'unique' && style.field) {
    const freq = new Map<string, number>()
    for (const feature of collection.features) {
      const raw = feature?.properties?.[style.field]
      if (raw === null || raw === undefined) continue
      const key = String(raw).trim()
      if (!key) continue
      freq.set(key, (freq.get(key) || 0) + 1)
    }
    const sorted = Array.from(freq.entries()).sort((a, b) => {
      if (b[1] !== a[1]) return b[1] - a[1]
      return a[0].localeCompare(b[0], 'zh-Hans-CN')
    })
    const top = sorted.slice(0, 16).map(([value]) => value)
    hasCategoryOverflow = sorted.length > 16
    categories = hasCategoryOverflow ? [...top, OTHER_CATEGORY_LABEL] : top
    const reverse = Boolean(style.reverseRamp)
    top.forEach((value, index) => {
      topCategorySet.add(value)
      categoryColors[value] = categoryColorFor(
        value,
        index,
        style.categoryColors,
        style.categoryPalette,
        top.length,
        reverse,
      )
    })
    if (hasCategoryOverflow) {
      categoryColors[OTHER_CATEGORY_LABEL] = categoryColorFor(
        OTHER_CATEGORY_LABEL,
        top.length,
        style.categoryColors,
        style.categoryPalette,
        top.length,
        reverse,
      )
    }
  } else if (mode === 'graduated' && style.field) {
    const values: number[] = []
    for (const feature of collection.features) {
      const parsed = parseNumeric(feature?.properties?.[style.field])
      if (parsed !== null) values.push(parsed)
    }
    breaks = computeGraduatedBreaks(values, style)
  }

  const scale = ramp(style.rampName, Boolean(style.reverseRamp))
  const classCount = Math.max(1, breaks.length)

  const classIndexFor = (feature?: Feature): number => {
    if (mode !== 'graduated' || !style.field || !breaks.length) return -1
    const val = parseNumeric(feature?.properties?.[style.field])
    if (val === null) return -1
    const index = breaks.findIndex((boundary) => val <= boundary)
    return index < 0 ? breaks.length - 1 : index
  }

  const colorFor = (feature?: Feature): string => {
    if (mode === 'unique' && style.field && categories.length) {
      const raw = feature?.properties?.[style.field]
      const key = raw === null || raw === undefined ? '' : String(raw).trim()
      if (key && topCategorySet.has(key)) return categoryColors[key]
      if (hasCategoryOverflow) return categoryColors[OTHER_CATEGORY_LABEL]
      return OTHER_CATEGORY_COLOR
    }
    if (mode === 'graduated' && style.field && breaks.length) {
      const idx = classIndexFor(feature)
      if (idx < 0) return style.singleColor
      return scale(idx / Math.max(1, classCount - 1)).hex()
    }
    return style.singleColor
  }

  const weightFor = (feature?: Feature): number => {
    if (mode === 'graduated' && style.graduatedSize && breaks.length) {
      const minW = Number.isFinite(style.minSize) ? Number(style.minSize) : 1.2
      const maxW = Number.isFinite(style.maxSize) ? Number(style.maxSize) : 7
      const idx = classIndexFor(feature)
      if (idx < 0) return Math.max(0.5, minW)
      const t = classCount <= 1 ? 0.5 : idx / (classCount - 1)
      return Math.max(0.5, minW + t * (maxW - minW))
    }
    return Math.max(0.5, style.weight)
  }

  const radiusFor = (feature?: Feature): number => {
    if (mode === 'graduated' && style.graduatedSize && breaks.length) {
      const minR = Number.isFinite(style.minSize) ? Number(style.minSize) : 4
      const maxR = Number.isFinite(style.maxSize) ? Number(style.maxSize) : 16
      const idx = classIndexFor(feature)
      if (idx < 0) return Math.max(1, minR)
      const t = classCount <= 1 ? 0.5 : idx / (classCount - 1)
      return Math.max(1, minR + t * (maxR - minR))
    }
    return Math.max(1, style.radius)
  }

  const styleFn: L.StyleFunction = (feature) => {
    const color = colorFor(feature)
    if (kind === 'line') {
      return {
        color,
        weight: weightFor(feature),
        opacity: style.opacity,
        dashArray,
        lineCap,
        lineJoin: 'round',
      }
    }
    if (kind === 'point') {
      const outlineW = style.outlineWeight ?? 0
      const baseFillOpacity = style.fillOpacity ?? 1
      return {
        fillColor: color,
        fillOpacity: Math.max(0, Math.min(1, baseFillOpacity * style.opacity)),
        color: style.outlineColor || '#ffffff',
        weight: outlineW,
        stroke: outlineW > 0,
        opacity: style.opacity,
      }
    }
    const outlineW = style.outlineWeight ?? 0
    const hollow = Boolean(style.hollowFill)
    const baseFillOpacity = style.fillOpacity ?? 1
    const resolvedFillOpacity = hollow
      ? 0
      : Math.max(0, Math.min(1, baseFillOpacity * style.opacity))
    return {
      color: style.outlineColor || color,
      weight: outlineW,
      stroke: outlineW > 0,
      opacity: style.opacity,
      dashArray,
      lineCap,
      lineJoin: 'round',
      fill: !hollow,
      fillColor: color,
      fillOpacity: resolvedFillOpacity,
    }
  }

  layer.setStyle(styleFn)

  if (kind === 'point') {
    layer.eachLayer((child) => {
      if (child instanceof L.CircleMarker) {
        const feature = (child as L.CircleMarker & { feature?: Feature }).feature
        child.setRadius(radiusFor(feature))
      }
    })
  }

  if (casingLayer && kind === 'line' && style.roadCasing) {
    const casingColor = style.casingColor || '#0b1220'
    const casingWidth = style.casingWidth ?? 2
    casingLayer.setStyle((feature) => ({
      color: casingColor,
      weight: weightFor(feature) + casingWidth * 2,
      opacity: style.opacity,
      lineCap,
      lineJoin: 'round',
    }))
  }

  return { kind, breaks, categories, categoryColors, styleFn }
}

function sampleRasterValues(raster: BrowserRaster, min: number, max: number, limit = 4096): number[] {
  const band = raster.values?.[0]
  if (!band || !raster.width || !raster.height) return []
  const total = raster.width * raster.height
  const step = Math.max(1, Math.floor(Math.sqrt(total / limit)))
  const samples: number[] = []
  for (let y = 0; y < raster.height; y += step) {
    const row = band[y]
    if (!row) continue
    for (let x = 0; x < raster.width; x += step) {
      const v = Number(row[x])
      if (!Number.isFinite(v) || v === raster.noDataValue || v < min || v > max) continue
      samples.push(v)
    }
  }
  return samples
}

export function rasterBreaks(
  style: LayerStyle,
  statistics: Record<string, unknown>,
  raster?: BrowserRaster,
) {
  if (style.classify === 'manual') {
    const parsed = manualBreaks(style.manualBreaks, style.classes)
    if (parsed.length) return parsed
  }
  if (style.classify === 'quantile') {
    const values = (statistics.quantiles as number[] | undefined) || []
    if (values.length) return quantileBreaks(values, style.classes, style.min, style.max)
    if (raster) {
      const sampled = sampleRasterValues(raster, style.min, style.max)
      if (sampled.length) return quantileBreaks(sampled, style.classes, style.min, style.max)
    }
  }
  return equalBreaks(style.min, style.max, style.classes)
}

export function rasterPreviewImage(
  raster: BrowserRaster,
  style: LayerStyle,
  statistics: Record<string, unknown>,
) {
  const breaks = rasterBreaks(style, statistics, raster)
  const maxCanvasDimension = 1200
  const ratio = Math.min(1, maxCanvasDimension / Math.max(raster.width, raster.height))
  const width = Math.max(1, Math.round(raster.width * ratio))
  const height = Math.max(1, Math.round(raster.height * ratio))
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const context = canvas.getContext('2d')
  if (!context) throw new Error('浏览器无法创建栅格绘图画布')
  const image = context.createImageData(width, height)
  const scale = ramp(style.rampName, Boolean(style.reverseRamp))
  const continuousColors = Array.from({ length: 512 }, (_, index) => scale(index / 511).rgb())
  const classColors = breaks.map((_, index) => scale(index / Math.max(1, breaks.length - 1)).rgb())
  const band = raster.values[0]
  const valueRange = Math.max(Number.EPSILON, style.max - style.min)

  for (let y = 0; y < height; y += 1) {
    const sourceY = Math.min(raster.height - 1, Math.floor(y / ratio))
    const row = band[sourceY]
    for (let x = 0; x < width; x += 1) {
      const sourceX = Math.min(raster.width - 1, Math.floor(x / ratio))
      const value = Number(row[sourceX])
      const offset = (y * width + x) * 4
      if (!Number.isFinite(value) || value === raster.noDataValue || value < style.min || value > style.max) {
        image.data[offset + 3] = 0
        continue
      }
      let color: number[]
      if (style.rasterMode === 'continuous') {
        const colorIndex = Math.max(0, Math.min(511, Math.round(((value - style.min) / valueRange) * 511)))
        color = continuousColors[colorIndex]
      } else {
        let classIndex = breaks.findIndex((boundary) => value <= boundary)
        if (classIndex < 0) classIndex = Math.max(0, breaks.length - 1)
        color = classColors[classIndex] || continuousColors[0]
      }
      image.data[offset] = color[0]
      image.data[offset + 1] = color[1]
      image.data[offset + 2] = color[2]
      image.data[offset + 3] = 255
    }
  }
  context.putImageData(image, 0, 0)
  return { url: canvas.toDataURL('image/png'), breaks }
}

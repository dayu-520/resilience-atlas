import { describe, expect, it } from 'vitest'
import { defaultStyle } from '../store'
import type { Dataset } from '../types'
import {
  CATEGORY_PALETTES,
  DEFAULT_CATEGORY_PALETTE,
  categoryColorFor,
  categoryPaletteColors,
  equalBreaks,
  manualBreaks,
  pickDefaultUniqueField,
  quantileBreaks,
  ramp,
  rampCss,
} from './ramps'

function makeDataset(partial: Partial<Dataset>): Dataset {
  return {
    id: 'ds-1',
    workspace_id: 'ws-1',
    owner_id: 'u-1',
    name: '测试图层',
    type: 'vector',
    status: 'ready',
    bounds: null,
    fields: [],
    statistics: {},
    style: {},
    source_filename: 'sample.zip',
    size_bytes: 1024,
    created_at: '2026-01-01T00:00:00Z',
    updated_at: '2026-01-01T00:00:00Z',
    ...partial,
  }
}

describe('classification helpers', () => {
  it('creates equal interval upper bounds', () => {
    expect(equalBreaks(0, 100, 5)).toEqual([20, 40, 60, 80, 100])
  })

  it('ignores non-finite values in quantiles', () => {
    expect(quantileBreaks([1, 2, Number.NaN, 3, 4, 5], 5)).toEqual([1, 2, 3, 4, 5])
  })

  it('accepts class boundaries and full boundary lists', () => {
    expect(manualBreaks('20,40,60,80,100', 5)).toEqual([20, 40, 60, 80, 100])
    expect(manualBreaks('0 20 40 60 80 100', 5)).toEqual([20, 40, 60, 80, 100])
  })

  it('falls back to the default palette', () => {
    expect(rampCss('missing')).toContain('#440154')
  })

  it('applies user-requested defaults for lines, shapefiles, unique categories, and rasters', () => {
    const lineStyle = defaultStyle(
      makeDataset({
        geometry_type: 'MultiLineString',
        source_filename: 'roads.zip',
        fields: [
          { name: 'objectid', type: 'number' },
          { name: 'fclass', type: 'text' },
        ],
      }),
    )
    expect(lineStyle.weight).toBe(0.5)
    expect(lineStyle.opacity).toBe(1)
    expect(lineStyle.fillOpacity).toBe(1)
    expect(lineStyle.vectorMode).toBe('unique')
    expect(lineStyle.field).toBe('fclass')
    expect(lineStyle.categoryPalette).toBe('AtlasOcean')
    expect(lineStyle.categoryPalette).toBe(DEFAULT_CATEGORY_PALETTE)

    const polygonShpStyle = defaultStyle(
      makeDataset({
        geometry_type: 'MultiPolygon',
        source_filename: 'landuse.zip',
        fields: [
          { name: 'FID', type: 'number' },
          { name: '用地性质', type: 'text' },
        ],
      }),
    )
    expect(polygonShpStyle.opacity).toBe(1)
    expect(polygonShpStyle.fillOpacity).toBe(1)
    expect(polygonShpStyle.outlineWeight).toBe(0)
    expect(polygonShpStyle.vectorMode).toBe('unique')
    expect(polygonShpStyle.field).toBe('用地性质')
    expect(pickDefaultUniqueField([{ name: 'id', type: 'number' }, { name: 'landuse', type: 'text' }])).toBe('landuse')

    const rasterStyle = defaultStyle(
      makeDataset({
        type: 'raster',
        source_filename: 'dem.tif',
        statistics: { min: 10, max: 520, quantiles: [10, 100, 200, 350, 520] },
      }),
    )
    expect(rasterStyle.opacity).toBe(1)
    expect(rasterStyle.rasterMode).toBe('classified')
    expect(rasterStyle.classify).toBe('quantile')
  })

  it('switches unique-value colors across gradient ramps and auxiliary discrete palettes', () => {
    expect(CATEGORY_PALETTES.length).toBeGreaterThanOrEqual(3)
    const oceanFirst = categoryColorFor('居住用地', 0, undefined, 'AtlasOcean', 5)
    const oceanLast = categoryColorFor('商业用地', 4, undefined, 'AtlasOcean', 5)
    const emberFirst = categoryColorFor('居住用地', 0, undefined, 'AtlasEmber', 5)
    expect(oceanFirst).not.toBe(oceanLast)
    expect(oceanFirst).not.toBe(emberFirst)
    expect(categoryColorFor('居住用地', 0, { 居住用地: '#123456' }, 'AtlasOcean', 5)).toBe('#123456')
  })

  it('reverses continuous ramps, CSS gradients, and categorical palettes cleanly', () => {
    const forward = ramp('AtlasOcean', false)
    const reversed = ramp('AtlasOcean', true)
    expect(reversed(0).hex()).toBe(forward(1).hex())
    expect(reversed(1).hex()).toBe(forward(0).hex())
    expect(reversed(0).hex()).not.toBe(forward(0).hex())

    const forwardCss = rampCss('AtlasOcean', false)
    const reversedCss = rampCss('AtlasOcean', true)
    expect(reversedCss).not.toBe(forwardCss)
    const forwardStops = forwardCss.replace(/^linear-gradient\(90deg,\s*|\)$/g, '').split(',')
    const reversedStops = reversedCss.replace(/^linear-gradient\(90deg,\s*|\)$/g, '').split(',')
    expect(reversedStops).toEqual([...forwardStops].reverse())

    const gradForward = categoryPaletteColors('AtlasOcean', 5, false)
    const gradReversed = categoryPaletteColors('AtlasOcean', 5, true)
    expect(gradReversed).toEqual([...gradForward].reverse())

    const discreteName = CATEGORY_PALETTES[0].name
    const discForward = categoryPaletteColors(discreteName, 5, false)
    const discReversed = categoryPaletteColors(discreteName, 5, true)
    expect(discReversed).toEqual([...discForward].reverse())

    expect(categoryColorFor('A', 0, undefined, 'AtlasOcean', 5, true)).toBe(
      categoryColorFor('E', 4, undefined, 'AtlasOcean', 5, false),
    )
    // Manual override still takes precedence even when ramp is reversed
    expect(categoryColorFor('A', 0, { A: '#abcdef' }, 'AtlasOcean', 5, true)).toBe('#abcdef')

    const style = defaultStyle(makeDataset({ type: 'raster', source_filename: 'dem.tif' }))
    expect(style.reverseRamp).toBe(false)
  })
})

import { describe, expect, it } from 'vitest'
import {
  DEFAULT_VIZ_TYPOGRAPHY_PREFS,
  VIZ_FONT_MIN_PX,
  clampVizFontSize,
  scaleAllLayers,
} from './vizTypography'

describe('vizTypography hierarchical preferences', () => {
  it('supports fine-grained small font sizes down to 4.5px', () => {
    expect(VIZ_FONT_MIN_PX).toBe(4.5)
    expect(clampVizFontSize(4.5, 10)).toBe(4.5)
    expect(clampVizFontSize(5.2, 10)).toBe(5)
    expect(clampVizFontSize(2, 10)).toBe(4.5)
    expect(clampVizFontSize(30, 10)).toBe(22)
  })

  it('scales all KG / Co-occurrence / Chord layers proportionally while respecting floor', () => {
    const shrunk = scaleAllLayers(DEFAULT_VIZ_TYPOGRAPHY_PREFS, 5.5)
    expect(shrunk.fontSize).toBe(5.5)
    // Delta = -5.0px
    expect(shrunk.kg.cluster.size).toBe(6)
    expect(shrunk.kg.hubNode.size).toBe(5.5)
    expect(shrunk.kg.leafNode.size).toBe(4.5) // clamped at floor
    expect(shrunk.kg.edge.size).toBe(4.5) // clamped at floor
    expect(shrunk.cooc.core.size).toBe(6.5)
    expect(shrunk.cooc.periphery.size).toBe(4.5)
    expect(shrunk.chord.coreTerm.size).toBe(5.5)
    expect(shrunk.chord.minorTerm.size).toBe(4.5)
  })

  it('provides independent visibility defaults for all hierarchical layers', () => {
    const d = DEFAULT_VIZ_TYPOGRAPHY_PREFS
    expect(d.masterVisible).toBe(true)
    expect(d.kg.cluster.visible).toBe(true)
    expect(d.kg.hubNode.visible).toBe(true)
    expect(d.kg.leafNode.visible).toBe(true)
    expect(d.kg.edge.visible).toBe(true)
    expect(d.kg.edgeMode).toBe('auto')
    expect(d.cooc.core.visible).toBe(true)
    expect(d.cooc.periphery.visible).toBe(true)
    expect(d.chord.topicTitle.visible).toBe(true)
    expect(d.chord.coreTerm.visible).toBe(true)
    expect(d.chord.minorTerm.visible).toBe(true)
    expect(d.chord.ribbonMetric.visible).toBe(false)
  })
})

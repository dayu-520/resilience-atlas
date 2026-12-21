import { Compass, Layers, Map as MapIcon } from 'lucide-react'
import {
  OTHER_CATEGORY_LABEL,
  categoryColorFor,
  equalBreaks,
  ramp,
  rampCss,
} from '../lib/ramps'
import { useAppStore } from '../store'
import type { LoadedLayer } from '../types'
import { FloatingWindow } from './FloatingWindow'

function formatBoundValue(val: number): string {
  if (!Number.isFinite(val)) return '0'
  if (Math.abs(val) >= 1000) return val.toFixed(0)
  if (Math.abs(val) >= 10) return val.toFixed(1)
  return val.toFixed(2)
}

function renderLayerLegend(layer: LoadedLayer) {
  const { dataset, style } = layer
  const isRaster = dataset.type === 'raster'
  const reverse = Boolean(style.reverseRamp)

  if (isRaster) {
    const min = Number.isFinite(style.min) ? style.min : 0
    const max = Number.isFinite(style.max) ? style.max : 100
    if (style.rasterMode === 'continuous') {
      return (
        <div className="fl-legend-continuous">
          <div className="fl-legend-bar" style={{ background: rampCss(style.rampName, reverse) }} />
          <div className="fl-legend-range">
            <span>{formatBoundValue(min)}</span>
            <span>{formatBoundValue((min + max) / 2)}</span>
            <span>{formatBoundValue(max)}</span>
          </div>
        </div>
      )
    }

    const classes = Math.max(2, Math.min(9, style.classes || 5))
    const breaks =
      style.breaks && style.breaks.length >= classes
        ? style.breaks.slice(0, classes)
        : equalBreaks(min, max, classes)
    const scale = ramp(style.rampName, reverse)
    return (
      <div className="fl-legend-items">
        {breaks.map((upper, index) => {
          const lower = index === 0 ? min : breaks[index - 1]
          const color = scale(index / Math.max(1, classes - 1)).hex()
          return (
            <div key={index} className="fl-legend-item">
              <i className="fl-legend-swatch" style={{ background: color }} />
              <span>
                {formatBoundValue(lower)} – {formatBoundValue(upper)}
              </span>
            </div>
          )
        })}
      </div>
    )
  }

  // Vector layer
  const vectorMode = style.vectorMode || 'single'
  if (vectorMode === 'unique' && style.field) {
    const values = layer.categoryValues || Object.keys(style.categoryColors || {})
    const visibleValues = values.slice(0, 10)
    const extraCount = Math.max(0, values.length - visibleValues.length)
    const effectiveCount =
      values.filter((v) => v !== OTHER_CATEGORY_LABEL).length || values.length

    if (!visibleValues.length) {
      return <p className="fl-legend-note">按字段 {style.field} 分类设色</p>
    }

    return (
      <div className="fl-legend-items">
        {visibleValues.map((value, index) => {
          const color = categoryColorFor(
            value,
            index,
            style.categoryColors,
            style.categoryPalette,
            effectiveCount,
            reverse,
          )
          return (
            <div key={value} className="fl-legend-item">
              <i className="fl-legend-swatch" style={{ background: color }} />
              <span title={value}>{value || '(空值)'}</span>
            </div>
          )
        })}
        {extraCount > 0 && <small className="fl-legend-more">+{extraCount} 个其他类别</small>}
      </div>
    )
  }

  if (vectorMode === 'graduated' && style.field) {
    const classes = Math.max(2, Math.min(9, style.classes || 5))
    const min = Number.isFinite(style.min) ? style.min : 0
    const max = Number.isFinite(style.max) ? style.max : 100
    const breaks =
      style.breaks && style.breaks.length >= classes
        ? style.breaks.slice(0, classes)
        : equalBreaks(min, max, classes)
    const scale = ramp(style.rampName, reverse)

    return (
      <div className="fl-legend-items">
        {breaks.map((upper, index) => {
          const lower = index === 0 ? min : breaks[index - 1]
          const color = scale(index / Math.max(1, classes - 1)).hex()
          return (
            <div key={index} className="fl-legend-item">
              <i className="fl-legend-swatch" style={{ background: color }} />
              <span>
                {formatBoundValue(lower)} – {formatBoundValue(upper)}
              </span>
            </div>
          )
        })}
      </div>
    )
  }

  // Single symbol
  const isLine = layer.detectedKind === 'line' || (dataset.geometry_type || '').toLowerCase().includes('line')
  const isPoint = layer.detectedKind === 'point' || (dataset.geometry_type || '').toLowerCase().includes('point')

  return (
    <div className="fl-legend-item">
      <i
        className={`fl-legend-swatch ${isLine ? 'is-line' : isPoint ? 'is-point' : ''}`}
        style={{
          background: style.hollowFill ? 'transparent' : style.singleColor,
          borderColor: style.hollowFill ? style.singleColor : style.outlineColor,
          borderWidth: style.hollowFill ? 2 : 1,
        }}
      />
      <span>单一符号{isLine ? ' · 线要素' : isPoint ? ' · 点要素' : ' · 面要素'}</span>
    </div>
  )
}

export function FloatingLegend() {
  const layers = useAppStore((state) => state.layers)
  const basemapInfo = useAppStore((state) => state.basemapInfo)
  const visibleLayers = layers.filter((layer) => layer.visible)
  const isGcj02 = basemapInfo.crs === 'gcj02'

  return (
    <FloatingWindow
      id="legend"
      title="图例与配准"
      icon={<MapIcon size={14} />}
      badge={visibleLayers.length}
      minWidth={220}
      minHeight={150}
      maxWidth={420}
      maxHeight={520}
      className="floating-legend-win"
    >
      <div className="fl-legend-content">
        {!visibleLayers.length ? (
          <div className="fl-legend-empty">
            <Layers size={16} />
            <span>暂无可见图层，加载数据后将在此自动生成图例</span>
          </div>
        ) : (
          <div className="fl-legend-groups">
            {visibleLayers.map((layer) => {
              const titleText = layer.style.legendTitle?.trim() || layer.dataset.name
              const unitText = layer.style.legendUnit?.trim()
              const metaText = layer.dataset.type === 'raster' ? '栅格' : layer.style.field || '矢量'
              return (
                <section key={layer.dataset.id} className="fl-legend-group">
                  <header>
                    <strong title={layer.dataset.name}>{titleText}</strong>
                    <div className="fl-legend-header-meta">
                      {unitText && <span className="fl-legend-unit">{unitText}</span>}
                      <span>{metaText}</span>
                    </div>
                  </header>
                  {renderLayerLegend(layer)}
                </section>
              )
            })}
          </div>
        )}
      </div>

      <footer className="fl-basemap-capsule">
        <div className="fl-basemap-name">
          <Compass size={13} />
          <span>{basemapInfo.name}</span>
        </div>
        <span className={`fl-crs-badge ${isGcj02 ? 'is-gcj02' : 'is-wgs84'}`}>
          <i />
          {isGcj02 ? 'GCJ-02 零偏移对齐' : 'WGS-84 原生'}
        </span>
      </footer>
    </FloatingWindow>
  )
}

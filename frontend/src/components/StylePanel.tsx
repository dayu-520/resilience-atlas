import { ArrowLeftRight, Check, ChevronLeft, Palette, RotateCcw, Save } from 'lucide-react'
import { api } from '../lib/api'
import {
  CATEGORY_GRADIENT_RAMPS,
  CATEGORY_PALETTES,
  DEFAULT_CATEGORY_PALETTE,
  categoryColorFor,
  categoryPaletteLabel,
  resolveVectorMode,
  sortFieldsForUnique,
  type GeometryKind,
} from '../lib/mapStyles'
import { OTHER_CATEGORY_LABEL, RAMPS, ramp, rampCss } from '../lib/ramps'
import { defaultStyle, useAppStore } from '../store'
import type { FieldInfo, LayerStyle, LineDashStyle, VectorRenderMode } from '../types'

const DASH_OPTIONS: Array<{ value: LineDashStyle; label: string; dash?: string }> = [
  { value: 'solid', label: '实线' },
  { value: 'dashed', label: '虚线', dash: '6 3' },
  { value: 'dotted', label: '点线', dash: '1.5 3' },
  { value: 'dashdot', label: '点划线', dash: '7 2.5 1.5 2.5' },
]

function fieldTypeLabel(type: FieldInfo['type']) {
  if (type === 'number') return '数值'
  if (type === 'date') return '日期'
  return '文本'
}

function kindLabel(kind: GeometryKind) {
  if (kind === 'line') return '线要素'
  if (kind === 'point') return '点要素'
  return '面要素'
}

function formatBreakValue(value: number) {
  if (!Number.isFinite(value)) return '—'
  if (Number.isInteger(value)) return value.toString()
  if (Math.abs(value) >= 100) return value.toFixed(1)
  return value.toFixed(2)
}

function previewDash(dashStyle?: LineDashStyle): string | undefined {
  return DASH_OPTIONS.find((item) => item.value === dashStyle)?.dash
}

function ReverseRampButton({
  reversed,
  onToggle,
}: {
  reversed: boolean
  onToggle: () => void
}) {
  return (
    <button
      type="button"
      className={`ramp-reverse-btn ${reversed ? 'active' : ''}`}
      aria-pressed={reversed}
      title={reversed ? '当前已反向（点击恢复正向）' : '反转色带方向（如由浅到深切换为由深到浅）'}
      onClick={onToggle}
    >
      <ArrowLeftRight size={12} />
      <span>{reversed ? '已反向' : '色带反向'}</span>
    </button>
  )
}

function ColorRamp({
  value,
  reverse = false,
  onChange,
}: {
  value: string
  reverse?: boolean
  onChange: (name: string) => void
}) {
  return (
    <div className="ramp-options">
      {RAMPS.map((item) => (
        <button
          key={item.name}
          type="button"
          className={value === item.name ? 'active' : ''}
          onClick={() => onChange(item.name)}
        >
          <span>{item.name}</span>
          <i style={{ background: rampCss(item.name, reverse) }} />
          {value === item.name && <Check size={14} />}
        </button>
      ))}
    </div>
  )
}

function CategoryPalettePicker({
  value,
  reverse = false,
  onChange,
}: {
  value?: string
  reverse?: boolean
  onChange: (name: string) => void
}) {
  const active = value || DEFAULT_CATEGORY_PALETTE
  return (
    <div className="category-palette-group">
      <div className="ramp-options category-gradient-options">
        {CATEGORY_GRADIENT_RAMPS.map((item) => (
          <button
            key={item.name}
            type="button"
            className={active === item.name ? 'active' : ''}
            onClick={() => onChange(item.name)}
          >
            <span>{item.label}</span>
            <i style={{ background: rampCss(item.name, reverse) }} />
            {active === item.name && <Check size={14} />}
          </button>
        ))}
      </div>
      <div className="palette-group-divider">辅助离散配色</div>
      <div className="ramp-options category-palette-options">
        {CATEGORY_PALETTES.map((item) => {
          const previewColors = reverse ? [...item.colors].reverse() : item.colors
          return (
            <button
              key={item.name}
              type="button"
              className={active === item.name ? 'active' : ''}
              onClick={() => onChange(item.name)}
            >
              <span>{item.label}</span>
              <div className="palette-swatches" aria-hidden="true">
                {previewColors.slice(0, 7).map((hex) => (
                  <em key={hex} style={{ background: hex }} />
                ))}
              </div>
              {active === item.name && <Check size={14} />}
            </button>
          )
        })}
      </div>
    </div>
  )
}

function DashPicker({
  value,
  onChange,
}: {
  value?: LineDashStyle
  onChange: (next: LineDashStyle) => void
}) {
  const active = value || 'solid'
  return (
    <div className="dash-options">
      {DASH_OPTIONS.map((item) => (
        <button
          key={item.value}
          type="button"
          className={active === item.value ? 'active' : ''}
          onClick={() => onChange(item.value)}
        >
          <svg width="32" height="8" viewBox="0 0 32 8" aria-hidden="true">
            <line
              x1="2"
              y1="4"
              x2="30"
              y2="4"
              stroke="currentColor"
              strokeWidth="2"
              strokeDasharray={item.dash}
              strokeLinecap="round"
            />
          </svg>
          <span>{item.label}</span>
        </button>
      ))}
    </div>
  )
}

function ToggleRow({
  label,
  hint,
  checked,
  onChange,
}: {
  label: string
  hint?: string
  checked: boolean
  onChange: (checked: boolean) => void
}) {
  return (
    <div className="toggle-row">
      <div className="toggle-copy">
        <span>{label}</span>
        {hint && <small>{hint}</small>}
      </div>
      <button
        type="button"
        role="switch"
        aria-checked={checked}
        className={`switch-control ${checked ? 'on' : ''}`}
        onClick={() => onChange(!checked)}
      >
        <span />
      </button>
    </div>
  )
}

function SymbolSwatch({
  kind,
  color,
  style,
  sizeOverride,
}: {
  kind: GeometryKind
  color: string
  style: LayerStyle
  sizeOverride?: number
}) {
  const dash = previewDash(style.dashStyle)
  if (kind === 'line') {
    const rawW = sizeOverride ?? style.weight
    const strokeW = Math.max(1.5, Math.min(6, 1 + rawW * 0.48))
    const casingW = Math.min(11, strokeW + Math.min(2.6, (style.casingWidth ?? 2) * 0.7) * 2)
    const cap = style.lineCap || 'round'
    return (
      <svg className="legend-swatch" width="34" height="14" viewBox="0 0 34 14" aria-hidden="true">
        {style.roadCasing && (
          <line
            x1="4"
            y1="7"
            x2="30"
            y2="7"
            stroke={style.casingColor || '#0b1220'}
            strokeWidth={casingW}
            strokeOpacity={style.opacity}
            strokeLinecap={cap}
          />
        )}
        <line
          x1="4"
          y1="7"
          x2="30"
          y2="7"
          stroke={color}
          strokeWidth={strokeW}
          strokeOpacity={style.opacity}
          strokeDasharray={dash}
          strokeLinecap={cap}
        />
      </svg>
    )
  }

  if (kind === 'point') {
    const rawR = sizeOverride ?? style.radius
    const r = Math.max(3, Math.min(7.5, 2 + rawR * 0.3))
    const outlineW = Math.min(2.4, Math.max(0, style.outlineWeight ?? 1.5))
    return (
      <svg className="legend-swatch" width="22" height="18" viewBox="0 0 22 18" aria-hidden="true">
        <circle
          cx="11"
          cy="9"
          r={r}
          fill={color}
          fillOpacity={style.opacity}
          stroke={style.outlineColor}
          strokeWidth={outlineW}
          strokeOpacity={outlineW > 0 ? style.opacity : 0}
        />
      </svg>
    )
  }

  const outlineW = Math.min(3, Math.max(0, style.outlineWeight ?? 0))
  const hollow = Boolean(style.hollowFill)
  const fillOpacity = hollow
    ? 0
    : Math.max(0, Math.min(1, (style.fillOpacity ?? 1) * style.opacity))
  return (
    <svg className="legend-swatch" width="24" height="16" viewBox="0 0 24 16" aria-hidden="true">
      <rect
        x="2"
        y="2"
        width="20"
        height="12"
        rx="2"
        fill={hollow ? 'none' : color}
        fillOpacity={fillOpacity}
        stroke={style.outlineColor}
        strokeWidth={outlineW}
        strokeOpacity={outlineW > 0 ? style.opacity : 0}
        strokeDasharray={dash}
      />
    </svg>
  )
}

function Legend({
  style,
  type,
  kind,
  categories,
}: {
  style: LayerStyle
  type: 'vector' | 'raster'
  kind: GeometryKind
  categories: string[]
}) {
  const reverse = Boolean(style.reverseRamp)

  if (type === 'raster') {
    if (style.rasterMode === 'continuous') {
      return (
        <div className="continuous-legend">
          <i style={{ background: rampCss(style.rampName, reverse) }} />
          <div>
            <span>{style.min.toFixed(2)}</span>
            <span>{style.max.toFixed(2)}</span>
          </div>
        </div>
      )
    }
    const scale = ramp(style.rampName, reverse)
    let previous: number | null = style.min
    return (
      <div className="legend-list">
        {style.breaks.map((boundary, index) => {
          const start = previous
          previous = boundary
          return (
            <div key={`${boundary}-${index}`}>
              <i style={{ background: scale(index / Math.max(1, style.breaks.length - 1)).hex() }} />
              <span>
                {start == null
                  ? `≤ ${formatBreakValue(boundary)}`
                  : `${formatBreakValue(start)} – ${formatBreakValue(boundary)}`}
              </span>
            </div>
          )
        })}
      </div>
    )
  }

  const mode = resolveVectorMode(style)
  if (mode === 'single') {
    return (
      <div className="legend-list">
        <div className="legend-row">
          <SymbolSwatch kind={kind} color={style.singleColor} style={style} />
          <span>全部要素</span>
        </div>
      </div>
    )
  }

  if (mode === 'unique') {
    if (!style.field || !categories.length) {
      return <p className="control-note">请选择分类字段以生成唯一值图例。</p>
    }
    const effectiveCount =
      categories.filter((cat) => cat !== OTHER_CATEGORY_LABEL).length || categories.length
    return (
      <div className="legend-list legend-scroll">
        {categories.map((cat, index) => (
          <div key={cat} className="legend-row">
            <SymbolSwatch
              kind={kind}
              color={categoryColorFor(
                cat,
                index,
                style.categoryColors,
                style.categoryPalette,
                effectiveCount,
                reverse,
              )}
              style={style}
            />
            <span title={cat}>{cat}</span>
          </div>
        ))}
      </div>
    )
  }

  if (!style.field || !style.breaks.length) {
    return <p className="control-note">请选择数值字段以生成分级图例。</p>
  }

  const scale = ramp(style.rampName, reverse)
  const count = style.breaks.length
  const minSize = Number.isFinite(style.minSize) ? Number(style.minSize) : kind === 'line' ? 1.2 : 4
  const maxSize = Number.isFinite(style.maxSize) ? Number(style.maxSize) : kind === 'line' ? 7 : 16
  let previous: number | null = null

  return (
    <div className="legend-list">
      {style.breaks.map((boundary, index) => {
        const start = previous
        previous = boundary
        const t = count <= 1 ? 0.5 : index / (count - 1)
        const color = scale(t).hex()
        const sizeOverride = style.graduatedSize ? minSize + t * (maxSize - minSize) : undefined
        return (
          <div key={`${boundary}-${index}`} className="legend-row">
            <SymbolSwatch kind={kind} color={color} style={style} sizeOverride={sizeOverride} />
            <span>
              {start == null
                ? `≤ ${formatBreakValue(boundary)}`
                : `${formatBreakValue(start)} – ${formatBreakValue(boundary)}`}
            </span>
          </div>
        )
      })}
    </div>
  )
}

export function StylePanel() {
  const activeId = useAppStore((state) => state.activeLayerId)
  const layer = useAppStore((state) => state.layers.find((item) => item.dataset.id === activeId))
  const update = useAppStore((state) => state.updateLayerStyle)
  const setPanel = useAppStore((state) => state.setPanel)
  const notify = useAppStore((state) => state.notify)

  if (!layer) {
    return (
      <div className="panel-body">
        <div className="empty-state large">
          <Palette />
          <b>请选择图层</b>
          <span>从图层面板选择一个图层后调整样式</span>
          <button type="button" className="small-button" onClick={() => setPanel('layers')}>
            返回图层
          </button>
        </div>
      </div>
    )
  }

  const { dataset, style } = layer
  const numericFields = dataset.fields.filter((field) => field.type === 'number')
  const uniqueFields = sortFieldsForUnique(dataset.fields)
  const geometry = (dataset.geometry_type || '').toLowerCase()
  const kind: GeometryKind =
    layer.detectedKind ||
    (geometry.includes('line') ? 'line' : geometry.includes('point') ? 'point' : 'polygon')
  const vectorMode = resolveVectorMode(style)
  const categories = layer.categoryValues || []
  const set = (patch: Partial<LayerStyle>) => update(dataset.id, patch)

  const handleModeChange = (nextMode: VectorRenderMode) => {
    if (nextMode === 'single') {
      set({ vectorMode: 'single' })
      return
    }
    if (nextMode === 'unique') {
      const hasField = Boolean(style.field && dataset.fields.some((f) => f.name === style.field))
      set({
        vectorMode: 'unique',
        field: hasField ? style.field : uniqueFields[0]?.name || null,
      })
      return
    }
    const validNumeric = numericFields.some((f) => f.name === style.field)
      ? style.field
      : numericFields[0]?.name || null
    set({
      vectorMode: 'graduated',
      field: validNumeric,
      vectorClassify: style.vectorClassify || 'quantile',
    })
  }

  const handleReset = () => {
    const base = defaultStyle({ ...dataset, style: {} })
    if (dataset.type === 'vector') {
      set({
        ...base,
        weight: kind === 'line' ? 0.5 : base.weight,
        outlineWeight: kind === 'polygon' ? 0 : base.outlineWeight,
      })
    } else {
      set(base)
    }
  }

  async function save() {
    if (dataset.local) return notify({ type: 'success', message: '本地样式已应用到当前地图' })
    try {
      await api.patchDataset(dataset.id, { style })
      notify({ type: 'success', message: '制图样式已保存到团队空间' })
    } catch (error) {
      notify({ type: 'error', message: error instanceof Error ? error.message : '样式保存失败' })
    }
  }

  const modeBadge =
    vectorMode === 'unique'
      ? style.field || '唯一值'
      : vectorMode === 'graduated'
        ? style.field || '数值分级'
        : '单一符号'

  const hasCustomCategoryColors = Object.keys(style.categoryColors || {}).length > 0
  const isRampReversed = Boolean(style.reverseRamp)
  const effectiveCategoryCount =
    categories.filter((cat) => cat !== OTHER_CATEGORY_LABEL).length || categories.length

  return (
    <div className="panel-body style-panel">
      <button type="button" className="back-link" onClick={() => setPanel('layers')}>
        <ChevronLeft size={15} />
        返回图层列表
      </button>

      <div className="style-layer-title">
        <span className={`file-kind ${dataset.type}`}>
          <Palette />
        </span>
        <div>
          <h3>{dataset.name}</h3>
          <p>
            {dataset.type === 'raster'
              ? '栅格 · GeoTIFF'
              : `矢量 · ${kindLabel(kind)}${dataset.geometry_type ? ` (${dataset.geometry_type})` : ''}`}
          </p>
        </div>
      </div>

      {dataset.type === 'vector' ? (
        <>
          <section className="control-section">
            <div className="control-title">
              <b>渲染方式</b>
              <span>{modeBadge}</span>
            </div>
            <div className="segmented three-way">
              <button
                type="button"
                className={vectorMode === 'single' ? 'active' : ''}
                onClick={() => handleModeChange('single')}
              >
                单一符号
              </button>
              <button
                type="button"
                className={vectorMode === 'unique' ? 'active' : ''}
                onClick={() => handleModeChange('unique')}
              >
                唯一值分类
              </button>
              <button
                type="button"
                className={vectorMode === 'graduated' ? 'active' : ''}
                onClick={() => handleModeChange('graduated')}
              >
                数值分级
              </button>
            </div>

            {vectorMode === 'single' && (
              <div className="mode-block">
                <div className="color-controls single-col">
                  <label className={kind === 'polygon' && style.hollowFill ? 'is-disabled' : ''}>
                    <span>
                      {kind === 'line'
                        ? '线颜色'
                        : kind === 'polygon'
                          ? style.hollowFill
                            ? '填充颜色（空心面已禁用）'
                            : '填充颜色'
                          : '点填充颜色'}
                    </span>
                    <input
                      type="color"
                      disabled={kind === 'polygon' && Boolean(style.hollowFill)}
                      value={style.singleColor}
                      onChange={(event) => set({ singleColor: event.target.value })}
                    />
                    <code>{style.singleColor}</code>
                  </label>
                </div>
              </div>
            )}

            {vectorMode === 'unique' && (
              <div className="mode-block">
                <label className="field-label">
                  分类字段
                  <select
                    value={style.field || ''}
                    onChange={(event) => set({ field: event.target.value || null, categoryColors: {} })}
                  >
                    <option value="">请选择分类字段</option>
                    {uniqueFields.map((field) => (
                      <option key={field.name} value={field.name}>
                        {field.name}（{fieldTypeLabel(field.type)}）
                      </option>
                    ))}
                  </select>
                </label>

                <div className="sub-label-row">
                  <span>配色方案 · {categoryPaletteLabel(style.categoryPalette)}</span>
                  <ReverseRampButton
                    reversed={isRampReversed}
                    onToggle={() => set({ reverseRamp: !isRampReversed })}
                  />
                </div>
                <CategoryPalettePicker
                  value={style.categoryPalette}
                  reverse={isRampReversed}
                  onChange={(categoryPalette) => set({ categoryPalette, categoryColors: {} })}
                />

                {!uniqueFields.length ? (
                  <p className="control-note">该图层没有可用于分类的属性字段。</p>
                ) : style.field && categories.length > 0 ? (
                  <div className="category-editor">
                    <div className="category-header">
                      <span>分类颜色微调（共 {categories.length} 类）</span>
                      {hasCustomCategoryColors && (
                        <button
                          type="button"
                          className="mini-link"
                          onClick={() => set({ categoryColors: {} })}
                        >
                          重置微调
                        </button>
                      )}
                    </div>
                    <div className="category-list">
                      {categories.map((cat, index) => {
                        const color = categoryColorFor(
                          cat,
                          index,
                          style.categoryColors,
                          style.categoryPalette,
                          effectiveCategoryCount,
                          isRampReversed,
                        )
                        return (
                          <label key={cat} className="category-item">
                            <input
                              type="color"
                              value={color}
                              onChange={(event) =>
                                set({
                                  categoryColors: {
                                    ...(style.categoryColors || {}),
                                    [cat]: event.target.value,
                                  },
                                })
                              }
                            />
                            <span title={cat}>{cat}</span>
                            <code>{color}</code>
                          </label>
                        )
                      })}
                    </div>
                  </div>
                ) : style.field ? (
                  <p className="control-note">正在提取字段「{style.field}」的唯一值…</p>
                ) : null}
              </div>
            )}

            {vectorMode === 'graduated' && (
              <div className="mode-block">
                <label className="field-label">
                  数值字段
                  <select
                    value={style.field && numericFields.some((f) => f.name === style.field) ? style.field : ''}
                    onChange={(event) => set({ field: event.target.value || null })}
                  >
                    <option value="">请选择数值字段</option>
                    {numericFields.map((field) => (
                      <option key={field.name} value={field.name}>
                        {field.name}
                      </option>
                    ))}
                  </select>
                </label>

                {!numericFields.length ? (
                  <p className="control-note">没有检测到数值字段，可切换「单一符号」或「唯一值分类」。</p>
                ) : (
                  <>
                    <label className="field-label">
                      分类方法
                      <select
                        value={style.vectorClassify || 'quantile'}
                        onChange={(event) =>
                          set({ vectorClassify: event.target.value as LayerStyle['vectorClassify'] })
                        }
                      >
                        <option value="quantile">分位数</option>
                        <option value="equal">等距</option>
                        <option value="manual">手动阈值</option>
                      </select>
                    </label>

                    {(style.vectorClassify || 'quantile') === 'manual' && (
                      <label className="field-label manual-field">
                        阈值（逗号分隔）
                        <textarea
                          rows={2}
                          value={style.vectorManualBreaks || ''}
                          onChange={(event) => set({ vectorManualBreaks: event.target.value })}
                          placeholder="例如：10, 25, 50, 100, 200"
                        />
                      </label>
                    )}

                    <div className="sub-label-row">
                      <span>配色方案 · {style.rampName}</span>
                      <ReverseRampButton
                        reversed={isRampReversed}
                        onToggle={() => set({ reverseRamp: !isRampReversed })}
                      />
                    </div>
                    <ColorRamp
                      value={style.rampName}
                      reverse={isRampReversed}
                      onChange={(rampName) => set({ rampName })}
                    />

                    <div className="range-field">
                      <div>
                        <span>分级数量</span>
                        <span>{style.classes} 级</span>
                      </div>
                      <input
                        className="full-range"
                        type="range"
                        min="3"
                        max="9"
                        step="1"
                        value={style.classes}
                        onChange={(event) => set({ classes: Number(event.target.value) })}
                      />
                    </div>

                    {(kind === 'line' || kind === 'point') && (
                      <div className="sub-card">
                        <ToggleRow
                          label={kind === 'line' ? '同步按数值变化线宽' : '同步按数值变化点大小'}
                          checked={Boolean(style.graduatedSize)}
                          onChange={(graduatedSize) => set({ graduatedSize })}
                        />
                        {style.graduatedSize && (
                          <div className="number-pair">
                            <label>
                              {kind === 'line' ? '最小线宽 (px)' : '最小半径 (px)'}
                              <input
                                type="number"
                                min="0.5"
                                max="24"
                                step="0.5"
                                value={style.minSize ?? (kind === 'line' ? 1.2 : 4)}
                                onChange={(event) => set({ minSize: Number(event.target.value) })}
                              />
                            </label>
                            <label>
                              {kind === 'line' ? '最大线宽 (px)' : '最大半径 (px)'}
                              <input
                                type="number"
                                min="0.5"
                                max="36"
                                step="0.5"
                                value={style.maxSize ?? (kind === 'line' ? 7 : 16)}
                                onChange={(event) => set({ maxSize: Number(event.target.value) })}
                              />
                            </label>
                          </div>
                        )}
                      </div>
                    )}
                  </>
                )}
              </div>
            )}
          </section>

          {kind === 'line' && (
            <section className="control-section">
              <div className="control-title">
                <b>线符号参数</b>
                <span>道路 / 管网</span>
              </div>

              <div className="range-field">
                <div>
                  <span>
                    线宽{vectorMode === 'graduated' && style.graduatedSize ? '（分级线宽已接管）' : ''}
                  </span>
                  <span>{style.weight.toFixed(1)} px</span>
                </div>
                <input
                  className="full-range"
                  type="range"
                  min="0.5"
                  max="12"
                  step="0.5"
                  disabled={vectorMode === 'graduated' && Boolean(style.graduatedSize)}
                  value={style.weight}
                  onChange={(event) => set({ weight: Number(event.target.value) })}
                />
              </div>

              <div className="sub-label-row">
                <span>线型</span>
                <span>{DASH_OPTIONS.find((item) => item.value === (style.dashStyle || 'solid'))?.label}</span>
              </div>
              <DashPicker value={style.dashStyle} onChange={(dashStyle) => set({ dashStyle })} />

              <div className="sub-label-row">
                <span>线端样式</span>
                <span>{(style.lineCap || 'round') === 'round' ? '圆角' : '平角'}</span>
              </div>
              <div className="segmented">
                <button
                  type="button"
                  className={(style.lineCap || 'round') === 'round' ? 'active' : ''}
                  onClick={() => set({ lineCap: 'round' })}
                >
                  圆角
                </button>
                <button
                  type="button"
                  className={style.lineCap === 'butt' ? 'active' : ''}
                  onClick={() => set({ lineCap: 'butt' })}
                >
                  平角
                </button>
              </div>

              <div className="sub-card">
                <ToggleRow
                  label="道路双线外框 (Casing)"
                  hint="在道路底部绘制描边轮廓，提升路网层次"
                  checked={Boolean(style.roadCasing)}
                  onChange={(roadCasing) => set({ roadCasing })}
                />
                {style.roadCasing && (
                  <>
                    <div className="color-controls single-col">
                      <label>
                        <span>外框颜色</span>
                        <input
                          type="color"
                          value={style.casingColor || '#0b1220'}
                          onChange={(event) => set({ casingColor: event.target.value })}
                        />
                        <code>{style.casingColor || '#0b1220'}</code>
                      </label>
                    </div>
                    <div className="range-field">
                      <div>
                        <span>外框宽度</span>
                        <span>{(style.casingWidth ?? 2).toFixed(1)} px</span>
                      </div>
                      <input
                        className="full-range"
                        type="range"
                        min="0.5"
                        max="5"
                        step="0.5"
                        value={style.casingWidth ?? 2}
                        onChange={(event) => set({ casingWidth: Number(event.target.value) })}
                      />
                    </div>
                  </>
                )}
              </div>

              <div className="range-field">
                <div>
                  <span>整体透明度</span>
                  <span>{Math.round(style.opacity * 100)}%</span>
                </div>
                <input
                  className="full-range"
                  type="range"
                  min="0"
                  max="1"
                  step="0.05"
                  value={style.opacity}
                  onChange={(event) => set({ opacity: Number(event.target.value) })}
                />
              </div>
            </section>
          )}

          {kind === 'polygon' && (
            <section className="control-section">
              <div className="control-title">
                <b>面符号参数</b>
                <span>地块 / 区划</span>
              </div>

              <ToggleRow
                label="仅显示轮廓（空心面）"
                hint="关闭内部填充，仅保留边界线"
                checked={Boolean(style.hollowFill)}
                onChange={(hollowFill) => set({ hollowFill })}
              />

              {!style.hollowFill && (
                <div className="range-field">
                  <div>
                    <span>填充透明度</span>
                    <span>{Math.round((style.fillOpacity ?? 1) * 100)}%</span>
                  </div>
                  <input
                    className="full-range"
                    type="range"
                    min="0"
                    max="1"
                    step="0.05"
                    value={style.fillOpacity ?? 1}
                    onChange={(event) => set({ fillOpacity: Number(event.target.value) })}
                  />
                </div>
              )}

              <div className="range-field">
                <div>
                  <span>轮廓线宽</span>
                  <span>{(style.outlineWeight ?? 0).toFixed(1)} px</span>
                </div>
                <input
                  className="full-range"
                  type="range"
                  min="0"
                  max="8"
                  step="0.2"
                  value={style.outlineWeight ?? 0}
                  onChange={(event) => set({ outlineWeight: Number(event.target.value) })}
                />
              </div>

              <div className="sub-label-row">
                <span>轮廓线型</span>
                <span>{DASH_OPTIONS.find((item) => item.value === (style.dashStyle || 'solid'))?.label}</span>
              </div>
              <DashPicker value={style.dashStyle} onChange={(dashStyle) => set({ dashStyle })} />

              <div className="color-controls single-col">
                <label>
                  <span>轮廓线颜色</span>
                  <input
                    type="color"
                    value={style.outlineColor}
                    onChange={(event) => set({ outlineColor: event.target.value })}
                  />
                  <code>{style.outlineColor}</code>
                </label>
              </div>

              <div className="range-field">
                <div>
                  <span>整体透明度</span>
                  <span>{Math.round(style.opacity * 100)}%</span>
                </div>
                <input
                  className="full-range"
                  type="range"
                  min="0"
                  max="1"
                  step="0.05"
                  value={style.opacity}
                  onChange={(event) => set({ opacity: Number(event.target.value) })}
                />
              </div>
            </section>
          )}

          {kind === 'point' && (
            <section className="control-section">
              <div className="control-title">
                <b>点符号参数</b>
                <span>POI / 设施</span>
              </div>

              <div className="range-field">
                <div>
                  <span>
                    点半径{vectorMode === 'graduated' && style.graduatedSize ? '（分级点大小已接管）' : ''}
                  </span>
                  <span>{style.radius} px</span>
                </div>
                <input
                  className="full-range"
                  type="range"
                  min="2"
                  max="20"
                  step="0.5"
                  disabled={vectorMode === 'graduated' && Boolean(style.graduatedSize)}
                  value={style.radius}
                  onChange={(event) => set({ radius: Number(event.target.value) })}
                />
              </div>

              <div className="range-field">
                <div>
                  <span>轮廓线宽</span>
                  <span>{(style.outlineWeight ?? 1.5).toFixed(1)} px</span>
                </div>
                <input
                  className="full-range"
                  type="range"
                  min="0"
                  max="5"
                  step="0.5"
                  value={style.outlineWeight ?? 1.5}
                  onChange={(event) => set({ outlineWeight: Number(event.target.value) })}
                />
              </div>

              <div className="color-controls single-col">
                <label>
                  <span>轮廓颜色</span>
                  <input
                    type="color"
                    value={style.outlineColor}
                    onChange={(event) => set({ outlineColor: event.target.value })}
                  />
                  <code>{style.outlineColor}</code>
                </label>
              </div>

              <div className="range-field">
                <div>
                  <span>整体透明度</span>
                  <span>{Math.round(style.opacity * 100)}%</span>
                </div>
                <input
                  className="full-range"
                  type="range"
                  min="0"
                  max="1"
                  step="0.05"
                  value={style.opacity}
                  onChange={(event) => set({ opacity: Number(event.target.value) })}
                />
              </div>
            </section>
          )}
        </>
      ) : (
        <>
          <section className="control-section">
            <div className="control-title">
              <b>基础显示</b>
              <span>{Math.round(style.opacity * 100)}%</span>
            </div>
            <label className="range-row">
              <span>透明度</span>
              <input
                type="range"
                min="0"
                max="1"
                step="0.05"
                value={style.opacity}
                onChange={(event) => set({ opacity: Number(event.target.value) })}
              />
            </label>
          </section>

          <section className="control-section">
            <div className="control-title">
              <b>配色方案</b>
              <div className="ramp-title-tools">
                <span>{style.rampName}</span>
                <ReverseRampButton
                  reversed={isRampReversed}
                  onToggle={() => set({ reverseRamp: !isRampReversed })}
                />
              </div>
            </div>
            <ColorRamp
              value={style.rampName}
              reverse={isRampReversed}
              onChange={(rampName) => set({ rampName })}
            />
          </section>

          <section className="control-section">
            <div className="control-title">
              <b>渲染方式</b>
            </div>
            <div className="segmented">
              <button
                type="button"
                className={style.rasterMode === 'classified' ? 'active' : ''}
                onClick={() => set({ rasterMode: 'classified' })}
              >
                按数据分级
              </button>
              <button
                type="button"
                className={style.rasterMode === 'continuous' ? 'active' : ''}
                onClick={() => set({ rasterMode: 'continuous' })}
              >
                连续渐变
              </button>
            </div>
          </section>

          {style.rasterMode === 'classified' && (
            <section className="control-section">
              <div className="control-title">
                <b>分段规则</b>
                <span>{style.classes} 级</span>
              </div>
              <label className="field-label">
                分类方法
                <select
                  value={style.classify}
                  onChange={(event) => set({ classify: event.target.value as LayerStyle['classify'] })}
                >
                  <option value="quantile">分位数</option>
                  <option value="equal">等距</option>
                  <option value="manual">手动阈值</option>
                </select>
              </label>
              <input
                className="full-range"
                type="range"
                min="3"
                max="12"
                value={style.classes}
                onChange={(event) => set({ classes: Number(event.target.value) })}
              />
              {style.classify === 'manual' && (
                <label className="field-label manual-field">
                  阈值（逗号分隔）
                  <textarea
                    rows={3}
                    value={style.manualBreaks}
                    onChange={(event) => set({ manualBreaks: event.target.value })}
                    placeholder="20, 40, 60, 80, 100"
                  />
                </label>
              )}
            </section>
          )}

          <section className="control-section">
            <div className="control-title">
              <b>数值范围</b>
            </div>
            <div className="number-pair">
              <label>
                最小值
                <input
                  type="number"
                  value={style.min}
                  onChange={(event) => set({ min: Number(event.target.value) })}
                />
              </label>
              <label>
                最大值
                <input
                  type="number"
                  value={style.max}
                  onChange={(event) => set({ max: Number(event.target.value) })}
                />
              </label>
            </div>
          </section>
        </>
      )}

      <section className="control-section">
        <div className="control-title">
          <b>实时图例</b>
          <span>{dataset.type === 'raster' ? '像元值' : modeBadge}</span>
        </div>
        <Legend style={style} type={dataset.type} kind={kind} categories={categories} />
      </section>

      <div className="style-actions">
        <button type="button" className="secondary-button" onClick={handleReset}>
          <RotateCcw size={15} />
          恢复默认
        </button>
        <button type="button" className="primary-button" onClick={() => void save()}>
          <Save size={15} />
          保存样式
        </button>
      </div>
    </div>
  )
}

import { useState } from 'react'
import { ChevronDown, ChevronUp, Eye, EyeOff, RotateCcw, Type } from 'lucide-react'
import {
  VIZ_FONT_FAMILIES,
  VIZ_FONT_MIN_PX,
  type KGEdgeLabelMode,
  type VizFontFamilyKey,
  type VizFontWeightKey,
  type VizHaloMode,
  type VizLabelLayerStyle,
  type VizTypographyPrefs,
} from '../lib/vizTypography'

export type VizTypographyScope = 'kg' | 'cooc' | 'chord'

interface LayerRowSpec {
  id: string
  label: string
  hint?: string
  dotColor: string
  min?: number
  max?: number
  value: VizLabelLayerStyle
  onChange: (patch: Partial<VizLabelLayerStyle>) => void
}

interface Props {
  scope: VizTypographyScope
  prefs: VizTypographyPrefs
  onUpdate: (
    patch: Partial<VizTypographyPrefs> | ((prev: VizTypographyPrefs) => VizTypographyPrefs),
  ) => void
  onScaleBase: (nextBaseSize: number) => void
  onReset: () => void
  defaultOpen?: boolean
}

export function VizTypographyPanel({
  scope,
  prefs,
  onUpdate,
  onScaleBase,
  onReset,
  defaultOpen = true,
}: Props) {
  const [open, setOpen] = useState(defaultOpen)

  const layerRows: LayerRowSpec[] =
    scope === 'kg'
      ? [
          {
            id: 'kg-cluster',
            label: '大聚类标题',
            hint: 'Louvain 社区名称胶囊',
            dotColor: '#38bdf8',
            min: 5,
            max: 20,
            value: prefs.kg.cluster,
            onChange: (patch) =>
              onUpdate((prev) => ({ ...prev, kg: { ...prev.kg, cluster: { ...prev.kg.cluster, ...patch } } })),
          },
          {
            id: 'kg-hub',
            label: '核心 / 枢纽节点',
            hint: 'Core 核心实体与高亮节点',
            dotColor: '#e05263',
            min: VIZ_FONT_MIN_PX,
            max: 19,
            value: prefs.kg.hubNode,
            onChange: (patch) =>
              onUpdate((prev) => ({ ...prev, kg: { ...prev.kg, hubNode: { ...prev.kg.hubNode, ...patch } } })),
          },
          {
            id: 'kg-leaf',
            label: '普通 / 小节点',
            hint: '次核心与外围实体名',
            dotColor: '#10b981',
            min: VIZ_FONT_MIN_PX,
            max: 17,
            value: prefs.kg.leafNode,
            onChange: (patch) =>
              onUpdate((prev) => ({ ...prev, kg: { ...prev.kg, leafNode: { ...prev.kg.leafNode, ...patch } } })),
          },
          {
            id: 'kg-edge',
            label: '联系 / 关系文字',
            hint: '实体间连线关系标注',
            dotColor: '#f59e0b',
            min: VIZ_FONT_MIN_PX,
            max: 15,
            value: {
              ...prefs.kg.edge,
              visible: prefs.kg.edge.visible && prefs.kg.edgeMode !== 'off',
            },
            onChange: (patch) =>
              onUpdate((prev) => {
                const nextVisible = patch.visible ?? prev.kg.edge.visible
                const nextEdgeMode: KGEdgeLabelMode =
                  patch.visible === false
                    ? 'off'
                    : patch.visible === true && prev.kg.edgeMode === 'off'
                      ? 'auto'
                      : prev.kg.edgeMode
                return {
                  ...prev,
                  kg: {
                    ...prev.kg,
                    edgeMode: nextEdgeMode,
                    edge: { ...prev.kg.edge, ...patch, visible: nextVisible },
                  },
                }
              }),
          },
        ]
      : scope === 'cooc'
        ? [
            {
              id: 'cooc-core',
              label: '核心层 Core',
              hint: '内环红圈核心主题',
              dotColor: '#d94854',
              min: VIZ_FONT_MIN_PX,
              max: 19,
              value: prefs.cooc.core,
              onChange: (patch) =>
                onUpdate((prev) => ({ ...prev, cooc: { ...prev.cooc, core: { ...prev.cooc.core, ...patch } } })),
            },
            {
              id: 'cooc-semicore',
              label: '次核心 Semicore',
              hint: '二环黄绿圈主题',
              dotColor: '#b5be42',
              min: VIZ_FONT_MIN_PX,
              max: 17,
              value: prefs.cooc.semicore,
              onChange: (patch) =>
                onUpdate((prev) => ({
                  ...prev,
                  cooc: { ...prev.cooc, semicore: { ...prev.cooc.semicore, ...patch } },
                })),
            },
            {
              id: 'cooc-semiperiph',
              label: '半边缘 Semiperiphery',
              hint: '三环绿圈主题',
              dotColor: '#4ea864',
              min: VIZ_FONT_MIN_PX,
              max: 16,
              value: prefs.cooc.semiperiphery,
              onChange: (patch) =>
                onUpdate((prev) => ({
                  ...prev,
                  cooc: { ...prev.cooc, semiperiphery: { ...prev.cooc.semiperiphery, ...patch } },
                })),
            },
            {
              id: 'cooc-periph',
              label: '边缘层 Periphery',
              hint: '最外环蓝圈主题',
              dotColor: '#4d94c4',
              min: VIZ_FONT_MIN_PX,
              max: 15,
              value: prefs.cooc.periphery,
              onChange: (patch) =>
                onUpdate((prev) => ({
                  ...prev,
                  cooc: { ...prev.cooc, periphery: { ...prev.cooc.periphery, ...patch } },
                })),
            },
            {
              id: 'cooc-title',
              label: '图题与四层图例',
              hint: '左上标题副题与左下角图例',
              dotColor: '#64748b',
              min: 8,
              max: 22,
              value: prefs.cooc.title,
              onChange: (patch) =>
                onUpdate((prev) => ({ ...prev, cooc: { ...prev.cooc, title: { ...prev.cooc.title, ...patch } } })),
            },
          ]
        : [
            {
              id: 'chord-title',
              label: '大主题 / 子图标题',
              hint: '各主题卡片及导出总图题',
              dotColor: '#6366f1',
              min: 6,
              max: 20,
              value: prefs.chord.topicTitle,
              onChange: (patch) =>
                onUpdate((prev) => ({
                  ...prev,
                  chord: { ...prev.chord, topicTitle: { ...prev.chord.topicTitle, ...patch } },
                })),
            },
            {
              id: 'chord-core',
              label: '核心高权特征词',
              hint: '各主题权重前 40% 词条',
              dotColor: '#d94854',
              min: VIZ_FONT_MIN_PX,
              max: 18,
              value: prefs.chord.coreTerm,
              onChange: (patch) =>
                onUpdate((prev) => ({
                  ...prev,
                  chord: { ...prev.chord, coreTerm: { ...prev.chord.coreTerm, ...patch } },
                })),
            },
            {
              id: 'chord-minor',
              label: '次级 / 外围特征词',
              hint: '其余中低权重环带词条',
              dotColor: '#4ea864',
              min: VIZ_FONT_MIN_PX,
              max: 16,
              value: prefs.chord.minorTerm,
              onChange: (patch) =>
                onUpdate((prev) => ({
                  ...prev,
                  chord: { ...prev.chord, minorTerm: { ...prev.chord.minorTerm, ...patch } },
                })),
            },
            {
              id: 'chord-ribbon',
              label: '弦带共现数值',
              hint: '强共现弦上的共现次数/余弦',
              dotColor: '#f59e0b',
              min: VIZ_FONT_MIN_PX,
              max: 14,
              value: prefs.chord.ribbonMetric,
              onChange: (patch) =>
                onUpdate((prev) => ({
                  ...prev,
                  chord: { ...prev.chord, ribbonMetric: { ...prev.chord.ribbonMetric, ...patch } },
                })),
            },
          ]

  return (
    <section className="kg-side-block viz-typo-panel" aria-label="字体与分层标签设置">
      <div className="viz-typo-head">
        <button
          type="button"
          className="kg-collapse-head viz-typo-collapse"
          onClick={() => setOpen((v) => !v)}
        >
          <span>
            <Type size={12} />
            字体与分层标签
          </span>
          {open ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
        </button>
        <div className="viz-typo-head-actions">
          <button
            type="button"
            className={`viz-typo-icon-btn ${prefs.masterVisible ? 'active' : ''}`}
            title={prefs.masterVisible ? '一键隐藏全部文字' : '一键显示全部文字'}
            onClick={() => onUpdate({ masterVisible: !prefs.masterVisible })}
          >
            {prefs.masterVisible ? <Eye size={12} /> : <EyeOff size={12} />}
          </button>
          <button
            type="button"
            className="viz-typo-icon-btn"
            title="恢复默认分层字号与显隐"
            onClick={onReset}
          >
            <RotateCcw size={11} />
          </button>
        </div>
      </div>

      {open && (
        <div className="kg-tuning-body viz-typo-body">
          <label className="chord-field">
            <span>全局字体（图谱 / 共现 / 弦图同步）</span>
            <select
              value={prefs.fontFamily}
              onChange={(e) => onUpdate({ fontFamily: e.target.value as VizFontFamilyKey })}
            >
              {(Object.keys(VIZ_FONT_FAMILIES) as VizFontFamilyKey[]).map((fk) => (
                <option key={fk} value={fk}>
                  {VIZ_FONT_FAMILIES[fk].label}
                </option>
              ))}
            </select>
          </label>

          <div className="viz-typo-two-col">
            <label className="chord-field">
              <span>字重</span>
              <select
                value={prefs.fontWeight}
                onChange={(e) => onUpdate({ fontWeight: e.target.value as VizFontWeightKey })}
              >
                <option value="light">细体 (300)</option>
                <option value="normal">常规 (400)</option>
                <option value="medium">适中 (500)</option>
                <option value="semibold">半粗 (600)</option>
                <option value="bold">加粗 (700)</option>
              </select>
            </label>

            <label className="chord-field">
              <span>防遮挡底衬</span>
              <select
                value={prefs.haloMode}
                onChange={(e) => onUpdate({ haloMode: e.target.value as VizHaloMode })}
              >
                <option value="soft">清晰描边</option>
                <option value="pill">胶囊白底</option>
                <option value="none">纯字无底</option>
              </select>
            </label>
          </div>

          <label className="kg-slider-row">
            <div>
              <span>全局字号联动缩放</span>
              <b>{prefs.fontSize.toFixed(1)} px</b>
            </div>
            <input
              type="range"
              min={VIZ_FONT_MIN_PX}
              max={18}
              step={0.5}
              value={prefs.fontSize}
              onChange={(e) => onScaleBase(Number(e.target.value))}
            />
          </label>

          {!prefs.masterVisible && (
            <div className="viz-typo-muted-banner">
              当前已开启「隐藏全部文字」，点击右上角眼睛图标恢复显示
            </div>
          )}

          <div className="viz-typo-layers" aria-label="分层标签显隐与字号">
            <div className="viz-typo-layers-title">
              <span>分层显隐与独立字号</span>
              <em>可低至 4.5px 或关闭</em>
            </div>

            {layerRows.map((row) => {
              const effectiveVisible = prefs.masterVisible && row.value.visible
              return (
                <div
                  key={row.id}
                  className={`viz-typo-layer-row ${effectiveVisible ? '' : 'is-hidden'}`}
                >
                  <div className="viz-typo-layer-top">
                    <button
                      type="button"
                      className={`viz-typo-eye ${row.value.visible ? 'is-on' : ''}`}
                      title={row.value.visible ? `隐藏「${row.label}」` : `显示「${row.label}」`}
                      onClick={() => row.onChange({ visible: !row.value.visible })}
                    >
                      {row.value.visible ? <Eye size={11} /> : <EyeOff size={11} />}
                    </button>
                    <i className="viz-typo-dot" style={{ background: row.dotColor }} />
                    <span className="viz-typo-layer-name" title={row.hint}>
                      {row.label}
                    </span>
                    <b className="viz-typo-layer-val">
                      {effectiveVisible ? `${row.value.size.toFixed(1)}px` : '已隐藏'}
                    </b>
                  </div>

                  {row.value.visible && (
                    <input
                      type="range"
                      className="viz-typo-range"
                      min={row.min ?? VIZ_FONT_MIN_PX}
                      max={row.max ?? 18}
                      step={0.5}
                      value={row.value.size}
                      disabled={!prefs.masterVisible}
                      onChange={(e) => row.onChange({ size: Number(e.target.value) })}
                    />
                  )}

                  {scope === 'kg' && row.id === 'kg-edge' && (
                    <div className="viz-typo-edge-modes" role="group" aria-label="连线关系标签显示策略">
                      {(
                        [
                          ['auto', '聚焦显示'],
                          ['always', '常显防重叠'],
                          ['off', '隐藏'],
                        ] as const
                      ).map(([modeKey, modeLabel]) => (
                        <button
                          key={modeKey}
                          type="button"
                          className={prefs.kg.edgeMode === modeKey ? 'active' : ''}
                          onClick={() =>
                            onUpdate((prev) => ({
                              ...prev,
                              kg: {
                                ...prev.kg,
                                edgeMode: modeKey,
                                edge: { ...prev.kg.edge, visible: modeKey !== 'off' },
                              },
                            }))
                          }
                        >
                          {modeLabel}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              )
            })}
          </div>
        </div>
      )}
    </section>
  )
}

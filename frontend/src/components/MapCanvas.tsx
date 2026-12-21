import { bbox as turfBbox } from '@turf/turf'
import type { FeatureCollection, Geometry } from 'geojson'
import L from 'leaflet'
import 'leaflet/dist/leaflet.css'
import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from 'react'
import { useAppStore } from '../store'
import type { Bounds, Dataset, IdentifyResult, LayerStyle } from '../types'
import { api } from '../lib/api'
import { identifyAdmin, loadAdminBoundaries } from '../lib/adminCache'
import {
  gcj02ToWgs84,
  wgs84ToGcj02,
  transformBoundsWgs84ToGcj02,
  transformGeoJsonWgs84ToGcj02,
  type BasemapCrs,
} from '../lib/coordTransform'
import { localRepository } from '../lib/localRepository'
import {
  geometryKind,
  rasterPreviewImage,
  styleVector,
  type BrowserRaster,
  type GeometryKind,
} from '../lib/mapStyles'

export interface MapCanvasHandle {
  zoomToDataset: (dataset: Dataset) => void
  zoomToBounds: (bounds: Bounds) => void
  getMapContext: () => Record<string, unknown>
  clearIdentify: () => void
}

type RuntimeLayer = {
  layer: L.Layer
  casingLayer?: L.GeoJSON
  vectorData?: FeatureCollection
  detectedKind?: GeometryKind
  rasterLayer?: L.ImageOverlay
  rasterData?: BrowserRaster
  rawBounds?: Bounds
  lastStyle?: LayerStyle
  styleFn?: L.StyleFunction
}

type SelectedFeatureState = {
  datasetId: string
  geoLayer: L.GeoJSON
  featureLayer: L.Path
}

function getBasemapCrs(name: string): BasemapCrs {
  return name.includes('高德') ? 'gcj02' : 'wgs84'
}

function escapeHtml(value: unknown) {
  return String(value ?? '').replace(
    /[&<>"']/g,
    (char) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[char] || char,
  )
}

function popupFor(name: string, properties: Record<string, unknown> | null | undefined) {
  const rows = Object.entries(properties || {})
    .slice(0, 60)
    .map(([key, value]) => `<div class="feature-row"><b>${escapeHtml(key)}</b><span>${escapeHtml(value)}</span></div>`)
    .join('')
  return `<div class="feature-popup"><div class="feature-title">${escapeHtml(name)}</div>${rows || '<div class="muted">无属性</div>'}</div>`
}

function intersects(bounds: Dataset['bounds'], box: [number, number, number, number]) {
  return !!bounds && bounds.west <= box[2] && bounds.east >= box[0] && bounds.south <= box[3] && bounds.north >= box[1]
}

function applyFeatureRestoredStyle(
  geoLayer: L.GeoJSON | null,
  featureLayer: L.Path,
  styleFn?: L.StyleFunction,
) {
  if (styleFn) {
    const feat = (featureLayer as L.Path & { feature?: GeoJSON.Feature }).feature
    featureLayer.setStyle(styleFn(feat))
    return
  }
  geoLayer?.resetStyle(featureLayer)
}

function attachFeatureInteractions(
  datasetId: string,
  getGeoLayer: () => L.GeoJSON | null,
  getStyleFn: () => L.StyleFunction | undefined,
  featureLayer: L.Layer,
  selectedRef: { current: SelectedFeatureState | null },
  onSelectFeature: (next: SelectedFeatureState) => void,
) {
  if (!(featureLayer instanceof L.Path)) return
  featureLayer.on('mouseover', () => {
    if (selectedRef.current?.featureLayer === featureLayer) return
    const currentWeight = typeof featureLayer.options.weight === 'number' ? featureLayer.options.weight : 1
    const currentFillOpacity =
      typeof featureLayer.options.fillOpacity === 'number' ? featureLayer.options.fillOpacity : 0.8
    featureLayer.setStyle({
      stroke: true,
      weight: Math.min(5, Math.max(2, currentWeight + 1.5)),
      color: '#0f172a',
      fillOpacity: featureLayer.options.fill === false ? 0 : Math.min(0.95, currentFillOpacity + 0.12),
    })
    featureLayer.bringToFront()
  })
  featureLayer.on('mouseout', () => {
    if (selectedRef.current?.featureLayer === featureLayer) return
    applyFeatureRestoredStyle(getGeoLayer(), featureLayer, getStyleFn())
  })
  featureLayer.on('click', (event: L.LeafletMouseEvent) => {
    L.DomEvent.stopPropagation(event)
    const geo = getGeoLayer()
    if (!geo) return
    const el = featureLayer.getElement?.()
    if (el && 'blur' in el && typeof el.blur === 'function') {
      el.blur()
    }
    onSelectFeature({ datasetId, geoLayer: geo, featureLayer })
  })
}

export const MapCanvas = forwardRef<MapCanvasHandle>(function MapCanvas(_, ref) {
  const containerRef = useRef<HTMLDivElement>(null)
  const mapRef = useRef<L.Map | null>(null)
  const [position, setPosition] = useState('')
  const [tilesMissing, setTilesMissing] = useState(false)
  const basemap = useAppStore(state => state.basemapInfo)
  const runtimeRef = useRef(new Map<string, RuntimeLayer>())
  const loadingRef = useRef(new Set<string>())
  const adminLayerRef = useRef<L.GeoJSON | null>(null)
  const identifyRegionWgs84Ref = useRef<Geometry | null>(null)
  const selectedFeatureRef = useRef<SelectedFeatureState | null>(null)
  const basemapCrsRef = useRef<BasemapCrs>('gcj02')

  const clearSelectedFeature = () => {
    const prev = selectedFeatureRef.current
    if (!prev) return
    selectedFeatureRef.current = null
    const rt = runtimeRef.current.get(prev.datasetId)
    applyFeatureRestoredStyle(prev.geoLayer, prev.featureLayer, rt?.styleFn)
  }

  const selectFeature = (next: SelectedFeatureState) => {
    const prev = selectedFeatureRef.current
    if (prev && prev.featureLayer !== next.featureLayer) {
      const prevRt = runtimeRef.current.get(prev.datasetId)
      applyFeatureRestoredStyle(prev.geoLayer, prev.featureLayer, prevRt?.styleFn)
    }
    if (adminLayerRef.current) {
      adminLayerRef.current.remove()
      adminLayerRef.current = null
      identifyRegionWgs84Ref.current = null
      setIdentify(null)
    }
    selectedFeatureRef.current = next
    const curRt = runtimeRef.current.get(next.datasetId)
    applyFeatureRestoredStyle(next.geoLayer, next.featureLayer, curRt?.styleFn)
    const baseWeight = typeof next.featureLayer.options.weight === 'number' ? next.featureLayer.options.weight : 1
    const baseFillOpacity =
      typeof next.featureLayer.options.fillOpacity === 'number' ? next.featureLayer.options.fillOpacity : 0.78
    next.featureLayer.setStyle({
      stroke: true,
      weight: Math.min(6, Math.max(2.5, baseWeight + 1.8)),
      color: '#d97706',
      fillOpacity: next.featureLayer.options.fill === false ? 0 : Math.min(0.95, baseFillOpacity + 0.14),
    })
    next.featureLayer.bringToFront()
  }
  const basemapNameRef = useRef<string>('高德路网')
  const layers = useAppStore((state) => state.layers)
  const datasets = useAppStore((state) => state.datasets)
  const mode = useAppStore((state) => state.mode)
  const workspace = useAppStore((state) => state.workspace)
  const setIdentify = useAppStore((state) => state.setIdentify)
  const identify = useAppStore((state) => state.identify)
  const setLayerRuntimeState = useAppStore((state) => state.setLayerRuntimeState)
  const updateLayerStyle = useAppStore((state) => state.updateLayerStyle)
  const notify = useAppStore((state) => state.notify)

  useImperativeHandle(
    ref,
    () => ({
      zoomToDataset(dataset) {
        if (!dataset.bounds || !mapRef.current) return
        const b =
          basemapCrsRef.current === 'gcj02'
            ? transformBoundsWgs84ToGcj02(dataset.bounds)
            : dataset.bounds
        mapRef.current.fitBounds(
          [
            [b.south, b.west],
            [b.north, b.east],
          ],
          { padding: [42, 42] },
        )
      },
      zoomToBounds(bounds) {
        if (!mapRef.current) return
        const b = basemapCrsRef.current === 'gcj02' ? transformBoundsWgs84ToGcj02(bounds) : bounds
        mapRef.current.fitBounds(
          [
            [b.south, b.west],
            [b.north, b.east],
          ],
          { padding: [42, 42] },
        )
      },
      getMapContext() {
        const map = mapRef.current
        const state = useAppStore.getState()
        const loadedLayers = state.layers.map((item) => ({
          dataset_id: item.dataset.id,
          name: item.dataset.name,
          type: item.dataset.type,
          visible: item.visible,
          field: item.style.field,
          geometry_type: item.dataset.geometry_type,
          feature_count: item.dataset.feature_count,
          source_crs: item.dataset.source_crs,
          fields: item.dataset.fields?.slice(0, 50),
        }))
        if (!map) return { loaded_layers: loadedLayers }
        const rawCenter = map.getCenter()
        const rawB = map.getBounds()
        const [cLng, cLat] =
          basemapCrsRef.current === 'gcj02'
            ? gcj02ToWgs84(rawCenter.lng, rawCenter.lat)
            : [rawCenter.lng, rawCenter.lat]
        const [swLng, swLat] =
          basemapCrsRef.current === 'gcj02'
            ? gcj02ToWgs84(rawB.getWest(), rawB.getSouth())
            : [rawB.getWest(), rawB.getSouth()]
        const [neLng, neLat] =
          basemapCrsRef.current === 'gcj02'
            ? gcj02ToWgs84(rawB.getEast(), rawB.getNorth())
            : [rawB.getEast(), rawB.getNorth()]
        return {
          center: { lat: Number(cLat.toFixed(5)), lng: Number(cLng.toFixed(5)) },
          zoom: map.getZoom(),
          bbox: [
            Number(swLat.toFixed(5)),
            Number(swLng.toFixed(5)),
            Number(neLat.toFixed(5)),
            Number(neLng.toFixed(5)),
          ],
          basemap: basemapNameRef.current,
          basemap_crs: basemapCrsRef.current,
          loaded_layers: loadedLayers,
          active_layer_id: state.activeLayerId,
        }
      },
      clearIdentify() {
        clearSelectedFeature()
        adminLayerRef.current?.remove()
        adminLayerRef.current = null
        identifyRegionWgs84Ref.current = null
        mapRef.current?.closePopup()
        setIdentify(null)
      },
    }),
    [setIdentify],
  )

  useEffect(() => {
    if (identify) return
    adminLayerRef.current?.remove()
    adminLayerRef.current = null
    identifyRegionWgs84Ref.current = null
    mapRef.current?.closePopup()
  }, [identify])

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return
    const runtimeLayers = runtimeRef.current
    const loadingLayers = loadingRef.current
    const map = L.map(containerRef.current, {
      zoomControl: false,
      doubleClickZoom: false,
      minZoom: 3,
      worldCopyJump: true,
      preferCanvas: true,
    }).setView([39.3, 116.45], 7)
    mapRef.current = map
    const resize = new ResizeObserver(() => map.invalidateSize({ animate: false }))
    resize.observe(containerRef.current)
    const updateCenter = () => {
      const { lng, lat } = map.getCenter()
      const [x, y] = basemapCrsRef.current === 'gcj02' ? gcj02ToWgs84(lng, lat) : [lng, lat]
      setPosition(`${x.toFixed(5)}, ${y.toFixed(5)}  ·  Z${map.getZoom()}`)
    }
    map.on('moveend', updateCenter)
    updateCenter()

    const gaodeRoad = L.tileLayer(
      'https://webrd02.is.autonavi.com/appmaptile?lang=zh_cn&size=1&scale=1&style=8&x={x}&y={y}&z={z}',
      { attribution: '高德地图', maxZoom: 18 },
    )
    const gaodeSatellite = L.layerGroup([
      L.tileLayer('https://webst02.is.autonavi.com/appmaptile?style=6&x={x}&y={y}&z={z}', {
        attribution: '高德卫星',
        maxZoom: 18,
      }),
      L.tileLayer('https://webst02.is.autonavi.com/appmaptile?style=8&x={x}&y={y}&z={z}', { maxZoom: 18 }),
    ])
    const arcgisSatellite = L.tileLayer(
      'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
      { attribution: 'Esri', maxZoom: 19 },
    )
    const arcgisDarkGray = L.layerGroup([
      L.tileLayer(
        'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}',
        { attribution: 'Esri', maxZoom: 16 },
      ),
      L.tileLayer(
        'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}',
        { maxZoom: 16 },
      ),
    ])
    const arcgisLightGray = L.layerGroup([
      L.tileLayer(
        'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}',
        { attribution: 'Esri', maxZoom: 16 },
      ),
      L.tileLayer(
        'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}',
        { maxZoom: 16 },
      ),
    ])
    const arcgisTopo = L.tileLayer(
      'https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}',
      { attribution: 'Esri', maxZoom: 18 },
    )
    const osmTile = L.tileLayer(
      'https://tile.openstreetmap.org/{z}/{x}/{y}.png',
      { attribution: '© OpenStreetMap', maxZoom: 19 },
    )

    function monitorTiles(layer: L.Layer) {
      if (layer instanceof L.LayerGroup) layer.eachLayer(monitorTiles)
      if (!(layer instanceof L.TileLayer)) return
      let loaded = 0
      layer.on('loading', () => { loaded = 0 })
      layer.on('tileload', () => { loaded++ })
      layer.on('load', () => {
        if (map.hasLayer(layer)) setTilesMissing(loaded === 0)
      })
    }
    ;[gaodeRoad, gaodeSatellite, arcgisSatellite, arcgisDarkGray, arcgisLightGray, arcgisTopo,
      osmTile].forEach(monitorTiles)
    gaodeRoad.addTo(map)
    basemapNameRef.current = '高德路网'
    basemapCrsRef.current = 'gcj02'
    window.dispatchEvent(new CustomEvent('atlas:basemap-change', { detail: { name: '高德路网', crs: 'gcj02' } }))

    L.control
      .layers(
        {
          '高德路网': gaodeRoad,
          '高德卫星': gaodeSatellite,
          'ArcGIS 卫星': arcgisSatellite,
          'ArcGIS 深灰底图': arcgisDarkGray,
          'ArcGIS 浅灰底图': arcgisLightGray,
          'ArcGIS 地形': arcgisTopo,
          'OpenStreetMap': osmTile,
        },
        undefined,
        { position: 'bottomleft' },
      )
      .addTo(map)

    map.on('baselayerchange', (event: L.LayersControlEvent) => {
      const nextName = event.name
      const nextCrs = getBasemapCrs(nextName)
      basemapNameRef.current = nextName
      const center = map.getCenter()
      const previousCrs = basemapCrsRef.current
      basemapCrsRef.current = nextCrs
      if (previousCrs !== nextCrs) {
        const [lng, lat] = nextCrs === 'gcj02'
          ? wgs84ToGcj02(center.lng, center.lat) : gcj02ToWgs84(center.lng, center.lat)
        map.setView([lat, lng], map.getZoom(), { animate: false })
      }
      updateCenter()
      window.dispatchEvent(new CustomEvent('atlas:basemap-change', { detail: { name: nextName, crs: nextCrs } }))

      const storeLayers = useAppStore.getState().layers
      for (const item of storeLayers) {
        const runtime = runtimeLayers.get(item.dataset.id)
        if (!runtime) continue
        if (runtime.vectorData) {
          const displayData =
            nextCrs === 'gcj02' ? transformGeoJsonWgs84ToGcj02(runtime.vectorData) : runtime.vectorData
          const geoLayer = runtime.layer as L.GeoJSON
          geoLayer.clearLayers()
          geoLayer.addData(displayData)
          if (runtime.casingLayer) {
            runtime.casingLayer.clearLayers()
            runtime.casingLayer.addData(displayData)
          }
          const styled = styleVector(geoLayer, displayData, item.style, runtime.casingLayer)
          runtime.styleFn = styled.styleFn
          clearSelectedFeature()
        } else if (runtime.rasterLayer && runtime.rawBounds) {
          const b =
            nextCrs === 'gcj02' ? transformBoundsWgs84ToGcj02(runtime.rawBounds) : runtime.rawBounds
          runtime.rasterLayer.setBounds(
            L.latLngBounds([b.south, b.west], [b.north, b.east]),
          )
        }
      }

      if (adminLayerRef.current && identifyRegionWgs84Ref.current) {
        adminLayerRef.current.remove()
        const displayGeom =
          nextCrs === 'gcj02'
            ? transformGeoJsonWgs84ToGcj02(identifyRegionWgs84Ref.current)
            : identifyRegionWgs84Ref.current
        adminLayerRef.current = L.geoJSON(displayGeom, {
          pane: 'admin-selection',
          style: { color: '#ffcc66', weight: 3, fillColor: '#ffcc66', fillOpacity: 0.12, dashArray: '8 7' },
          interactive: false,
        }).addTo(map)
      }
    })
    L.control.zoom({ position: 'bottomright' }).addTo(map)
    L.control.scale({ imperial: false, position: 'bottomright' }).addTo(map)
    map.createPane('admin-selection')
    const pane = map.getPane('admin-selection')
    if (pane) {
      pane.style.zIndex = '620'
      pane.style.pointerEvents = 'none'
    }
    const resetMapSelection = () => {
      clearSelectedFeature()
      adminLayerRef.current?.remove()
      adminLayerRef.current = null
      identifyRegionWgs84Ref.current = null
      setIdentify(null)
      map.closePopup()
    }
    map.on('click', () => {
      resetMapSelection()
    })
    map.on('popupclose', () => {
      clearSelectedFeature()
    })
    map.on('contextmenu', (event) => {
      event.originalEvent.preventDefault()
      resetMapSelection()
    })
    void loadAdminBoundaries().catch(() => undefined)
    return () => {
      resize.disconnect()
      runtimeLayers.clear()
      loadingLayers.clear()
      map.remove()
      mapRef.current = null
    }
  }, [setIdentify])

  useEffect(() => {
    const map = mapRef.current
    if (!map) return
    let requestId = 0
    const onDoubleClick = async (event: L.LeafletMouseEvent) => {
      const request = ++requestId
      const rawLat = event.latlng.lat
      const rawLng = event.latlng.lng
      const [lng, lat] = basemapCrsRef.current === 'gcj02' ? gcj02ToWgs84(rawLng, rawLat) : [rawLng, rawLat]
      try {
        let result: IdentifyResult
        if (mode === 'shared' && workspace) {
          result = await api.identify(workspace.id, lng, lat)
          if (!result.region) {
            result.region = await identifyAdmin(lng, lat).catch(() => null)
          }
        } else {
          const region = await identifyAdmin(lng, lat).catch(() => null)
          const queryBox = region ? turfBbox(region.geometry) : [lng, lat, lng, lat]
          result = {
            region,
            datasets: datasets.filter((dataset) =>
              intersects(dataset.bounds, queryBox as [number, number, number, number]),
            ),
            point: { lat, lng },
          }
        }
        if (request !== requestId) return
        adminLayerRef.current?.remove()
        identifyRegionWgs84Ref.current = result.region?.geometry ?? null
        if (result.region?.geometry) {
          const displayGeom =
            basemapCrsRef.current === 'gcj02'
              ? transformGeoJsonWgs84ToGcj02(result.region.geometry)
              : result.region.geometry
          adminLayerRef.current = L.geoJSON(displayGeom, {
            pane: 'admin-selection',
            style: { color: '#ffcc66', weight: 3, fillColor: '#ffcc66', fillOpacity: 0.12, dashArray: '8 7' },
            interactive: false,
          }).addTo(map)
        }
        setIdentify(result)
      } catch (error) {
        notify({ type: 'error', message: error instanceof Error ? error.message : '空间识别失败' })
      }
    }
    const cancelIdentify = () => { requestId++ }
    map.on('contextmenu', cancelIdentify)
    map.on('dblclick', onDoubleClick)
    return () => {
      cancelIdentify()
      map.off('contextmenu', cancelIdentify)
      map.off('dblclick', onDoubleClick)
    }
  }, [datasets, mode, notify, setIdentify, workspace])

  useEffect(() => {
    const map = mapRef.current
    if (!map) return
    const wanted = new Set(layers.map((item) => item.dataset.id))
    for (const [id, runtime] of runtimeRef.current) {
      if (!wanted.has(id)) {
        runtime.casingLayer?.remove()
        runtime.layer.remove()
        runtimeRef.current.delete(id)
      }
    }

    for (const item of layers) {
      if (runtimeRef.current.has(item.dataset.id) || loadingRef.current.has(item.dataset.id)) continue
      loadingRef.current.add(item.dataset.id)
      setLayerRuntimeState(item.dataset.id, { loading: true, error: undefined })
      void (async () => {
        try {
          let payload: FeatureCollection | ArrayBuffer
          if (item.dataset.local) {
            const record = await localRepository.get(item.dataset.id)
            if (!record) throw new Error('本地数据已丢失')
            payload = record.preview
          } else {
            const response = await api.preview(item.dataset.id)
            payload =
              item.dataset.type === 'vector'
                ? ((await response.json()) as FeatureCollection)
                : await response.arrayBuffer()
          }
          const currentMap = mapRef.current
          const latest = useAppStore.getState().layers.find((layer) => layer.dataset.id === item.dataset.id)
          if (!currentMap || !latest) return
          if (item.dataset.type === 'vector') {
            const collection = payload as FeatureCollection
            const kind = geometryKind(collection)
            setLayerRuntimeState(item.dataset.id, { detectedKind: kind })

            let effectiveStyle = latest.style
            const savedStyle = item.dataset.style || {}
            const autoPatch: Partial<LayerStyle> = {}
            if (kind === 'line' && savedStyle.weight === undefined && latest.style.weight !== 0.5) {
              autoPatch.weight = 0.5
            }
            if (kind === 'polygon' && savedStyle.outlineWeight === undefined && (latest.style.outlineWeight ?? 0) !== 0) {
              autoPatch.outlineWeight = 0
            }
            if (Object.keys(autoPatch).length > 0) {
              effectiveStyle = { ...latest.style, ...autoPatch }
              updateLayerStyle(item.dataset.id, autoPatch)
            }

            const displayData =
              basemapCrsRef.current === 'gcj02' ? transformGeoJsonWgs84ToGcj02(collection) : collection

            let layerRef: L.GeoJSON | null = null
            const datasetId = item.dataset.id
            const layer = L.geoJSON(displayData, {
              pointToLayer: (_, latlng) => L.circleMarker(latlng, { radius: effectiveStyle.radius }),
              onEachFeature: (feature, featureLayer) => {
                featureLayer.bindPopup(popupFor(item.dataset.name, feature.properties as Record<string, unknown>))
                attachFeatureInteractions(
                  datasetId,
                  () => layerRef,
                  () => runtimeRef.current.get(datasetId)?.styleFn,
                  featureLayer,
                  selectedFeatureRef,
                  selectFeature,
                )
              },
            })
            layerRef = layer
            const casingLayer =
              kind === 'line' && effectiveStyle.roadCasing
                ? L.geoJSON(displayData, { interactive: false })
                : undefined
            const styled = styleVector(layer, displayData, effectiveStyle, casingLayer)
            if (latest.visible) {
              casingLayer?.addTo(currentMap)
              layer.addTo(currentMap)
            }
            runtimeRef.current.set(item.dataset.id, {
              layer,
              casingLayer,
              vectorData: collection,
              detectedKind: kind,
              lastStyle: effectiveStyle,
              styleFn: styled.styleFn,
            })
            if (JSON.stringify(styled.breaks) !== JSON.stringify(latest.style.breaks)) {
              updateLayerStyle(item.dataset.id, { breaks: styled.breaks })
            }
            setLayerRuntimeState(item.dataset.id, {
              loading: false,
              error: undefined,
              detectedKind: kind,
              categoryValues: styled.categories,
            })
          } else {
            const { default: parseGeoraster } = await import('georaster')
            const raster = (await parseGeoraster((payload as ArrayBuffer).slice(0))) as unknown as BrowserRaster
            const latestRaster = useAppStore.getState().layers.find((layer) => layer.dataset.id === item.dataset.id)
            if (mapRef.current !== currentMap || !latestRaster) return
            if (!item.dataset.bounds) throw new Error('栅格数据缺少地图范围')
            const rendered = rasterPreviewImage(raster, latestRaster.style, item.dataset.statistics)
            const displayBounds =
              basemapCrsRef.current === 'gcj02'
                ? transformBoundsWgs84ToGcj02(item.dataset.bounds)
                : item.dataset.bounds
            const bounds = L.latLngBounds(
              [displayBounds.south, displayBounds.west],
              [displayBounds.north, displayBounds.east],
            )
            const rasterLayer = L.imageOverlay(rendered.url, bounds, {
              opacity: latestRaster.style.opacity,
              interactive: false,
            })
            if (latestRaster.visible) rasterLayer.addTo(currentMap)
            runtimeRef.current.set(item.dataset.id, {
              layer: rasterLayer,
              rasterLayer,
              rasterData: raster,
              rawBounds: item.dataset.bounds,
              lastStyle: latestRaster.style,
            })
            if (JSON.stringify(rendered.breaks) !== JSON.stringify(latestRaster.style.breaks)) {
              updateLayerStyle(item.dataset.id, { breaks: rendered.breaks })
            }
            setLayerRuntimeState(item.dataset.id, { loading: false, error: undefined })
          }
          if (runtimeRef.current.size === 1 && item.dataset.bounds) {
            const b =
              basemapCrsRef.current === 'gcj02'
                ? transformBoundsWgs84ToGcj02(item.dataset.bounds)
                : item.dataset.bounds
            currentMap.fitBounds(
              [
                [b.south, b.west],
                [b.north, b.east],
              ],
              { padding: [48, 48] },
            )
          }
        } catch (error) {
          setLayerRuntimeState(item.dataset.id, {
            loading: false,
            error: error instanceof Error ? error.message : '渲染失败',
          })
        } finally {
          loadingRef.current.delete(item.dataset.id)
        }
      })()
    }
  }, [layers, setLayerRuntimeState, updateLayerStyle])

  useEffect(() => {
    const map = mapRef.current
    if (!map) return
    layers.forEach((item, index) => {
      const runtime = runtimeRef.current.get(item.dataset.id)
      if (!runtime) return

      if (runtime.vectorData) {
        const displayData =
          basemapCrsRef.current === 'gcj02'
            ? transformGeoJsonWgs84ToGcj02(runtime.vectorData)
            : runtime.vectorData
        const kind = runtime.detectedKind || geometryKind(runtime.vectorData)
        const needsCasing = kind === 'line' && Boolean(item.style.roadCasing)
        let casingCreated = false

        if (needsCasing && !runtime.casingLayer) {
          runtime.casingLayer = L.geoJSON(displayData, { interactive: false })
          casingCreated = true
        } else if (!needsCasing && runtime.casingLayer) {
          runtime.casingLayer.remove()
          runtime.casingLayer = undefined
        }

        if (item.visible) {
          if (runtime.casingLayer && !map.hasLayer(runtime.casingLayer)) runtime.casingLayer.addTo(map)
          if (!map.hasLayer(runtime.layer)) runtime.layer.addTo(map)
        } else {
          if (runtime.casingLayer && map.hasLayer(runtime.casingLayer)) runtime.casingLayer.remove()
          if (map.hasLayer(runtime.layer)) runtime.layer.remove()
        }

        if (runtime.lastStyle !== item.style || casingCreated) {
          const styled = styleVector(
            runtime.layer as L.GeoJSON,
            displayData,
            item.style,
            runtime.casingLayer,
          )
          runtime.styleFn = styled.styleFn
          if (selectedFeatureRef.current?.datasetId === item.dataset.id) {
            selectedFeatureRef.current = null
          }
          runtime.lastStyle = item.style
          if (JSON.stringify(styled.breaks) !== JSON.stringify(item.style.breaks)) {
            updateLayerStyle(item.dataset.id, { breaks: styled.breaks })
          }
          if (JSON.stringify(styled.categories) !== JSON.stringify(item.categoryValues || [])) {
            setLayerRuntimeState(item.dataset.id, { categoryValues: styled.categories })
          }
        }
      } else if (runtime.rasterLayer && runtime.rasterData) {
        if (item.visible && !map.hasLayer(runtime.layer)) runtime.layer.addTo(map)
        if (!item.visible && map.hasLayer(runtime.layer)) runtime.layer.remove()
        if (runtime.lastStyle !== item.style) {
          const rendered = rasterPreviewImage(runtime.rasterData, item.style, item.dataset.statistics)
          runtime.rasterLayer.setUrl(rendered.url)
          runtime.rasterLayer.setOpacity(item.style.opacity)
          runtime.lastStyle = item.style
          if (JSON.stringify(rendered.breaks) !== JSON.stringify(item.style.breaks)) {
            updateLayerStyle(item.dataset.id, { breaks: rendered.breaks })
          }
        }
        runtime.rasterLayer.setZIndex(200 + layers.length - index)
      }
    })

    ;[...layers].reverse().forEach((item) => {
      const runtime = runtimeRef.current.get(item.dataset.id)
      if (!runtime || !item.visible) return
      if (runtime.casingLayer && map.hasLayer(runtime.casingLayer)) {
        runtime.casingLayer.bringToFront()
      }
      if (runtime.vectorData && map.hasLayer(runtime.layer)) {
        ;(runtime.layer as L.GeoJSON).bringToFront?.()
      }
    })
  }, [layers, setLayerRuntimeState, updateLayerStyle])

  return <>
    <div ref={containerRef} className="map-canvas" aria-label="空间数据地图" />
    {tilesMissing && <div className="atlas-tile-warning" role="status">底图未加载，可在左下角切换底图</div>}
    <footer className="map-readout">
      <span>{basemap.name} · {basemap.crs === 'gcj02' ? 'GCJ-02' : 'WGS-84'}</span>
      <span>双击识别区域</span>
      <code title="中心点经纬度（WGS-84）和缩放级别">WGS-84 {position}</code>
    </footer>
  </>
})

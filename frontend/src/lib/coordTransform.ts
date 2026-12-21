import type { GeoJsonObject, Geometry } from 'geojson'
import type { Bounds } from '../types'

export type BasemapCrs = 'gcj02' | 'wgs84'

const PI = Math.PI
const K_AXIS = 6378245.0
const K_EE = 0.006693421622965943

function outOfChina(lng: number, lat: number): boolean {
  return lng < 72.004 || lng > 137.8347 || lat < 0.8293 || lat > 55.8271
}

function transformLat(x: number, y: number): number {
  let ret = -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * Math.sqrt(Math.abs(x))
  ret += ((20.0 * Math.sin(6.0 * x * PI) + 20.0 * Math.sin(2.0 * x * PI)) * 2.0) / 3.0
  ret += ((20.0 * Math.sin(y * PI) + 40.0 * Math.sin((y / 3.0) * PI)) * 2.0) / 3.0
  ret += ((160.0 * Math.sin((y / 12.0) * PI) + 320.0 * Math.sin((y * PI) / 30.0)) * 2.0) / 3.0
  return ret
}

function transformLng(x: number, y: number): number {
  let ret = 300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * Math.sqrt(Math.abs(x))
  ret += ((20.0 * Math.sin(6.0 * x * PI) + 20.0 * Math.sin(2.0 * x * PI)) * 2.0) / 3.0
  ret += ((20.0 * Math.sin(x * PI) + 40.0 * Math.sin((x / 3.0) * PI)) * 2.0) / 3.0
  ret += ((150.0 * Math.sin((x / 12.0) * PI) + 300.0 * Math.sin((x / 30.0) * PI)) * 2.0) / 3.0
  return ret
}

export function wgs84ToGcj02(lng: number, lat: number): [number, number] {
  if (outOfChina(lng, lat)) return [lng, lat]
  let dlat = transformLat(lng - 105.0, lat - 35.0)
  let dlng = transformLng(lng - 105.0, lat - 35.0)
  const radlat = (lat / 180.0) * PI
  let magic = Math.sin(radlat)
  magic = 1.0 - K_EE * magic * magic
  const sqrtmagic = Math.sqrt(magic)
  dlat = (dlat * 180.0) / (((K_AXIS * (1.0 - K_EE)) / (magic * sqrtmagic)) * PI)
  dlng = (dlng * 180.0) / ((K_AXIS / sqrtmagic) * Math.cos(radlat) * PI)
  return [lng + dlng, lat + dlat]
}

export function gcj02ToWgs84(lng: number, lat: number): [number, number] {
  if (outOfChina(lng, lat)) return [lng, lat]
  let wgsLng = lng
  let wgsLat = lat
  for (let i = 0; i < 3; i += 1) {
    const [gcjLng, gcjLat] = wgs84ToGcj02(wgsLng, wgsLat)
    wgsLng += lng - gcjLng
    wgsLat += lat - gcjLat
  }
  return [wgsLng, wgsLat]
}

function mapCoords(coords: unknown, fn: (lng: number, lat: number) => [number, number]): unknown {
  if (!Array.isArray(coords)) return coords
  if (coords.length >= 2 && typeof coords[0] === 'number' && typeof coords[1] === 'number') {
    const [nx, ny] = fn(coords[0], coords[1])
    return coords.length > 2 ? [nx, ny, ...coords.slice(2)] : [nx, ny]
  }
  return coords.map((item) => mapCoords(item, fn))
}

function mapGeometry(geom: Geometry, fn: (lng: number, lat: number) => [number, number]): Geometry {
  if (geom.type === 'GeometryCollection') {
    return {
      ...geom,
      geometries: geom.geometries.map((g) => mapGeometry(g, fn)),
    }
  }
  return {
    ...geom,
    coordinates: mapCoords(geom.coordinates, fn),
  } as Geometry
}

export function transformGeoJson<T extends GeoJsonObject>(
  geojson: T,
  fn: (lng: number, lat: number) => [number, number],
): T {
  if (geojson.type === 'FeatureCollection') {
    const fc = geojson as unknown as GeoJSON.FeatureCollection
    return {
      ...fc,
      features: fc.features.map((feat) => ({
        ...feat,
        geometry: feat.geometry ? mapGeometry(feat.geometry, fn) : feat.geometry,
      })),
    } as unknown as T
  }
  if (geojson.type === 'Feature') {
    const feat = geojson as unknown as GeoJSON.Feature
    return {
      ...feat,
      geometry: feat.geometry ? mapGeometry(feat.geometry, fn) : feat.geometry,
    } as unknown as T
  }
  return mapGeometry(geojson as unknown as Geometry, fn) as unknown as T
}

export function transformGeoJsonWgs84ToGcj02<T extends GeoJsonObject>(geojson: T): T {
  return transformGeoJson(geojson, wgs84ToGcj02)
}

export function transformGeoJsonGcj02ToWgs84<T extends GeoJsonObject>(geojson: T): T {
  return transformGeoJson(geojson, gcj02ToWgs84)
}

export function transformBoundsWgs84ToGcj02(bounds: Bounds): Bounds {
  const [west, south] = wgs84ToGcj02(bounds.west, bounds.south)
  const [east, north] = wgs84ToGcj02(bounds.east, bounds.north)
  return { west, south, east, north }
}

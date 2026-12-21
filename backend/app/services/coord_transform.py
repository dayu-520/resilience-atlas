"""GCJ-02 <-> WGS-84 coordinate transformation utilities for administrative boundaries and exports."""

from __future__ import annotations

import math
from typing import Any

_PI = math.pi
_K_AXIS = 6378245.0
_K_EE = 0.00669342162296594323


def _out_of_china(lng: float, lat: float) -> bool:
    return not (72.004 <= lng <= 137.8347 and 0.8293 <= lat <= 55.8271)


def _transform_lat(x: float, y: float) -> float:
    ret = -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * math.sqrt(abs(x))
    ret += (20.0 * math.sin(6.0 * x * _PI) + 20.0 * math.sin(2.0 * x * _PI)) * 2.0 / 3.0
    ret += (20.0 * math.sin(y * _PI) + 40.0 * math.sin(y / 3.0 * _PI)) * 2.0 / 3.0
    ret += (160.0 * math.sin(y / 12.0 * _PI) + 320.0 * math.sin(y * _PI / 30.0)) * 2.0 / 3.0
    return ret


def _transform_lng(x: float, y: float) -> float:
    ret = 300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * math.sqrt(abs(x))
    ret += (20.0 * math.sin(6.0 * x * _PI) + 20.0 * math.sin(2.0 * x * _PI)) * 2.0 / 3.0
    ret += (20.0 * math.sin(x * _PI) + 40.0 * math.sin(x / 3.0 * _PI)) * 2.0 / 3.0
    ret += (150.0 * math.sin(x / 12.0 * _PI) + 300.0 * math.sin(x / 30.0 * _PI)) * 2.0 / 3.0
    return ret


def wgs84_to_gcj02(lng: float, lat: float) -> tuple[float, float]:
    if _out_of_china(lng, lat):
        return lng, lat
    dlat = _transform_lat(lng - 105.0, lat - 35.0)
    dlng = _transform_lng(lng - 105.0, lat - 35.0)
    radlat = lat / 180.0 * _PI
    magic = math.sin(radlat)
    magic = 1.0 - _K_EE * magic * magic
    sqrtmagic = math.sqrt(magic)
    dlat = (dlat * 180.0) / ((_K_AXIS * (1.0 - _K_EE)) / (magic * sqrtmagic) * _PI)
    dlng = (dlng * 180.0) / (_K_AXIS / sqrtmagic * math.cos(radlat) * _PI)
    return lng + dlng, lat + dlat


def gcj02_to_wgs84(lng: float, lat: float) -> tuple[float, float]:
    """High-precision iterative GCJ-02 -> WGS-84 inverse transform (sub-meter accuracy)."""
    if _out_of_china(lng, lat):
        return lng, lat
    wgs_lng, wgs_lat = lng, lat
    for _ in range(3):
        gcj_lng, gcj_lat = wgs84_to_gcj02(wgs_lng, wgs_lat)
        wgs_lng += lng - gcj_lng
        wgs_lat += lat - gcj_lat
    return wgs_lng, wgs_lat


def _transform_coords_gcj02_to_wgs84(coords: Any) -> Any:
    if not isinstance(coords, list):
        return coords
    if coords and isinstance(coords[0], (int, float)):
        lng, lat = gcj02_to_wgs84(float(coords[0]), float(coords[1]))
        if len(coords) > 2:
            return [lng, lat, *coords[2:]]
        return [lng, lat]
    return [_transform_coords_gcj02_to_wgs84(item) for item in coords]


def _transform_geometry_gcj02_to_wgs84(geom: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(geom, dict):
        return geom
    gtype = geom.get("type")
    if gtype == "GeometryCollection":
        return {
            "type": "GeometryCollection",
            "geometries": [_transform_geometry_gcj02_to_wgs84(g) for g in (geom.get("geometries") or [])],
        }
    if "coordinates" in geom:
        return {**geom, "coordinates": _transform_coords_gcj02_to_wgs84(geom["coordinates"])}
    return geom

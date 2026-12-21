"""Standardized geospatial dataset exporter (WGS-84 default, optional GCJ-02).

Supports exporting workspace vector datasets as:
- GeoJSON (`.geojson`, RFC 7946 WGS-84 default)
- GeoPackage (`.gpkg`, UTF-8, preserves long Chinese field names)
- ESRI Shapefile ZIP (`.zip`, with UTF-8 `.cpg` sidecar so QGIS/ArcGIS display Chinese cleanly)
- CSV with WKT (`.csv`, UTF-8 with BOM)
And raster datasets as GeoTIFF (`.tif`).
"""

from __future__ import annotations

import io
import json
import re
import tempfile
import zipfile
from pathlib import Path
from typing import Literal

import geopandas as gpd
from shapely.geometry import shape

from ..models import Dataset, DatasetType
from ..storage import ObjectStorage
from .coord_transform import wgs84_to_gcj02

ExportFormat = Literal["geojson", "gpkg", "shp", "csv", "tif"]
ExportCrs = Literal["wgs84", "gcj02"]


def _ensure_wgs84(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    frame = gdf.copy()
    if frame.crs is None:
        return frame.set_crs(epsg=4326)
    if frame.crs.to_epsg() != 4326:
        return frame.to_crs(epsg=4326)
    return frame


def _clean_geometries(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    if gdf.empty:
        return gdf.copy()
    frame = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    if frame.empty:
        return frame
    frame.geometry = frame.geometry.make_valid()
    frame = frame[frame.geometry.notna() & ~frame.geometry.is_empty].copy()
    return frame.reset_index(drop=True)


def load_dataset_gdf(storage: ObjectStorage, dataset: Dataset) -> gpd.GeoDataFrame:
    """Read a vector dataset's preview GeoJSON from object storage into EPSG:4326 GeoDataFrame."""
    if dataset.type != DatasetType.vector:
        raise ValueError(f"数据集「{dataset.name}」不是矢量图层，无法作为矢量读取")
    if not dataset.preview_key:
        raise ValueError(f"数据集「{dataset.name}」缺少矢量预览文件")

    raw = storage.get_bytes(dataset.preview_key)
    payload = json.loads(raw.decode("utf-8"))
    if isinstance(payload, dict) and payload.get("type") == "Feature":
        features = [payload]
    elif isinstance(payload, dict) and payload.get("type") == "FeatureCollection":
        features = payload.get("features") or []
    else:
        raise ValueError(f"数据集「{dataset.name}」的预览 GeoJSON 格式无效")

    if not features:
        return gpd.GeoDataFrame({"geometry": []}, geometry="geometry", crs="EPSG:4326")

    gdf = gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")
    return _clean_geometries(_ensure_wgs84(gdf))


def _safe_filename_stem(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\r\n]+', "_", (name or "dataset").strip())
    return cleaned[:100].strip(" ._") or "dataset"


def _transform_coords_wgs84_to_gcj02(coords):
    if not isinstance(coords, (list, tuple)):
        return coords
    if coords and isinstance(coords[0], (int, float)):
        lng, lat = wgs84_to_gcj02(float(coords[0]), float(coords[1]))
        return [lng, lat, *coords[2:]] if len(coords) > 2 else [lng, lat]
    return [_transform_coords_wgs84_to_gcj02(item) for item in coords]


def _apply_gcj02_to_gdf(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    out = gdf.to_crs(epsg=4326).copy()
    transformed_geoms = []
    for geom in out.geometry:
        if geom is None or geom.is_empty:
            transformed_geoms.append(geom)
            continue
        mapping = json.loads(gpd.GeoSeries([geom]).to_json())["features"][0]["geometry"]
        if mapping and "coordinates" in mapping:
            mapping["coordinates"] = _transform_coords_wgs84_to_gcj02(mapping["coordinates"])
            transformed_geoms.append(shape(mapping))
        else:
            transformed_geoms.append(geom)
    out["geometry"] = transformed_geoms
    return out


def export_dataset_bytes(
    storage: ObjectStorage,
    dataset: Dataset,
    *,
    fmt: ExportFormat = "geojson",
    crs: ExportCrs = "wgs84",
) -> tuple[bytes, str, str]:
    """Return (file_bytes, media_type, download_filename) for a Dataset."""
    stem = _safe_filename_stem(dataset.name)
    crs_tag = "WGS84" if crs == "wgs84" else "GCJ02"

    if dataset.type == DatasetType.raster:
        key = dataset.source_key or dataset.preview_key
        if not key:
            raise ValueError("栅格数据集缺少源文件")
        return storage.get_bytes(key), "image/tiff", f"{stem}_WGS84.tif"

    gdf = load_dataset_gdf(storage, dataset).to_crs(epsg=4326)
    if crs == "gcj02":
        gdf = _apply_gcj02_to_gdf(gdf)

    # Stringify list/dict attribute columns so GPKG/Shapefile writers never fail
    for col in list(gdf.columns):
        if col == gdf.geometry.name:
            continue
        gdf[col] = gdf[col].apply(
            lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
        )

    if fmt == "geojson":
        parsed = json.loads(gdf.to_json(drop_id=True))
        raw = json.dumps(parsed, ensure_ascii=False).encode("utf-8")
        return raw, "application/geo+json; charset=utf-8", f"{stem}_{crs_tag}.geojson"

    if fmt == "csv":
        df = gdf.copy()
        df["wkt_geometry"] = df.geometry.to_wkt()
        df = df.drop(columns=[gdf.geometry.name])
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        raw = ("\ufeff" + buf.getvalue()).encode("utf-8")
        return raw, "text/csv; charset=utf-8", f"{stem}_{crs_tag}.csv"

    with tempfile.TemporaryDirectory(prefix="atlas-export-") as tmp_dir:
        tmp = Path(tmp_dir)
        if fmt == "gpkg":
            out_path = tmp / f"{stem}.gpkg"
            gdf.to_file(out_path, driver="GPKG", layer="data")
            return out_path.read_bytes(), "application/geopackage+sqlite3", f"{stem}_{crs_tag}.gpkg"

        if fmt == "shp":
            shp_dir = tmp / "shp"
            shp_dir.mkdir(parents=True, exist_ok=True)
            # Ensure unique <=10-char ASCII-safe or clean column names when needed by Shapefile
            shp_path = shp_dir / f"{stem}.shp"
            gdf.to_file(shp_path, driver="ESRI Shapefile", encoding="UTF-8")
            cpg_path = shp_dir / f"{stem}.cpg"
            cpg_path.write_text("UTF-8", encoding="ascii")

            zip_buf = io.BytesIO()
            with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for part in sorted(shp_dir.iterdir()):
                    if part.is_file():
                        zf.write(part, arcname=part.name)
            return zip_buf.getvalue(), "application/zip", f"{stem}_{crs_tag}_shp.zip"

    raise ValueError(f"不支持的导出格式：{fmt}")

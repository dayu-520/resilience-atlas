"""Download and import Beijing/Tianjin/Hebei administrative boundaries in strict WGS-84.

Aliyun DataV returns GCJ-02 coordinates; this script converts both geometry and
center coordinates to strict WGS-84 (EPSG:4326) before persisting to PostGIS.

Run inside the API container:
    docker compose exec api python3 scripts/seed_admin_regions.py
"""

import asyncio

import httpx
from geoalchemy2.shape import from_shape
from shapely.geometry import MultiPolygon, shape
from sqlalchemy.dialects.postgresql import insert

from app.database import SessionLocal
from app.models import AdminRegion
from app.services.coord_transform import _transform_geometry_gcj02_to_wgs84, gcj02_to_wgs84

BASE = "https://geo.datav.aliyun.com/areas_v3/bound/geojson?code={}"
PROVINCES = ["110000", "120000", "130000"]
HEBEI_CITIES = [
    "130100",
    "130200",
    "130300",
    "130400",
    "130500",
    "130600",
    "130700",
    "130800",
    "130900",
    "131000",
    "131100",
]


def level_for(adcode: str) -> str:
    if adcode.endswith("0000"):
        return "province"
    if adcode.endswith("00"):
        return "city"
    return "district"


async def main() -> None:
    urls = [BASE.format(code) for code in PROVINCES] + [
        BASE.format(f"{code}_full") for code in PROVINCES + HEBEI_CITIES
    ]
    features: dict[str, dict] = {}
    async with httpx.AsyncClient(timeout=60) as client:
        for url in urls:
            response = await client.get(url)
            response.raise_for_status()
            for feature in response.json().get("features", []):
                features[str(feature["properties"]["adcode"])] = feature
    async with SessionLocal() as db:
        for adcode, feature in features.items():
            wgs_geom_dict = _transform_geometry_gcj02_to_wgs84(feature["geometry"])
            geometry = shape(wgs_geom_dict)
            if geometry.geom_type == "Polygon":
                geometry = MultiPolygon([geometry])
            props = feature["properties"]
            parent = props.get("parent", {}) or {}
            raw_center = props.get("center")
            center_payload = None
            if isinstance(raw_center, (list, tuple)) and len(raw_center) >= 2:
                c_lng, c_lat = gcj02_to_wgs84(float(raw_center[0]), float(raw_center[1]))
                center_payload = {"coordinates": [round(c_lng, 6), round(c_lat, 6)], "crs": "wgs84"}

            wgs_wkb = from_shape(geometry, srid=4326)
            statement = insert(AdminRegion).values(
                adcode=adcode,
                name=props.get("name", adcode),
                level=props.get("level") or level_for(adcode),
                parent_adcode=str(parent.get("adcode")) if parent.get("adcode") else None,
                center=center_payload,
                geom=wgs_wkb,
            ).on_conflict_do_update(
                index_elements=[AdminRegion.adcode],
                set_={
                    "name": props.get("name", adcode),
                    "center": center_payload,
                    "geom": wgs_wkb,
                },
            )
            await db.execute(statement)
        await db.commit()
    print(f"Imported {len(features)} administrative regions (converted GCJ-02 -> WGS-84)")


if __name__ == "__main__":
    asyncio.run(main())

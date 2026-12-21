import asyncio
import json
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from geoalchemy2.shape import from_shape
from shapely.geometry import MultiPolygon, shape
from sqlalchemy import func, select, text

from .api import router
from .config import settings
from .database import Base, SessionLocal, engine
from .models import AdminRegion
from .services.coord_transform import _transform_geometry_gcj02_to_wgs84, gcj02_to_wgs84
from .services.ingest_queue import run_worker

logger = logging.getLogger(__name__)


async def _ensure_extensions_and_columns() -> None:
    async with engine.begin() as connection:
        for ext in ("postgis", "pg_trgm", "vector"):
            # PostGIS and pgvector are required by the schema. Fail startup if
            # unavailable instead of continuing in an aborted transaction.
            await connection.execute(text(f"CREATE EXTENSION IF NOT EXISTS {ext}"))

    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
        migration_statements = [
            "ALTER TABLE research_projects ADD COLUMN IF NOT EXISTS scope VARCHAR(24) NOT NULL DEFAULT 'dataset'",
            "CREATE INDEX IF NOT EXISTS ix_research_projects_ws_scope ON research_projects(workspace_id, scope)",
            "ALTER TABLE research_projects DROP CONSTRAINT IF EXISTS research_projects_workspace_id_name_key",
            "CREATE UNIQUE INDEX IF NOT EXISTS uq_research_projects_ws_scope_name ON research_projects(workspace_id, scope, name)",
            (
                "UPDATE research_projects rp SET scope = 'literature' "
                "WHERE rp.scope = 'dataset' "
                "AND EXISTS (SELECT 1 FROM documents d WHERE d.project_id = rp.id) "
                "AND NOT EXISTS (SELECT 1 FROM datasets ds WHERE ds.project_id = rp.id)"
            ),
            "ALTER TABLE datasets ALTER COLUMN source_crs TYPE TEXT",
            "ALTER TABLE datasets ADD COLUMN IF NOT EXISTS project_id UUID REFERENCES research_projects(id) ON DELETE SET NULL",
            "ALTER TABLE datasets ADD COLUMN IF NOT EXISTS source_kind VARCHAR(32) NOT NULL DEFAULT 'upload'",
            "ALTER TABLE datasets ADD COLUMN IF NOT EXISTS review_status VARCHAR(24) NOT NULL DEFAULT 'approved'",
            "ALTER TABLE datasets ADD COLUMN IF NOT EXISTS reviewed_by UUID REFERENCES users(id) ON DELETE SET NULL",
            "ALTER TABLE datasets ADD COLUMN IF NOT EXISTS reviewed_at TIMESTAMPTZ",
            "ALTER TABLE datasets ADD COLUMN IF NOT EXISTS review_note TEXT",
            "ALTER TABLE datasets ADD COLUMN IF NOT EXISTS tags JSONB NOT NULL DEFAULT '[]'::jsonb",
            "ALTER TABLE datasets ADD COLUMN IF NOT EXISTS lineage JSONB NOT NULL DEFAULT '{}'::jsonb",
            "CREATE INDEX IF NOT EXISTS ix_datasets_project_id ON datasets(project_id)",
            "CREATE INDEX IF NOT EXISTS ix_datasets_review_status ON datasets(review_status)",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS markdown_key VARCHAR(500)",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS content_sha256 VARCHAR(64)",
            "CREATE INDEX IF NOT EXISTS ix_documents_ws_sha256 ON documents(workspace_id, content_sha256)",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS doc_type VARCHAR(32) NOT NULL DEFAULT 'auto'",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS review_status VARCHAR(24) NOT NULL DEFAULT 'approved'",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS reviewed_by UUID REFERENCES users(id) ON DELETE SET NULL",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS reviewed_at TIMESTAMPTZ",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS review_note TEXT",
            "CREATE INDEX IF NOT EXISTS ix_documents_review_status ON documents(review_status)",
            "ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS chunk_level VARCHAR(16) NOT NULL DEFAULT 'child'",
            "ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS parent_chunk_index INTEGER",
            "ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS chunk_kind VARCHAR(24) NOT NULL DEFAULT 'section'",
            "ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS heading_path JSONB NOT NULL DEFAULT '[]'::jsonb",
            "ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS page_end INTEGER",
            "ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS figure_label VARCHAR(120)",
            "ALTER TABLE document_chunks ADD COLUMN IF NOT EXISTS image_key VARCHAR(512)",
            "CREATE INDEX IF NOT EXISTS ix_document_chunks_level ON document_chunks(workspace_id, chunk_level)",
            "CREATE INDEX IF NOT EXISTS ix_document_chunks_doc_level ON document_chunks(document_id, chunk_level, chunk_index)",
            "CREATE INDEX IF NOT EXISTS ix_analysis_snapshots_ws_view_updated ON analysis_snapshots(workspace_id, view_type, updated_at DESC)",
            "CREATE INDEX IF NOT EXISTS ix_literature_sessions_ws_user ON literature_sessions(workspace_id, user_id)",
            "CREATE INDEX IF NOT EXISTS ix_kg_entities_workspace_type ON kg_entities(workspace_id, entity_type)",
            "CREATE INDEX IF NOT EXISTS ix_kg_entities_workspace_name ON kg_entities(workspace_id, name)",
            "CREATE INDEX IF NOT EXISTS ix_kg_relations_workspace_src_tgt ON kg_relations(workspace_id, source_entity_id, target_entity_id)",
            "CREATE INDEX IF NOT EXISTS ix_document_chunks_embedding_hnsw ON document_chunks USING hnsw ((embedding::vector(1024)) vector_cosine_ops) WHERE embedding IS NOT NULL AND vector_dims(embedding) = 1024",
            "CREATE INDEX IF NOT EXISTS ix_kg_entities_embedding_hnsw ON kg_entities USING hnsw (embedding vector_cosine_ops) WHERE embedding IS NOT NULL",
            "ALTER TABLE literature_messages ADD COLUMN IF NOT EXISTS scope_snapshot JSONB",
            "ALTER TABLE literature_messages ADD COLUMN IF NOT EXISTS answer_status VARCHAR(32)",
            "ALTER TABLE literature_messages ADD COLUMN IF NOT EXISTS evidence JSONB",
        ]
        for stmt in migration_statements:
            # Roll back one optional upgrade without poisoning the entire transaction.
            try:
                async with connection.begin_nested():
                    await connection.execute(text(stmt))
            except Exception:
                logger.exception("Legacy schema upgrade failed: %s", stmt.split(" IF ")[0])
        for stmt in (
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS index_revision INTEGER NOT NULL DEFAULT 1",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS ingest_job JSONB",
            "ALTER TABLE documents ADD COLUMN IF NOT EXISTS retry_at TIMESTAMPTZ",
            "ALTER TABLE literature_messages ADD COLUMN IF NOT EXISTS verification JSONB",
            "CREATE INDEX IF NOT EXISTS ix_documents_ingest_queue ON documents(retry_at, created_at) WHERE status='processing'",
        ):
            await connection.execute(text(stmt))


async def _migrate_admin_regions_gcj02_to_wgs84() -> None:
    """Idempotent one-time fix for existing PostGIS admin_regions seeded with raw Aliyun DataV GCJ-02 coords."""
    try:
        async with SessionLocal() as db:
            rows = (
                await db.execute(
                    select(AdminRegion, func.ST_AsGeoJSON(AdminRegion.geom))
                )
            ).all()
            updated = 0
            for region, geom_json in rows:
                center_obj = region.center if isinstance(region.center, dict) else {}
                if center_obj.get("crs") == "wgs84":
                    continue
                if not geom_json:
                    continue
                wgs_geom_dict = _transform_geometry_gcj02_to_wgs84(json.loads(geom_json))
                geom_shape = shape(wgs_geom_dict)
                if geom_shape.geom_type == "Polygon":
                    geom_shape = MultiPolygon([geom_shape])
                region.geom = from_shape(geom_shape, srid=4326)
                coords = center_obj.get("coordinates")
                if isinstance(coords, (list, tuple)) and len(coords) >= 2:
                    c_lng, c_lat = gcj02_to_wgs84(float(coords[0]), float(coords[1]))
                    region.center = {"coordinates": [round(c_lng, 6), round(c_lat, 6)], "crs": "wgs84"}
                else:
                    pt = geom_shape.representative_point()
                    region.center = {"coordinates": [round(pt.x, 6), round(pt.y, 6)], "crs": "wgs84"}
                updated += 1
            if updated > 0:
                await db.commit()
                logger.info("Converted %d PostGIS admin_regions from GCJ-02 to strict WGS-84", updated)
    except Exception as exc:
        logger.warning("Skipped admin_regions GCJ-02 -> WGS-84 auto-fix: %s", exc)


@asynccontextmanager
async def lifespan(_: FastAPI):
    await _ensure_extensions_and_columns()
    await _migrate_admin_regions_gcj02_to_wgs84()
    workers = [
        asyncio.create_task(run_worker(), name=f"ingest-{i}")
        for i in range(settings.ingest_workers)
    ]
    try:
        yield
    finally:
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)
        await engine.dispose()


app = FastAPI(title=settings.app_name, version="2.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition"],
)
app.include_router(router, prefix=settings.api_prefix)

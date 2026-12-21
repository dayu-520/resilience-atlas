from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from ..database import SessionLocal
from ..deps import require_membership
from ..llm import EmbeddingClient, LLMClient, LLMNotConfiguredError, get_embedding_client, get_llm_client
from ..models import Document, DocumentChunk, KGEntity, KGRelation, WorkspaceRole
from ..schemas import KGBuildStatusOut, KGEdgeOut, KGNodeOut, KGStatsOut, KnowledgeGraphOut
from .analysis_snapshots import load_analysis_documents
from .bibliometrics import (
    compute_network_analytics,
    find_bilingual_bridge_pairs,
    is_noise_academic_term,
)

logger = logging.getLogger(__name__)

KG_ENTITY_TYPES: tuple[str, ...] = (
    "研究概念/理论",
    "评价指标",
    "研究方法/空间模型",
    "地理区域/案例地",
    "空间数据源",
    "政策/规划策略",
    "灾害/风险因子",
)

_ENTITY_TYPE_SET = frozenset(KG_ENTITY_TYPES)

_INVALID_SECTION_RE = re.compile(
    r"^(?:#{1,6}\s*)?(?:(?:\d+(?:\.\d+)*|[一二三四五六七八九十]+)[\.、\s]+)?(?:references|bibliography|works\s+cited|acknowledgements?|appendix|参\s*考\s*文\s*献|致\s*谢|附\s*录|作者简介)\b",
    re.IGNORECASE,
)

# High-throughput concurrency guard (inspired by Yuxi-Know / LightRAG parallel extraction)
_KG_LLM_SEMAPHORE = asyncio.Semaphore(6)

# Pack adjacent chunks into dense macro-windows so each paper needs <=4 LLM calls instead of 16
_KG_WINDOW_TARGET_CHARS = 3800
_KG_MAX_WINDOWS_PER_DOC = 4
_THINK_TAG_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)

# In-memory background build status per workspace
_BUILD_STATUS: dict[uuid.UUID, dict[str, Any]] = {}
_BUILD_TASKS: dict[uuid.UUID, asyncio.Task[None]] = {}
_EMBED_TASKS: dict[uuid.UUID, asyncio.Task[None]] = {}


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _cosine_sim(a: list[float], b: Any) -> float:
    if not a or b is None:
        return 0.0
    try:
        b_list = list(b)
    except TypeError:
        return 0.0
    if len(a) != len(b_list) or not b_list:
        return 0.0
    dot = sum(x * float(y) for x, y in zip(a, b_list))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(float(y) * float(y) for y in b_list))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (na * nb)


def _is_valid_kg_section(section_title: str | None, content: str | None) -> bool:
    text = (content or "").strip()
    if len(text) < 80:
        return False
    title = (section_title or "").strip()
    if title and _INVALID_SECTION_RE.match(title):
        return False
    first_line = text.splitlines()[0].strip() if text else ""
    if first_line and _INVALID_SECTION_RE.match(first_line):
        return False
    return True


def _normalize_entity_type(raw_type: str | None) -> str:
    cleaned = (raw_type or "").strip()
    if cleaned in _ENTITY_TYPE_SET:
        return cleaned
    mapping = {
        "概念": "研究概念/理论",
        "理论": "研究概念/理论",
        "指标": "评价指标",
        "方法": "研究方法/空间模型",
        "模型": "研究方法/空间模型",
        "空间模型": "研究方法/空间模型",
        "地理区域": "地理区域/案例地",
        "区域": "地理区域/案例地",
        "案例地": "地理区域/案例地",
        "数据": "空间数据源",
        "数据源": "空间数据源",
        "政策": "政策/规划策略",
        "规划": "政策/规划策略",
        "策略": "政策/规划策略",
        "灾害": "灾害/风险因子",
        "风险": "灾害/风险因子",
    }
    for key, target in mapping.items():
        if key in cleaned:
            return target
    return "研究概念/理论"


def _pack_chunks_for_kg(
    chunks: list[DocumentChunk],
    target_chars: int = _KG_WINDOW_TARGET_CHARS,
    max_windows: int = _KG_MAX_WINDOWS_PER_DOC,
) -> list[dict[str, Any]]:
    """Pack adjacent valid chunks into dense macro-windows to minimize LLM roundtrips
    while preserving full document coverage (abstract, methods, results, conclusions)."""
    if not chunks:
        return []

    raw_windows: list[dict[str, Any]] = []
    cur_parts: list[str] = []
    cur_titles: list[str] = []
    cur_chunk_ids: list[str] = []
    cur_len = 0

    for ch in chunks:
        text = (ch.content or "").strip()
        if not text:
            continue
        title = (ch.section_title or "").strip()
        block = f"【{title}】\n{text}" if title else text
        block = block[:target_chars]
        if cur_parts and cur_len + len(block) + 2 > target_chars:
            raw_windows.append(
                {
                    "section_title": " / ".join(dict.fromkeys(cur_titles))[:120] or "正文",
                    "content": "\n\n".join(cur_parts),
                    "chunk_ids": cur_chunk_ids,
                }
            )
            cur_parts = []
            cur_titles = []
            cur_chunk_ids = []
            cur_len = 0
        cur_parts.append(block)
        if title:
            cur_titles.append(title)
        cur_chunk_ids.append(str(ch.id))
        cur_len += len(block) + 2

    if cur_parts:
        raw_windows.append(
            {
                "section_title": " / ".join(dict.fromkeys(cur_titles))[:120] or "正文",
                "content": "\n\n".join(cur_parts),
                "chunk_ids": cur_chunk_ids,
            }
        )

    if len(raw_windows) <= max_windows:
        return raw_windows

    # Uniformly sample across beginning, middle, and conclusion so long papers stay fast yet representative
    if max_windows <= 1:
        return [raw_windows[0]]
    step = (len(raw_windows) - 1) / (max_windows - 1)
    selected_indices = sorted({round(i * step) for i in range(max_windows)})
    return [raw_windows[i] for i in selected_indices]


async def _call_llm_with_backoff(
    llm_client: LLMClient,
    messages: list[dict[str, Any]],
    temperature: float = 0.0,
    max_retries: int = 3,
    max_tokens: int = 1200,
) -> str:
    last_exc: Exception | None = None
    model_lower = (getattr(llm_client, "model", "") or "").lower()
    # Qwen3 on SiliconFlow enables verbose <think> reasoning by default; disable for rapid structured JSON extraction.
    extra_body: dict[str, Any] | None = {"enable_thinking": False} if "qwen3" in model_lower else None
    response_format: dict[str, Any] | None = {"type": "json_object"} if "reasoner" not in model_lower else None

    for attempt in range(max_retries + 1):
        try:
            async with _KG_LLM_SEMAPHORE:
                try:
                    res = await llm_client.complete(
                        messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        response_format=response_format,
                        extra_body=extra_body,
                    )
                except TypeError:
                    # Compatibility with minimal mock LLM clients in unit tests
                    res = await llm_client.complete(messages, temperature=temperature)
            return res.content or ""
        except LLMNotConfiguredError:
            raise
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            is_rate_limit = "429" in msg or "rate" in msg or "too many" in msg or "timeout" in msg
            if attempt < max_retries and is_rate_limit:
                delay = min(8, 2 ** attempt)
                logger.warning("KG 抽取触发限流/超时，%ss 后重试 (attempt=%s): %s", delay, attempt + 1, exc)
                await asyncio.sleep(delay)
                continue
            raise
    if last_exc:
        raise last_exc
    return ""


def _parse_kg_json(raw: str) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    text = _THINK_TAG_RE.sub("", (raw or "")).strip()
    if not text:
        return [], []
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE).strip()

    data: dict[str, Any] | None = None
    json_match = re.search(r"\{[\s\S]*\}", text)
    if json_match:
        try:
            parsed = json.loads(json_match.group(0))
            if isinstance(parsed, dict):
                data = parsed
        except json.JSONDecodeError:
            data = None

    if data is None:
        # Lenient recovery if response was slightly truncated near token limit
        ent_items: list[dict[str, Any]] = []
        rel_items: list[dict[str, Any]] = []
        for m in re.finditer(r"\{[^{}]+\}", text):
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            if "name" in obj and ("type" in obj or "entity_type" in obj):
                ent_items.append(obj)
            elif "source" in obj and "target" in obj and ("relation" in obj or "relation_type" in obj):
                rel_items.append(obj)
        if not ent_items and not rel_items:
            return [], []
        data = {"entities": ent_items, "relations": rel_items}

    entities: list[dict[str, str]] = []
    for item in data.get("entities") or []:
        if not isinstance(item, dict):
            continue
        name = re.sub(r"\s+", " ", str(item.get("name") or "")).strip()
        if not (2 <= len(name) <= 120) or is_noise_academic_term(name):
            continue
        etype = _normalize_entity_type(str(item.get("type") or item.get("entity_type") or ""))
        desc = re.sub(r"\s+", " ", str(item.get("description") or "")).strip()[:600]
        entities.append({"name": name, "entity_type": etype, "description": desc})

    relations: list[dict[str, str]] = []
    for item in data.get("relations") or []:
        if not isinstance(item, dict):
            continue
        src = re.sub(r"\s+", " ", str(item.get("source") or "")).strip()
        tgt = re.sub(r"\s+", " ", str(item.get("target") or "")).strip()
        rel = re.sub(r"\s+", " ", str(item.get("relation") or item.get("relation_type") or "")).strip()
        desc = re.sub(r"\s+", " ", str(item.get("description") or "")).strip()[:600]
        if src and tgt and rel and src.casefold() != tgt.casefold():
            relations.append({"source": src, "target": tgt, "relation_type": rel[:80], "description": desc})

    return entities, relations


async def _extract_chunk_kg(
    llm_client: LLMClient,
    doc_title: str,
    section_title: str | None,
    content: str,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    system_prompt = (
        "你是城市韧性与空间规划领域的科研知识图谱抽取专家。请快速抽取核心学术概念、指标、模型与机理关系，仅输出合法 JSON。\n"
        "实体类别限定为7类：研究概念/理论、评价指标、研究方法/空间模型、地理区域/案例地、空间数据源、政策/规划策略、灾害/风险因子。\n"
        '格式：{"entities":[{"name":"实体名","type":"7类之一","description":"<=45字定义"}],'
        '"relations":[{"source":"源实体","target":"目标实体","relation":"简短关系","description":"<=45字依据"}]}\n'
        "严格过滤：禁止抽取国家/行业/地方/团体/民航标准编号（如GB 50016、DB 43/T 2511—2022、T/SDTRB XXXX-2026、T/CCAATB 0062—2024、MH/T 5001、CCAR-117-R2）、图表与条款编号（如表4.2.2、图1.1、附录A、第X条）、纯数值单位（如30 min、12 h）、规范条文套话（如符合下列规定、现行国家标准、条文说明、强制性工程建设规范、XXXX）、法规/规范书名（如《...条例》、通用规范、可靠性鉴定标准、人民政府规章）、普通省市地名及政府部门名称（如山东省、深圳市、人民政府、公安机关）。\n"
        "要求：每段抽取6-10个高价值科研概念实体与8-12条核心关系，尽量构建概念间的连通关系网络，source/target必须严格匹配entities中的name。"
    )
    user_prompt = (
        f"文献：《{doc_title}》\n"
        f"章节：{section_title or '正文'}\n"
        f"内容：\n{content[:_KG_WINDOW_TARGET_CHARS]}"
    )
    raw = await _call_llm_with_backoff(
        llm_client,
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        temperature=0.0,
        max_tokens=1200,
    )
    return _parse_kg_json(raw)


def _merge_id_list(existing: list[Any] | None, new_id: str) -> list[str]:
    items = [str(x) for x in (existing or []) if x]
    if new_id not in items:
        items.append(new_id)
    return items


def _has_current_provenance(
    row: KGEntity | KGRelation,
    allowed_doc_ids: set[str],
    chunk_owners: dict[str, str],
) -> bool:
    docs = {str(doc_id) for doc_id in (row.source_doc_ids or [])}
    chunks = {str(chunk_id) for chunk_id in (row.source_chunk_ids or [])}
    # Description, type, weight and embeddings are merged fields. They cannot be split by source.
    return bool(docs and docs <= allowed_doc_ids and {chunk_owners.get(cid) for cid in chunks} == docs)


async def _load_provenance_chunk_owners(
    db: AsyncSession,
    rows: list[KGEntity | KGRelation],
    allowed_doc_ids: set[str],
) -> dict[str, str]:
    chunk_ids: set[uuid.UUID] = set()
    for row in rows:
        docs = {str(doc_id) for doc_id in (row.source_doc_ids or [])}
        if docs and docs <= allowed_doc_ids:
            for chunk_id in row.source_chunk_ids or []:
                try:
                    chunk_ids.add(uuid.UUID(str(chunk_id)))
                except ValueError:
                    continue
    ids = list(chunk_ids)
    owners: dict[str, str] = {}
    for offset in range(0, len(ids), 5000):
        chunk_rows = await db.execute(select(DocumentChunk.id, DocumentChunk.document_id).where(
            DocumentChunk.id.in_(ids[offset:offset + 5000])
        ))
        owners.update((str(cid), str(did)) for cid, did in chunk_rows.all())
    return owners


async def _load_current_graph(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    allowed_doc_ids: set[str],
    *,
    include_embeddings: bool = False,
) -> tuple[list[KGEntity], list[KGRelation]]:
    if not allowed_doc_ids:
        return [], []
    entity_stmt = (
        select(KGEntity)
        .where(KGEntity.workspace_id == workspace_id)
        .order_by(KGEntity.mention_count.desc(), KGEntity.created_at.asc())
        .execution_options(populate_existing=True)
    )
    if not include_embeddings:
        entity_stmt = entity_stmt.options(defer(KGEntity.embedding))
    entities = list((await db.scalars(entity_stmt)).all())
    relations = list((await db.scalars(
        select(KGRelation)
        .where(KGRelation.workspace_id == workspace_id)
        .order_by(KGRelation.weight.desc())
        .execution_options(populate_existing=True)
    )).all())
    owners = await _load_provenance_chunk_owners(db, [*entities, *relations], allowed_doc_ids)
    entities = [ent for ent in entities if _has_current_provenance(ent, allowed_doc_ids, owners)]
    entity_ids = {ent.id for ent in entities}
    relations = [
        rel for rel in relations
        if rel.source_entity_id in entity_ids and rel.target_entity_id in entity_ids
        and _has_current_provenance(rel, allowed_doc_ids, owners)
    ]
    return entities, relations


async def build_workspace_knowledge_graph(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    doc_id: uuid.UUID | None = None,
    force: bool = False,
    llm_client: LLMClient | None = None,
    embedding_client: EmbeddingClient | None = None,
    viewer_user_id: uuid.UUID | None = None,
) -> dict[str, Any]:
    client = llm_client or get_llm_client()
    if not client.is_configured:
        raise LLMNotConfiguredError("尚未配置 LLM_API_KEY，无法抽取科研知识图谱")
    emb_client = embedding_client or get_embedding_client()

    include_unapproved = viewer_user_id is None
    if viewer_user_id is not None:
        membership = await require_membership(db, workspace_id, viewer_user_id)
        include_unapproved = membership.role == WorkspaceRole.owner
    docs = await load_analysis_documents(
        db,
        workspace_id,
        scope_doc_ids=[doc_id] if doc_id else None,
        viewer_user_id=viewer_user_id,
        include_unapproved=include_unapproved,
    )
    # Reusing the workspace graph requires current provenance. A previously merged, stale row
    # must never have old fields carried forward when the source is indexed again.
    all_docs = await load_analysis_documents(db, workspace_id, include_unapproved=True)
    existing_entities, existing_relations = await _load_current_graph(
        db, workspace_id, {str(doc.id) for doc in all_docs}, include_embeddings=True
    )
    entity_by_key: dict[str, KGEntity] = {
        e.name.strip().casefold(): e for e in existing_entities
    }

    already_processed_doc_ids: set[str] = set()
    for ent in existing_entities:
        for did in ent.source_doc_ids or []:
            already_processed_doc_ids.add(str(did))

    if not force and doc_id is None:
        target_docs = [d for d in docs if str(d.id) not in already_processed_doc_ids]
    else:
        target_docs = list(docs)

    rel_by_key: dict[tuple[uuid.UUID, uuid.UUID, str], KGRelation] = {
        (r.source_entity_id, r.target_entity_id, r.relation_type.strip().casefold()): r
        for r in existing_relations
    }

    total_docs = len(target_docs)
    status_entry = _BUILD_STATUS.setdefault(workspace_id, {})
    status_entry.update(
        {
            "workspace_id": workspace_id,
            "status": "running",
            "progress": 0.0 if total_docs > 0 else 100.0,
            "processed_docs": 0,
            "total_docs": total_docs,
            "entities_created": 0,
            "relations_created": 0,
            "current_doc_title": None,
            "error": None,
            "updated_at": _now_utc(),
        }
    )

    if total_docs == 0:
        status_entry["status"] = "completed"
        status_entry["progress"] = 100.0
        status_entry["updated_at"] = _now_utc()
        return status_entry

    entities_created = 0
    relations_created = 0
    dirty_entities: dict[uuid.UUID, KGEntity] = {}

    # Prepare macro-windows for all target documents up front so extraction runs with
    # cross-document parallelism and smooth per-window progress & incremental commits.
    doc_windows_map: dict[uuid.UUID, int] = {}
    doc_completed_windows: dict[uuid.UUID, int] = {}
    extraction_jobs: list[tuple[Document, dict[str, Any]]] = []

    for doc in target_docs:
        parent_chunks = (
            await db.scalars(
                select(DocumentChunk)
                .where(
                    DocumentChunk.document_id == doc.id,
                    DocumentChunk.chunk_level == "parent",
                )
                .order_by(DocumentChunk.chunk_index.asc())
            )
        ).all()
        chunks = list(parent_chunks)
        if not chunks:
            chunks = list(
                (
                    await db.scalars(
                        select(DocumentChunk)
                        .where(DocumentChunk.document_id == doc.id)
                        .order_by(DocumentChunk.chunk_index.asc())
                    )
                ).all()
            )

        valid_chunks = [c for c in chunks if _is_valid_kg_section(c.section_title, c.content)]
        windows = _pack_chunks_for_kg(valid_chunks)
        doc_windows_map[doc.id] = len(windows)
        doc_completed_windows[doc.id] = 0
        for win in windows:
            extraction_jobs.append((doc, win))

    total_windows = len(extraction_jobs)
    processed_docs_count = sum(1 for d in target_docs if doc_windows_map.get(d.id, 0) == 0)
    status_entry["processed_docs"] = processed_docs_count
    if total_windows == 0:
        status_entry["status"] = "completed"
        status_entry["progress"] = 100.0
        status_entry["current_doc_title"] = None
        status_entry["updated_at"] = _now_utc()
        return status_entry

    status_entry["current_doc_title"] = target_docs[0].title
    status_entry["progress"] = 5.0
    status_entry["updated_at"] = _now_utc()

    async def _run_window_job(
        doc_obj: Document,
        win_obj: dict[str, Any],
    ) -> tuple[Document, dict[str, Any], list[dict[str, str]], list[dict[str, str]], Exception | None]:
        try:
            ents, rels = await _extract_chunk_kg(
                client, doc_obj.title, win_obj["section_title"], win_obj["content"]
            )
            return doc_obj, win_obj, ents, rels, None
        except Exception as exc:
            return doc_obj, win_obj, [], [], exc

    pending_tasks = [asyncio.create_task(_run_window_job(doc_obj, win_obj)) for doc_obj, win_obj in extraction_jobs]
    completed_windows = 0

    for fut in asyncio.as_completed(pending_tasks):
        doc, win, extracted_entities, extracted_relations, err = await fut
        completed_windows += 1
        doc_completed_windows[doc.id] = doc_completed_windows.get(doc.id, 0) + 1

        if err is not None:
            logger.warning("章节窗口 KG 抽取失败 (doc=%s, section=%s): %s", doc.id, win["section_title"], err)
        else:
            doc_id_str = str(doc.id)
            chunk_ids = list(win.get("chunk_ids") or [])
            primary_chunk_id = chunk_ids[0] if chunk_ids else ""

            local_entity_map: dict[str, KGEntity] = {}
            for ent_data in extracted_entities:
                key = ent_data["name"].casefold()
                ent = entity_by_key.get(key)
                if ent is None:
                    ent = KGEntity(
                        id=uuid.uuid4(),
                        workspace_id=workspace_id,
                        name=ent_data["name"][:160],
                        entity_type=ent_data["entity_type"],
                        description=ent_data["description"],
                        source_doc_ids=[doc_id_str],
                        source_chunk_ids=chunk_ids[:4] if chunk_ids else [],
                        mention_count=1,
                    )
                    db.add(ent)
                    entity_by_key[key] = ent
                    entities_created += 1
                else:
                    ent.mention_count = (ent.mention_count or 1) + 1
                    ent.source_doc_ids = _merge_id_list(ent.source_doc_ids, doc_id_str)
                    if primary_chunk_id:
                        ent.source_chunk_ids = _merge_id_list(ent.source_chunk_ids, primary_chunk_id)
                    if ent_data["description"] and len(ent_data["description"]) > len(ent.description or ""):
                        ent.description = ent_data["description"]
                dirty_entities[ent.id] = ent
                local_entity_map[key] = ent

            for rel_data in extracted_relations:
                src_ent = local_entity_map.get(rel_data["source"].casefold()) or entity_by_key.get(
                    rel_data["source"].casefold()
                )
                tgt_ent = local_entity_map.get(rel_data["target"].casefold()) or entity_by_key.get(
                    rel_data["target"].casefold()
                )
                if src_ent is None or tgt_ent is None or src_ent.id == tgt_ent.id:
                    continue
                rel_key = (src_ent.id, tgt_ent.id, rel_data["relation_type"].casefold())
                rel = rel_by_key.get(rel_key)
                if rel is None:
                    rel = KGRelation(
                        id=uuid.uuid4(),
                        workspace_id=workspace_id,
                        source_entity_id=src_ent.id,
                        target_entity_id=tgt_ent.id,
                        relation_type=rel_data["relation_type"],
                        description=rel_data["description"],
                        weight=1.0,
                        source_doc_ids=[doc_id_str],
                        source_chunk_ids=[primary_chunk_id] if primary_chunk_id else [],
                    )
                    db.add(rel)
                    rel_by_key[rel_key] = rel
                    relations_created += 1
                else:
                    rel.weight = float(rel.weight or 1.0) + 1.0
                    rel.source_doc_ids = _merge_id_list(rel.source_doc_ids, doc_id_str)
                    if primary_chunk_id:
                        rel.source_chunk_ids = _merge_id_list(rel.source_chunk_ids, primary_chunk_id)
                    if rel_data["description"] and len(rel_data["description"]) > len(rel.description or ""):
                        rel.description = rel_data["description"]

            await db.commit()

        if doc_completed_windows[doc.id] >= doc_windows_map.get(doc.id, 1):
            processed_docs_count += 1

        status_entry["current_doc_title"] = doc.title
        status_entry["processed_docs"] = min(total_docs, processed_docs_count)
        status_entry["progress"] = round(min(96.0, 5.0 + (completed_windows / total_windows) * 91.0), 1)
        status_entry["entities_created"] = entities_created
        status_entry["relations_created"] = relations_created
        status_entry["updated_at"] = _now_utc()

    # Compute entity embeddings: run inline when an explicit embedding_client was injected (e.g. tests),
    # otherwise fire-and-forget in background so the graph becomes immediately interactive without blocking.
    visible_build_ids = {str(doc.id) for doc in docs}
    entities_needing_vec = [
        ent for ent in dirty_entities.values()
        if ent.embedding is None and set(ent.source_doc_ids or ()) <= visible_build_ids
    ]
    if emb_client.is_configured and entities_needing_vec:
        if embedding_client is not None:
            texts = [f"{e.name} [{e.entity_type}]: {e.description}" for e in entities_needing_vec]
            try:
                vectors = await emb_client.embed_texts(texts, batch_size=32)
                if vectors and len(vectors) == len(entities_needing_vec):
                    for ent, vec in zip(entities_needing_vec, vectors):
                        if vec and len(vec) == 1024:
                            ent.embedding = vec
                    await db.commit()
            except Exception as exc:
                logger.warning("KG 实体向量化失败，保留文本检索回退: %s", exc)
        else:
            entity_ids = [e.id for e in entities_needing_vec]
            prev_embed = _EMBED_TASKS.get(workspace_id)
            if prev_embed is None or prev_embed.done():
                _EMBED_TASKS[workspace_id] = asyncio.create_task(
                    _embed_kg_entities_background(workspace_id, entity_ids)
                )

    status_entry["status"] = "completed"
    status_entry["progress"] = 100.0
    status_entry["processed_docs"] = total_docs
    status_entry["current_doc_title"] = None
    status_entry["updated_at"] = _now_utc()
    return status_entry


async def _embed_kg_entities_background(workspace_id: uuid.UUID, entity_ids: list[uuid.UUID]) -> None:
    """Non-blocking vectorization of newly created KG entities for hybrid GraphRAG retrieval."""
    if not entity_ids:
        return
    emb_client = get_embedding_client()
    if not emb_client.is_configured:
        return
    try:
        async with SessionLocal() as db:
            entities = list(
                (
                    await db.scalars(
                        select(KGEntity).where(
                            KGEntity.workspace_id == workspace_id,
                            KGEntity.id.in_(entity_ids),
                            KGEntity.embedding.is_(None),
                        )
                    )
                ).all()
            )
            if not entities:
                return
            texts = [f"{e.name} [{e.entity_type}]: {e.description}" for e in entities]
            vectors = await emb_client.embed_texts(texts, batch_size=32)
            if vectors and len(vectors) == len(entities):
                for ent, vec in zip(entities, vectors):
                    if vec and len(vec) == 1024:
                        ent.embedding = vec
                await db.commit()
    except Exception as exc:
        logger.warning("后台 KG 实体向量化跳过 (workspace=%s): %s", workspace_id, exc)
    finally:
        _EMBED_TASKS.pop(workspace_id, None)


async def _run_kg_build_background(
    workspace_id: uuid.UUID,
    doc_id: uuid.UUID | None = None,
    force: bool = False,
    viewer_user_id: uuid.UUID | None = None,
) -> None:
    try:
        async with SessionLocal() as db:
            await build_workspace_knowledge_graph(
                db, workspace_id, doc_id=doc_id, force=force, viewer_user_id=viewer_user_id
            )
    except Exception as exc:
        logger.exception("后台知识图谱构建失败 (workspace=%s): %s", workspace_id, exc)
        entry = _BUILD_STATUS.setdefault(workspace_id, {"workspace_id": workspace_id})
        entry["status"] = "failed"
        entry["error"] = str(exc)
        entry["updated_at"] = _now_utc()
    finally:
        _BUILD_TASKS.pop(workspace_id, None)


def start_kg_build_task(
    workspace_id: uuid.UUID,
    doc_id: uuid.UUID | None = None,
    force: bool = False,
    viewer_user_id: uuid.UUID | None = None,
) -> KGBuildStatusOut:
    existing_task = _BUILD_TASKS.get(workspace_id)
    if existing_task is not None and not existing_task.done():
        return get_kg_build_status(workspace_id)

    _BUILD_STATUS[workspace_id] = {
        "workspace_id": workspace_id,
        "status": "running",
        "progress": 0.0,
        "processed_docs": 0,
        "total_docs": 0,
        "entities_created": 0,
        "relations_created": 0,
        "current_doc_title": "正在初始化知识图谱任务...",
        "error": None,
        "updated_at": _now_utc(),
    }
    task = asyncio.create_task(_run_kg_build_background(
        workspace_id, doc_id=doc_id, force=force, viewer_user_id=viewer_user_id
    ))
    _BUILD_TASKS[workspace_id] = task
    return get_kg_build_status(workspace_id)


def get_kg_build_status(workspace_id: uuid.UUID) -> KGBuildStatusOut:
    entry = _BUILD_STATUS.get(workspace_id)
    if not entry:
        return KGBuildStatusOut(workspace_id=workspace_id, status="idle", progress=0.0)
    return KGBuildStatusOut(**entry)


async def get_workspace_knowledge_graph(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    entity_type: str | None = None,
    q: str | None = None,
    max_nodes: int = 120,
    include_noise: bool = False,
    project_id: uuid.UUID | None = None,
    exclude_doc_ids: set[str] | None = None,
    scope_doc_ids: list[uuid.UUID] | None = None,
    viewer_user_id: uuid.UUID | None = None,
    include_unapproved: bool = False,
) -> KnowledgeGraphOut:
    docs = await load_analysis_documents(
        db,
        workspace_id,
        project_id=project_id,
        exclude_doc_ids=exclude_doc_ids,
        scope_doc_ids=scope_doc_ids,
        viewer_user_id=viewer_user_id,
        include_unapproved=include_unapproved,
    )
    all_entities, all_relations = await _load_current_graph(
        db, workspace_id, {str(doc.id) for doc in docs}, include_embeddings=True
    )

    # Academic noise filtering happens after source authorization for nodes and edges.
    clean_entities = [e for e in all_entities if include_noise or not is_noise_academic_term(e.name)]
    if not clean_entities and project_id is None and not exclude_doc_ids:
        clean_entities = all_entities

    type_counts: dict[str, int] = {}
    doc_ids_set: set[str] = set()
    entity_by_id: dict[uuid.UUID, KGEntity] = {}
    for ent in clean_entities:
        entity_by_id[ent.id] = ent
        type_counts[ent.entity_type] = type_counts.get(ent.entity_type, 0) + 1
        for did in ent.source_doc_ids or []:
            doc_ids_set.add(str(did))

    filtered_entities = list(clean_entities)
    if entity_type and entity_type.strip():
        et = entity_type.strip()
        filtered_entities = [e for e in filtered_entities if e.entity_type == et]
    if q and q.strip():
        needle = q.strip().casefold()
        filtered_entities = [
            e
            for e in filtered_entities
            if needle in (e.name or "").casefold() or needle in (e.description or "").casefold()
        ]

    # 2. Pre-score clean entities by explicit relation degree + mention frequency + doc coverage,
    #    and select the top connected core backbone (default <= 120 nodes) so massive corpora stay crisp & connected.
    cand_ids = {e.id for e in filtered_entities}
    deg_counter: dict[uuid.UUID, int] = {e.id: 0 for e in filtered_entities}
    for r in all_relations:
        if r.source_entity_id in cand_ids and r.target_entity_id in cand_ids and r.source_entity_id != r.target_entity_id:
            deg_counter[r.source_entity_id] = deg_counter.get(r.source_entity_id, 0) + 1
            deg_counter[r.target_entity_id] = deg_counter.get(r.target_entity_id, 0) + 1

    # Also compute chunk co-occurrence signal for ranking
    chunk_members: dict[str, list[uuid.UUID]] = {}
    for e in filtered_entities:
        for cid in (e.source_chunk_ids or [])[:8]:
            chunk_members.setdefault(str(cid), []).append(e.id)

    effective_max = max(20, min(300, int(max_nodes)))
    if len(filtered_entities) > effective_max and not (q and q.strip()):
        def _backbone_score(ent: KGEntity) -> tuple[int, float]:
            deg = deg_counter.get(ent.id, 0)
            mentions = ent.mention_count or 1
            docs_cov = len(ent.source_doc_ids or [])
            has_conn = 1 if deg > 0 else 0
            return (has_conn, deg * 2.5 + math.log1p(mentions) * 2.0 + docs_cov * 2.2)

        filtered_entities.sort(key=_backbone_score, reverse=True)
        filtered_entities = filtered_entities[:effective_max]

    node_ids = {e.id for e in filtered_entities}
    id_by_str = {str(e.id): e for e in filtered_entities}

    # Explicit LLM-extracted relations within the selected core backbone
    filtered_edges = [
        r
        for r in all_relations
        if r.source_entity_id in node_ids and r.target_entity_id in node_ids and r.source_entity_id != r.target_entity_id
    ]
    existing_undirected: set[tuple[str, str]] = set()
    for r in filtered_edges:
        u, v = str(r.source_entity_id), str(r.target_entity_id)
        existing_undirected.add((u, v) if u < v else (v, u))

    edges: list[KGEdgeOut] = [
        KGEdgeOut(
            id=r.id,
            source_entity_id=r.source_entity_id,
            target_entity_id=r.target_entity_id,
            source_name=entity_by_id[r.source_entity_id].name if r.source_entity_id in entity_by_id else "",
            target_name=entity_by_id[r.target_entity_id].name if r.target_entity_id in entity_by_id else "",
            relation_type=r.relation_type,
            description=r.description or "",
            weight=float(r.weight or 1.0),
            source_doc_ids=[str(x) for x in (r.source_doc_ids or [])],
        )
        for r in filtered_edges
    ]

    # 3. Synthesize scientific Cross-Language Semantic Bridges (ZH <-> EN, keeping nodes separate!)
    embeddings_map: dict[str, list[float]] = {}
    for e in filtered_entities:
        if e.embedding is not None:
            try:
                vec = [float(x) for x in list(e.embedding)]
                if vec:
                    embeddings_map[str(e.id)] = vec
            except TypeError:
                pass

    bilingual_bridges = await asyncio.to_thread(
        find_bilingual_bridge_pairs,
        [str(e.id) for e in filtered_entities],
        {str(e.id): e.name for e in filtered_entities},
        embeddings_map,
        0.76,
    )
    for u_str, v_str, bw in bilingual_bridges:
        pair = (u_str, v_str) if u_str < v_str else (v_str, u_str)
        if pair in existing_undirected:
            continue
        existing_undirected.add(pair)
        eu = id_by_str[u_str]
        ev = id_by_str[v_str]
        edges.append(
            KGEdgeOut(
                id=uuid.uuid5(uuid.NAMESPACE_DNS, f"kg-bridge:{pair[0]}:{pair[1]}"),
                source_entity_id=eu.id,
                target_entity_id=ev.id,
                source_name=eu.name,
                target_name=ev.name,
                relation_type="跨语言语义桥接",
                description="基于双语学术术语对齐与多语种向量相似度自动建立的跨语言关联",
                weight=round(float(bw), 3),
                source_doc_ids=list(dict.fromkeys([*(str(x) for x in (eu.source_doc_ids or [])), *(str(x) for x in (ev.source_doc_ids or []))]))[:6],
            )
        )

    # 4. Synthesize chunk co-occurrence edges to weave disconnected islands into a coherent research network
    co_pair_counts: dict[tuple[str, str], int] = {}
    for cid, members in chunk_members.items():
        active = [str(mid) for mid in members if mid in node_ids]
        if len(active) < 2:
            continue
        uniq = sorted(set(active))[:14]
        for i in range(len(uniq)):
            for j in range(i + 1, len(uniq)):
                pair = (uniq[i], uniq[j])
                co_pair_counts[pair] = co_pair_counts.get(pair, 0) + 1

    # Add strongest chunk co-occurrence links (capped so graph stays airy and structured)
    co_candidates = [
        (pair, cnt)
        for pair, cnt in co_pair_counts.items()
        if pair not in existing_undirected and cnt >= 1
    ]
    co_candidates.sort(key=lambda item: item[1], reverse=True)
    added_co_per_node: dict[str, int] = {}
    max_co_edges = max(40, len(filtered_entities) * 2)
    added_co_total = 0
    for (u_str, v_str), cnt in co_candidates:
        if added_co_total >= max_co_edges:
            break
        # Require cnt >= 2 for already well-connected pairs; allow cnt == 1 to rescue degree-0/1 nodes
        if cnt < 2 and added_co_per_node.get(u_str, 0) >= 2 and added_co_per_node.get(v_str, 0) >= 2:
            continue
        if added_co_per_node.get(u_str, 0) >= 4 or added_co_per_node.get(v_str, 0) >= 4:
            continue
        existing_undirected.add((u_str, v_str))
        added_co_per_node[u_str] = added_co_per_node.get(u_str, 0) + 1
        added_co_per_node[v_str] = added_co_per_node.get(v_str, 0) + 1
        added_co_total += 1
        eu = id_by_str[u_str]
        ev = id_by_str[v_str]
        edges.append(
            KGEdgeOut(
                id=uuid.uuid5(uuid.NAMESPACE_DNS, f"kg-co:{u_str}:{v_str}"),
                source_entity_id=eu.id,
                target_entity_id=ev.id,
                source_name=eu.name,
                target_name=ev.name,
                relation_type="共现关联",
                description=f"在 {cnt} 个文献段落窗口中共现",
                weight=round(0.8 + cnt * 0.6, 2),
                source_doc_ids=list(dict.fromkeys([*(str(x) for x in (eu.source_doc_ids or [])), *(str(x) for x in (ev.source_doc_ids or []))]))[:6],
            )
        )

    # 5. Drop residual isolated singletons (degree == 0) when we have a healthy connected backbone
    connected_node_strs: set[str] = set()
    for edge in edges:
        connected_node_strs.add(str(edge.source_entity_id))
        connected_node_strs.add(str(edge.target_entity_id))
    if len(connected_node_strs) >= 8 and not (q and q.strip()):
        filtered_entities = [e for e in filtered_entities if str(e.id) in connected_node_strs]

    # 6. Run VOSviewer/GraphRAG-style macro Louvain community detection off the main event loop
    analytics = await asyncio.to_thread(
        compute_network_analytics,
        [str(e.id) for e in filtered_entities],
        {str(e.id): e.name for e in filtered_entities},
        {str(e.id): e.entity_type for e in filtered_entities},
        {str(e.id): float(e.mention_count or 1) for e in filtered_entities},
        [
            (str(r.source_entity_id), str(r.target_entity_id), float(r.weight or 1.0))
            for r in edges
        ],
        7,
    )

    nodes = [
        KGNodeOut(
            id=e.id,
            name=e.name,
            entity_type=e.entity_type,
            description=e.description or "",
            mention_count=e.mention_count or 1,
            source_doc_ids=[str(x) for x in (e.source_doc_ids or [])],
            source_chunk_ids=[str(x) for x in (e.source_chunk_ids or [])],
            degree=analytics.node_metrics[str(e.id)]["degree"],
            weighted_degree=analytics.node_metrics[str(e.id)]["weighted_degree"],
            pagerank=analytics.node_metrics[str(e.id)]["pagerank"],
            betweenness=analytics.node_metrics[str(e.id)]["betweenness"],
            k_core=analytics.node_metrics[str(e.id)]["k_core"],
            community_id=analytics.node_metrics[str(e.id)]["community_id"],
            community_label=analytics.node_metrics[str(e.id)]["community_label"],
            tier=analytics.node_metrics[str(e.id)]["tier"],
        )
        for e in filtered_entities
    ]

    return KnowledgeGraphOut(
        nodes=nodes,
        edges=edges,
        communities=analytics.communities,
        stats=KGStatsOut(
            entity_count=len(nodes),
            relation_count=len(edges),
            type_counts=type_counts,
            doc_coverage=len(doc_ids_set),
            community_count=analytics.community_count,
            modularity_q=analytics.modularity_q,
            density=analytics.density,
            avg_clustering=analytics.avg_clustering,
        ),
    )


async def query_knowledge_graph_context(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    query: str,
    query_vector: list[float] | None = None,
    top_k: int = 8,
    embedding_client: EmbeddingClient | None = None,
    *,
    scope_doc_ids: list[uuid.UUID] | None = None,
    viewer_user_id: uuid.UUID | None = None,
    include_unapproved: bool = False,
) -> dict[str, Any]:
    cleaned = (query or "").strip()
    if not cleaned:
        return {"entities": [], "relations": [], "summary_text": ""}

    docs = await load_analysis_documents(
        db,
        workspace_id,
        scope_doc_ids=scope_doc_ids,
        viewer_user_id=viewer_user_id,
        include_unapproved=include_unapproved,
    )
    entities, relations = await _load_current_graph(db, workspace_id, {str(doc.id) for doc in docs})
    entities = [e for e in entities if not is_noise_academic_term(e.name)]
    if not entities:
        return {"entities": [], "relations": [], "summary_text": ""}

    ent_by_id = {e.id: e for e in entities}

    emb_client = embedding_client or get_embedding_client()
    q_vec = query_vector
    if q_vec is None and emb_client.is_configured:
        has_any_emb = await db.scalar(
            select(KGEntity.id)
            .where(KGEntity.id.in_(ent_by_id), KGEntity.embedding.is_not(None))
            .limit(1)
        )
        if has_any_emb is not None:
            try:
                vecs = await emb_client.embed_texts([cleaned])
                if vecs and vecs[0]:
                    q_vec = vecs[0]
            except Exception as exc:
                logger.debug("KG 查询向量化跳过: %s", exc)

    scored_entities: list[tuple[Any, float]] = []
    if q_vec is not None and len(q_vec) == 1024:
        used_pgvector = False
        try:
            bind = db.get_bind()
            if bind is not None and bind.dialect.name == "postgresql" and hasattr(KGEntity.embedding, "cosine_distance"):
                dist_col = KGEntity.embedding.cosine_distance(q_vec).label("dist")
                vec_rows = (
                    await db.execute(
                        select(KGEntity.id, dist_col)
                        .where(KGEntity.id.in_(ent_by_id), KGEntity.embedding.is_not(None))
                        .order_by(dist_col.asc())
                        .limit(top_k)
                    )
                ).all()
                scored_entities = [
                    (ent_by_id[eid], max(0.0, 1.0 - float(dist)))
                    for eid, dist in vec_rows
                    if eid in ent_by_id and dist is not None and (1.0 - float(dist)) > 0.25
                ]
                used_pgvector = True
        except Exception:
            used_pgvector = False

        if not used_pgvector:
            emb_rows = (
                await db.execute(
                    select(KGEntity.id, KGEntity.embedding).where(
                        KGEntity.id.in_(ent_by_id), KGEntity.embedding.is_not(None)
                    )
                )
            ).all()
            for eid, emb in emb_rows:
                if eid not in ent_by_id:
                    continue
                sim = _cosine_sim(q_vec, emb)
                if sim > 0.25:
                    scored_entities.append((ent_by_id[eid], sim))
            scored_entities.sort(key=lambda pair: pair[1], reverse=True)
            scored_entities = scored_entities[:top_k]

    # Lexical fallback / supplement if vector search yielded too few hits
    if len(scored_entities) < top_k:
        seen_ids = {ent.id for ent, _ in scored_entities}
        q_lower = cleaned.casefold()
        tokens = [t for t in re.split(r"[\s,，。；;、]+", q_lower) if len(t) >= 2]
        lex_hits: list[tuple[KGEntity, float]] = []
        for ent in entities:
            if ent.id in seen_ids:
                continue
            hay = f"{ent.name} {ent.description}".casefold()
            score = 0.0
            if ent.name.casefold() in q_lower:
                score += 2.0
            for tok in tokens:
                if tok in hay:
                    score += 1.0
            if score > 0:
                lex_hits.append((ent, score))
        lex_hits.sort(key=lambda pair: (pair[1], pair[0].mention_count or 1), reverse=True)
        scored_entities.extend(lex_hits[: max(0, top_k - len(scored_entities))])

    if not scored_entities:
        return {"entities": [], "relations": [], "summary_text": ""}

    seed_entities = [ent for ent, _ in scored_entities[:top_k]]
    seed_ids = {ent.id for ent in seed_entities}

    # Expand through the authorized relation set. Hidden edges cannot affect top-k selection.
    hop1_rels = [
        rel for rel in relations if rel.source_entity_id in seed_ids or rel.target_entity_id in seed_ids
    ][:24]
    neighbor_ids = set(seed_ids)
    for rel in hop1_rels:
        neighbor_ids.update((rel.source_entity_id, rel.target_entity_id))

    extra_ids = neighbor_ids - seed_ids
    hop2_rels = [
        rel for rel in relations if rel.source_entity_id in extra_ids or rel.target_entity_id in extra_ids
    ][:12]
    for rel in hop2_rels:
        neighbor_ids.update((rel.source_entity_id, rel.target_entity_id))

    all_rel_map: dict[uuid.UUID, KGRelation] = {r.id: r for r in [*hop1_rels, *hop2_rels]}
    rel_list = list(all_rel_map.values())[:24]

    ent_map: dict[uuid.UUID, KGEntity] = {e.id: e for e in entities if e.id in neighbor_ids}

    entity_dicts = [
        {
            "id": str(ent.id),
            "name": ent.name,
            "entity_type": ent.entity_type,
            "description": ent.description or "",
            "mention_count": ent.mention_count or 1,
            "source_doc_ids": [str(x) for x in (ent.source_doc_ids or [])],
        }
        for ent in seed_entities
    ]
    relation_dicts = [
        {
            "id": str(rel.id),
            "source": ent_map[rel.source_entity_id].name if rel.source_entity_id in ent_map else "",
            "target": ent_map[rel.target_entity_id].name if rel.target_entity_id in ent_map else "",
            "relation_type": rel.relation_type,
            "description": rel.description or "",
            "weight": float(rel.weight or 1.0),
        }
        for rel in rel_list
        if rel.source_entity_id in ent_map and rel.target_entity_id in ent_map
    ]

    summary_lines: list[str] = []
    if entity_dicts:
        summary_lines.append("【命中的科研知识图谱实体】")
        for ed in entity_dicts:
            desc_part = f"：{ed['description']}" if ed["description"] else ""
            summary_lines.append(f"- {ed['name']}（{ed['entity_type']}）{desc_part}")
    if relation_dicts:
        summary_lines.append("【关联图谱关系路径】")
        for rd in relation_dicts[:15]:
            desc_part = f"（{rd['description']}）" if rd["description"] else ""
            summary_lines.append(f"- {rd['source']} --[{rd['relation_type']}]--> {rd['target']}{desc_part}")

    return {
        "entities": entity_dicts,
        "relations": relation_dicts,
        "summary_text": "\n".join(summary_lines),
    }

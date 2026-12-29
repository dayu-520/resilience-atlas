"""
AI-Powered Graph Intelligence Engine for Pure Knowledge Graph, Co-occurrence Network,
and Topic Chord Analysis (strictly decoupled from Q&A RAG pipelines).

Capabilities:
  1. `refine_knowledge_graph_with_ai`: Cross-lingual `bge-m3` embedding clustering +
     batched LLM adjudication for entity deduplication, noise pruning, type correction,
     and parallel relation consolidation.
  2. `refine_cooccurrence_terms_with_ai`: Domain-adaptive LLM synonym unification and
     corpus-specific noise filtering for bibliometric co-occurrence networks.
  3. `cluster_chunks_semantically_with_embeddings`: Cross-lingual embedding KMeans++
     clustering (BERTopic-style) for semantic topic chord diagrams.
  4. `generate_graph_ai_insight`: Topology-grounded AI scientific insights (community
     profiles, betweenness bridge concepts, and inter-community structural holes / gaps).
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timezone
from typing import Any

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..llm import EmbeddingClient, LLMClient, get_embedding_client, get_llm_client
from ..models import Document, KGEntity, KGRelation
from ..schemas import (
    GraphBridgeConceptOut,
    GraphCommunityProfileOut,
    GraphInsightOut,
    GraphResearchGapOut,
    KGRefineResultOut,
)
from .analysis_snapshots import load_analysis_documents
from .bibliometrics import is_noise_academic_term

logger = logging.getLogger(__name__)

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_CLEAN_KEY_RE = re.compile(r"[\s\-_—–·()（）\[\]【】\"'“”‘’.,，。:：;/\\]+")

# Generic non-entity / boilerplate fragments that small LLMs occasionally extract as KG nodes
_KG_NOISE_EXACT = frozenset(
    {
        "新技术", "新方法", "新模式", "新范式", "新思路", "新路径", "问题", "挑战", "对策",
        "建议", "现状", "趋势", "展望", "结论", "摘要", "引言", "本文", "本研究", "作者",
        "案例", "数据", "模型", "系统", "方法", "技术", "政策", "指标", "因素", "要素",
        "结果", "分析", "评估", "评价", "研究", "规划", "设计", "建设", "发展", "应用",
        "目标", "任务", "功能", "作用", "机制", "框架", "体系", "结构", "模式", "策略",
        "需求点集合", "候选点集合", "研究区域", "研究对象", "研究方法", "实验结果",
        "case study", "data", "model", "method", "system", "result", "results",
        "analysis", "approach", "framework", "study", "paper", "research", "technology",
    }
)


def _now_utc() -> datetime:
    return datetime.now(timezone.utc)


def _parse_json_object(raw: str) -> dict[str, Any] | None:
    text = (raw or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        text = _JSON_FENCE_RE.sub("", text).strip()
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        start = text.find("{")
        if start != -1:
            try:
                obj, _ = json.JSONDecoder().raw_decode(text[start:])
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                pass
    return None


def _norm_key(name: str) -> str:
    return _CLEAN_KEY_RE.sub("", (name or "").strip().casefold())


def _is_paper_title_or_noise_entity(name: str, doc_title_norms: set[str]) -> bool:
    s = (name or "").strip()
    if not s or len(s) < 2:
        return True
    low = s.casefold()
    if low in _KG_NOISE_EXACT:
        return True
    if is_noise_academic_term(s):
        return True
    # Reject entities that are essentially an entire paper title (>= 22 CJK chars or >= 65 ASCII chars)
    cjk_len = sum(1 for ch in s if "\u4e00" <= ch <= "\u9fff")
    if cjk_len >= 22 or len(s) >= 68:
        return True
    nk = _norm_key(s)
    if len(nk) >= 12:
        for tnorm in doc_title_norms:
            if nk == tnorm or (len(nk) >= 16 and nk in tnorm and len(nk) >= len(tnorm) * 0.72):
                return True
    return False


def _merge_id_lists(base: list[Any] | None, extra: list[Any] | None) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in [*(base or []), *(extra or [])]:
        s = str(item)
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _choose_primary_entity(cluster: list[KGEntity]) -> tuple[KGEntity, str, str]:
    """Pick primary entity & canonical name preferring bilingual/Chinese authoritative forms and higher doc support."""
    from .knowledge_graph import canonical_kg_entity_name, sanitize_kg_entity

    def _score(e: KGEntity) -> tuple[int, int, int, int, int]:
        cname, _, _ = sanitize_kg_entity(e.name, e.entity_type, e.description or "")
        has_zh = 1 if any("\u4e00" <= ch <= "\u9fff" for ch in cname) else 0
        has_paren_acr = 1 if re.search(r"[（(][A-Za-z0-9\-]{2,12}[）)]", cname) else 0
        doc_cnt = len(e.source_doc_ids or [])
        mentions = int(e.mention_count or 1)
        has_emb = 1 if e.embedding is not None else 0
        return (doc_cnt, mentions, has_zh + has_paren_acr, has_emb, -len(cname))

    ordered = sorted(cluster, key=_score, reverse=True)
    primary = ordered[0]
    cname, ctype, _ = sanitize_kg_entity(primary.name, primary.entity_type, primary.description or "")
    canon = canonical_kg_entity_name(cname) or primary.name.strip()
    return primary, canon, ctype


async def _adjudicate_entity_clusters_with_llm(
    client: LLMClient,
    clusters: list[dict[str, Any]],
    active_types: list[str] | tuple[str, ...],
) -> dict[int, dict[str, Any]]:
    """Ask LLM in compact batches to adjudicate medium-confidence candidate synonym clusters."""
    if not clusters or not client.is_configured:
        return {}

    batch_size = 18
    batches = [clusters[i : i + batch_size] for i in range(0, len(clusters), batch_size)]
    sem = asyncio.Semaphore(3)
    decisions: dict[int, dict[str, Any]] = {}

    types_str = "、".join(t for t in active_types if t) if active_types else ""
    type_guidance = (
        f"最准确的语义类别 `entity_type`（优先从当前语料已有类别中选择：{types_str}；若均不贴合可给出简洁中文类别名 2-8 字）"
        if types_str
        else "最准确的简洁中文语义类别 `entity_type`（2-8 字，贴合该实体所属学科）"
    )
    sys_prompt = (
        "你是跨学科科研知识图谱语义消歧专家。输入若干实体候选簇（可能包含中英文同义词、大小写/缩写变体、或被误聚在一起的不同概念）。\n"
        "请对每个簇给出严格 JSON 裁决：\n"
        "- 若簇内实体指向同一科研概念（例如中英文等价概念、全称与缩写变体），"
        f"设置 `action: \"merge\"`，给出最规范的中文主名 `canonical_name`（必要时带英文缩写）和{type_guidance}；\n"
        "- 若簇内实体实际上是不同概念，设置 `action: \"split\"`；\n"
        "- 若簇内全是无意义泛词/论文标题/噪音，设置 `action: \"drop\"`。\n"
        '严格仅输出 JSON 对象：{"decisions": [{"cluster_id": 0, "action": "merge|split|drop", "canonical_name": "...", "entity_type": "..."}]}'
    )

    async def _run_batch(batch: list[dict[str, Any]]) -> None:
        compact = [
            {
                "cluster_id": item["cluster_id"],
                "max_sim": round(item["max_sim"], 3),
                "members": [
                    {"name": m["name"], "type": m["type"], "docs": m["docs"]}
                    for m in item["members"][:8]
                ],
            }
            for item in batch
        ]
        async with sem:
            try:
                res = await client.complete(
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": json.dumps({"clusters": compact}, ensure_ascii=False)},
                    ],
                    temperature=0.0,
                    max_tokens=1400,
                    response_format={"type": "json_object"},
                    extra_body={"enable_thinking": False},
                )
                parsed = _parse_json_object(res.content or "")
                if not parsed:
                    return
                for row in parsed.get("decisions") or []:
                    if not isinstance(row, dict):
                        continue
                    cid = row.get("cluster_id")
                    if isinstance(cid, int):
                        decisions[cid] = row
            except Exception as exc:
                logger.warning("KG LLM 语义消歧批处理跳过: %s", exc)

    await asyncio.gather(*(_run_batch(b) for b in batches))
    return decisions


async def consolidate_entity_types_with_llm(
    client: LLMClient,
    type_profiles: list[dict[str, Any]],
    *,
    max_types: int = 8,
) -> dict[str, str]:
    """Consolidate fragmented or synonymous dynamic KG entity categories into 5-8 clean,
    corpus-authentic categories so the graph legend and filters stay crisp."""
    if not client.is_configured or len(type_profiles) <= max_types:
        return {}

    sys_prompt = (
        "你是知识图谱本体归并专家。下方列表展示当前文献图谱中自动形成的实体类别、节点数量及代表实体。\n"
        f"由于类别数量偏多或存在近义拆分，请基于这些真实实体内容，将它们收敛合并为 5-{max_types} 个语义清晰、互斥、贴合本批资料学科主题的简洁中文大类（每个类名 2-8 字）。\n"
        "要求：\n"
        "1. 每个输入类别都必须映射到某个最终大类；\n"
        "2. 保留已有高质量大类名，仅合并近义/过细/边缘类别；严禁套用与代表实体无关的行业标签。\n"
        '严格仅输出 JSON：{"mapping": {"原类别名": "合并后规范大类名"}}'
    )
    compact = [
        {
            "type": p["type"],
            "count": int(p.get("count", 0)),
            "samples": list(p.get("samples", []))[:6],
        }
        for p in type_profiles[:36]
    ]
    try:
        res = await asyncio.wait_for(
            client.complete(
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": json.dumps({"categories": compact}, ensure_ascii=False)},
                ],
                temperature=0.0,
                max_tokens=900,
                response_format={"type": "json_object"},
                extra_body={"enable_thinking": False},
            ),
            timeout=25.0,
        )
        parsed = _parse_json_object(res.content or "")
        if not parsed:
            return {}
        raw_map = parsed.get("mapping")
        if not isinstance(raw_map, dict):
            return {}
        out: dict[str, str] = {}
        known_sources = {str(p["type"]) for p in type_profiles}
        for src, dst in raw_map.items():
            s = str(src or "").strip()
            d = re.sub(r"\s+", " ", str(dst or "")).strip(" \t\r\n：:、，,。;；\"'“”()（）[]【】")[:20]
            if s in known_sources and 2 <= len(d) <= 16:
                out[s] = d
        return out
    except Exception as exc:
        logger.warning("KG 动态类别自动收敛跳过: %s", exc)
        return {}


async def refine_knowledge_graph_with_ai(
    db: AsyncSession,
    workspace_id: uuid.UUID,
    *,
    project_id: uuid.UUID | None = None,
    use_llm: bool = True,
    similarity_threshold: float = 0.87,
    viewer_user_id: uuid.UUID | None = None,
    include_unapproved: bool = True,
    llm_client: LLMClient | None = None,
    embedding_client: EmbeddingClient | None = None,
) -> KGRefineResultOut:
    """Perform cross-lingual embedding clustering + batched LLM adjudication to deduplicate
    KG entities, remove paper-title/generic noise, consolidate dynamic categories, and merge parallel edges."""
    from .knowledge_graph import (
        _clean_dynamic_type_label,
        _is_legacy_fixed_type,
        canonical_kg_entity_name,
        normalize_kg_relation_type,
        sanitize_kg_entity,
    )

    docs = await load_analysis_documents(
        db,
        workspace_id,
        project_id=project_id,
        viewer_user_id=viewer_user_id,
        include_unapproved=include_unapproved,
    )
    scoped_doc_ids = {str(d.id) for d in docs}
    doc_title_norms = {_norm_key(d.title) for d in docs if d.title}
    if not scoped_doc_ids:
        return KGRefineResultOut(workspace_id=workspace_id, project_id=project_id)

    all_entities = list(
        (await db.scalars(select(KGEntity).where(KGEntity.workspace_id == workspace_id))).all()
    )
    all_relations = list(
        (await db.scalars(select(KGRelation).where(KGRelation.workspace_id == workspace_id))).all()
    )

    # Scope to entities participating in the selected project (or whole workspace)
    scoped_entities = [
        e for e in all_entities
        if (set(str(x) for x in (e.source_doc_ids or [])) & scoped_doc_ids)
    ]
    scoped_entity_ids = {e.id for e in scoped_entities}
    scoped_relations = [
        r for r in all_relations
        if r.source_entity_id in scoped_entity_ids and r.target_entity_id in scoped_entity_ids
    ]

    before_entities = len(scoped_entities)
    relations_before = len(scoped_relations)
    if before_entities == 0:
        return KGRefineResultOut(workspace_id=workspace_id, project_id=project_id)

    # 1. Backfill missing 1024-dim embeddings for scoped entities so cross-lingual similarity works
    emb_client = embedding_client or get_embedding_client()
    missing_emb = [e for e in scoped_entities if e.embedding is None]
    if missing_emb and emb_client.is_configured:
        try:
            texts = [f"{e.name} [{e.entity_type}]: {(e.description or '')[:120]}" for e in missing_emb]
            vecs = await emb_client.embed_texts(texts, batch_size=32)
            if vecs and len(vecs) == len(missing_emb):
                for ent, vec in zip(missing_emb, vecs):
                    if vec and len(vec) == 1024:
                        ent.embedding = vec
                await db.flush()
        except Exception as exc:
            logger.warning("KG 精炼前补齐实体向量失败，继续使用已有向量与规则: %s", exc)

    # 2. Identify deterministic noise / paper-title pseudo-entities (only drop if exclusive to scoped docs)
    noise_ids: set[uuid.UUID] = set()
    sample_removed: list[str] = []
    surviving: list[KGEntity] = []
    for e in scoped_entities:
        ent_docs = {str(x) for x in (e.source_doc_ids or [])}
        exclusive_to_scope = project_id is None or ent_docs <= scoped_doc_ids
        if exclusive_to_scope and _is_paper_title_or_noise_entity(e.name, doc_title_norms):
            noise_ids.add(e.id)
            if len(sample_removed) < 15:
                sample_removed.append(e.name)
            continue
        surviving.append(e)

    # 3. Build candidate synonym clusters via:
    #    (a) Exact canonical alias / normalized-string collision
    #    (b) 1024-dim cross-lingual embedding cosine similarity >= similarity_threshold
    n = len(surviving)
    uf = _UnionFind(n)
    pair_sims: dict[tuple[int, int], float] = {}

    # (a) Canonical & string-normalized grouping
    by_canon: dict[str, list[int]] = defaultdict(list)
    for idx, e in enumerate(surviving):
        cname = canonical_kg_entity_name(e.name)
        ck = _norm_key(cname)
        if ck:
            by_canon[ck].append(idx)
    for idxs in by_canon.values():
        if len(idxs) > 1:
            for j in idxs[1:]:
                uf.union(idxs[0], j)
                pair_sims[(min(idxs[0], j), max(idxs[0], j))] = 0.99

    # (b) Cross-lingual bge-m3 embedding cosine similarity matrix (chunked for low memory)
    emb_indices: list[int] = []
    emb_rows: list[np.ndarray] = []
    for idx, e in enumerate(surviving):
        if e.embedding is not None:
            try:
                arr = np.asarray(e.embedding, dtype=np.float32)
                if arr.ndim == 1 and arr.shape[0] >= 64:
                    norm = float(np.linalg.norm(arr))
                    if norm > 1e-8:
                        emb_indices.append(idx)
                        emb_rows.append(arr / norm)
            except Exception:
                continue

    if len(emb_rows) >= 2:
        mat = np.vstack(emb_rows)  # shape (M, D)
        m = mat.shape[0]
        block = 512
        for start in range(0, m, block):
            end = min(m, start + block)
            sims = mat[start:end] @ mat.T  # (end-start, M)
            for local_i in range(end - start):
                gi = start + local_i
                row_sims = sims[local_i]
                # Only inspect upper triangle (gj > gi) with similarity >= threshold
                hits = np.where(row_sims[gi + 1 :] >= similarity_threshold)[0]
                for offset in hits:
                    gj = gi + 1 + int(offset)
                    sim_val = float(row_sims[gj])
                    orig_i, orig_j = emb_indices[gi], emb_indices[gj]
                    uf.union(orig_i, orig_j)
                    key = (min(orig_i, orig_j), max(orig_i, orig_j))
                    if sim_val > pair_sims.get(key, 0.0):
                        pair_sims[key] = sim_val

    # Collect multi-member clusters
    comp_map: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        comp_map[uf.find(idx)].append(idx)

    auto_merge_clusters: list[tuple[list[KGEntity], str | None, str | None]] = []
    llm_review_clusters: list[dict[str, Any]] = []

    for members_idx in comp_map.values():
        if len(members_idx) < 2:
            continue
        # Cap overly broad transitive chains (>12 members) by keeping only strong edges >= 0.91
        if len(members_idx) > 12:
            sub_uf = _UnionFind(len(members_idx))
            for a_pos in range(len(members_idx)):
                for b_pos in range(a_pos + 1, len(members_idx)):
                    ia, ib = members_idx[a_pos], members_idx[b_pos]
                    if pair_sims.get((min(ia, ib), max(ia, ib)), 0.0) >= max(0.92, similarity_threshold + 0.04):
                        sub_uf.union(a_pos, b_pos)
            sub_groups: dict[int, list[int]] = defaultdict(list)
            for pos, orig in enumerate(members_idx):
                sub_groups[sub_uf.find(pos)].append(orig)
            iter_groups = [g for g in sub_groups.values() if len(g) >= 2]
        else:
            iter_groups = [members_idx]

        for grp in iter_groups:
            max_sim = max(
                (pair_sims.get((min(a, b), max(a, b)), 0.0) for i, a in enumerate(grp) for b in grp[i + 1 :]),
                default=0.0,
            )
            ents = [surviving[i] for i in grp]
            same_type = len({e.entity_type for e in ents}) == 1
            if max_sim >= 0.94 and same_type:
                auto_merge_clusters.append((ents, None, None))
            else:
                llm_review_clusters.append(
                    {
                        "cluster_id": len(llm_review_clusters),
                        "max_sim": max_sim,
                        "entities": ents,
                        "members": [
                            {"name": e.name, "type": e.entity_type, "docs": len(e.source_doc_ids or [])}
                            for e in ents
                        ],
                    }
                )

    # 4. Run batched LLM adjudication on medium-confidence clusters (cap at top 120 most impactful clusters)
    active_type_counter = Counter(
        _clean_dynamic_type_label(e.entity_type)
        for e in surviving
        if _clean_dynamic_type_label(e.entity_type)
    )
    active_types = [t for t, _ in active_type_counter.most_common(12)]

    client = llm_client or get_llm_client()
    used_llm = False
    llm_decisions: dict[int, dict[str, Any]] = {}
    if use_llm and client.is_configured and llm_review_clusters:
        llm_review_clusters.sort(
            key=lambda c: (sum(m["docs"] for m in c["members"]), c["max_sim"]),
            reverse=True,
        )
        for new_cid, c in enumerate(llm_review_clusters):
            c["cluster_id"] = new_cid
        to_review = llm_review_clusters[:120]
        llm_decisions = await _adjudicate_entity_clusters_with_llm(client, to_review, active_types)
        used_llm = bool(llm_decisions)

    for item in llm_review_clusters:
        dec = llm_decisions.get(item["cluster_id"])
        ents = item["entities"]
        if dec:
            action = str(dec.get("action") or "").strip().lower()
            if action == "drop":
                for e in ents:
                    ent_docs = {str(x) for x in (e.source_doc_ids or [])}
                    if project_id is None or ent_docs <= scoped_doc_ids:
                        noise_ids.add(e.id)
                        if len(sample_removed) < 15:
                            sample_removed.append(e.name)
                continue
            if action == "merge":
                cname = str(dec.get("canonical_name") or "").strip()[:160] or None
                ctype = _clean_dynamic_type_label(str(dec.get("entity_type") or ""))
                ctype = ctype if 2 <= len(ctype) <= 20 else None
                auto_merge_clusters.append((ents, cname, ctype))
                continue
            # action == "split": keep entities separate
            continue
        # Offline / unreviewed fallback: merge only high-confidence (>= 0.91) clusters
        if item["max_sim"] >= 0.91:
            auto_merge_clusters.append((ents, None, None))

    # 5. Apply merges, type sanitization, relation redirection, and noise removal atomically
    remap: dict[uuid.UUID, uuid.UUID] = {}
    entities_merged = 0
    merged_clusters = 0
    types_corrected = 0
    sample_merges: list[dict[str, Any]] = []
    entity_by_id = {e.id: e for e in all_entities}

    for ents, llm_name, llm_type in auto_merge_clusters:
        active = [e for e in ents if e.id not in noise_ids]
        if len(active) < 2:
            continue
        primary, default_name, default_type = _choose_primary_entity(active)
        final_name = (llm_name or default_name).strip()[:160]
        final_type = llm_type or default_type
        if primary.entity_type != final_type:
            primary.entity_type = final_type
            types_corrected += 1
        primary.name = final_name

        merged_names: list[str] = []
        for other in active:
            if other.id == primary.id:
                continue
            remap[other.id] = primary.id
            merged_names.append(other.name)
            primary.mention_count = int(primary.mention_count or 1) + int(other.mention_count or 1)
            primary.source_doc_ids = _merge_id_lists(primary.source_doc_ids, other.source_doc_ids)
            primary.source_chunk_ids = _merge_id_lists(primary.source_chunk_ids, other.source_chunk_ids)
            if other.description and len(other.description) > len(primary.description or ""):
                primary.description = other.description
            if primary.embedding is None and other.embedding is not None:
                primary.embedding = other.embedding
            entities_merged += 1

        merged_clusters += 1
        if len(sample_merges) < 15:
            sample_merges.append({"primary": final_name, "type": final_type, "merged": merged_names[:6]})

    # Sanitize remaining surviving entities while preserving corpus-induced dynamic categories
    surviving_final: list[KGEntity] = []
    for e in surviving:
        if e.id in noise_ids or e.id in remap:
            continue
        is_dynamic = bool(_clean_dynamic_type_label(e.entity_type)) and not _is_legacy_fixed_type(e.entity_type)
        cname, ctype, cdesc = sanitize_kg_entity(
            e.name,
            e.entity_type,
            e.description or "",
            dynamic_schema=is_dynamic,
        )
        if ctype and ctype != e.entity_type:
            e.entity_type = ctype
            types_corrected += 1
        if cname and cname != e.name:
            e.name = cname[:160]
        if cdesc and not e.description:
            e.description = cdesc
        surviving_final.append(e)

    # 5b. Consolidate fragmented dynamic categories if too many distinct labels accumulated (> 8)
    if use_llm and client.is_configured and surviving_final:
        by_type_entities: dict[str, list[KGEntity]] = defaultdict(list)
        for e in surviving_final:
            t = _clean_dynamic_type_label(e.entity_type) or "核心概念"
            by_type_entities[t].append(e)
        if len(by_type_entities) > 8:
            profiles = [
                {
                    "type": t,
                    "count": len(ents_list),
                    "samples": [
                        x.name
                        for x in sorted(ents_list, key=lambda k: int(k.mention_count or 1), reverse=True)[:6]
                    ],
                }
                for t, ents_list in sorted(by_type_entities.items(), key=lambda kv: len(kv[1]), reverse=True)
            ]
            type_remap = await consolidate_entity_types_with_llm(client, profiles, max_types=8)
            if type_remap:
                used_llm = True
                for e in surviving_final:
                    old_t = _clean_dynamic_type_label(e.entity_type)
                    new_t = type_remap.get(old_t)
                    if new_t and new_t != e.entity_type:
                        e.entity_type = new_t
                        types_corrected += 1

    # Redirect relations, normalize predicates, deduplicate parallel edges, and remove self-loops/dangling edges
    drop_entity_ids = noise_ids | set(remap.keys())
    keep_rel_by_key: dict[tuple[uuid.UUID, uuid.UUID, str], KGRelation] = {}
    rels_to_delete: list[uuid.UUID] = []

    for rel in all_relations:
        src_id = remap.get(rel.source_entity_id, rel.source_entity_id)
        tgt_id = remap.get(rel.target_entity_id, rel.target_entity_id)
        if src_id in noise_ids or tgt_id in noise_ids or src_id == tgt_id:
            rels_to_delete.append(rel.id)
            continue
        if src_id not in entity_by_id or tgt_id not in entity_by_id:
            rels_to_delete.append(rel.id)
            continue
        norm_pred = normalize_kg_relation_type(rel.relation_type)
        rkey = (src_id, tgt_id, norm_pred.casefold())
        existing_rel = keep_rel_by_key.get(rkey)
        if existing_rel is None:
            rel.source_entity_id = src_id
            rel.target_entity_id = tgt_id
            rel.relation_type = norm_pred
            keep_rel_by_key[rkey] = rel
        else:
            existing_rel.weight = float(existing_rel.weight or 1.0) + float(rel.weight or 1.0)
            existing_rel.source_doc_ids = _merge_id_lists(existing_rel.source_doc_ids, rel.source_doc_ids)
            existing_rel.source_chunk_ids = _merge_id_lists(existing_rel.source_chunk_ids, rel.source_chunk_ids)
            if rel.description and len(rel.description) > len(existing_rel.description or ""):
                existing_rel.description = rel.description
            rels_to_delete.append(rel.id)

    if rels_to_delete:
        await db.execute(delete(KGRelation).where(KGRelation.id.in_(rels_to_delete)))
    if drop_entity_ids:
        await db.execute(delete(KGEntity).where(KGEntity.id.in_(drop_entity_ids)))
    await db.commit()

    # Recompute post-refinement counts in scope
    remaining_scoped_ids = {
        remap.get(e.id, e.id) for e in surviving if e.id not in noise_ids
    }
    relations_after = sum(
        1
        for rel in keep_rel_by_key.values()
        if rel.source_entity_id in remaining_scoped_ids and rel.target_entity_id in remaining_scoped_ids
    )

    return KGRefineResultOut(
        workspace_id=workspace_id,
        project_id=project_id,
        before_entities=before_entities,
        after_entities=len(remaining_scoped_ids),
        merged_clusters=merged_clusters,
        entities_merged=entities_merged,
        noise_removed=len(noise_ids),
        types_corrected=types_corrected,
        relations_before=relations_before,
        relations_after=relations_after,
        used_llm=used_llm,
        sample_merges=sample_merges,
        sample_removed=sample_removed,
    )


async def refine_cooccurrence_terms_with_ai(
    selected_terms: list[dict[str, Any]],
    term_chunks_map: dict[str, set[str]],
    *,
    top_n: int,
    llm_client: LLMClient | None = None,
) -> tuple[list[dict[str, Any]], dict[str, set[str]], bool]:
    """Use 1 lightweight LLM call to perform domain-adaptive synonym merging (including ZH-EN pairs)
    and corpus-specific noise filtering on candidate co-occurrence terms.

    Gracefully returns the original statistical pool unchanged when LLM is unconfigured or fails.
    """
    if len(selected_terms) < 6:
        return selected_terms[:top_n], term_chunks_map, False
    client = llm_client or get_llm_client()
    if not client.is_configured:
        return selected_terms[:top_n], term_chunks_map, False

    by_term_lower: dict[str, dict[str, Any]] = {}
    for item in selected_terms:
        by_term_lower[str(item["term"]).strip().casefold()] = item
        by_term_lower[str(item["key"]).strip().casefold()] = item

    compact_terms = [str(item["term"]) for item in selected_terms[:72]]
    sys_prompt = (
        "你是文献计量专家。给定候选术语表，识别同义/中英等价词组(merges)与明显噪音词(drop)。"
        "切勿合并上下位不同概念。所有词必须原样来自输入列表。"
        '严格仅输出紧凑JSON：{"merges":[{"canonical":"...","aliases":["..."]}],"drop":["..."]}'
    )

    try:
        res = await asyncio.wait_for(
            client.complete(
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": "候选术语：" + "、".join(compact_terms)},
                ],
                temperature=0.0,
                max_tokens=550,
                response_format={"type": "json_object"},
                extra_body={"enable_thinking": False},
            ),
            timeout=15.0,
        )
        parsed = _parse_json_object(res.content or "")
        if not parsed:
            return selected_terms[:top_n], term_chunks_map, False
    except Exception as exc:
        logger.warning("共现网络 AI 词表精炼跳过，回退纯统计结果: %s", exc)
        return selected_terms[:top_n], term_chunks_map, False

    drop_keys: set[str] = set()
    for raw_drop in parsed.get("drop") or []:
        item = by_term_lower.get(str(raw_drop).strip().casefold())
        if item is not None:
            drop_keys.add(item["key"])

    # Guard against over-aggressive dropping (never drop > 30% of candidates)
    if len(drop_keys) > max(4, int(len(selected_terms) * 0.30)):
        drop_keys.clear()

    alias_to_canon_key: dict[str, str] = {}
    canon_display: dict[str, str] = {}
    for grp in parsed.get("merges") or []:
        if not isinstance(grp, dict):
            continue
        c_raw = str(grp.get("canonical") or "").strip()
        c_item = by_term_lower.get(c_raw.casefold())
        if c_item is None or c_item["key"] in drop_keys:
            continue
        ckey = c_item["key"]
        canon_display[ckey] = c_item["term"]
        for al in grp.get("aliases") or []:
            a_item = by_term_lower.get(str(al).strip().casefold())
            if a_item is None or a_item["key"] == ckey or a_item["key"] in drop_keys:
                continue
            alias_to_canon_key[a_item["key"]] = ckey

    if not drop_keys and not alias_to_canon_key:
        return selected_terms[:top_n], term_chunks_map, True

    merged_items: dict[str, dict[str, Any]] = {}
    merged_chunks: dict[str, set[str]] = defaultdict(set)

    for item in selected_terms:
        key = item["key"]
        if key in drop_keys:
            continue
        target_key = alias_to_canon_key.get(key, key)
        merged_chunks[target_key].update(term_chunks_map.get(key, set()))
        if target_key not in merged_items:
            cloned = dict(item)
            cloned["key"] = target_key
            if target_key in canon_display:
                cloned["term"] = canon_display[target_key]
            cloned["doc_ids"] = list(item.get("doc_ids") or item.get("sample_doc_ids") or [])
            cloned["sample_doc_ids"] = list(cloned["doc_ids"])
            merged_items[target_key] = cloned
        else:
            dst = merged_items[target_key]
            dst["frequency"] = int(dst.get("frequency", 0)) + int(item.get("frequency", 0))
            dst["tfidf"] = max(float(dst.get("tfidf", 0.0)), float(item.get("tfidf", 0.0)))
            dst_docs = list(
                dict.fromkeys(
                    [
                        *(dst.get("doc_ids") or dst.get("sample_doc_ids") or []),
                        *(item.get("doc_ids") or item.get("sample_doc_ids") or []),
                    ]
                )
            )
            dst["doc_ids"] = dst_docs
            dst["sample_doc_ids"] = dst_docs
            dst["doc_frequency"] = max(
                int(dst.get("doc_frequency", 0)),
                int(item.get("doc_frequency", 0)),
                len(dst_docs),
            )
            dst["chunk_frequency"] = len(merged_chunks[target_key])

    final_list = sorted(
        merged_items.values(),
        key=lambda x: (x.get("doc_frequency", 0), x.get("frequency", 0), x.get("tfidf", 0.0)),
        reverse=True,
    )[:top_n]
    final_chunks = {item["key"]: merged_chunks[item["key"]] for item in final_list}
    return final_list, final_chunks, True


def cluster_chunks_semantically_with_embeddings(
    chunk_ids: list[str],
    embeddings_by_id: dict[str, list[float]],
    num_topics: int,
    *,
    seed: int = 42,
) -> list[int] | None:
    """Cluster document chunks by cross-lingual 1024-dim embeddings using density-weighted cosine KMeans++.

    Because `bge-m3` aligns Chinese and English semantics into one shared vector space, papers
    discussing the same topic in different languages cluster together naturally instead of
    splitting by language as bag-of-words LDA tends to do.
    """
    valid_rows: list[np.ndarray] = []
    valid_positions: list[int] = []
    for idx, cid in enumerate(chunk_ids):
        vec = embeddings_by_id.get(cid)
        if vec is None:
            continue
        arr = np.asarray(vec, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] < 64:
            continue
        norm = float(np.linalg.norm(arr))
        if norm <= 1e-8:
            continue
        valid_positions.append(idx)
        valid_rows.append(arr / norm)

    D = len(valid_rows)
    K = max(2, min(int(num_topics), D))
    if D < max(K * 2, 6):
        return None

    X = np.vstack(valid_rows)
    rng = np.random.default_rng(seed)

    # Deterministic KMeans++ seeding over cosine distance (subsample density matrix if D > 900)
    if D > 900:
        sample_idx = rng.choice(D, size=500, replace=False)
        sim_ref = X @ X[sample_idx].T
    else:
        sim_ref = X @ X.T
    density = np.maximum(1.0, (sim_ref >= 0.55).sum(axis=1).astype(np.float32))
    first = int(np.argmax(density * sim_ref.mean(axis=1)))
    centers = [X[first].copy()]
    chosen = {first}
    for _ in range(1, K):
        c_mat = np.vstack(centers)
        max_sim = (X @ c_mat.T).max(axis=1)
        dists = np.maximum(0.0, 1.0 - max_sim)
        scores = (dists ** 2) * np.sqrt(density)
        for ci in chosen:
            scores[ci] = -1.0
        nxt = int(np.argmax(scores))
        if scores[nxt] <= 0.0:
            nxt = int(rng.integers(0, D))
        chosen.add(nxt)
        centers.append(X[nxt].copy())

    C = np.vstack(centers)
    labels = np.zeros(D, dtype=np.int32)
    for _ in range(25):
        sims = X @ C.T
        new_labels = np.argmax(sims, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for k in range(K):
            members = np.where(labels == k)[0]
            if len(members) > 0:
                mean_vec = X[members].mean(axis=0)
                nrm = float(np.linalg.norm(mean_vec))
                if nrm > 1e-10:
                    C[k] = mean_vec / nrm

    # Map back to full chunk_ids array (assign any unembedded chunk to nearest fallback 0)
    full_labels = [0] * len(chunk_ids)
    for pos, lbl in zip(valid_positions, labels.tolist()):
        full_labels[pos] = int(lbl)
    return full_labels


async def generate_graph_ai_insight(
    *,
    view_type: str,
    communities: list[dict[str, Any]],
    bridges: list[dict[str, Any]],
    gaps: list[dict[str, Any]],
    total_docs: int,
    node_count: int,
    edge_count: int,
    llm_client: LLMClient | None = None,
) -> GraphInsightOut:
    """Generate structured, topology-grounded scientific insights (community profiles,
    betweenness bridge concepts, and structural-hole research gaps) from computed graph metrics."""
    # Deterministic fallback baselines always grounded in exact graph topology
    fallback_profiles = [
        GraphCommunityProfileOut(
            community_id=int(c["id"]),
            label=str(c["label"]),
            core_focus=f"围绕「{'、'.join(c.get('keywords', [])[:4])}」展开研究（覆盖约 {c.get('doc_count', 0)} 篇文献）。",
            key_terms=list(c.get("keywords", []))[:8],
            doc_count=int(c.get("doc_count", 0)),
            node_count=int(c.get("node_count", 0)),
        )
        for c in communities
    ]
    fallback_bridges = [
        GraphBridgeConceptOut(
            name=str(b["name"]),
            betweenness=round(float(b.get("betweenness", 0.0)), 4),
            connected_communities=list(b.get("connected_communities", []))[:4],
            role_explanation=f"高中心度枢纽节点，连接「{' / '.join(b.get('connected_communities', [])[:3]) or '多个子社区'}」。",
        )
        for b in bridges[:6]
    ]
    fallback_gaps = [
        GraphResearchGapOut(
            community_a=str(g["community_a"]),
            community_b=str(g["community_b"]),
            cross_edges=int(g.get("cross_edges", 0)),
            gap_description=f"「{g['community_a']}」与「{g['community_b']}」当前跨社区连边仅 {g.get('cross_edges', 0)} 条，属于图谱中的稀疏结构洞。",
            opportunity=f"可探索将「{'、'.join(g.get('keywords_a', [])[:2])}」与「{'、'.join(g.get('keywords_b', [])[:2])}」结合形成交叉研究切入点。",
        )
        for g in gaps[:4]
    ]
    fallback_overview = (
        f"当前图谱覆盖 {total_docs} 篇文献（{node_count} 个核心节点、{edge_count} 条关联边），"
        f"共形成 {len(communities)} 个主要研究社区。"
    )

    client = llm_client or get_llm_client()
    if not client.is_configured or not communities:
        return GraphInsightOut(
            view_type=view_type,  # type: ignore[arg-type]
            overview=fallback_overview,
            community_profiles=fallback_profiles,
            bridge_concepts=fallback_bridges,
            research_gaps=fallback_gaps,
            used_llm=False,
            generated_at=_now_utc(),
        )

    payload = {
        "view_type": view_type,
        "total_docs": total_docs,
        "node_count": node_count,
        "edge_count": edge_count,
        "communities": communities[:8],
        "bridge_nodes": bridges[:6],
        "sparse_community_pairs": gaps[:4],
    }
    sys_prompt = (
        "你是城乡规划与科研文献计量图谱分析专家。请严格依据下方由图算法计算出的真实社区、高介数中心性桥接节点与稀疏结构洞数据，"
        "生成凝练、学术化的图谱结构解读（严禁编造数据中不存在的社区或指标）。\n"
        "严格仅输出 JSON 对象：\n"
        "{\n"
        '  "overview": "80-140字的整体研究格局总览",\n'
        '  "community_profiles": [{"community_id": 0, "label": "精炼中文社区名", "core_focus": "35-60字概括该社区核心研究议题与方法特征"}],\n'
        '  "bridge_concepts": [{"name": "原桥接节点名", "role_explanation": "25-50字解释它如何串联不同研究社区"}],\n'
        '  "research_gaps": [{"community_a": "社区A名", "community_b": "社区B名", "gap_description": "25-45字说明两者当前联系薄弱点", "opportunity": "30-55字提出可落地的交叉研究切入点"}]\n'
        "}"
    )

    try:
        res = await asyncio.wait_for(
            client.complete(
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
                ],
                temperature=0.2,
                max_tokens=1050,
                response_format={"type": "json_object"},
                extra_body={"enable_thinking": False},
            ),
            timeout=45.0,
        )
        parsed = _parse_json_object(res.content or "")
        if not parsed:
            raise ValueError("empty json")

        llm_profiles_by_id = {
            int(p["community_id"]): p
            for p in (parsed.get("community_profiles") or [])
            if isinstance(p, dict) and isinstance(p.get("community_id"), int)
        }
        profiles = []
        for fp in fallback_profiles:
            lp = llm_profiles_by_id.get(fp.community_id)
            if lp:
                profiles.append(
                    fp.model_copy(
                        update={
                            "label": str(lp.get("label") or fp.label).strip()[:40],
                            "core_focus": str(lp.get("core_focus") or fp.core_focus).strip()[:160],
                        }
                    )
                )
            else:
                profiles.append(fp)

        llm_bridges_by_name = {
            str(b.get("name") or "").strip().casefold(): b
            for b in (parsed.get("bridge_concepts") or [])
            if isinstance(b, dict)
        }
        out_bridges = []
        for fb in fallback_bridges:
            lb = llm_bridges_by_name.get(fb.name.casefold())
            if lb and str(lb.get("role_explanation") or "").strip():
                out_bridges.append(
                    fb.model_copy(update={"role_explanation": str(lb["role_explanation"]).strip()[:140]})
                )
            else:
                out_bridges.append(fb)

        llm_gaps = [g for g in (parsed.get("research_gaps") or []) if isinstance(g, dict)]
        out_gaps = []
        for idx, fg in enumerate(fallback_gaps):
            lg = llm_gaps[idx] if idx < len(llm_gaps) else None
            if lg:
                out_gaps.append(
                    fg.model_copy(
                        update={
                            "gap_description": str(lg.get("gap_description") or fg.gap_description).strip()[:140],
                            "opportunity": str(lg.get("opportunity") or fg.opportunity).strip()[:160],
                        }
                    )
                )
            else:
                out_gaps.append(fg)

        overview = str(parsed.get("overview") or fallback_overview).strip()[:320]
        return GraphInsightOut(
            view_type=view_type,  # type: ignore[arg-type]
            overview=overview,
            community_profiles=profiles,
            bridge_concepts=out_bridges,
            research_gaps=out_gaps,
            used_llm=True,
            generated_at=_now_utc(),
        )
    except Exception as exc:
        logger.warning("图谱 AI 洞察生成回退到确定性拓扑总结: %s", exc)
        return GraphInsightOut(
            view_type=view_type,  # type: ignore[arg-type]
            overview=fallback_overview,
            community_profiles=fallback_profiles,
            bridge_concepts=fallback_bridges,
            research_gaps=fallback_gaps,
            used_llm=False,
            generated_at=_now_utc(),
        )

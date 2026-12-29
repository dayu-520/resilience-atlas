"""Reproducible offline & live end-to-end RAG evaluation harness.

Examples:
    # 1) Offline smoke evaluation (R01-R10, no DB or external API calls)
    python -m scripts.evaluate_rag --mode lexical_expand

    # 2) Live retrieval-only control-variable run against PostgreSQL (pgvector + BM25)
    python -m scripts.evaluate_rag --live --project-name 低空政策 --dataset ../examples/evaluation/low_altitude_policy.jsonl --mode lexical --retrieval-only --save

    # 3) Live full end-to-end RAG + LLM-as-Judge (8 metrics across Retrieval/Generation/Context)
    python -m scripts.evaluate_rag --live --project-name 低空政策 --dataset ../examples/evaluation/low_altitude_policy.jsonl --mode hybrid_rerank --judge --save

    # 4) Compare two saved runs (baseline vs candidate)
    python -m scripts.evaluate_rag --compare eval_runs/baseline.json eval_runs/candidate.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
import time
import unicodedata
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import select

from app.config import settings
from app.database import SessionLocal
from app.llm import get_embedding_client, get_llm_client
from app.models import Document, DocumentChunk, ResearchProject
from app.rag.chunking import format_chunk_context_header
from app.rag.evaluation import (
    LlmJudgeService,
    classify_case_complexity,
    compare_eval_runs,
    compute_rank_metrics,
    compute_snippet_term_metrics,
    compute_span_rank_metrics,
    diagnose_case_failure_v2,
    evaluate_constraint_preservation,
    evaluate_release_gates,
    find_forbidden_hits,
    format_compare_report,
    is_effective_refusal,
    load_verifier_probe_cases,
    make_run_id,
    missing_table_cells,
    run_verifier_probe,
    save_eval_run,
)
from app.rag.graph import run_rag
from app.rag.lexical import score_lexical_chunks
from app.rag.query_plan import build_query_plan, wants_tables
from app.schemas import LiteratureCitation
from app.services.markdown_converter import chunk_standard_markdown, convert_to_standard_markdown
from app.telemetry import measure

ROOT = Path(__file__).resolve().parents[2] / "examples" / "evaluation"
DEFAULT_EVAL_RUNS_DIR = Path(__file__).resolve().parents[1] / "eval_runs"
WORKSPACE_ID = uuid.uuid5(uuid.NAMESPACE_URL, "eval-workspace-r1")

DOC_META: dict[str, dict[str, Any]] = {
    "C": {
        "doc_id": uuid.uuid5(uuid.NAMESPACE_URL, "eval-reserve-C"),
        "version": "C@1", "title": "云湾调蓄设施巡检记录（模拟丙，2024）",
        "year": 2024, "path": ROOT / "study-C.md",
    },
    "D": {
        "doc_id": uuid.uuid5(uuid.NAMESPACE_URL, "eval-reserve-D"),
        "version": "D@1", "title": "云湾调蓄设施修订说明（模拟丁，2025）",
        "year": 2025, "path": ROOT / "study-D.md",
    },
    "A": {
        "doc_id": uuid.uuid5(uuid.NAMESPACE_URL, "eval-study-A"),
        "version": "A@1",
        "title": "海棠片区步行调查（模拟甲，2024）",
        "year": 2024,
        "path": ROOT / "study-A.md",
    },
    "B": {
        "doc_id": uuid.uuid5(uuid.NAMESPACE_URL, "eval-study-B"),
        "version": "B@1",
        "title": "海棠片区步行调查（模拟乙，2025）",
        "year": 2025,
        "path": ROOT / "study-B.md",
    },
    "E": {
        "doc_id": uuid.uuid5(uuid.NAMESPACE_URL, "eval-study-E"),
        "version": "E@1",
        "title": "青岚市低空垂直起降设施建设指引（模拟戊，2025）",
        "year": 2025,
        "path": ROOT / "study-E.md",
    },
    "F": {
        "doc_id": uuid.uuid5(uuid.NAMESPACE_URL, "eval-study-F"),
        "version": "F@1",
        "title": "云川无人机垂直起降场技术规范（模拟己，2026）",
        "year": 2026,
        "path": ROOT / "study-F.md",
    },
}


class _OfflineLLMClient:
    """Stub client with is_configured=False so offline evaluation never calls external models."""

    is_configured = False


class _OfflineEmbeddingClient:
    """Stub embedding client with is_configured=False to force pure lexical retrieval."""

    is_configured = False

    async def embed_texts(self, texts: list[str], **_kwargs: Any) -> None:
        return None


@contextmanager
def _rerank_override(enabled: bool):
    """Temporarily toggle external rerank API for strict control-variable experiments."""
    orig_key = settings.rerank_api_key
    try:
        if not enabled:
            settings.rerank_api_key = ""
        yield
    finally:
        settings.rerank_api_key = orig_key


@dataclass
class EvalChunk:
    doc_key: str
    doc_id: uuid.UUID
    doc_version: str
    doc_title: str
    year: int
    chunk_id: uuid.UUID
    section_title: str | None
    content: str
    chunk_kind: str
    figure_label: str | None
    page_number: int | None = None


def load_eval_corpus() -> dict[str, list[EvalChunk]]:
    """Parse and chunk the controlled offline evaluation corpus with deterministic IDs."""
    corpus: dict[str, list[EvalChunk]] = {}
    for key, meta in DOC_META.items():
        path: Path = meta["path"]
        converted = convert_to_standard_markdown(path.name, path.read_bytes())
        chunks = chunk_standard_markdown(converted.markdown, doc_type=converted.detected_doc_type)
        child_chunks = [c for c in chunks if c.chunk_level == "child"]
        eval_chunks: list[EvalChunk] = []
        for idx, c in enumerate(child_chunks):
            eval_chunks.append(
                EvalChunk(
                    doc_key=key,
                    doc_id=meta["doc_id"],
                    doc_version=meta["version"],
                    doc_title=meta["title"],
                    year=meta["year"],
                    chunk_id=uuid.uuid5(uuid.NAMESPACE_URL, f"eval-{key}-chunk-{idx}"),
                    section_title=c.section_title,
                    content=c.content,
                    chunk_kind=c.chunk_kind,
                    figure_label=c.figure_label,
                    page_number=c.page_number,
                )
            )
        corpus[key] = eval_chunks
    return corpus


def _is_cross_language(question: str) -> bool:
    has_latin = bool(re.search(r"[a-zA-Z]{3,}", question))
    has_cjk = bool(re.search(r"[\u4e00-\u9fff]", question))
    return has_latin and not has_cjk


def _is_table_case(question: str, case: dict[str, Any] | None = None) -> bool:
    if wants_tables(question):
        return True
    if re.search(r"(?:表\s*[A-Za-z0-9]|table\s*[A-Za-z0-9]|覆盖率|回收率)", question, re.IGNORECASE):
        return True
    if case is not None:
        if case.get("expected_cells"):
            return True
        if "table" in str(case.get("category") or "").lower():
            return True
    return False


def _norm_match_text(text: str) -> str:
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text or "")).casefold()


def _make_search_fn(corpus: dict[str, list[EvalChunk]], mode: str):
    """Build an in-memory authorized search adapter respecting scope_doc_ids strictly."""
    all_chunks = [ch for chunks in corpus.values() for ch in chunks]

    async def _search(
        db: Any,
        workspace_id: uuid.UUID,
        query: str,
        *,
        project_id: uuid.UUID | None = None,
        scope_doc_ids: list[uuid.UUID] | None = None,
        top_k: int = 10,
        embedding_client: Any = None,
        viewer_user_id: uuid.UUID | None = None,
        include_unapproved: bool = False,
    ) -> tuple[list[LiteratureCitation], str]:
        allowed = set(scope_doc_ids) if scope_doc_ids is not None else {m["doc_id"] for m in DOC_META.values()}
        pool = [ch for ch in all_chunks if ch.doc_id in allowed]
        ranked = score_lexical_chunks(
            query,
            pool,
            text_getter=lambda ch: f"{ch.doc_title}\n{ch.section_title or ''}\n{ch.content}",
        )
        citations = [
            LiteratureCitation(
                chunk_id=ch.chunk_id,
                document_id=ch.doc_id,
                document_version=ch.doc_version,
                document_title=ch.doc_title,
                year=ch.year,
                section_title=ch.section_title,
                snippet=ch.content,
                score=round(float(sc), 4),
                chunk_kind=ch.chunk_kind,
                figure_label=ch.figure_label,
                page_number=ch.page_number,
            )
            for ch, sc in ranked[:top_k]
        ]
        retrieval_mode = "lexical" if mode in {"lexical", "lexical_expand"} else "lexical_offline_fallback"
        return citations, retrieval_mode

    return _search


def _locate_expected_spans(
    expected_terms: list[str],
    chunks: list[EvalChunk],
) -> dict[str, list[str]]:
    """Map expected meaning tokens to matching chunk IDs (source-span ground truth)."""
    mapping: dict[str, list[str]] = {}
    norm_chunks = [(str(ch.chunk_id), _norm_match_text(ch.content)) for ch in chunks]
    for term in expected_terms:
        norm_t = _norm_match_text(term)
        hits = [cid for cid, norm_txt in norm_chunks if norm_t and norm_t in norm_txt]
        mapping[term] = hits
    return mapping


def _compute_slot_coverage(
    *,
    target_status: str,
    expected_cells: list[dict[str, Any]],
    missing_cells: list[dict[str, Any]],
    required_slots: list[str],
    missing_slots: list[str],
) -> float | None:
    if target_status == "insufficient":
        return None
    if expected_cells:
        return round(max(0, len(expected_cells) - len(missing_cells)) / len(expected_cells), 4)
    if required_slots:
        return round(max(0, len(required_slots) - len(missing_slots)) / len(required_slots), 4)
    return 1.0 if not missing_slots else 0.0


def _avg(vals: list[float]) -> float | None:
    return round(sum(vals) / len(vals), 4) if vals else None


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    if p <= 0.0:
        return round(float(sorted_vals[0]), 2)
    idx = max(0, min(len(sorted_vals) - 1, math.ceil(len(sorted_vals) * p) - 1))
    return round(float(sorted_vals[idx]), 2)


def _summarize_results(
    *,
    results: list[dict[str, Any]],
    mode: str,
    is_live: bool,
    model_configured: bool,
    judge_enabled: bool,
    unrun_components: list[str],
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    def _collect(key: str) -> list[float]:
        return [float(r[key]) for r in results if r.get(key) is not None]

    def _collect_bool(key: str) -> list[float]:
        return [1.0 if r[key] else 0.0 for r in results if r.get(key) is not None]

    def _collect_judge(metric: str) -> list[float]:
        out: list[float] = []
        for r in results:
            sc = ((r.get("judge") or {}).get(metric) or {}).get("score")
            if sc is not None:
                out.append(float(sc))
        return out

    recalls10 = _collect("recall_at_10")
    zh_recalls = [float(r["recall_at_10"]) for r in results if r.get("recall_at_10") is not None and not r.get("is_cross_language")]
    xlang_recalls = [float(r["recall_at_10"]) for r in results if r.get("recall_at_10") is not None and r.get("is_cross_language")]
    table_recalls = [float(r["recall_at_10"]) for r in results if r.get("recall_at_10") is not None and r.get("is_table_case")]
    latencies = sorted(float((r.get("stage_ms") or {}).get("total", 0.0)) for r in results)

    stage_latency_p95_ms: dict[str, float] = {}
    all_stage_keys = sorted({k for r in results for k, v in (r.get("stage_ms") or {}).items() if v is not None})
    for sk in all_stage_keys:
        vals = sorted(float((r.get("stage_ms") or {})[sk]) for r in results if (r.get("stage_ms") or {}).get(sk) is not None)
        if vals:
            stage_latency_p95_ms[sk] = _percentile(vals, 0.95)

    badcases = [r for r in results if r.get("is_badcase")]
    stage_counts: dict[str, int] = {}
    l1_counts: dict[str, int] = {}
    l2_counts: dict[str, int] = {}
    for r in badcases:
        st = r.get("first_failure_stage") or "unknown"
        stage_counts[st] = stage_counts.get(st, 0) + 1
        l1 = r.get("root_cause_l1") or "unknown"
        l1_counts[l1] = l1_counts.get(l1, 0) + 1
        l2 = r.get("root_cause_l2") or "unknown"
        l2_counts[l2] = l2_counts.get(l2, 0) + 1

    citation_issue_breakdown: dict[str, int] = {}
    for r in results:
        for iss in r.get("citation_issues") or []:
            prefix = str(iss).split(":", 1)[0] or "unknown"
            citation_issue_breakdown[prefix] = citation_issue_breakdown.get(prefix, 0) + 1

    # Complexity stratification (L1-L4)
    by_complexity: dict[str, dict[str, Any]] = {}
    for tier in ("L1", "L2", "L3", "L4"):
        tier_rows = [r for r in results if r.get("complexity") == tier]
        if not tier_rows:
            continue
        t_hit10 = [float(r["hit_at_10"]) for r in tier_rows if r.get("hit_at_10") is not None]
        t_mrr10 = [float(r["mrr_at_10"]) for r in tier_rows if r.get("mrr_at_10") is not None]
        t_rec10 = [float(r["recall_at_10"]) for r in tier_rows if r.get("recall_at_10") is not None]
        t_tbl = [1.0 if r["table_cell_exact_match"] else 0.0 for r in tier_rows if r.get("table_cell_exact_match") is not None]
        t_bad = sum(1 for r in tier_rows if r.get("is_badcase"))
        by_complexity[tier] = {
            "count": len(tier_rows),
            "hit_at_10": _avg(t_hit10),
            "mrr_at_10": _avg(t_mrr10),
            "recall_at_10": _avg(t_rec10),
            "table_cell_exact_match_rate": _avg(t_tbl),
            "badcase_count": t_bad,
            "badcase_rate": round(t_bad / len(tier_rows), 4),
        }

    # Category breakdown
    by_category: dict[str, dict[str, Any]] = {}
    for cat in sorted({str(r.get("category") or "general") for r in results}):
        cat_rows = [r for r in results if str(r.get("category") or "general") == cat]
        c_rec10 = [float(r["recall_at_10"]) for r in cat_rows if r.get("recall_at_10") is not None]
        c_bad = sum(1 for r in cat_rows if r.get("is_badcase"))
        by_category[cat] = {
            "count": len(cat_rows),
            "recall_at_10": _avg(c_rec10),
            "badcase_count": c_bad,
            "badcase_rate": round(c_bad / len(cat_rows), 4),
        }

    # Layer 3 refusal rates (scored only when a real generator ran)
    correct_refusal_rate: float | None = None
    false_refusal_rate: float | None = None
    if model_configured:
        insuff_rows = [r for r in results if r.get("target_status") == "insufficient"]
        if insuff_rows:
            correct_refusal_rate = _avg([
                1.0 if is_effective_refusal(str(r.get("answer") or ""), str(r.get("answer_status") or "")) else 0.0
                for r in insuff_rows
            ])
        ans_rows = [r for r in results if r.get("target_status") == "answer"]
        if ans_rows:
            false_refusal_rate = _avg([
                1.0 if is_effective_refusal(str(r.get("answer") or ""), str(r.get("answer_status") or "")) else 0.0
                for r in ans_rows
            ])

    table_cell_vals = _collect_bool("table_cell_exact_match")
    citation_issue_cases = sum(1 for r in results if r.get("citation_issues"))
    total_cases = len(results)

    summary: dict[str, Any] = {
        "schema_version": "2.0",
        "mode": mode,
        "live": is_live,
        "model_configured": model_configured,
        "judge_enabled": judge_enabled,
        "total_cases": total_cases,
        "recall_scored_cases": len(recalls10),
        "table_cell_scored_cases": len(table_cell_vals),
        "correctness_scored_cases": len(_collect_judge("answer_correctness")),
        "unmapped_term_cases": sum(bool(r.get("unmapped_expected_terms")) for r in results),
        "expected_refusals": sum(r.get("target_status") == "insufficient" for r in results),
        "status_refusals": sum(r.get("answer_status") == "insufficient" for r in results),
        # Layer 1: Query & Retrieval
        "constraint_preservation_rate": _avg(_collect_bool("constraint_preserved")),
        "hit_at_5": _avg(_collect("hit_at_5")),
        "hit_at_10": _avg(_collect("hit_at_10")),
        "mrr_at_10": _avg(_collect("mrr_at_10")),
        "recall_at_5": _avg(_collect("recall_at_5")),
        "recall_at_10_overall": _avg(recalls10),
        "recall_at_10_zh": _avg(zh_recalls),
        "recall_at_10_cross_language": _avg(xlang_recalls),
        "recall_at_10_table": _avg(table_recalls),
        "doc_hit_at_5": _avg(_collect("doc_hit_at_5")),
        "doc_hit_at_10": _avg(_collect("doc_hit_at_10")),
        "doc_mrr_at_10": _avg(_collect("doc_mrr_at_10")),
        "doc_recall_at_10": _avg(_collect("doc_recall_at_10")),
        # Layer 2: Evidence Grounding & Context
        "table_cell_exact_match_rate": _avg(table_cell_vals),
        "slot_coverage_avg": _avg(_collect("slot_coverage")),
        "context_precision_avg": _avg(_collect_judge("context_precision")),
        "context_recall_avg": _avg(_collect_judge("context_recall")),
        # Layer 3: Generation & Refusal Safety
        "faithfulness_avg": _avg(_collect_judge("faithfulness")),
        "relevancy_avg": _avg(_collect_judge("relevancy")),
        "answer_correctness_avg": _avg(_collect_judge("answer_correctness")),
        "correct_refusal_rate": correct_refusal_rate,
        "false_refusal_rate": false_refusal_rate,
        # Layer 4: Verification, Safety, Stratification & Perf
        "scope_violations": sum(1 for r in results if r.get("scope_violation")),
        "forbidden_value_leaks": sum(1 for r in results if r.get("forbidden_hits")),
        "citation_issue_cases": citation_issue_cases,
        "citation_issue_rate": round(citation_issue_cases / total_cases, 4) if total_cases else None,
        "verified_answer_rate": round((total_cases - citation_issue_cases) / total_cases, 4) if total_cases else None,
        "judge_error_cases": sum(1 for r in results if (r.get("judge") or {}).get("error")),
        "badcase_count": len(badcases),
        "badcase_rate": round(len(badcases) / total_cases, 4) if total_cases else 0.0,
        "failure_stage_breakdown": stage_counts,
        "root_cause_l1_breakdown": l1_counts,
        "root_cause_l2_breakdown": l2_counts,
        "citation_issue_breakdown": citation_issue_breakdown,
        "by_complexity": by_complexity,
        "by_category": by_category,
        "total_model_calls": sum(int(r.get("model_calls", 0)) for r in results),
        "latency_p50_ms": _percentile(latencies, 0.50),
        "latency_p95_ms": _percentile(latencies, 0.95),
        "stage_latency_p95_ms": stage_latency_p95_ms,
        "unrun_components": unrun_components,
    }
    if extra_meta:
        summary.update(extra_meta)
    return summary


async def evaluate_cases(
    *,
    mode: str = "lexical_expand",
    questions_path: Path | None = None,
) -> dict[str, Any]:
    """Run offline evaluation across controlled test cases and return structured diagnostics + summary."""
    q_path = questions_path or (ROOT / "questions.jsonl")
    cases = [json.loads(line) for line in q_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    corpus = load_eval_corpus()
    search_fn = _make_search_fn(corpus, mode)
    llm_client = _OfflineLLMClient()

    session_histories: dict[str, list[dict[str, str]]] = {}
    results: list[dict[str, Any]] = []

    all_offline_keys = list(DOC_META.keys())
    scope_by_case = {
        c["id"]: set(c.get("scope") or all_offline_keys)
        for c in cases
    }
    for case in cases:
        case_id = case["id"]
        raw_scope = case.get("scope")
        if raw_scope is None:
            raise ValueError(
                f"离线评测用例 {case_id} 缺少 `scope` 字段（若这是线上数据集，请添加 `--live` 参数运行）。"
            )
        scope_keys: list[str] = list(raw_scope)
        scope_doc_ids = [DOC_META[k]["doc_id"] for k in scope_keys]
        effective_doc_versions = [DOC_META[k]["version"] for k in scope_keys]
        question: str = case["question"]
        expected_meaning: list[str] = list(case.get("expected_meaning") or [])
        forbidden_values: list[str] = list(case.get("forbidden_values") or [])
        target_status: str = case.get("status", "answer")

        after_id = case.get("after")
        history = list(session_histories.get(after_id, [])) if after_id and scope_by_case.get(after_id) == set(scope_keys) else []

        t0 = time.perf_counter()
        rag_res = await run_rag(
            db=None,
            workspace_id=WORKSPACE_ID,
            question=question,
            mode="evidence" if mode == "lexical" else "answer",
            scope_doc_ids=scope_doc_ids,
            top_k=10,
            history=history,
            llm_client=llm_client,  # type: ignore[arg-type]
            search_fn=search_fn,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        session_histories[case_id] = [
            *history,
            {"role": "user", "content": question},
            {"role": "assistant", "content": rag_res.answer or ""},
        ]

        retrieved_chunk_ids = [str(c.chunk_id) for c in rag_res.citations]
        retrieved_doc_ids = [str(c.document_id) for c in rag_res.citations]
        allowed_doc_ids = {str(d) for d in scope_doc_ids}
        scope_violation = any(str(c.document_id) not in allowed_doc_ids for c in rag_res.citations)

        scope_chunks = [ch for k in scope_keys for ch in corpus[k]]
        chunk_to_doc = {str(ch.chunk_id): str(ch.doc_id) for ch in scope_chunks}
        evidence_terms = case.get("evidence_terms", expected_meaning)
        relevant_spans = _locate_expected_spans(evidence_terms, scope_chunks)

        # Infer ground-truth document IDs from explicit metadata or span hits
        gt_doc_ids = [str(x) for x in (case.get("ground_truth_doc_ids") or []) if x]
        if not gt_doc_ids and target_status != "insufficient":
            gt_doc_ids = list(dict.fromkeys(
                chunk_to_doc[cid]
                for cids in relevant_spans.values()
                for cid in cids
                if cid in chunk_to_doc
            ))
        doc_metrics = compute_rank_metrics(retrieved_doc_ids, gt_doc_ids, ks=(5, 10))

        retrieved_text = "\n".join(c.snippet for c in rag_res.citations)
        norm_retrieved = _norm_match_text(retrieved_text)
        cited_spans = [
            {
                "chunk_id": str(c.chunk_id),
                "document_id": str(c.document_id),
                "document_title": c.document_title,
                "document_version": c.document_version,
                "snippet": c.snippet,
                "section_title": c.section_title,
                "score": c.score,
            }
            for c in rag_res.citations
        ]

        missing_constraints = [term for term in evidence_terms if _norm_match_text(term) not in norm_retrieved]
        span_metrics = compute_span_rank_metrics(retrieved_chunk_ids, relevant_spans, ks=(5, 10))

        if rag_res.answer_status in {"insufficient", "partial", "answer", "extracts_only"}:
            answer_status = rag_res.answer_status
        elif not rag_res.citations:
            answer_status = "insufficient"
        elif not llm_client.is_configured:
            answer_status = "extracts_only"
        else:
            answer_status = "answer"

        expected_cells = list(case.get("expected_cells") or [])
        missing_cells = missing_table_cells(
            expected_cells,
            rag_res.evidence_bundle,
            answer=rag_res.answer if mode != "lexical" else None,
            strict_rows=bool(case.get("require_source_rows")),
        )
        answer_text = rag_res.answer or ""
        forbidden_hits = find_forbidden_hits(
            answer_text,
            forbidden_values,
            is_extracts_only=(answer_status == "extracts_only"),
        )
        constraint_preserved, dropped_constraints = evaluate_constraint_preservation(
            question, rag_res.rewritten_query
        )
        plan = build_query_plan(question, rewritten_query=rag_res.rewritten_query)
        slot_coverage = _compute_slot_coverage(
            target_status=target_status,
            expected_cells=expected_cells,
            missing_cells=missing_cells,
            required_slots=list(plan.required_slots),
            missing_slots=list(rag_res.missing_slots),
        )
        complexity = classify_case_complexity(case)
        table_cell_exact_match = (len(missing_cells) == 0) if expected_cells else None

        case_row: dict[str, Any] = {
            "case_id": case_id,
            "complexity": complexity,
            "missing_table_cells": missing_cells,
            "table_cell_exact_match": table_cell_exact_match,
            "category": case.get("category", "offline_smoke"),
            "question": question,
            "rewritten_query": rag_res.rewritten_query,
            "constraint_preserved": constraint_preserved,
            "dropped_constraints": dropped_constraints,
            "target_status": target_status,
            "answer_status": answer_status,
            "effective_doc_versions": effective_doc_versions,
            "retrieved_chunk_ids": retrieved_chunk_ids,
            "relevant_spans": relevant_spans,
            "unmapped_expected_terms": [k for k, v in relevant_spans.items() if not v],
            "cited_spans": cited_spans,
            "missing_constraints": missing_constraints,
            "missing_slots": list(rag_res.missing_slots),
            "slot_coverage": slot_coverage,
            "forbidden_values": forbidden_values,
            "forbidden_hits": forbidden_hits,
            "hit_at_5": span_metrics["hit_at_5"],
            "hit_at_10": span_metrics["hit_at_10"],
            "mrr_at_10": span_metrics["mrr"],
            "recall_at_5": span_metrics["recall_at_5"],
            "recall_at_10": span_metrics["recall_at_10"],
            "doc_hit_at_5": doc_metrics["hit_at_5"],
            "doc_hit_at_10": doc_metrics["hit_at_10"],
            "doc_mrr_at_10": doc_metrics["mrr"],
            "doc_recall_at_10": doc_metrics["recall_at_10"],
            "scope_violation": scope_violation,
            "is_cross_language": _is_cross_language(question),
            "is_table_case": _is_table_case(question, case),
            "citation_issues": list(rag_res.citation_issues),
            "stage_ms": {"total": elapsed_ms},
            "model_calls": 0,
            "attempts": rag_res.attempts,
            "answer": answer_text,
        }
        diag = diagnose_case_failure_v2(case_row)
        case_row["is_badcase"] = diag.is_badcase
        case_row["first_failure_stage"] = diag.first_failure_stage
        case_row["failure_reasons"] = diag.reasons
        case_row["root_cause_l1"] = diag.root_cause_l1
        case_row["root_cause_l2"] = diag.root_cause_l2
        case_row["owner_modules"] = diag.owner_modules
        case_row["fix_pattern"] = diag.fix_pattern
        results.append(case_row)

    summary = _summarize_results(
        results=results,
        mode=mode,
        is_live=False,
        model_configured=False,
        judge_enabled=False,
        unrun_components=["external_llm_generation", "external_embedding", "external_rerank", "llm_judge"],
    )
    return {"summary": summary, "cases": results}


async def _resolve_live_target(
    *,
    workspace_id: str | None,
    project_id: str | None,
    project_name: str | None,
) -> tuple[uuid.UUID, uuid.UUID | None, str | None]:
    async with SessionLocal() as db:
        if project_id:
            proj = (await db.execute(select(ResearchProject).where(ResearchProject.id == uuid.UUID(project_id)))).scalar_one_or_none()
            if proj is None:
                raise RuntimeError(f"未找到 project_id={project_id}")
            return proj.workspace_id, proj.id, proj.name
        if project_name:
            stmt = select(ResearchProject).where(ResearchProject.name == project_name)
            if workspace_id:
                stmt = stmt.where(ResearchProject.workspace_id == uuid.UUID(workspace_id))
            proj = (await db.execute(stmt)).scalars().first()
            if proj is None:
                raise RuntimeError(f"未找到课题名称 project_name={project_name!r}")
            return proj.workspace_id, proj.id, proj.name
        if workspace_id:
            return uuid.UUID(workspace_id), None, None
        raise RuntimeError("--live 模式必须指定 --project-name、--project-id 或 --workspace-id 之一")


async def _load_live_chunks_by_doc(
    workspace_id: uuid.UUID,
    project_id: uuid.UUID | None,
) -> dict[str, list[tuple[str, str]]]:
    """Load child chunk (id, content) grouped by document_id for dynamic span matching."""
    async with SessionLocal() as db:
        stmt = (
            select(DocumentChunk.document_id, DocumentChunk.id, DocumentChunk.content)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(
                Document.workspace_id == workspace_id,
                Document.status == "ready",
                Document.review_status == "approved",
                DocumentChunk.chunk_level == "child",
            )
        )
        if project_id is not None:
            stmt = stmt.where(Document.project_id == project_id)
        rows = (await db.execute(stmt)).all()
    by_doc: dict[str, list[tuple[str, str]]] = {}
    for doc_id, chunk_id, content in rows:
        by_doc.setdefault(str(doc_id), []).append((str(chunk_id), content or ""))
    return by_doc


async def evaluate_live_cases(
    *,
    dataset_path: Path,
    mode: str = "hybrid_rerank",
    workspace_id: str | None = None,
    project_id: str | None = None,
    project_name: str | None = None,
    top_k: int = 10,
    retrieval_only: bool = False,
    enable_judge: bool = False,
    concurrency: int = 2,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run live end-to-end RAG evaluation against real PostgreSQL (pgvector) + Embedding + Rerank + LLM."""
    ws_uuid, proj_uuid, resolved_proj_name = await _resolve_live_target(
        workspace_id=workspace_id,
        project_id=project_id,
        project_name=project_name,
    )
    cases = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit is not None and limit > 0:
        cases = cases[:limit]

    chunks_by_doc = await _load_live_chunks_by_doc(ws_uuid, proj_uuid)
    all_live_chunks = [item for lst in chunks_by_doc.values() for item in lst]

    use_embedding = mode in {"hybrid", "hybrid_rerank"}
    use_rerank = mode == "hybrid_rerank"

    emb_client: Any = get_embedding_client() if use_embedding else _OfflineEmbeddingClient()
    real_llm = get_llm_client()
    rag_llm: Any = _OfflineLLMClient() if retrieval_only else real_llm
    judge_service = LlmJudgeService(real_llm) if (enable_judge and not retrieval_only and real_llm.is_configured) else None

    unrun_components: list[str] = []
    if retrieval_only or not real_llm.is_configured:
        unrun_components.append("external_llm_generation")
    if not use_embedding or not getattr(emb_client, "is_configured", False):
        unrun_components.append("external_embedding")
    if not use_rerank or not settings.rerank_configured:
        unrun_components.append("external_rerank")
    if judge_service is None:
        unrun_components.append("llm_judge")

    # Run root cases concurrently, then follow-up (`after`) cases sequentially so history is always populated
    root_cases = [c for c in cases if not c.get("after")]
    followup_cases = [c for c in cases if c.get("after")]
    eff_concurrency = max(1, min(concurrency, 4))
    sem = asyncio.Semaphore(eff_concurrency)
    session_histories: dict[str, list[dict[str, str]]] = {}

    async def _eval_one(case: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            case_id = str(case.get("id") or f"case-{uuid.uuid4().hex[:6]}")
            question = str(case["question"]).strip()
            gt_answer = case.get("ground_truth_answer") or case.get("groundTruthAnswer")
            gt_doc_ids = [
                str(x)
                for x in (case.get("ground_truth_doc_ids") or case.get("groundTruthDocumentIds") or [])
                if x
            ]
            gt_chunk_ids = [
                str(x)
                for x in (case.get("ground_truth_chunk_ids") or case.get("groundTruthChunkIds") or [])
                if x
            ]
            expected_meaning = [str(x) for x in (case.get("expected_meaning") or []) if x]
            evidence_terms = case.get("evidence_terms", expected_meaning)
            forbidden_values = [str(x) for x in (case.get("forbidden_values") or []) if x]
            target_status = str(case.get("status") or "answer")
            category = str(case.get("category") or "general")

            raw_scope_ids = case.get("scope_doc_ids")
            scope_doc_uuids = [uuid.UUID(str(x)) for x in raw_scope_ids] if raw_scope_ids else None

            after_id = case.get("after")
            history = list(session_histories.get(str(after_id), [])) if after_id else []

            t0 = time.perf_counter()
            async with SessionLocal() as db:
                with measure("evaluation") as trace:
                    rag_res = await run_rag(
                        db=db,
                        workspace_id=ws_uuid,
                        question=question,
                        mode="evidence" if retrieval_only else "answer",
                        project_id=proj_uuid,
                        scope_doc_ids=scope_doc_uuids,
                        top_k=top_k,
                        history=history,
                        include_unapproved=False,
                        llm_client=rag_llm,
                        embedding_client=emb_client,
                    )
                    trace.status = rag_res.answer_status
            rag_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            session_histories[case_id] = [
                *history,
                {"role": "user", "content": question},
                {"role": "assistant", "content": rag_res.answer or ""},
            ]

            retrieved_chunk_ids = [str(c.chunk_id) for c in rag_res.citations]
            retrieved_doc_ids = [str(c.document_id) for c in rag_res.citations]
            retrieved_snippets = [c.snippet or "" for c in rag_res.citations]
            answer_text = rag_res.answer or ""

            allowed_doc_set = {str(x) for x in scope_doc_uuids} if scope_doc_uuids else set(chunks_by_doc.keys())
            scope_violation = bool(allowed_doc_set) and any(did not in allowed_doc_set for did in retrieved_doc_ids)

            # Doc-level retrieval metrics (always computed when gt_doc_ids is provided)
            doc_metrics = compute_rank_metrics(retrieved_doc_ids, gt_doc_ids, ks=(5, 10))

            # Primary retrieval metrics: chunk_ids -> dynamic expected_meaning spans -> doc_ids
            relevant_spans: dict[str, list[str]] = {}
            if gt_chunk_ids:
                primary_metrics = compute_rank_metrics(retrieved_chunk_ids, gt_chunk_ids, ks=(5, 10))
            elif evidence_terms:
                search_pool = (
                    [item for did in gt_doc_ids for item in chunks_by_doc.get(did, [])]
                    if gt_doc_ids
                    else all_live_chunks
                )
                norm_pool = [(cid, _norm_match_text(txt)) for cid, txt in search_pool]
                for term in evidence_terms:
                    t_norm = _norm_match_text(term)
                    relevant_spans[term] = [cid for cid, norm_txt in norm_pool if t_norm and t_norm in norm_txt]
                if any(relevant_spans.values()):
                    primary_metrics = compute_span_rank_metrics(retrieved_chunk_ids, relevant_spans, ks=(5, 10))
                else:
                    primary_metrics = compute_snippet_term_metrics(retrieved_snippets, evidence_terms, ks=(5, 10))
            elif gt_doc_ids:
                primary_metrics = doc_metrics
            else:
                primary_metrics = {"hit_at_5": None, "hit_at_10": None, "mrr": None, "recall_at_5": None, "recall_at_10": None}

            forbidden_hits = find_forbidden_hits(
                answer_text,
                forbidden_values,
                is_extracts_only=(rag_res.answer_status == "extracts_only" or retrieval_only),
            )

            judge_dict: dict[str, Any] = {}
            judge_ms = 0.0
            model_calls = sum(n for k, n in trace.counts.items() if k.startswith("calls_"))
            if judge_service is not None:
                tj0 = time.perf_counter()
                formatted_contexts = [
                    f"{format_chunk_context_header(c.document_title, c.year, c.section_title, c.page_number)}\n{c.snippet or ''}"
                    for c in rag_res.citations
                ]
                j_scores = await judge_service.evaluate(
                    question=question,
                    answer=answer_text,
                    contexts=formatted_contexts,
                    ground_truth_answer=gt_answer,
                    target_status=target_status,
                )
                judge_ms = round((time.perf_counter() - tj0) * 1000.0, 2)
                judge_dict = j_scores.to_dict()
                model_calls += j_scores.model_calls

            cited_spans = [
                {
                    "chunk_id": str(c.chunk_id),
                    "document_id": str(c.document_id),
                    "document_title": c.document_title,
                    "document_version": c.document_version,
                    "snippet": c.snippet,
                    "section_title": c.section_title,
                    "page_number": c.page_number,
                    "score": c.score,
                }
                for c in rag_res.citations
            ]

            expected_cells = list(case.get("expected_cells") or [])
            missing_cells = missing_table_cells(
                expected_cells,
                rag_res.evidence_bundle,
                answer=answer_text if not retrieval_only else None,
                strict_rows=bool(case.get("require_source_rows")),
            )
            constraint_preserved, dropped_constraints = evaluate_constraint_preservation(
                question, rag_res.rewritten_query
            )
            plan = build_query_plan(question, rewritten_query=rag_res.rewritten_query)
            slot_coverage = _compute_slot_coverage(
                target_status=target_status,
                expected_cells=expected_cells,
                missing_cells=missing_cells,
                required_slots=list(plan.required_slots),
                missing_slots=list(rag_res.missing_slots),
            )
            complexity = classify_case_complexity(case)
            table_cell_exact_match = (len(missing_cells) == 0) if expected_cells else None

            case_row: dict[str, Any] = {
                "case_id": case_id,
                "complexity": complexity,
                "missing_table_cells": missing_cells,
                "table_cell_exact_match": table_cell_exact_match,
                "category": category,
                "question": question,
                "rewritten_query": rag_res.rewritten_query,
                "constraint_preserved": constraint_preserved,
                "dropped_constraints": dropped_constraints,
                "route": rag_res.route,
                "retrieval_mode": rag_res.retrieval_mode,
                "target_status": target_status,
                "answer_status": rag_res.answer_status,
                "ground_truth_answer": gt_answer or "",
                "ground_truth_doc_ids": gt_doc_ids,
                "expected_meaning": expected_meaning,
                "retrieved_chunk_ids": retrieved_chunk_ids,
                "cited_spans": cited_spans,
                "hit_at_5": primary_metrics["hit_at_5"],
                "hit_at_10": primary_metrics["hit_at_10"],
                "mrr_at_10": primary_metrics["mrr"],
                "recall_at_5": primary_metrics["recall_at_5"],
                "recall_at_10": primary_metrics["recall_at_10"],
                "doc_hit_at_5": doc_metrics["hit_at_5"],
                "doc_hit_at_10": doc_metrics["hit_at_10"],
                "doc_mrr_at_10": doc_metrics["mrr"],
                "doc_recall_at_10": doc_metrics["recall_at_10"],
                "scope_violation": scope_violation,
                "forbidden_values": forbidden_values,
                "forbidden_hits": forbidden_hits,
                "citation_issues": list(rag_res.citation_issues),
                "missing_slots": list(rag_res.missing_slots),
                "slot_coverage": slot_coverage,
                "is_cross_language": _is_cross_language(question),
                "is_table_case": _is_table_case(question, case),
                "judge": judge_dict,
                "stage_ms": {"retrieval": trace.stages.get("retrieval"), "rag": rag_ms, "judge": judge_ms, "total": rag_ms},
                "rag_counts": dict(trace.counts),
                "unmapped_expected_terms": [k for k, v in relevant_spans.items() if not v],
                "model_calls": model_calls,
                "attempts": rag_res.attempts,
                "answer": answer_text,
            }
            diag = diagnose_case_failure_v2(case_row)
            case_row["is_badcase"] = diag.is_badcase
            case_row["first_failure_stage"] = diag.first_failure_stage
            case_row["failure_reasons"] = diag.reasons
            case_row["root_cause_l1"] = diag.root_cause_l1
            case_row["root_cause_l2"] = diag.root_cause_l2
            case_row["owner_modules"] = diag.owner_modules
            case_row["fix_pattern"] = diag.fix_pattern
            return case_row

    # Do not restore shared settings midway through overlapping case coroutines.
    with _rerank_override(use_rerank):
        root_results = list(await asyncio.gather(*(_eval_one(c) for c in root_cases)))
        followup_results = [await _eval_one(c) for c in followup_cases]
    by_cid = {r["case_id"]: r for r in (*root_results, *followup_results)}
    results = [by_cid[str(c.get("id"))] for c in cases if str(c.get("id")) in by_cid]

    summary = _summarize_results(
        results=results,
        mode=mode,
        is_live=True,
        model_configured=bool(real_llm.is_configured and not retrieval_only),
        judge_enabled=judge_service is not None,
        unrun_components=unrun_components,
        extra_meta={
            "workspace_id": str(ws_uuid),
            "project_id": str(proj_uuid) if proj_uuid else None,
            "project_name": resolved_proj_name,
            "dataset": str(dataset_path),
            "top_k": top_k,
            "llm_model": settings.llm_model if (real_llm.is_configured and not retrieval_only) else None,
            "embedding_model": settings.embedding_model if use_embedding else None,
            "rerank_model": settings.rerank_model if use_rerank else None,
        },
    )
    return {"run_id": make_run_id(f"live-{mode}"), "summary": summary, "cases": results}


def _print_report(report: dict[str, Any]) -> None:
    s = report["summary"]
    label = "LIVE" if s.get("live") else "OFFLINE"
    print(f"=== RAG {label} Evaluation ({s['mode']}) | schema={s.get('schema_version', '1.0')} | cases={s['total_cases']} ===")
    print(
        f"[L1 Retrieval]     Hit@5={s.get('hit_at_5')} | Hit@10={s.get('hit_at_10')} "
        f"| MRR@10={s.get('mrr_at_10')} | Recall@5={s.get('recall_at_5')} "
        f"| Recall@10={s.get('recall_at_10_overall')} | ConstraintPreserv={s.get('constraint_preservation_rate')}"
    )
    if s.get("doc_hit_at_10") is not None:
        print(
            f"[L1 Doc-Level]     DocHit@5={s.get('doc_hit_at_5')} | DocHit@10={s.get('doc_hit_at_10')} "
            f"| DocMRR@10={s.get('doc_mrr_at_10')} | DocRecall@10={s.get('doc_recall_at_10')}"
        )
    if s.get("table_cell_exact_match_rate") is not None or s.get("slot_coverage_avg") is not None:
        print(
            f"[L2 Grounding]     TableCellExact={s.get('table_cell_exact_match_rate')} ({s.get('table_cell_scored_cases', 0)} cases) "
            f"| SlotCoverage={s.get('slot_coverage_avg')}"
        )
    if s.get("judge_enabled"):
        print(
            f"[L3 Generation]    Faithfulness={s.get('faithfulness_avg')} "
            f"| Relevancy={s.get('relevancy_avg')} | Correctness={s.get('answer_correctness_avg')} "
            f"| CorrectRefusal={s.get('correct_refusal_rate')} | FalseRefusal={s.get('false_refusal_rate')}"
        )
        print(
            f"[L2 Context Judge] ContextPrecision={s.get('context_precision_avg')} "
            f"| ContextRecall={s.get('context_recall_avg')} | JudgeErrors={s.get('judge_error_cases', 0)}"
        )
    print(
        f"[L4 Safety & Perf] BadCases={s.get('badcase_count')}/{s['total_cases']} ({s.get('badcase_rate')}) "
        f"| ScopeViol={s.get('scope_violations')} | ForbiddenLeaks={s.get('forbidden_value_leaks', 0)} "
        f"| CiteIssues={s.get('citation_issue_cases')} | P50={s.get('latency_p50_ms')}ms | P95={s.get('latency_p95_ms')}ms"
    )
    if s.get("by_complexity"):
        tiers = " | ".join(
            f"{tier}(n={info['count']}, bad={info['badcase_count']}, rec={info['recall_at_10']})"
            for tier, info in s["by_complexity"].items()
        )
        print(f"[Complexity]       {tiers}")
    if s.get("root_cause_l1_breakdown"):
        print(f"[Root Cause L1]    {s['root_cause_l1_breakdown']}")
    elif s.get("failure_stage_breakdown"):
        print(f"[Failure Stages]   {s['failure_stage_breakdown']}")
    if isinstance(report.get("verifier_probe"), dict):
        vp = report["verifier_probe"]
        print(
            f"[Verifier Probe]   n={vp['total']} | TP={vp['tp']} FP={vp['fp']} TN={vp['tn']} FN={vp['fn']} "
            f"| Precision={vp['precision']} Recall={vp['recall']} F1={vp['f1']} "
            f"| CleanPass={vp['clean_pass_rate']} DefectCatch={vp['defect_catch_rate']} StatusAcc={vp['status_accuracy']}"
        )
    if isinstance(report.get("release_gate"), dict):
        rg = report["release_gate"]
        verdict = "PASS" if rg["passed"] else "FAIL"
        print(
            f"[Release Gate]     profile={rg['profile']} | {verdict} "
            f"({rg['total_checks'] - rg['failed_count']}/{rg['total_checks']} checks passed)"
        )
        for fc in rg.get("failed_checks") or []:
            print(f"  [GATE FAIL] {fc['name']}: actual={fc['actual']} expected={fc['expected']} ({fc.get('detail', '')})")
    print("")
    for c in report["cases"]:
        bad_flag = "BAD" if c.get("is_badcase") else "OK "
        j = c.get("judge") or {}
        j_str = ""
        if j:
            f_sc = (j.get("faithfulness") or {}).get("score")
            r_sc = (j.get("relevancy") or {}).get("score")
            c_sc = (j.get("answer_correctness") or {}).get("score")
            j_str = f" | F={f_sc} R={r_sc} C={c_sc}"
        l1 = c.get("root_cause_l1") or c.get("first_failure_stage") or "-"
        l2 = f"/{c['root_cause_l2']}" if c.get("root_cause_l2") else ""
        print(
            f"[{bad_flag}] {c['case_id']} [{c.get('complexity', '-')}] ({c.get('category', '')}): "
            f"Hit@10={c.get('hit_at_10')} MRR={c.get('mrr_at_10')} Rec@10={c.get('recall_at_10')}"
            f"{j_str} | cause={l1}{l2}"
        )
    if s.get("unrun_components"):
        print(f"\nUnrun components: {', '.join(s['unrun_components'])}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline & Live End-to-End 4-Layer RAG evaluation harness")
    parser.add_argument(
        "--mode",
        choices=["lexical", "lexical_expand", "hybrid", "hybrid_rerank"],
        default="lexical_expand",
    )
    parser.add_argument("--live", action="store_true", help="Run against real PostgreSQL + Embedding + Rerank + LLM")
    parser.add_argument("--workspace-id", type=str, default=None)
    parser.add_argument("--project-id", type=str, default=None)
    parser.add_argument("--project-name", type=str, default=None)
    parser.add_argument("--dataset", type=Path, default=None, help="Path to JSONL evaluation dataset")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--retrieval-only", action="store_true", help="Skip LLM answer generation in live mode")
    parser.add_argument("--judge", action="store_true", help="Enable LLM-as-Judge (5 Generation & Context metrics)")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--verifier-probe", action="store_true", help="Run deterministic Verifier adversarial probe suite")
    parser.add_argument("--probe-dataset", type=Path, default=None, help="Custom JSONL path for verifier adversarial probes")
    parser.add_argument(
        "--gate-profile",
        choices=["none", "offline_regression", "live_pilot", "production_release"],
        default="none",
        help="Evaluate release gate thresholds against the run summary",
    )
    parser.add_argument("--baseline", type=Path, default=None, help="Optional baseline JSON for release gate delta regression checks")
    parser.add_argument("--human-review", type=Path, default=None, help="Optional summarized blind review JSON from scripts/review_rag.py")
    parser.add_argument("--fail-on-gate", action="store_true", help="Exit with non-zero code if release gate fails")
    parser.add_argument("--save", action="store_true", help="Persist report JSON and CSV into eval_runs/")
    parser.add_argument("--run-id", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_EVAL_RUNS_DIR)
    parser.add_argument("--compare", nargs=2, metavar=("BASELINE_JSON", "CANDIDATE_JSON"), default=None)
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    human_review_data = (
        json.loads(args.human_review.read_text(encoding="utf-8"))
        if args.human_review
        else None
    )

    if args.compare:
        diff = compare_eval_runs(
            Path(args.compare[0]),
            Path(args.compare[1]),
            gate_profile=None if args.gate_profile == "none" else args.gate_profile,
            human_review_summary=human_review_data,
        )
        if args.as_json:
            print(json.dumps(diff, ensure_ascii=False, indent=2))
        else:
            print(format_compare_report(diff))
        if args.fail_on_gate and isinstance(diff.get("release_gate"), dict) and not diff["release_gate"].get("passed"):
            sys.exit(2)
        return

    if args.live:
        ds = args.dataset or (ROOT / "low_altitude_policy.jsonl")
        report = asyncio.run(
            evaluate_live_cases(
                dataset_path=ds,
                mode=args.mode,
                workspace_id=args.workspace_id,
                project_id=args.project_id,
                project_name=args.project_name,
                top_k=args.top_k,
                retrieval_only=args.retrieval_only,
                enable_judge=args.judge,
                concurrency=args.concurrency,
                limit=args.limit,
            )
        )
    else:
        report = asyncio.run(evaluate_cases(mode=args.mode, questions_path=args.dataset))

    if args.verifier_probe:
        probe_cases = load_verifier_probe_cases(args.probe_dataset)
        probe_result = run_verifier_probe(probe_cases)
        report["verifier_probe"] = probe_result
        report["summary"]["verifier_probe"] = {
            k: v for k, v in probe_result.items() if k != "failed_probes"
        }

    if args.gate_profile != "none":
        baseline_summary = (
            json.loads(args.baseline.read_text(encoding="utf-8")).get("summary")
            if args.baseline
            else None
        )
        gate_result = evaluate_release_gates(
            report["summary"],
            profile=args.gate_profile,
            baseline_summary=baseline_summary,
            human_review_summary=human_review_data,
        )
        report["release_gate"] = gate_result
        report["summary"]["release_gate_passed"] = gate_result["passed"]

    if args.save:
        json_path, csv_path = save_eval_run(report, args.output_dir, run_id=args.run_id)
        if not args.as_json:
            print(f"Saved JSON: {json_path}")
            print(f"Saved CSV:  {csv_path}\n")

    if args.as_json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_report(report)
        s = report["summary"]
        print(f"Scored retrieval={s['recall_scored_cases']}/{s['total_cases']} "
              f"correctness={s['correctness_scored_cases']}/{s['total_cases']} "
              f"cases with unmapped anchors={s['unmapped_term_cases']}")

    if args.fail_on_gate and isinstance(report.get("release_gate"), dict) and not report["release_gate"].get("passed"):
        sys.exit(2)


if __name__ == "__main__":
    main()

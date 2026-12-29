"""Comprehensive public benchmark suite for Resilience Atlas:
  1. Chunking / Slicing quality (CMRC2018 Chinese long docs + FinQA tables + ChartQA chart tables)
  2. Chinese Document RAG Retrieval + Verification (CMRC2018 dev, 180 articles / 200 queries)
  3. Table + Text Hybrid RAG, Cell Grounding, Deterministic Table QA & Verifier (FinQA dev, 120 cases)
  4. Chart + Underlying Data Table QA & Retrieval (ChartQA human, 45 charts / 90 queries + Chinese Chart/Table probes)
  5. Knowledge Graph & Bibliometrics (Chinese FinRE + English SciERC: JSON parsing, noise guard,
     Louvain community modularity Q, GraphRAG lexical/path retrieval, and term extraction quality)

Zero external LLM API calls required — exercises production Python code paths deterministically.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import uuid
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.rag.chunking import (
    _extract_centered_parent_window,
    _split_markdown_table_chunks,
    chunk_document_segments,
)
from app.rag.evidence import markdown_table_cells, select_evidence
from app.rag.fusion import _academic_rerank_candidates, interleave_subquery_top_hits, reciprocal_rank_fusion
from app.rag.lexical_index import LexicalQuery, LexicalShard
from app.rag.parsing import ParsedSegment
from app.rag.query_plan import build_query_plan
from app.rag.table_answer import table_lookup_answer
from app.rag.verify_answer import verify_answer_against_evidence
from app.schemas import LiteratureCitation
from app.services.bibliometrics import (
    _extract_candidate_terms_from_corpus,
    compute_network_analytics,
    is_noise_academic_term,
)
from app.services.knowledge_graph import _parse_kg_json
from app.services.markdown_tables import is_markdown_table_separator


def _to_markdown_table(rows: list[list[str]], caption: str | None = None) -> str:
    clean_rows: list[list[str]] = []
    max_cols = 0
    for r in rows:
        vals = [re.sub(r"[\r\n|]+", " ", str(c or "")).strip() for c in r]
        if any(vals):
            clean_rows.append(vals)
            max_cols = max(max_cols, len(vals))
    if len(clean_rows) < 2 or max_cols < 2:
        return ""
    norm = [r + [""] * (max_cols - len(r)) for r in clean_rows]
    # Merge 2-row super-headers common in financial tables (FinQA / TAT-QA)
    if len(norm) >= 3:
        non_empty_0 = sum(1 for c in norm[0] if c)
        non_empty_1 = sum(1 for c in norm[1] if c)
        row1_looks_header = non_empty_1 >= 2 and all(
            not re.search(r"[$€£¥%]\s*\d|\(\d", c) for c in norm[1][1:] if c
        )
        if non_empty_0 <= 2 and row1_looks_header:
            merged_hdr = [
                f"{c0} / {c1}" if (c0 and c1 and c0 != c1) else (c1 or c0)
                for c0, c1 in zip(norm[0], norm[1])
            ]
            norm = [merged_hdr, *norm[2:]]
    header = "| " + " | ".join(norm[0]) + " |"
    sep = "| " + " | ".join(["---"] * max_cols) + " |"
    body = ["| " + " | ".join(r) + " |" for r in norm[1:]]
    lines = [header, sep, *body]
    if caption:
        return f"{caption}\n" + "\n".join(lines)
    return "\n".join(lines)


def _make_citation(
    doc_id: uuid.UUID,
    title: str,
    content: str,
    *,
    chunk_id: uuid.UUID | None = None,
    section_title: str | None = None,
    chunk_kind: str = "text",
    figure_label: str | None = None,
    score: float = 1.0,
) -> LiteratureCitation:
    return LiteratureCitation(
        chunk_id=chunk_id or uuid.uuid4(),
        document_id=doc_id,
        document_title=title,
        page_number=1,
        section_title=section_title,
        chunk_kind=chunk_kind,
        figure_label=figure_label,
        snippet=content,
        score=score,
    )


class _ProdRetriever:
    """In-memory harness exercising our exact LexicalShard + query_plan + RRF + academic rerank."""

    def __init__(self, items: list[tuple[uuid.UUID, uuid.UUID, str, str, str | None, str]]) -> None:
        # Pack into a single shared LexicalShard (identical to production workspace shard!)
        self.shard = LexicalShard()
        self.by_chunk_id: dict[uuid.UUID, tuple[Any, Any]] = {}
        self.cits_by_id: dict[uuid.UUID, LiteratureCitation] = {}
        for cid, did, title, content, section, kind in items:
            full_text = f"[{title}]\n{content}" if title else content
            self.shard.add(cid, full_text)
            self.by_chunk_id[cid] = (
                SimpleNamespace(
                    id=cid,
                    content=content,
                    section_title=section,
                    figure_label=section if kind == "table" else None,
                    chunk_kind=kind,
                ),
                SimpleNamespace(id=did, title=title),
            )
            self.cits_by_id[cid] = _make_citation(
                did,
                title,
                content,
                chunk_id=cid,
                section_title=section,
                chunk_kind=kind,
                figure_label=section if kind == "table" else None,
                score=0.0,
            )

    def search(self, query: str, *, top_k: int = 10) -> list[LiteratureCitation]:
        plan = build_query_plan(query)
        subqueries = plan.subqueries or [query]
        requests = [LexicalQuery(q) for q in subqueries]
        for req in requests:
            req.consume(0, self.shard)
        rankings = [req.rank(max(24, top_k * 3)) for req in requests]
        rankings = [r for r in rankings if r]
        if not rankings:
            return []
        fused = rankings[0] if len(rankings) == 1 else reciprocal_rank_fusion(rankings)
        base_scores = dict(fused)
        reranked = _academic_rerank_candidates(
            plan.effective_query,
            [cid for cid, _ in fused[: max(24, top_k * 3)]],
            base_scores,
            self.by_chunk_id,
            top_k=max(top_k, 16),
            sub_queries=subqueries,
        )
        if len(rankings) > 1:
            reranked = interleave_subquery_top_hits(reranked, rankings, per_subquery_slots=1, top_k=top_k)
        out: list[LiteratureCitation] = []
        for cid, sc in reranked[:top_k]:
            base = self.cits_by_id.get(cid)
            if base is not None:
                out.append(base.model_copy(update={"score": float(sc)}))
        return out


def _norm_ans(s: str) -> str:
    return re.sub(r"[\s,$€£¥%￥，。、；;：:（）()\"'“”]+", "", (s or "").casefold())


def _extract_numeric_tokens(text: str) -> list[float]:
    out: list[float] = []
    for m in re.finditer(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text or ""):
        try:
            out.append(float(m.group(0).replace(",", "")))
        except ValueError:
            pass
    return out


# ---------------------------------------------------------------------------
# Suite 1: Chunking / Slicing Quality (Chinese Long Docs + Tables + Charts)
# ---------------------------------------------------------------------------

def eval_chunking_suite(data_dir: Path, max_cmrc_docs: int = 160, max_finqa_tables: int = 120) -> dict[str, Any]:
    with open(data_dir / "cmrc2018_dev.json", encoding="utf-8") as f:
        cmrc = json.load(f)["data"][:max_cmrc_docs]

    total_qas = 0
    answer_intact = 0
    total_chunks = 0
    oversized_chunks = 0
    empty_chunks = 0

    for art in cmrc:
        title = art.get("title", "文章")
        for para in art.get("paragraphs", []):
            ctx = (para.get("context") or "").strip()
            if not ctx:
                continue
            chunks = chunk_document_segments(
                [ParsedSegment(text=ctx, page_number=1, section_title=title, is_table=False)],
                max_chars=360,
                overlap_chars=80,
            )
            total_chunks += len(chunks)
            for ch in chunks:
                if not ch.content.strip():
                    empty_chunks += 1
                if len(ch.content) > 420:
                    oversized_chunks += 1
            for qa in para.get("qas", []):
                ans_texts = [a.get("text", "").strip() for a in qa.get("answers", []) if a.get("text", "").strip()]
                if not ans_texts:
                    continue
                total_qas += 1
                if any(any(ans in ch.content for ch in chunks) for ans in ans_texts):
                    answer_intact += 1

    # Table & Chart chunking integrity (FinQA + ChartQA)
    with open(data_dir / "finqa_dev.json", encoding="utf-8") as f:
        finqa = json.load(f)[:max_finqa_tables]

    table_docs = 0
    table_chunks_total = 0
    table_header_intact = 0
    table_caption_intact = 0
    table_midrow_broken = 0
    parent_window_broken = 0
    parent_window_tested = 0

    for idx, item in enumerate(finqa):
        raw_table = item.get("table_ori") or item.get("table") or []
        caption = f"表 {idx + 1}：{item.get('filename', 'Financial Statement')}"
        md_tbl = _to_markdown_table(raw_table, caption=caption)
        if not md_tbl:
            continue
        table_docs += 1
        pre = "\n".join(item.get("pre_text") or [])
        post = "\n".join(item.get("post_text") or [])
        segs = [
            ParsedSegment(text=pre, page_number=1, section_title="Context", is_table=False),
            ParsedSegment(text=md_tbl, page_number=1, section_title="Financial Table", is_table=True),
            ParsedSegment(text=post, page_number=1, section_title="Notes", is_table=False),
        ]
        chunks = chunk_document_segments(segs, max_chars=420, overlap_chars=80)
        tbl_chunks = [c for c in chunks if c.section_title == "Financial Table"]
        for tc in tbl_chunks:
            table_chunks_total += 1
            lines = [ln.strip() for ln in tc.content.splitlines() if ln.strip()]
            has_sep = any(is_markdown_table_separator(ln) for ln in lines)
            cit = _make_citation(uuid.uuid4(), caption, tc.content, chunk_kind="table")
            cells = markdown_table_cells(cit)
            if has_sep and cells:
                table_header_intact += 1
            if caption in tc.content:
                table_caption_intact += 1
            pipe_lines = [ln for ln in lines if "|" in ln]
            if any(not (ln.startswith("|") and ln.endswith("|")) for ln in pipe_lines):
                table_midrow_broken += 1

        long_parent = f"# {caption}\n\n{pre}\n\n{md_tbl}\n\n{post}\n\n" + ("Additional analysis notes. " * 90)
        if tbl_chunks and len(long_parent) > 2500:
            parent_window_tested += 1
            win = _extract_centered_parent_window(long_parent, tbl_chunks[0].content, max_chars=1800)
            win_lines = [ln.strip() for ln in win.splitlines() if "|" in ln]
            if any(ln and not ln.endswith("|") and not ln.endswith("…") for ln in win_lines):
                parent_window_broken += 1

    # ChartQA CSV tables chunking
    chart_csv_dir = data_dir / "chartqa_tables"
    chart_tables_ok = 0
    chart_tables_total = 0
    for p in sorted(chart_csv_dir.glob("*.csv")):
        with open(p, encoding="utf-8", errors="replace") as cf:
            rows = list(csv.reader(cf))
        caption = f"[图表数据表：{p.stem}]"
        md_tbl = _to_markdown_table(rows, caption=caption)
        if not md_tbl:
            continue
        chart_tables_total += 1
        pieces = _split_markdown_table_chunks(md_tbl, max_chars=420)
        if pieces and all(
            caption in pc and bool(markdown_table_cells(_make_citation(uuid.uuid4(), p.stem, pc, chunk_kind="table")))
            for pc in pieces
        ):
            chart_tables_ok += 1

    return {
        "cmrc_qas_tested": total_qas,
        "cmrc_answer_span_survival_rate": round(answer_intact / max(1, total_qas), 4),
        "cmrc_total_chunks": total_chunks,
        "cmrc_oversized_rate": round(oversized_chunks / max(1, total_chunks), 4),
        "cmrc_empty_chunks": empty_chunks,
        "finqa_tables_tested": table_docs,
        "finqa_table_chunks": table_chunks_total,
        "table_header_intact_rate": round(table_header_intact / max(1, table_chunks_total), 4),
        "table_caption_intact_rate": round(table_caption_intact / max(1, table_chunks_total), 4),
        "table_midrow_broken_count": table_midrow_broken,
        "parent_window_tested": parent_window_tested,
        "parent_window_midrow_broken": parent_window_broken,
        "chartqa_tables_tested": chart_tables_total,
        "chartqa_chunk_intact_rate": round(chart_tables_ok / max(1, chart_tables_total), 4),
    }


# ---------------------------------------------------------------------------
# Suite 2: Chinese RAG Retrieval & Verifier (CMRC2018)
# ---------------------------------------------------------------------------

def eval_cmrc_chinese_rag(data_dir: Path, max_docs: int = 180, max_queries: int = 200) -> dict[str, Any]:
    with open(data_dir / "cmrc2018_dev.json", encoding="utf-8") as f:
        articles = json.load(f)["data"][:max_docs]

    shard_items: list[tuple[uuid.UUID, uuid.UUID, str, str, str | None, str]] = []
    queries: list[dict[str, Any]] = []
    for art in articles:
        doc_id = uuid.uuid4()
        title = art.get("title", "中文维基")
        for para in art.get("paragraphs", []):
            ctx = (para.get("context") or "").strip()
            if not ctx:
                continue
            chunks = chunk_document_segments(
                [ParsedSegment(text=ctx, page_number=1, section_title=title, is_table=False)],
                max_chars=420,
                overlap_chars=90,
            )
            for ch in chunks:
                shard_items.append((uuid.uuid4(), doc_id, title, ch.content, ch.section_title, "text"))
            for qa in para.get("qas", []):
                if len(queries) >= max_queries:
                    break
                ans_list = [a.get("text", "").strip() for a in qa.get("answers", []) if a.get("text", "").strip()]
                if ans_list:
                    queries.append({"question": qa["question"], "doc_id": doc_id, "title": title, "answers": ans_list})

    retriever = _ProdRetriever(shard_items)

    hit1 = hit5 = hit10 = span_hit5 = 0
    mrr10 = 0.0
    v_clean_pass = v_clean_total = 0
    v_defect_caught = v_defect_total = 0
    bad_samples: list[dict[str, Any]] = []
    bad_v_clean: list[dict[str, Any]] = []

    for qobj in queries:
        q = qobj["question"]
        gold_did = qobj["doc_id"]
        gold_answers = qobj["answers"]
        reranked = retriever.search(q, top_k=10)

        rank = next((idx for idx, c in enumerate(reranked, 1) if c.document_id == gold_did), None)
        if rank is not None:
            if rank == 1:
                hit1 += 1
            if rank <= 5:
                hit5 += 1
            if rank <= 10:
                hit10 += 1
                mrr10 += 1.0 / rank
        elif len(bad_samples) < 8:
            bad_samples.append({
                "q": q,
                "gold_title": qobj["title"],
                "top3": [c.document_title for c in reranked[:3]],
            })

        if any(any(ans in c.snippet for ans in gold_answers) for c in reranked[:5]):
            span_hit5 += 1

        top_gold = next((c for c in reranked[:5] if c.document_id == gold_did and any(a in c.snippet for a in gold_answers)), None)
        if top_gold is not None and v_clean_total < 80:
            ans = next(a for a in gold_answers if a in top_gold.snippet)
            nums = _extract_numeric_tokens(ans)
            if nums:
                plan = build_query_plan(q)
                bundle = select_evidence(plan, [top_gold])
                clean_ans = f"根据原文，答案是{ans.rstrip('。！？!?')}[1]。"
                v_ok = verify_answer_against_evidence(clean_ans, [top_gold], bundle=bundle)
                v_clean_total += 1
                if v_ok.verified:
                    v_clean_pass += 1
                elif len(bad_v_clean) < 5:
                    bad_v_clean.append({"q": q, "ans": ans, "issues": list(v_ok.issues[:2])})
                tampered_val = int(nums[0] + 17) if nums[0].is_integer() else round(nums[0] + 17.5, 2)
                tampered_ans = f"根据原文，答案是{tampered_val}[1]。"
                v_bad = verify_answer_against_evidence(tampered_ans, [top_gold], bundle=bundle)
                v_defect_total += 1
                if not v_bad.verified:
                    v_defect_caught += 1

    n = max(1, len(queries))
    return {
        "corpus_docs": len(articles),
        "corpus_chunks": len(shard_items),
        "queries": len(queries),
        "hit_at_1": round(hit1 / n, 4),
        "hit_at_5": round(hit5 / n, 4),
        "hit_at_10": round(hit10 / n, 4),
        "span_hit_at_5": round(span_hit5 / n, 4),
        "mrr_at_10": round(mrr10 / n, 4),
        "verifier_clean_pass_rate": round(v_clean_pass / max(1, v_clean_total), 4),
        "verifier_clean_total": v_clean_total,
        "verifier_defect_catch_rate": round(v_defect_caught / max(1, v_defect_total), 4),
        "verifier_defect_total": v_defect_total,
        "sample_misses": bad_samples,
        "sample_v_clean_fails": bad_v_clean,
    }


# ---------------------------------------------------------------------------
# Suite 3: FinQA Table + Prose Hybrid RAG, Cell Grounding & Verifier
# ---------------------------------------------------------------------------

def eval_finqa_table_suite(data_dir: Path, max_cases: int = 120) -> dict[str, Any]:
    with open(data_dir / "finqa_dev.json", encoding="utf-8") as f:
        finqa = json.load(f)[:max_cases]

    shard_items: list[tuple[uuid.UUID, uuid.UUID, str, str, str | None, str]] = []
    case_records = []
    for idx, item in enumerate(finqa):
        raw_table = item.get("table_ori") or item.get("table") or []
        fname = item.get("filename", f"report_{idx}")
        md_tbl = _to_markdown_table(raw_table, caption=f"Table: {fname}")
        if not md_tbl:
            continue
        did = uuid.uuid4()
        pre = " ".join(item.get("pre_text") or [])
        post = " ".join(item.get("post_text") or [])
        shard_items.append((uuid.uuid4(), did, fname, md_tbl, "Financial Table", "table"))
        prose = (pre + "\n" + post).strip()
        if prose:
            shard_items.append((uuid.uuid4(), did, fname, prose[:1200], "Report Context", "text"))
        case_records.append({
            "doc_id": did,
            "filename": fname,
            "md_table": md_tbl,
            "prose": prose,
            "question": item["qa"]["question"],
            "answer": str(item["qa"].get("answer") or item["qa"].get("exe_ans") or ""),
            "table_rows": raw_table,
        })

    retriever = _ProdRetriever(shard_items)

    ret_hit1 = ret_hit5 = ret_hit10 = 0
    mrr10 = 0.0
    direct_cases = 0
    cell_grounded = 0
    cell_exact = 0
    det_answered = 0
    det_correct = 0
    v_clean_pass = v_clean_total = 0
    v_defect_caught = v_defect_total = 0
    ungrounded_samples: list[dict[str, Any]] = []

    for rec in case_records:
        q = rec["question"]
        did = rec["doc_id"]
        reranked = retriever.search(q, top_k=10)
        rank = next((i for i, c in enumerate(reranked, 1) if c.document_id == did), None)
        if rank is not None:
            if rank == 1:
                ret_hit1 += 1
            if rank <= 5:
                ret_hit5 += 1
            if rank <= 10:
                ret_hit10 += 1
                mrr10 += 1.0 / rank

        ans = rec["answer"].strip()
        ans_norm = _norm_ans(ans)
        if not ans_norm:
            continue
        in_table = any(
            ans_norm and ans_norm in _norm_ans(cell)
            for row in rec["table_rows"][1:]
            for cell in row
        )
        cit = _make_citation(did, rec["filename"], rec["md_table"], section_title="Financial Table", chunk_kind="table", figure_label="Table 1")
        plan = build_query_plan(q)
        bundle = select_evidence(plan, [cit])
        matched_cells = [e for e in bundle.evidence if e.row and e.column]
        if in_table:
            direct_cases += 1
            if matched_cells:
                cell_grounded += 1
                if any(ans_norm in _norm_ans(e.quote) for e in matched_cells):
                    cell_exact += 1
            elif len(ungrounded_samples) < 6:
                ungrounded_samples.append({"q": q, "ans": ans, "hdr": rec["table_rows"][0][:5]})
            det = table_lookup_answer(q, bundle)
            if det is not None:
                det_answered += 1
                if ans_norm in _norm_ans(det):
                    det_correct += 1
            nums = _extract_numeric_tokens(ans)
            if nums:
                v_clean_total += 1
                if verify_answer_against_evidence(f"According to the table, the value is {ans}[1].", [cit], bundle=bundle).verified:
                    v_clean_pass += 1
                v_defect_total += 1
                fake = round(abs(nums[0]) * 1.73 + 41.2, 2)
                if not verify_answer_against_evidence(f"According to the table, the value is {fake}[1].", [cit], bundle=bundle).verified:
                    v_defect_caught += 1

    n = max(1, len(case_records))
    return {
        "cases": len(case_records),
        "retrieval_hit_at_1": round(ret_hit1 / n, 4),
        "retrieval_hit_at_5": round(ret_hit5 / n, 4),
        "retrieval_hit_at_10": round(ret_hit10 / n, 4),
        "retrieval_mrr_at_10": round(mrr10 / n, 4),
        "direct_table_cases": direct_cases,
        "table_cell_grounded_rate": round(cell_grounded / max(1, direct_cases), 4),
        "table_cell_exact_rate": round(cell_exact / max(1, direct_cases), 4),
        "det_table_answer_rate": round(det_answered / max(1, direct_cases), 4),
        "det_table_exact_rate": round(det_correct / max(1, det_answered), 4) if det_answered else 0.0,
        "verifier_clean_pass_rate": round(v_clean_pass / max(1, v_clean_total), 4),
        "verifier_defect_catch_rate": round(v_defect_caught / max(1, v_defect_total), 4),
        "sample_ungrounded": ungrounded_samples,
    }


# ---------------------------------------------------------------------------
# Suite 4: ChartQA (Charts + Underlying Data Tables) + Chinese Chart/Table Probes
# ---------------------------------------------------------------------------

def eval_chartqa_suite(data_dir: Path) -> dict[str, Any]:
    with open(data_dir / "chartqa_human.json", encoding="utf-8") as f:
        cqa = json.load(f)
    csv_dir = data_dir / "chartqa_tables"

    chart_map: dict[str, dict[str, Any]] = {}
    shard_items: list[tuple[uuid.UUID, uuid.UUID, str, str, str | None, str]] = []
    for p in sorted(csv_dir.glob("*.csv")):
        with open(p, encoding="utf-8", errors="replace") as cf:
            rows = list(csv.reader(cf))
        if len(rows) < 2:
            continue
        title = " | ".join(h.strip() for h in rows[0] if h.strip())[:100] or p.stem
        md_tbl = _to_markdown_table(rows, caption=f"[Chart Data Table: {title}]")
        if not md_tbl:
            continue
        did = uuid.uuid4()
        chart_map[p.stem] = {"doc_id": did, "title": title, "md_table": md_tbl, "rows": rows}
        shard_items.append((uuid.uuid4(), did, title, md_tbl, title, "table"))

    retriever = _ProdRetriever(shard_items)
    matched_qas = [x for x in cqa if os.path.splitext(x.get("imgname", ""))[0] in chart_map]

    ret_hit1 = ret_hit5 = 0
    lookup_cases = 0
    grounded = 0
    exact_val = 0
    v_clean_pass = v_clean_total = 0
    v_defect_caught = v_defect_total = 0
    ungrounded_samples: list[dict[str, Any]] = []

    for item in matched_qas:
        stem = os.path.splitext(item["imgname"])[0]
        chart = chart_map[stem]
        q = item["query"]
        gold = str(item["label"]).strip()
        gold_norm = _norm_ans(gold)

        reranked = retriever.search(q, top_k=5)
        if reranked and reranked[0].document_id == chart["doc_id"]:
            ret_hit1 += 1
        if any(c.document_id == chart["doc_id"] for c in reranked[:5]):
            ret_hit5 += 1

        in_chart = any(
            gold_norm and gold_norm == _norm_ans(cell)
            for row in chart["rows"]
            for cell in row
        )
        if in_chart:
            lookup_cases += 1
            cit = _make_citation(chart["doc_id"], chart["title"], chart["md_table"], section_title=chart["title"], chunk_kind="table", figure_label="Chart 1")
            plan = build_query_plan(q)
            bundle = select_evidence(plan, [cit])
            matched_cells = [e for e in bundle.evidence if e.row and e.column]
            if matched_cells:
                grounded += 1
                if any(
                    gold_norm in (_norm_ans(e.quote), _norm_ans(e.row or ""), _norm_ans(e.column or ""))
                    for e in matched_cells
                ):
                    exact_val += 1
            elif len(ungrounded_samples) < 6:
                ungrounded_samples.append({"q": q, "gold": gold, "hdr": chart["rows"][0][:4]})

            nums = _extract_numeric_tokens(gold)
            if nums:
                v_clean_total += 1
                if verify_answer_against_evidence(f"The chart shows {gold}[1].", [cit], bundle=bundle).verified:
                    v_clean_pass += 1
                v_defect_total += 1
                fake = round(abs(nums[0]) + 37.9, 2)
                if not verify_answer_against_evidence(f"The chart shows {fake}[1].", [cit], bundle=bundle).verified:
                    v_defect_caught += 1

    # Chinese Chart + Table Grounding Probes
    zh_charts = [
        (
            "图1 2020-2024年中国低空经济市场规模与起降场数量",
            "| 年份 | 市场规模(亿元) | 通用机场数量(座) | 垂直起降场规划数(个) | 同比增长率(%) |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| 2020年 | 2100 | 339 | 18 | 12.4 |\n"
            "| 2021年 | 2911 | 370 | 35 | 38.6 |\n"
            "| 2022年 | 3780 | 399 | 64 | 29.9 |\n"
            "| 2023年 | 5059 | 449 | 128 | 33.8 |\n"
            "| 2024年 | 6702 | 475 | 246 | 32.5 |",
            [
                ("图1中2023年中国低空经济市场规模是多少？", "5059"),
                ("哪一年垂直起降场规划数最多？", "246"),
                ("2024年通用机场数量为多少座？", "475"),
                ("2021年同比增长率是多少？", "38.6"),
            ],
        ),
        (
            "图2 城市内涝防灾设施服务覆盖率对比（按区县）",
            "| 行政区 | 应急避难场所覆盖率(%) | 排涝管网达标率(%) | 5G应急通信覆盖率(%) |\n"
            "| --- | --- | --- | --- |\n"
            "| 天河区 | 92.5 | 86.2 | 98.4 |\n"
            "| 越秀区 | 88.1 | 79.5 | 99.1 |\n"
            "| 南沙区 | 95.3 | 93.8 | 96.0 |\n"
            "| 增城区 | 81.4 | 84.0 | 91.2 |",
            [
                ("图2中南沙区应急避难场所覆盖率是多少？", "95.3"),
                ("哪个行政区的排涝管网达标率最高？", "93.8"),
                ("越秀区5G应急通信覆盖率是多少？", "99.1"),
            ],
        ),
    ]
    zh_chart_total = zh_chart_grounded = zh_chart_exact = zh_chart_det = 0
    zh_chart_misses: list[dict[str, Any]] = []
    for title, md, qas in zh_charts:
        did = uuid.uuid4()
        cit = _make_citation(did, title, f"[{title}]\n{md}", section_title=title, chunk_kind="table", figure_label=title[:6])
        for q, gold in qas:
            zh_chart_total += 1
            plan = build_query_plan(q)
            bundle = select_evidence(plan, [cit])
            matched_cells = [e for e in bundle.evidence if e.row and e.column]
            if matched_cells:
                zh_chart_grounded += 1
                if any(_norm_ans(gold) in _norm_ans(e.quote) for e in matched_cells):
                    zh_chart_exact += 1
                else:
                    zh_chart_misses.append({"q": q, "gold": gold, "got": [(e.row, e.column, e.quote) for e in matched_cells[:3]]})
            else:
                zh_chart_misses.append({"q": q, "gold": gold, "got": []})
            det = table_lookup_answer(q, bundle)
            if det is not None and _norm_ans(gold) in _norm_ans(det):
                zh_chart_det += 1

    return {
        "chartqa_charts": len(chart_map),
        "chartqa_queries": len(matched_qas),
        "chartqa_retrieval_hit_at_1": round(ret_hit1 / max(1, len(matched_qas)), 4),
        "chartqa_retrieval_hit_at_5": round(ret_hit5 / max(1, len(matched_qas)), 4),
        "chartqa_lookup_cases": lookup_cases,
        "chartqa_cell_grounded_rate": round(grounded / max(1, lookup_cases), 4),
        "chartqa_cell_exact_rate": round(exact_val / max(1, lookup_cases), 4),
        "chartqa_verifier_clean_pass": round(v_clean_pass / max(1, v_clean_total), 4),
        "chartqa_verifier_defect_catch": round(v_defect_caught / max(1, v_defect_total), 4),
        "chartqa_sample_ungrounded": ungrounded_samples,
        "zh_chart_cases": zh_chart_total,
        "zh_chart_grounded_rate": round(zh_chart_grounded / max(1, zh_chart_total), 4),
        "zh_chart_exact_rate": round(zh_chart_exact / max(1, zh_chart_total), 4),
        "zh_chart_det_answer_exact_rate": round(zh_chart_det / max(1, zh_chart_total), 4),
        "zh_chart_misses": zh_chart_misses,
    }


# ---------------------------------------------------------------------------
# Suite 5: Knowledge Graph & Bibliometrics (Chinese FinRE + English SciERC)
# ---------------------------------------------------------------------------

def eval_knowledge_graph_suite(data_dir: Path) -> dict[str, Any]:
    finre_triples: list[tuple[str, str, str, str]] = []
    with open(data_dir / "finre_test.txt", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 4 and parts[2] != "unknown":
                finre_triples.append((parts[0].strip(), parts[1].strip(), parts[2].strip(), parts[3].strip()))

    ent_counts: Counter[str] = Counter()
    ent_descs: dict[str, str] = {}
    edge_weights: Counter[tuple[str, str, str]] = Counter()
    docs_by_sent: list[tuple[str, str, str]] = []
    seen_sents: set[str] = set()
    for h, t, r, sent in finre_triples[:600]:
        ent_counts[h] += 1
        ent_counts[t] += 1
        ent_descs.setdefault(h, sent[:100])
        ent_descs.setdefault(t, sent[:100])
        edge_weights[(h, t, r)] += 1
        if sent not in seen_sents and len(docs_by_sent) < 120:
            seen_sents.add(sent)
            docs_by_sent.append((f"finre_c{len(docs_by_sent)}", f"finre_d{len(docs_by_sent) // 3}", sent))

    top_ents = [name for name, _ in ent_counts.most_common(100) if not is_noise_academic_term(name)]
    top_set = set(top_ents)
    kg_edges = [(h, t, float(w)) for (h, t, _), w in edge_weights.items() if h in top_set and t in top_set and h != t]
    conn = {u for u, v, _ in kg_edges} | {v for u, v, _ in kg_edges}
    node_ids = [n for n in top_ents if n in conn]
    analytics = compute_network_analytics(
        node_ids=node_ids,
        node_labels={n: n for n in node_ids},
        node_types={n: "研究概念/理论" for n in node_ids},
        node_weights={n: float(ent_counts[n]) for n in node_ids},
        edges=kg_edges,
        target_max_communities=7,
    )

    parse_cases = [
        (
            '<think>Analyzing...</think>{"entities":[{"name":"垂直起降场","type":"研究概念/理论","description":"低空飞行器起降设施"},{"name":"GB 50016","type":"空间数据源","description":"规范"},{"name":"电磁环境","type":"评价指标","description":"射频干扰评估"}],"relations":[{"source":"垂直起降场","target":"电磁环境","relation":"受限于","description":"选址要求"}]}',
            2,
            1,
        ),
        (
            '```json\n{"entities":[{"name":"杉杉股份","type":"研究概念/理论","description":"上市公司"},{"name":"宁波杉杉","type":"研究概念/理论","description":"控股股东"},{"name":"表4.2.2","type":"评价指标","description":"噪声"}],"relations":[{"source":"宁波杉杉","target":"杉杉股份","relation":"持股","description":"大股东"}]}\n```',
            2,
            1,
        ),
        (
            '{"entities":[{"name":"低空经济","type":"研究概念/理论","description":"新兴产业"},{"name":"无人机","type":"研究方法/空间模型","description":"无人驾驶航空器"}], "relations":[{"source":"低空经济","target":"无人机","relation":"驱动","description":"核心载体"}, {"source":"broken',
            2,
            1,
        ),
    ]
    parse_ok = sum(
        1 for raw_json, exp_e, exp_r in parse_cases
        if (len(_parse_kg_json(raw_json)[0]) == exp_e and len(_parse_kg_json(raw_json)[1]) == exp_r)
    )

    # Exercise production KG lexical scoring function (if extracted) or current inline implementation
    try:
        from app.services.knowledge_graph import score_kg_entities_lexically as kg_lex_fn
    except ImportError:
        def kg_lex_fn(query: str, entities_list: list[Any], top_k: int = 8) -> list[tuple[Any, float]]:
            q_lower = query.casefold()
            tokens = [t for t in re.split(r"[\s,，。；;、]+", q_lower) if len(t) >= 2]
            scored = []
            for ent in entities_list:
                hay = f"{ent.name} {ent.description}".casefold()
                sc = 0.0
                if ent.name.casefold() in q_lower:
                    sc += 2.0
                for tok in tokens:
                    if tok in hay:
                        sc += 1.0
                if sc > 0:
                    scored.append((ent, sc))
            scored.sort(key=lambda pair: (pair[1], pair[0].mention_count or 1), reverse=True)
            return scored[:top_k]

    kg_entity_objs = [
        SimpleNamespace(id=n, name=n, description=ent_descs.get(n, ""), mention_count=ent_counts[n])
        for n in node_ids
    ]
    rel_index = defaultdict(list)
    for (h, t, r), _ in edge_weights.items():
        if h in conn and t in conn and h != t:
            rel_index[h].append((t, r))
            rel_index[t].append((h, r))

    kg_queries: list[tuple[str, set[str], str]] = []
    for h, t, r, sent in finre_triples[:400]:
        if h not in conn or t not in conn or h == t:
            continue
        if len(kg_queries) < 30:
            kg_queries.append((f"请问{h}和{t}之间存在什么{r}关系？", {h, t}, "direct"))
        elif len(kg_queries) < 60:
            frag = re.sub(re.escape(h), "该公司", sent)
            frag = re.sub(re.escape(t), "关联方", frag)[:28]
            if len(frag) >= 8:
                kg_queries.append((f"{frag}涉及哪些企业？", {h, t}, "context"))
        if len(kg_queries) >= 60:
            break

    direct_recall = context_recall = 0.0
    direct_n = context_n = 0
    path_hit = 0
    for q, gold_ents, kind in kg_queries:
        hits = kg_lex_fn(q, kg_entity_objs, top_k=8)
        hit_names = {ent.name for ent, _ in hits}
        expanded = set(hit_names)
        for hn in hit_names:
            for nb, _ in rel_index.get(hn, []):
                expanded.add(nb)
        rec = len(hit_names & gold_ents) / max(1, len(gold_ents))
        if kind == "direct":
            direct_recall += rec
            direct_n += 1
        else:
            context_recall += rec
            context_n += 1
        if gold_ents <= expanded:
            path_hit += 1

    finre_terms, _ = _extract_candidate_terms_from_corpus(
        chunk_records=docs_by_sent,
        seed_entities=[],
        top_n=30,
        min_freq=2,
    )
    generic_junk = {"设施", "设备", "技术", "满足", "使用", "符合", "规定", "设置", "实施", "下列", "保持", "明确"}
    finre_labels = {t["term"] for t in finre_terms}
    junk_leaked = len(finre_labels & generic_junk)

    with open(data_dir / "hf_scierc_dev.json", encoding="utf-8") as f:
        sci_rows = json.load(f).get("rows", [])
    sci_chunks = [
        (f"sci_c{i}", f"sci_d{i // 2}", row["row"].get("text", ""))
        for i, row in enumerate(sci_rows)
        if row.get("row", {}).get("text")
    ]
    sci_terms, _ = _extract_candidate_terms_from_corpus(
        chunk_records=sci_chunks,
        seed_entities=[],
        top_n=25,
        min_freq=2,
    )
    en_junk = {"how", "set", "influence", "range", "social", "using", "based", "method", "paper"}
    sci_keys = {t["key"] for t in sci_terms}
    sci_junk_leaked = len(sci_keys & en_junk)

    return {
        "finre_valid_triples_loaded": len(finre_triples),
        "finre_kg_nodes": len(node_ids),
        "finre_kg_edges": len(kg_edges),
        "finre_kg_communities": analytics.community_count,
        "finre_kg_modularity_q": analytics.modularity_q,
        "finre_kg_density": analytics.density,
        "kg_json_parse_robustness": round(parse_ok / len(parse_cases), 4),
        "kg_direct_entity_recall_at_8": round(direct_recall / max(1, direct_n), 4),
        "kg_context_entity_recall_at_8": round(context_recall / max(1, context_n), 4),
        "kg_1hop_path_recall": round(path_hit / max(1, len(kg_queries)), 4),
        "finre_biblio_terms_extracted": len(finre_terms),
        "finre_biblio_junk_leaked": junk_leaked,
        "finre_biblio_sample_top10": [t["term"] for t in finre_terms[:10]],
        "scierc_biblio_terms_extracted": len(sci_terms),
        "scierc_biblio_junk_leaked": sci_junk_leaked,
        "scierc_biblio_sample_top10": [t["term"] for t in sci_terms[:10]],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run comprehensive public benchmarks across Chunking, RAG, Tables/Charts, and KG.")
    parser.add_argument("--data-dir", required=True, help="Directory with downloaded public datasets")
    parser.add_argument("--output", default="", help="Optional path to save JSON report")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    t0 = time.perf_counter()
    report = {
        "suite_1_chunking": eval_chunking_suite(data_dir),
        "suite_2_cmrc2018_zh_rag": eval_cmrc_chinese_rag(data_dir),
        "suite_3_finqa_tables": eval_finqa_table_suite(data_dir),
        "suite_4_chartqa_and_zh_charts": eval_chartqa_suite(data_dir),
        "suite_5_knowledge_graph": eval_knowledge_graph_suite(data_dir),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

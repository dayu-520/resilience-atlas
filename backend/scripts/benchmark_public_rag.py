"""Public Out-of-Distribution RAG Benchmark Runner (RGB + TAT-QA).

Evaluates our actual RAG components (LexicalShard, TableIndex, query_plan, fusion rerank,
select_evidence, verify_answer_against_evidence) on real public benchmarks:
  1. RGB-ZH-Refine (Chinese noise robustness & retrieval under hard distractors)
  2. RGB-ZH-Int    (Chinese multi-passage information integration across 2 required passages)
  3. RGB-EN-Refine (English noise robustness & retrieval under hard distractors)
  4. TAT-QA-Dev    (Real financial hybrid Table+Text cell grounding & numeric verification)
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from app.rag.evidence import select_evidence
from app.rag.fusion import _academic_rerank_candidates, interleave_subquery_top_hits, reciprocal_rank_fusion
from app.rag.lexical_index import LexicalQuery, LexicalShard
from app.rag.query_plan import build_query_plan
from app.rag.verify_answer import verify_answer_against_evidence
from app.schemas import LiteratureCitation


def _format_tatqa_table(grid: list[list[str]]) -> str:
    """Convert TAT-QA 2D table grid (often with 2-row headers) into canonical Markdown pipe table."""
    if not grid:
        return ""
    width = max(len(r) for r in grid)
    norm = [[re.sub(r"\s+", " ", str(c or "")).strip().replace("|", r"\|") for c in r] + [""] * (width - len(r)) for r in grid]
    # Detect 2-row header (e.g. row 0 is super-header like 'Years Ended September 30,' and row 1 has years '2019','2018')
    header_idx = 0
    if len(norm) >= 3:
        non_empty_0 = sum(1 for c in norm[0] if c)
        non_empty_1 = sum(1 for c in norm[1] if c)
        row1_looks_header = non_empty_1 >= 2 and all(
            not re.search(r"[$€£¥%]\s*\d|\(\d", c) for c in norm[1][1:] if c
        )
        if non_empty_0 <= 2 and row1_looks_header:
            merged_hdr = []
            for c0, c1 in zip(norm[0], norm[1]):
                if c0 and c1 and c0 != c1:
                    merged_hdr.append(f"{c0} / {c1}")
                else:
                    merged_hdr.append(c1 or c0)
            norm = [merged_hdr, *norm[2:]]
    header = norm[header_idx]
    sep = ["---"] * width
    body = norm[header_idx + 1 :]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(sep) + " |",
        *("| " + " | ".join(r) + " |" for r in body if any(r)),
    ]
    return "\n".join(lines)


def _rank_passages_with_rag(
    query: str,
    passages: list[tuple[str, str, str]],
    *,
    top_k: int = 10,
) -> list[str]:
    """Run our real query_plan + LexicalShard + RRF + _academic_rerank_candidates over passages.

    `passages` is list of (passage_id_str, title, text).
    """
    plan = build_query_plan(query)
    subqueries = plan.subqueries or [query]
    shards: list[tuple[int, LexicalShard]] = []
    by_chunk_id: dict[uuid.UUID, tuple[Any, Any]] = {}
    id_to_pid: dict[uuid.UUID, str] = {}

    for order_idx, (pid, title, text) in enumerate(passages):
        cid = uuid.uuid5(uuid.NAMESPACE_DNS, f"{pid}:{order_idx}")
        did = uuid.uuid5(uuid.NAMESPACE_DNS, f"doc:{pid}:{order_idx}")
        id_to_pid[cid] = pid
        shard = LexicalShard()
        full_text = f"[{title}]\n{text}" if title else text
        shard.add(cid, full_text)
        shards.append((order_idx, shard))
        by_chunk_id[cid] = (
            SimpleNamespace(
                id=cid,
                content=text,
                section_title=title,
                figure_label=None,
                chunk_kind="table" if "| --- |" in text else "text",
            ),
            SimpleNamespace(id=did, title=title or pid),
        )

    requests = [LexicalQuery(q) for q in subqueries]
    for order_idx, shard in shards:
        for req in requests:
            req.consume(order_idx, shard)
    rankings = [req.rank(max(20, top_k * 2)) for req in requests]
    fused = rankings[0] if len(rankings) == 1 else reciprocal_rank_fusion(rankings)
    if not fused:
        return []
    base_scores = dict(fused)
    reranked = _academic_rerank_candidates(
        plan.effective_query,
        [cid for cid, _ in fused[: max(20, top_k * 2)]],
        base_scores,
        by_chunk_id,
        top_k=max(top_k, 16),
        sub_queries=subqueries,
    )
    if len(rankings) > 1:
        reranked = interleave_subquery_top_hits(reranked, rankings, per_subquery_slots=1, top_k=top_k)
    return [id_to_pid[cid] for cid, _ in reranked[:top_k]]


def eval_rgb_refine(path: Path, *, limit: int = 150, label: str = "RGB-ZH") -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()][:limit]
    hit1 = hit5 = hit10 = 0
    mrr_sum = 0.0
    rec5_sum = 0.0
    bad_examples: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for row in rows:
        query = str(row["query"])
        pos = [str(p) for p in (row.get("positive") or []) if str(p).strip()]
        neg = [str(p) for p in (row.get("negative") or []) if str(p).strip()]
        if not pos:
            continue
        # Keep up to 3 positives and up to 20 hard negatives (realistic hard distractor ratio)
        pos_sel = pos[:3]
        neg_sel = neg[:20]
        passages: list[tuple[str, str, str]] = []
        pos_ids: set[str] = set()
        for i, p in enumerate(pos_sel):
            pid = f"pos_{i}"
            pos_ids.add(pid)
            passages.append((pid, "", p))
        for i, n in enumerate(neg_sel):
            passages.append((f"neg_{i}", "", n))
        rng = random.Random(int(row.get("id", 0)) + 17)
        rng.shuffle(passages)

        ranked = _rank_passages_with_rag(query, passages, top_k=10)
        first_rank = next((i + 1 for i, pid in enumerate(ranked) if pid in pos_ids), None)
        if first_rank == 1:
            hit1 += 1
        if first_rank is not None and first_rank <= 5:
            hit5 += 1
        if first_rank is not None and first_rank <= 10:
            hit10 += 1
            mrr_sum += 1.0 / first_rank
        rec5 = len(set(ranked[:5]) & pos_ids) / len(pos_ids)
        rec5_sum += rec5
        if first_rank is None or first_rank > 5:
            bad_examples.append(
                {
                    "id": row.get("id"),
                    "query": query,
                    "first_rank": first_rank,
                    "top3": ranked[:3],
                    "pos0": pos_sel[0][:140],
                }
            )

    n = len(rows)
    elapsed = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "benchmark": label,
        "cases": n,
        "hit_at_1": round(hit1 / max(1, n), 4),
        "hit_at_5": round(hit5 / max(1, n), 4),
        "hit_at_10": round(hit10 / max(1, n), 4),
        "mrr_at_10": round(mrr_sum / max(1, n), 4),
        "recall_at_5": round(rec5_sum / max(1, n), 4),
        "elapsed_ms": elapsed,
        "sample_badcases": bad_examples[:8],
    }


def eval_rgb_integration(path: Path, *, limit: int = 100) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()][:limit]
    full_hit5 = full_hit10 = any_hit5 = 0
    rec5_sum = rec10_sum = 0.0
    bad_examples: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for row in rows:
        query = str(row["query"])
        raw_pos = row.get("positive") or []
        # RGB integration positive is list of sub-lists (one list of passages per required fact!)
        fact_groups: list[list[str]] = []
        for item in raw_pos:
            if isinstance(item, list):
                cleaned = [str(x) for x in item if str(x).strip()]
                if cleaned:
                    fact_groups.append(cleaned[:1])  # 1 gold passage per required hop
            elif isinstance(item, str) and item.strip():
                fact_groups.append([item.strip()])
        if len(fact_groups) < 2:
            continue
        neg = [str(p) for p in (row.get("negative") or []) if str(p).strip()][:25]

        passages: list[tuple[str, str, str]] = []
        fact_ids: list[str] = []
        for fi, grp in enumerate(fact_groups):
            pid = f"fact_{fi}"
            fact_ids.append(pid)
            passages.append((pid, "", grp[0]))
        for ni, n_txt in enumerate(neg):
            passages.append((f"neg_{ni}", "", n_txt))
        rng = random.Random(int(row.get("id", 0)) + 99)
        rng.shuffle(passages)

        ranked = _rank_passages_with_rag(query, passages, top_k=10)
        top5 = set(ranked[:5])
        top10 = set(ranked[:10])
        hits5 = sum(1 for fid in fact_ids if fid in top5)
        hits10 = sum(1 for fid in fact_ids if fid in top10)
        if hits5 > 0:
            any_hit5 += 1
        if hits5 == len(fact_ids):
            full_hit5 += 1
        if hits10 == len(fact_ids):
            full_hit10 += 1
        rec5_sum += hits5 / len(fact_ids)
        rec10_sum += hits10 / len(fact_ids)
        if hits5 < len(fact_ids):
            bad_examples.append(
                {
                    "id": row.get("id"),
                    "query": query,
                    "hits5": f"{hits5}/{len(fact_ids)}",
                    "hits10": f"{hits10}/{len(fact_ids)}",
                    "missing": [fact_groups[i][0][:100] for i, fid in enumerate(fact_ids) if fid not in top5],
                }
            )

    n = len(rows)
    elapsed = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "benchmark": "RGB-ZH-Integration (Multi-Hop)",
        "cases": n,
        "any_hit_at_5": round(any_hit5 / max(1, n), 4),
        "all_facts_hit_at_5": round(full_hit5 / max(1, n), 4),
        "all_facts_hit_at_10": round(full_hit10 / max(1, n), 4),
        "recall_at_5": round(rec5_sum / max(1, n), 4),
        "recall_at_10": round(rec10_sum / max(1, n), 4),
        "elapsed_ms": elapsed,
        "sample_badcases": bad_examples[:8],
    }


def eval_tatqa(path: Path, *, limit_docs: int = 120) -> dict[str, Any]:
    docs = json.loads(path.read_text(encoding="utf-8"))[:limit_docs]
    tbl_cases = 0
    tbl_cell_grounded = 0
    tbl_cell_value_match = 0
    verifier_pos_total = verifier_pos_pass = 0
    verifier_neg_total = verifier_neg_catch = 0
    bad_table_grounding: list[dict[str, Any]] = []
    bad_verifier_pos: list[dict[str, Any]] = []
    bad_verifier_neg: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for d_idx, doc in enumerate(docs):
        grid = doc["table"]["table"]
        md_table = _format_tatqa_table(grid)
        if "| --- |" not in md_table:
            continue
        paras = [str(p.get("text") or "").strip() for p in doc.get("paragraphs") or [] if str(p.get("text") or "").strip()]
        doc_uuid = uuid.uuid5(uuid.NAMESPACE_DNS, f"tatqa:{d_idx}")
        tbl_cit = LiteratureCitation(
            chunk_id=uuid.uuid5(uuid.NAMESPACE_DNS, f"tatqa:{d_idx}:tbl"),
            document_id=doc_uuid,
            document_title=f"Financial Report {d_idx}",
            page_number=1,
            chunk_kind="table",
            figure_label="Table 1",
            snippet=f"Table 1\n\n{md_table}",
            score=1.0,
        )
        para_cits = [
            LiteratureCitation(
                chunk_id=uuid.uuid5(uuid.NAMESPACE_DNS, f"tatqa:{d_idx}:p:{pi}"),
                document_id=doc_uuid,
                document_title=f"Financial Report {d_idx}",
                page_number=1,
                chunk_kind="text",
                snippet=pt,
                score=0.8,
            )
            for pi, pt in enumerate(paras)
        ]

        for q in doc.get("questions") or []:
            if q.get("answer_type") != "span":
                continue
            ans_list = q.get("answer") or []
            if not isinstance(ans_list, list) or len(ans_list) != 1:
                continue
            gold_val = str(ans_list[0]).strip()
            if not gold_val or not re.search(r"\d", gold_val):
                continue

            question = str(q["question"])
            ans_from = str(q.get("answer_from") or "")
            if ans_from == "table":
                tbl_cases += 1
                plan = build_query_plan(question)
                bundle = select_evidence(plan, [tbl_cit])
                matched_cells = [e for e in bundle.evidence if e.row and e.column]
                if matched_cells:
                    tbl_cell_grounded += 1
                    norm_gold = re.sub(r"[\s,$€£¥()]", "", gold_val).casefold()
                    if any(norm_gold in re.sub(r"[\s,$€£¥()]", "", e.quote).casefold() for e in matched_cells):
                        tbl_cell_value_match += 1
                        # Verifier positive & negative probe on matched real TAT-QA table cell!
                        cell = next(
                            e for e in matched_cells
                            if norm_gold in re.sub(r"[\s,$€£¥()]", "", e.quote).casefold()
                        )
                        verifier_pos_total += 1
                        pos_ans = f"In Table 1, {cell.row} for {cell.column} is {cell.quote} [1]."
                        vres_pos = verify_answer_against_evidence(pos_ans, bundle.citations, bundle=bundle)
                        if vres_pos.verified:
                            verifier_pos_pass += 1
                        elif len(bad_verifier_pos) < 8:
                            bad_verifier_pos.append(
                                {"q": question, "pos_ans": pos_ans, "quote": cell.quote, "issues": vres_pos.issues}
                            )

                        # Adversarial perturbation: mutate digit inside gold_val
                        m_num = re.search(r"\d+(?:,\d{3})*(?:\.\d+)?", cell.quote)
                        if m_num:
                            raw_num = m_num.group(0).replace(",", "")
                            try:
                                mutated = str(round(float(raw_num) + 17.0, 2)).rstrip("0").rstrip(".")
                            except ValueError:
                                mutated = "99999"
                            bad_quote = cell.quote[: m_num.start()] + mutated + cell.quote[m_num.end() :]
                            verifier_neg_total += 1
                            neg_ans = f"In Table 1, {cell.row} for {cell.column} is {bad_quote} [1]."
                            vres_neg = verify_answer_against_evidence(neg_ans, bundle.citations, bundle=bundle)
                            if not vres_neg.verified:
                                verifier_neg_catch += 1
                            elif len(bad_verifier_neg) < 8:
                                bad_verifier_neg.append(
                                    {"q": question, "neg_ans": neg_ans, "quote": cell.quote}
                                )
                    elif len(bad_table_grounding) < 10:
                        bad_table_grounding.append(
                            {
                                "q": question,
                                "gold": gold_val,
                                "got": [(e.row, e.column, e.quote) for e in matched_cells[:3]],
                                "headers": grid[:2],
                            }
                        )
                elif len(bad_table_grounding) < 10:
                    bad_table_grounding.append(
                        {
                            "q": question,
                            "gold": gold_val,
                            "got": [],
                            "headers": grid[:2],
                            "rows": [r[0] for r in grid[1:5] if r],
                        }
                    )
            elif ans_from == "text" and para_cits:
                # Verify real prose numeric claim from TAT-QA paragraph
                rel_p = q.get("rel_paragraphs") or []
                if rel_p:
                    try:
                        p_idx = int(rel_p[0]) - 1
                    except ValueError:
                        continue
                    if 0 <= p_idx < len(para_cits):
                        pcit = para_cits[p_idx]
                        if gold_val in pcit.snippet:
                            verifier_pos_total += 1
                            # Find the sentence containing gold_val
                            sents = re.split(r"(?<=[.!?])\s+", pcit.snippet)
                            src_sent = next((s for s in sents if gold_val in s), "")
                            if src_sent and len(src_sent) <= 220:
                                pos_ans = f"{src_sent.rstrip('.')} [1]."
                                vres = verify_answer_against_evidence(pos_ans, [pcit])
                                if vres.verified:
                                    verifier_pos_pass += 1
                                elif len(bad_verifier_pos) < 8:
                                    bad_verifier_pos.append(
                                        {"q": question, "pos_ans": pos_ans, "quote": gold_val, "issues": vres.issues}
                                    )
                            else:
                                verifier_pos_total -= 1

    elapsed = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "benchmark": "TAT-QA-Dev (Hybrid Table+Text)",
        "table_span_cases": tbl_cases,
        "table_cell_grounded_rate": round(tbl_cell_grounded / max(1, tbl_cases), 4),
        "table_cell_exact_value_rate": round(tbl_cell_value_match / max(1, tbl_cases), 4),
        "verifier_pos_total": verifier_pos_total,
        "verifier_clean_pass_rate": round(verifier_pos_pass / max(1, verifier_pos_total), 4),
        "verifier_neg_total": verifier_neg_total,
        "verifier_defect_catch_rate": round(verifier_neg_catch / max(1, verifier_neg_total), 4),
        "elapsed_ms": elapsed,
        "sample_bad_table_grounding": bad_table_grounding[:8],
        "sample_bad_verifier_pos": bad_verifier_pos[:8],
        "sample_bad_verifier_neg": bad_verifier_neg[:8],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run public RGB + TAT-QA benchmarks against Resilience Atlas RAG.")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--rgb-limit", type=int, default=150)
    parser.add_argument("--tatqa-docs", type=int, default=120)
    parser.add_argument("--save", type=Path, default=None)
    args = parser.parse_args()

    reports = [
        eval_rgb_refine(args.data_dir / "rgb_zh_refine.json", limit=args.rgb_limit, label="RGB-ZH-Refine"),
        eval_rgb_integration(args.data_dir / "rgb_zh_int.json", limit=100),
        eval_rgb_refine(args.data_dir / "rgb_en_refine.json", limit=args.rgb_limit, label="RGB-EN-Refine"),
        eval_tatqa(args.data_dir / "tatqa_dev.json", limit_docs=args.tatqa_docs),
    ]
    for r in reports:
        summary = {k: v for k, v in r.items() if not k.startswith("sample_")}
        print(json.dumps(summary, ensure_ascii=False))
        for k, v in r.items():
            if k.startswith("sample_") and v:
                print(f"  [{k}] ({len(v)} shown):")
                for item in v[:4]:
                    print("   ", json.dumps(item, ensure_ascii=False)[:260])
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        args.save.write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

"""End-to-end RAG evaluation metrics (3 layers, 8 core metrics), LLM-as-Judge,
BadCase attribution, run persistence (JSON/CSV), and baseline-vs-candidate diffing.

Layers & Metrics:
  1. Retrieval (deterministic):
     - Hit@5, Hit@10
     - MRR@10
     - Recall@5, Recall@10
     (plus doc-level DocHit@10 / DocMRR@10 for separating doc-miss vs chunk-miss)
  2. Generation (LLM-as-Judge + deterministic verification):
     - Faithfulness (0.0-1.0 + reason)
     - Relevancy (0.0-1.0 + reason)
     - Answer Correctness (0.0-1.0 + reason)
     - Deterministic: answer_status, citation_issues, forbidden_values, scope_violation
  3. Context (LLM-as-Judge):
     - Context Precision (0.0-1.0 + reason)
     - Context Recall (0.0-1.0 + reason)
"""
from __future__ import annotations

import csv
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..llm import LLMClient, _try_parse_json_lenient
from .evidence import EvidenceBundle
from .table_answer import source_rows

logger = logging.getLogger(__name__)


@dataclass
class JudgeMetric:
    score: float | None = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"score": self.score, "reason": self.reason}


@dataclass
class JudgeScores:
    faithfulness: JudgeMetric = field(default_factory=JudgeMetric)
    relevancy: JudgeMetric = field(default_factory=JudgeMetric)
    answer_correctness: JudgeMetric = field(default_factory=JudgeMetric)
    context_precision: JudgeMetric = field(default_factory=JudgeMetric)
    context_recall: JudgeMetric = field(default_factory=JudgeMetric)
    model_calls: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "faithfulness": self.faithfulness.to_dict(),
            "relevancy": self.relevancy.to_dict(),
            "answer_correctness": self.answer_correctness.to_dict(),
            "context_precision": self.context_precision.to_dict(),
            "context_recall": self.context_recall.to_dict(),
            "model_calls": self.model_calls,
            "error": self.error,
        }


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def compute_rank_metrics(
    retrieved_ids: list[str],
    gt_ids: list[str],
    ks: tuple[int, ...] = (5, 10),
) -> dict[str, float | None]:
    """Compute Hit@K, Recall@K, and MRR@max(ks) on ordered retrieved IDs vs GT IDs."""
    gt_unique = _dedupe_preserve_order([str(x) for x in gt_ids if x])
    if not gt_unique:
        res: dict[str, float | None] = {"mrr": None}
        for k in ks:
            res[f"hit_at_{k}"] = None
            res[f"recall_at_{k}"] = None
        return res

    gt_set = set(gt_unique)
    deduped_retrieved = _dedupe_preserve_order([str(x) for x in retrieved_ids if x])
    max_k = max(ks) if ks else 10

    mrr = 0.0
    for rank, rid in enumerate(deduped_retrieved[:max_k], start=1):
        if rid in gt_set:
            mrr = round(1.0 / rank, 4)
            break

    out: dict[str, float | None] = {"mrr": mrr}
    for k in ks:
        top_k_set = set(deduped_retrieved[:k])
        hits = len(top_k_set & gt_set)
        out[f"hit_at_{k}"] = 1.0 if hits > 0 else 0.0
        out[f"recall_at_{k}"] = round(hits / len(gt_set), 4)
    return out


def compute_span_rank_metrics(
    retrieved_chunk_ids: list[str],
    relevant_spans: dict[str, list[str]],
    ks: tuple[int, ...] = (5, 10),
) -> dict[str, float | None]:
    """Compute Hit@K, MRR, and Recall@K when ground truth is grouped by required evidence spans.

    Each key in `relevant_spans` is a required evidence term/fact whose value is the list of
    matching chunk IDs. A term is hit at K if ANY of its matching chunk IDs appears in top K.
    """
    # Count missing ground-truth anchors conservatively instead of silently
    # removing the hardest groups from the denominator.
    verifiable_groups = [set(cids) for cids in relevant_spans.values()]
    if not verifiable_groups:
        res: dict[str, float | None] = {"mrr": None}
        for k in ks:
            res[f"hit_at_{k}"] = None
            res[f"recall_at_{k}"] = None
        return res

    all_gt_chunks = set().union(*verifiable_groups)
    deduped_retrieved = _dedupe_preserve_order([str(x) for x in retrieved_chunk_ids if x])
    max_k = max(ks) if ks else 10

    mrr = 0.0
    for rank, cid in enumerate(deduped_retrieved[:max_k], start=1):
        if cid in all_gt_chunks:
            mrr = round(1.0 / rank, 4)
            break

    out: dict[str, float | None] = {"mrr": mrr}
    for k in ks:
        top_k_set = set(deduped_retrieved[:k])
        hit_groups = sum(1 for grp in verifiable_groups if grp & top_k_set)
        out[f"hit_at_{k}"] = 1.0 if hit_groups > 0 else 0.0
        out[f"recall_at_{k}"] = round(hit_groups / len(verifiable_groups), 4)
    return out


def compute_snippet_term_metrics(
    retrieved_snippets: list[str],
    expected_terms: list[str],
    ks: tuple[int, ...] = (5, 10),
) -> dict[str, float | None]:
    """Fallback span metrics directly over retrieved snippet text when full-corpus chunk IDs are unavailable."""
    terms = [t.strip() for t in expected_terms if t and t.strip()]
    if not terms:
        res: dict[str, float | None] = {"mrr": None}
        for k in ks:
            res[f"hit_at_{k}"] = None
            res[f"recall_at_{k}"] = None
        return res

    lower_snippets = [(s or "").lower() for s in retrieved_snippets]
    max_k = max(ks) if ks else 10

    mrr = 0.0
    for rank, snip in enumerate(lower_snippets[:max_k], start=1):
        if any(t.lower() in snip for t in terms):
            mrr = round(1.0 / rank, 4)
            break

    out: dict[str, float | None] = {"mrr": mrr}
    for k in ks:
        joined = "\n".join(lower_snippets[:k])
        hits = sum(1 for t in terms if t.lower() in joined)
        out[f"hit_at_{k}"] = 1.0 if hits > 0 else 0.0
        out[f"recall_at_{k}"] = round(hits / len(terms), 4)
    return out


def _clamp_score(val: Any) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if f > 1.0 and f <= 10.0:
        f = f / 10.0
    elif f > 10.0 and f <= 100.0:
        f = f / 100.0
    return round(max(0.0, min(1.0, f)), 4)


def _extract_metric(obj: dict[str, Any] | None, key: str) -> JudgeMetric:
    if not isinstance(obj, dict):
        return JudgeMetric()
    entry = obj.get(key)
    if isinstance(entry, dict):
        return JudgeMetric(
            score=_clamp_score(entry.get("score")),
            reason=str(entry.get("reason") or "").strip(),
        )
    if isinstance(entry, (int, float)):
        return JudgeMetric(score=_clamp_score(entry), reason="")
    return JudgeMetric()


_GEN_JUDGE_SYSTEM = """你是一名严谨的科研与政策 RAG 系统评测专家（LLM-as-Judge）。
请根据给定材料，对系统生成的回答从 3 个维度给出 0.0~1.0 的客观打分，并用简明中文写出扣分或给分理由（reason）。

评分标准：
1. faithfulness（忠实度）：回答中的每个事实、数值、条款是否都能由【检索上下文】直接支撑？有无捏造、夸大或与上下文矛盾（幻觉）？
   - 1.0：完全有据可依，无捏造；若【目标状态】为 insufficient 且模型正确拒答/指出缺失依据，应给 1.0。
   - 0.7~0.9：核心有依据，存在少量合理推论或轻微措辞偏差。
   - 0.4~0.6：部分有依据，夹杂无法由上下文支撑的表述。
   - 0.0~0.3：大量编造或与上下文明显矛盾（或无依据时强行编造答案）。
2. relevancy（相关性）：回答是否直接、完整地回应了【用户问题】？有无答非所问、跑题或冗余堆砌？
   - 1.0：完全切题且完整。
   - 0.7~0.9：基本切题，略有遗漏或冗余。
   - 0.4~0.6：部分相关，未充分回答核心问题。
   - 0.0~0.3：答非所问或对可回答问题错误拒答。
3. answer_correctness（答案正确性）：若提供了【标准答案】，模型回答与标准答案在核心事实、数值、条件与结论上是否语义一致？（表述不同但含义一致给高分；若未提供标准答案则 score 填 null）。

严格仅输出合法 JSON（不要 markdown 代码块外多余说明）：
{
  "faithfulness": {"score": 0.0, "reason": "..."},
  "relevancy": {"score": 0.0, "reason": "..."},
  "answer_correctness": {"score": 0.0, "reason": "..."}
}"""

_CTX_JUDGE_SYSTEM = """你是一名严谨的科研与政策 RAG 系统检索上下文评测专家（LLM-as-Judge）。
请评估【检索上下文】对回答【用户问题】和支撑【标准答案】的质量，输出 2 个维度的 0.0~1.0 分数及简明中文理由（reason）：

评分标准：
1. context_precision（上下文精确性）：检索返回的前 K 条上下文片段中，真正与【用户问题】高度相关的片段占比与排序是否靠前？噪声是否过多？
   - 1.0：排在前面的片段高度相关，几乎无噪声。
   - 0.7~0.9：主要片段相关，夹杂少量无关片段。
   - 0.4~0.6：相关片段与无关噪声各占一半，或关键片段排在靠后位置。
   - 0.0~0.3：大部分片段与问题无关。
2. context_recall（上下文召回率）：若提供了【标准答案】，【检索上下文】是否包含足够支撑【标准答案】全部关键事实的依据？（若目标状态为 insufficient 表示库中本无答案，则 score 填 null；若未提供标准答案也填 null）。
   - 1.0：标准答案的全部关键事实均可在上下文中找到支撑。
   - 0.5~0.9：仅覆盖部分关键事实，存在遗漏。
   - 0.0~0.4：上下文几乎不包含标准答案所需依据。

严格仅输出合法 JSON：
{
  "context_precision": {"score": 0.0, "reason": "..."},
  "context_recall": {"score": 0.0, "reason": "..."}
}"""


class LlmJudgeService:
    """LLM-as-Judge evaluator for Generation (Faithfulness/Relevancy/Correctness)
    and Context (Context Precision/Context Recall)."""

    def __init__(self, llm_client: LLMClient) -> None:
        self.llm_client = llm_client

    async def evaluate(
        self,
        *,
        question: str,
        answer: str,
        contexts: list[str],
        ground_truth_answer: str | None = None,
        target_status: str = "answer",
    ) -> JudgeScores:
        scores = JudgeScores()
        if not getattr(self.llm_client, "is_configured", False):
            scores.error = "LLM client not configured for Judge"
            return scores

        ctx_block = "\n\n".join(
            f"[片段{i}] {c[:900]}" for i, c in enumerate(contexts[:10], start=1)
        ) or "（无检索上下文）"
        gt_block = (ground_truth_answer or "").strip() or "（未提供标准答案）"

        # 1) Generation layer judge
        if (answer or "").strip():
            gen_user = (
                f"【用户问题】\n{question}\n\n"
                f"【目标状态】\n{target_status}\n\n"
                f"【标准答案】\n{gt_block}\n\n"
                f"【检索上下文】\n{ctx_block}\n\n"
                f"【系统回答】\n{answer[:3000]}"
            )
            try:
                res = await self.llm_client.complete(
                    messages=[
                        {"role": "system", "content": _GEN_JUDGE_SYSTEM},
                        {"role": "user", "content": gen_user},
                    ],
                    temperature=0.0,
                    max_tokens=700,
                )
                scores.model_calls += 1
                parsed = _try_parse_json_lenient(res.content or "")
                if parsed:
                    scores.faithfulness = _extract_metric(parsed, "faithfulness")
                    scores.relevancy = _extract_metric(parsed, "relevancy")
                    if ground_truth_answer:
                        scores.answer_correctness = _extract_metric(parsed, "answer_correctness")
            except Exception as exc:
                logger.warning("Generation Judge 调用失败: %s", exc)
                scores.error = f"gen_judge_error: {exc}"

        # 2) Context layer judge
        ctx_user = (
            f"【用户问题】\n{question}\n\n"
            f"【目标状态】\n{target_status}\n\n"
            f"【标准答案】\n{gt_block}\n\n"
            f"【检索上下文】\n{ctx_block}"
        )
        try:
            res_ctx = await self.llm_client.complete(
                messages=[
                    {"role": "system", "content": _CTX_JUDGE_SYSTEM},
                    {"role": "user", "content": ctx_user},
                ],
                temperature=0.0,
                max_tokens=500,
            )
            scores.model_calls += 1
            parsed_ctx = _try_parse_json_lenient(res_ctx.content or "")
            if parsed_ctx:
                scores.context_precision = _extract_metric(parsed_ctx, "context_precision")
                if ground_truth_answer and target_status != "insufficient":
                    scores.context_recall = _extract_metric(parsed_ctx, "context_recall")
        except Exception as exc:
            logger.warning("Context Judge 调用失败: %s", exc)
            scores.error = f"{scores.error + '; ' if scores.error else ''}ctx_judge_error: {exc}"

        return scores


def missing_table_cells(
    expected: list[dict[str, Any]],
    bundle: EvidenceBundle | None,
    *,
    answer: str | None = None,
    strict_rows: bool = True,
) -> list[dict[str, Any]]:
    """Require one traceable tuple, not keywords scattered across rows or documents.

    When `answer` is provided:
      - `strict_rows=True` (verbatim lookup): requires the exact verified source row line.
      - `strict_rows=False` (free-form generated answer): verifies the expected cell exists in
        `source_rows` AND that the answer mentions its table label, verbatim quote (with operator),
        and its bound citation index `[n]` on the same line/sentence.
    """
    if not expected:
        return []
    rows = source_rows(bundle, bundle.citations) if bundle else {}
    missing = []
    answer_lines = answer.splitlines() if answer is not None else []
    for cell in expected:
        if not all(cell.get(key) for key in ("document_title", "page", "table", "row", "column", "quote")):
            raise ValueError("expected_cells requires document_title, page, table, row, column and quote")
        matched_pairs = [
            (row, item)
            for row, item in rows.items()
            if all("".join(str(item.to_dict().get(k)).split()) == "".join(str(v).split()) for k, v in cell.items())
        ]
        if not matched_pairs:
            missing.append(cell)
            continue
        if answer is None:
            continue
        if strict_rows:
            if not any(row in answer_lines for row, _ in matched_pairs):
                missing.append(cell)
        else:
            compact_quote = "".join(str(cell["quote"]).split())
            compact_table = "".join(str(cell["table"]).split())
            found_bound = False
            for _row, item in matched_pairs:
                cite_tag = f"[{item.citation_index}]"
                for line in answer_lines:
                    compact_line = "".join(line.split())
                    if compact_quote in compact_line and cite_tag in line and (
                        compact_table in compact_line or compact_table in "".join(answer.split())
                    ):
                        found_bound = True
                        break
                if found_bound:
                    break
            if not found_bound:
                missing.append(cell)
    return missing


def diagnose_case_failure(case_result: dict[str, Any]) -> tuple[bool, str | None, list[str]]:
    """Classify whether a case is a BadCase, identify the first failure stage, and list reasons."""
    reasons: list[str] = []
    first_stage: str | None = None

    def _mark(stage: str, msg: str) -> None:
        nonlocal first_stage
        if first_stage is None:
            first_stage = stage
        reasons.append(msg)

    if case_result.get("scope_violation"):
        _mark("scope_isolation", "检索结果越界，包含授权范围之外的文献")
    if missing := case_result.get("missing_table_cells"):
        _mark("table_cell_miss", f"{len(missing)} 个目标单元格的出处、行列、比较符或原文未通过核验")

    target_status = case_result.get("target_status", "answer")
    answer_status = case_result.get("answer_status", "")
    hit10 = case_result.get("hit_at_10")
    hit5 = case_result.get("hit_at_5")
    mrr10 = case_result.get("mrr_at_10")
    recall10 = case_result.get("recall_at_10")
    doc_hit10 = case_result.get("doc_hit_at_10")

    if target_status != "insufficient":
        if doc_hit10 is not None and doc_hit10 == 0.0:
            _mark("retrieval_doc_miss", "目标文献未进入 Top-10（DocHit@10=0）")
        elif hit10 is not None and hit10 == 0.0:
            _mark("retrieval_span_miss", "目标文献或关键证据片段未进入 Top-10（Hit@10=0）")
        elif hit5 is not None and hit5 == 0.0 and hit10 == 1.0:
            _mark("ranking_or_rerank", "证据仅排在 Top-6~10，未进入 Top-5（Hit@5=0）")
        elif recall10 is not None and recall10 < 1.0:
            _mark("retrieval_incomplete", f"Top-10 证据未找全（Recall@10={recall10}）")
        elif mrr10 is not None and mrr10 < 0.34:
            _mark("ranking_or_rerank", f"首个命中片段排序偏靠后（MRR@10={mrr10}）")

    forbidden_hits = case_result.get("forbidden_hits") or []
    if forbidden_hits:
        _mark("forbidden_value_leak", f"回答中出现禁用/串表值：{', '.join(forbidden_hits)}")

    citation_issues = case_result.get("citation_issues") or []
    if citation_issues:
        _mark("citation_verify", f"引用/数值核验告警：{'; '.join(citation_issues[:2])}")

    if target_status == "insufficient" and answer_status == "answer":
        # Only flag if answer didn't actually refuse
        ans_text = str(case_result.get("answer") or "")
        refusal_pat = re.compile(r"(未找到|无法确认|并未提及|未提及|没有提及|未提供|未涉及|缺失|不足|无相关|无法直接|无法从现有|未规定|未作规定|暂无)")
        if ans_text and not refusal_pat.search(ans_text):
            _mark("refusal_failure", "无依据题未正确拒答")

    judge = case_result.get("judge") or {}
    ctx_prec = (judge.get("context_precision") or {}).get("score")
    ctx_rec = (judge.get("context_recall") or {}).get("score")
    faith = (judge.get("faithfulness") or {}).get("score")
    rel = (judge.get("relevancy") or {}).get("score")
    corr = (judge.get("answer_correctness") or {}).get("score")

    if target_status != "insufficient":
        if ctx_rec is not None and ctx_rec < 0.7:
            _mark("context_recall_low", f"上下文召回不足（ContextRecall={ctx_rec}）")
        if ctx_prec is not None and ctx_prec < 0.6:
            _mark("context_noise", f"上下文噪声较多（ContextPrecision={ctx_prec}）")
    if faith is not None and faith < 0.7:
        _mark("generation_hallucination", f"回答忠实度偏低（Faithfulness={faith}）")
    if rel is not None and rel < 0.7:
        _mark("generation_off_topic", f"回答相关性偏低（Relevancy={rel}）")
    if corr is not None and corr < 0.7:
        _mark("generation_incorrect", f"与标准答案偏差较大（Correctness={corr}）")

    return (len(reasons) > 0), first_stage, reasons


def make_run_id(prefix: str = "eval") -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{prefix}-{ts}"


def save_eval_run(
    report: dict[str, Any],
    output_dir: Path,
    run_id: str | None = None,
) -> tuple[Path, Path]:
    """Persist evaluation report as JSON and flattened CSV (UTF-8 with BOM for Excel)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    rid = run_id or report.get("run_id") or make_run_id(report.get("summary", {}).get("mode", "eval"))
    report["run_id"] = rid
    json_path = output_dir / f"{rid}.json"
    csv_path = output_dir / f"{rid}.csv"

    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    fieldnames = [
        "case_id",
        "category",
        "question",
        "target_status",
        "answer_status",
        "is_badcase",
        "first_failure_stage",
        "failure_reasons",
        "hit_at_5",
        "hit_at_10",
        "mrr_at_10",
        "recall_at_5",
        "recall_at_10",
        "doc_hit_at_10",
        "doc_mrr_at_10",
        "faithfulness",
        "faithfulness_reason",
        "relevancy",
        "relevancy_reason",
        "answer_correctness",
        "answer_correctness_reason",
        "context_precision",
        "context_precision_reason",
        "context_recall",
        "context_recall_reason",
        "citation_issues",
        "latency_ms",
        "rewritten_query",
        "ground_truth_answer",
        "answer",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for c in report.get("cases") or []:
            j = c.get("judge") or {}
            writer.writerow(
                {
                    "case_id": c.get("case_id", ""),
                    "category": c.get("category", ""),
                    "question": c.get("question", ""),
                    "target_status": c.get("target_status", ""),
                    "answer_status": c.get("answer_status", ""),
                    "is_badcase": c.get("is_badcase", False),
                    "first_failure_stage": c.get("first_failure_stage") or "",
                    "failure_reasons": " | ".join(c.get("failure_reasons") or []),
                    "hit_at_5": c.get("hit_at_5", ""),
                    "hit_at_10": c.get("hit_at_10", ""),
                    "mrr_at_10": c.get("mrr_at_10", ""),
                    "recall_at_5": c.get("recall_at_5", ""),
                    "recall_at_10": c.get("recall_at_10", ""),
                    "doc_hit_at_10": c.get("doc_hit_at_10", ""),
                    "doc_mrr_at_10": c.get("doc_mrr_at_10", ""),
                    "faithfulness": (j.get("faithfulness") or {}).get("score", ""),
                    "faithfulness_reason": (j.get("faithfulness") or {}).get("reason", ""),
                    "relevancy": (j.get("relevancy") or {}).get("score", ""),
                    "relevancy_reason": (j.get("relevancy") or {}).get("reason", ""),
                    "answer_correctness": (j.get("answer_correctness") or {}).get("score", ""),
                    "answer_correctness_reason": (j.get("answer_correctness") or {}).get("reason", ""),
                    "context_precision": (j.get("context_precision") or {}).get("score", ""),
                    "context_precision_reason": (j.get("context_precision") or {}).get("reason", ""),
                    "context_recall": (j.get("context_recall") or {}).get("score", ""),
                    "context_recall_reason": (j.get("context_recall") or {}).get("reason", ""),
                    "citation_issues": " | ".join(c.get("citation_issues") or []),
                    "latency_ms": (c.get("stage_ms") or {}).get("total", ""),
                    "rewritten_query": c.get("rewritten_query", ""),
                    "ground_truth_answer": c.get("ground_truth_answer", ""),
                    "answer": (c.get("answer") or "").replace("\n", " ")[:1500],
                }
            )
    return json_path, csv_path


COMPARABLE_METRICS = [
    ("hit_at_5", "Hit@5", True),
    ("hit_at_10", "Hit@10", True),
    ("mrr_at_10", "MRR@10", True),
    ("recall_at_5", "Recall@5", True),
    ("recall_at_10_overall", "Recall@10", True),
    ("doc_hit_at_10", "DocHit@10", True),
    ("doc_mrr_at_10", "DocMRR@10", True),
    ("faithfulness_avg", "Faithfulness", True),
    ("relevancy_avg", "Relevancy", True),
    ("answer_correctness_avg", "AnswerCorrectness", True),
    ("context_precision_avg", "ContextPrecision", True),
    ("context_recall_avg", "ContextRecall", True),
    ("badcase_rate", "BadCaseRate", False),
    ("latency_p50_ms", "LatencyP50(ms)", False),
    ("latency_p95_ms", "LatencyP95(ms)", False),
]


def compare_eval_runs(baseline_path: Path, candidate_path: Path) -> dict[str, Any]:
    """Compare two persisted evaluation runs and report metric deltas + case-level flips."""
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    cand = json.loads(candidate_path.read_text(encoding="utf-8"))
    bs = base.get("summary") or {}
    cs = cand.get("summary") or {}

    metric_diffs: list[dict[str, Any]] = []
    for key, label, higher_better in COMPARABLE_METRICS:
        bv = bs.get(key)
        cv = cs.get(key)
        if bv is None and cv is None:
            continue
        delta = round(float(cv) - float(bv), 4) if (bv is not None and cv is not None) else None
        status = "unchanged"
        if delta is not None and abs(delta) >= 1e-4:
            improved = (delta > 0) if higher_better else (delta < 0)
            status = "improved" if improved else "regressed"
        metric_diffs.append(
            {
                "key": key,
                "label": label,
                "baseline": bv,
                "candidate": cv,
                "delta": delta,
                "status": status,
            }
        )

    base_cases = {c["case_id"]: c for c in (base.get("cases") or [])}
    cand_cases = {c["case_id"]: c for c in (cand.get("cases") or [])}
    fixed_cases: list[dict[str, Any]] = []
    regressed_cases: list[dict[str, Any]] = []
    still_bad_cases: list[dict[str, Any]] = []

    for cid, cc in cand_cases.items():
        bc = base_cases.get(cid)
        if not bc:
            continue
        b_bad = bool(bc.get("is_badcase"))
        c_bad = bool(cc.get("is_badcase"))
        if b_bad and not c_bad:
            fixed_cases.append(
                {
                    "case_id": cid,
                    "question": cc.get("question", ""),
                    "previous_stage": bc.get("first_failure_stage"),
                    "base_hit10": bc.get("hit_at_10"),
                    "cand_hit10": cc.get("hit_at_10"),
                    "base_mrr10": bc.get("mrr_at_10"),
                    "cand_mrr10": cc.get("mrr_at_10"),
                }
            )
        elif not b_bad and c_bad:
            regressed_cases.append(
                {
                    "case_id": cid,
                    "question": cc.get("question", ""),
                    "new_stage": cc.get("first_failure_stage"),
                    "reasons": cc.get("failure_reasons") or [],
                }
            )
        elif b_bad and c_bad:
            still_bad_cases.append(
                {
                    "case_id": cid,
                    "question": cc.get("question", ""),
                    "stage": cc.get("first_failure_stage"),
                    "reasons": cc.get("failure_reasons") or [],
                }
            )

    return {
        "baseline_run_id": base.get("run_id") or baseline_path.stem,
        "candidate_run_id": cand.get("run_id") or candidate_path.stem,
        "baseline_mode": bs.get("mode"),
        "candidate_mode": cs.get("mode"),
        "metrics": metric_diffs,
        "fixed_cases": fixed_cases,
        "regressed_cases": regressed_cases,
        "still_bad_cases": still_bad_cases,
    }


def format_compare_report(diff: dict[str, Any]) -> str:
    lines = [
        f"=== RAG Evaluation Compare: {diff['baseline_run_id']} ({diff['baseline_mode']}) -> {diff['candidate_run_id']} ({diff['candidate_mode']}) ===",
        f"{'Metric':<20} {'Baseline':>10} {'Candidate':>10} {'Delta':>10}  Status",
        "-" * 66,
    ]
    for m in diff["metrics"]:
        bv = "-" if m["baseline"] is None else f"{m['baseline']:.4f}" if isinstance(m["baseline"], float) else str(m["baseline"])
        cv = "-" if m["candidate"] is None else f"{m['candidate']:.4f}" if isinstance(m["candidate"], float) else str(m["candidate"])
        dv = "-" if m["delta"] is None else f"{m['delta']:+.4f}"
        lines.append(f"{m['label']:<20} {bv:>10} {cv:>10} {dv:>10}  {m['status']}")
    lines.append("")
    lines.append(f"Fixed BadCases ({len(diff['fixed_cases'])}):")
    for item in diff["fixed_cases"][:10]:
        lines.append(f"  + {item['case_id']}: {item['question'][:50]} (was {item['previous_stage']})")
    lines.append(f"Regressed BadCases ({len(diff['regressed_cases'])}):")
    for item in diff["regressed_cases"][:10]:
        lines.append(f"  - {item['case_id']}: {item['question'][:50]} ({item['new_stage']}: {'; '.join(item['reasons'][:2])})")
    lines.append(f"Remaining BadCases ({len(diff['still_bad_cases'])}):")
    for item in diff["still_bad_cases"][:10]:
        lines.append(f"  * {item['case_id']}: {item['question'][:50]} ({item['stage']})")
    return "\n".join(lines)

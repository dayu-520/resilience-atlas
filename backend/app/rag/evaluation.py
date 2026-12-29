"""End-to-end 4-layer RAG evaluation metrics, LLM-as-Judge, Verifier Adversarial Probes,
Structured BadCase Attribution (L1/L2), Release Gate Verification, run persistence (JSON/CSV),
and baseline-vs-candidate diffing.

Layers & Metrics:
  1. Query & Retrieval (deterministic):
     - Hit@5, Hit@10, MRR@10, Recall@5, Recall@10, DocHit@5/10, DocMRR@10, DocRecall@10
     - Constraint Preservation Rate (exact refs, years, docs, negations, regions, time, bounds, conditions)
  2. Evidence Grounding & Context (deterministic + LLM-as-Judge):
     - Table Cell Exact Match Rate, Slot Coverage
     - Context Precision, Context Recall
  3. Generation & Refusal Safety (LLM-as-Judge + deterministic):
     - Faithfulness, Relevancy, Answer Correctness
     - Correct Refusal Rate, False Refusal Rate, Forbidden Value Leaks, Scope Violations
  4. Verification & System Reliability (deterministic + adversarial probe + release gates):
     - Citation Issue Rate, Verified Answer Rate, Judge Error Count
     - Verifier Adversarial Probe (TP/FP/TN/FN, Precision, Recall, F1, Clean Pass, Defect Catch, Status Accuracy)
     - Complexity Stratification (L1–L4), L1/L2 Root-Cause Attribution, Stage Latency P95, Release Gates
"""
from __future__ import annotations

import csv
import json
import logging
import re
import unicodedata
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..llm import LLMClient, _try_parse_json_lenient
from ..schemas import LiteratureCitation
from .evidence import EvidenceBundle, select_evidence
from .query_plan import (
    _DOC_ALIAS_RE,
    _NEGATION_RE,
    _QUERY_BOUND_RE,
    _QUERY_CONDITION_RE,
    _REGION_SLOT_RE,
    _TIME_SLOT_RE,
    _YEAR_RE,
    build_query_plan,
    extract_exact_refs,
    wants_measurement,
    wants_tables,
)
from .table_answer import source_rows
from .verify_answer import (
    _ABSENCE_RE,
    _REFUSAL_HINT_RE,
    _number_facts,
    _prose_parts,
    _split_sentences,
    verify_answer_against_evidence,
)

logger = logging.getLogger(__name__)

_EXTRACTS_BANNER = "### 精准切片检索结果（未配置大模型摘要）"
_DEFAULT_PROBE_DATASET = (
    Path(__file__).resolve().parents[3] / "examples" / "evaluation" / "verifier_adversarial_probes.jsonl"
)

_L4_CAT_RE = re.compile(r"refusal|unanswerable|scope_conflict|partial|unsupported|absence|adversarial|l4_", re.I)
_L3_CAT_RE = re.compile(r"compare|followup|multi_turn|cross_doc|cross_lang|synthesis|l3_", re.I)
_L2_CAT_RE = re.compile(r"table|numeric|clause|conditional|multi_col|multi_unit|l2_", re.I)


def extract_query_constraints(text: str) -> dict[str, list[str]]:
    """Extract deterministic structural constraints that must survive query rewriting."""
    raw = unicodedata.normalize("NFKC", text or "").strip()
    if not raw:
        return {
            "exact_refs": [],
            "years": [],
            "target_docs": [],
            "negations": [],
            "regions": [],
            "time_slots": [],
            "bounds": [],
            "conditions": [],
        }
    return {
        "exact_refs": [f"{k}{n}" for k, n in extract_exact_refs(raw)],
        "years": sorted(set(_YEAR_RE.findall(raw))),
        "target_docs": list(dict.fromkeys(_DOC_ALIAS_RE.findall(raw))),
        "negations": list(dict.fromkeys(m.casefold() for m in _NEGATION_RE.findall(raw))),
        "regions": list(dict.fromkeys(_REGION_SLOT_RE.findall(raw))),
        "time_slots": list(dict.fromkeys(m.casefold() for m in _TIME_SLOT_RE.findall(raw))),
        "bounds": list(dict.fromkeys(m.casefold() for m in _QUERY_BOUND_RE.findall(raw))),
        "conditions": list(dict.fromkeys(m.casefold() for m in _QUERY_CONDITION_RE.findall(raw))),
    }


def evaluate_constraint_preservation(original_question: str, rewritten_query: str) -> tuple[bool, list[str]]:
    """Verify whether `rewritten_query` preserves every structural constraint from `original_question`."""
    orig = (original_question or "").strip()
    rew = (rewritten_query or "").strip()
    if not orig or not rew or orig == rew:
        return True, []
    orig_c = extract_query_constraints(orig)
    rew_c = extract_query_constraints(rew)
    dropped: list[str] = []
    for kind, orig_vals in orig_c.items():
        if not orig_vals:
            continue
        rew_set = set(rew_c.get(kind) or [])
        for val in orig_vals:
            if val not in rew_set:
                dropped.append(f"{kind}:{val}")
    return len(dropped) == 0, dropped


def classify_case_complexity(case: dict[str, Any]) -> str:
    """Classify an evaluation case into complexity tier L1, L2, L3, or L4."""
    explicit = str(case.get("complexity") or "").strip().upper()
    if explicit in {"L1", "L2", "L3", "L4"}:
        return explicit

    target_status = str(case.get("target_status") or case.get("status") or "answer").strip().lower()
    category = str(case.get("category") or "").strip()
    question = str(case.get("question") or "").strip()

    if target_status in {"insufficient", "partial"} or _L4_CAT_RE.search(category):
        return "L4"

    plan = build_query_plan(question)
    expected_cells = case.get("expected_cells") or []
    if (
        case.get("after")
        or plan.is_cross_language
        or plan.intent == "compare"
        or len(plan.target_docs) >= 2
        or _L3_CAT_RE.search(category)
    ):
        return "L3"

    constraints = extract_query_constraints(question)
    has_conditional_clause = bool(
        constraints["conditions"]
        or (wants_measurement(question) and re.search(r"[\u4e00-\u9fff0-9%]{2,}(?:时|情况下|前提下)", question))
    )
    if (
        expected_cells
        or wants_tables(question)
        or (plan.exact_refs and wants_measurement(question))
        or has_conditional_clause
        or constraints["bounds"]
        or _L2_CAT_RE.search(category)
    ):
        return "L2"

    return "L1"


def find_forbidden_hits(
    answer: str,
    forbidden_values: Sequence[str],
    *,
    is_extracts_only: bool = False,
) -> list[str]:
    """Check whether any forbidden / cross-table value leaked into a generated or rendered answer.

    Raw unconfigured extracts dumps are skipped because adjacent rows/clauses in the same chunk
    naturally appear in unmodified snippet previews.
    """
    text = (answer or "").strip()
    if not text or not forbidden_values or is_extracts_only or _EXTRACTS_BANNER in text:
        return []
    norm_ans = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).casefold()
    hits: list[str] = []
    for raw_fv in forbidden_values:
        fv = str(raw_fv or "").strip()
        if not fv:
            continue
        norm_fv = re.sub(r"\s+", "", unicodedata.normalize("NFKC", fv)).casefold()
        if not norm_fv:
            continue
        prefix = r"(?<![0-9])" if norm_fv[0].isdigit() else ""
        suffix = r"(?![0-9])" if norm_fv[-1].isdigit() else ""
        if re.search(prefix + re.escape(norm_fv) + suffix, norm_ans):
            if fv not in hits:
                hits.append(fv)
    return hits


def is_effective_refusal(answer: str, answer_status: str = "") -> bool:
    """Return True when the system clearly refused / declared insufficient evidence."""
    if answer_status == "insufficient":
        return True
    text = (answer or "").strip()
    if not text or _EXTRACTS_BANNER in text or answer_status == "extracts_only":
        return False
    if not _REFUSAL_HINT_RE.search(text):
        return False
    sentences = _split_sentences(text)
    parts = [p for s in sentences for p in _prose_parts(s) if p.strip()]
    if not parts:
        return False
    return all((_ABSENCE_RE.search(p) or _REFUSAL_HINT_RE.search(p)) and not _number_facts(p) for p in parts)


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

        def _truncate_ctx(raw_ctx: str) -> str:
            text = raw_ctx or ""
            is_table = "| ---" in text or "|---" in text or "[数据表：" in text
            cap = 2200 if is_table else 1100
            return text[:cap]

        ctx_block = "\n\n".join(
            f"[片段{i}] {_truncate_ctx(c)}" for i, c in enumerate(contexts[:10], start=1)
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


@dataclass
class CaseDiagnosis:
    """Structured 2-level BadCase attribution with owner modules and remediation hint."""

    is_badcase: bool
    first_failure_stage: str | None = None
    root_cause_l1: str | None = None
    root_cause_l2: str | None = None
    owner_modules: list[str] = field(default_factory=list)
    fix_pattern: str = ""
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "is_badcase": self.is_badcase,
            "first_failure_stage": self.first_failure_stage,
            "root_cause_l1": self.root_cause_l1,
            "root_cause_l2": self.root_cause_l2,
            "owner_modules": list(self.owner_modules),
            "fix_pattern": self.fix_pattern,
            "reasons": list(self.reasons),
        }


_LEGACY_STAGE_TO_L1: dict[str, str] = {
    "scope_isolation": "scope_isolation",
    "query_rewrite_drop": "query_understanding",
    "retrieval_doc_miss": "retrieval",
    "retrieval_span_miss": "retrieval",
    "retrieval_incomplete": "retrieval",
    "ranking_or_rerank": "ranking",
    "context_noise": "ranking",
    "table_cell_miss": "evidence_grounding",
    "context_recall_low": "evidence_grounding",
    "partial_status_mismatch": "evidence_grounding",
    "forbidden_value_leak": "generation",
    "refusal_failure": "generation",
    "false_refusal": "generation",
    "generation_hallucination": "generation",
    "generation_off_topic": "generation",
    "generation_incorrect": "generation",
    "citation_verify": "verification",
    "judge_error": "evaluation_infra",
}


def diagnose_case_failure_v2(case_result: dict[str, Any]) -> CaseDiagnosis:
    """Classify a case across 8 L1 pipeline stages, granular L2 root causes, owner modules, and fix patterns."""
    reasons: list[str] = []
    first_stage: str | None = None
    root_l1: str | None = None
    root_l2: str | None = None
    owners: list[str] = []
    fix_pattern = ""

    def _mark(
        stage: str,
        l1: str,
        l2: str,
        msg: str,
        modules: list[str],
        fix: str,
    ) -> None:
        nonlocal first_stage, root_l1, root_l2, owners, fix_pattern
        if first_stage is None:
            first_stage = stage
            root_l1 = l1
            root_l2 = l2
            owners = list(modules)
            fix_pattern = fix
        reasons.append(msg)

    if case_result.get("scope_violation"):
        _mark(
            "scope_isolation",
            "scope_isolation",
            "scope_violation",
            "检索结果越界，包含授权范围之外的文献",
            ["app/rag/scope.py", "app/rag/evidence.py"],
            "强化 workspace_id/project_id/scope_doc_ids 权限过滤并复核候选池隔离",
        )

    dropped_constraints = case_result.get("dropped_constraints") or []
    if case_result.get("constraint_preserved") is False or dropped_constraints:
        _mark(
            "query_rewrite_drop",
            "query_understanding",
            "query_rewrite_drop",
            f"查询改写丢失关键约束：{', '.join(dropped_constraints[:3])}",
            ["app/rag/query_plan.py", "app/rag/graph.py"],
            "加固 guard_rewrite_constraints 与指代消解保留原表号/年份/否定/实体边界",
        )

    if missing := case_result.get("missing_table_cells"):
        _mark(
            "table_cell_miss",
            "evidence_grounding",
            "table_cell_miss",
            f"{len(missing)} 个目标单元格的出处、行列、比较符或原文未通过核验",
            ["app/rag/evidence.py", "app/rag/table_answer.py"],
            "检查表格行列轴匹配、双语映射、行枚举与 table_lookup_answer 直出路由",
        )

    target_status = str(case_result.get("target_status") or "answer")
    answer_status = str(case_result.get("answer_status") or "")
    hit10 = case_result.get("hit_at_10")
    hit5 = case_result.get("hit_at_5")
    mrr10 = case_result.get("mrr_at_10")
    recall10 = case_result.get("recall_at_10")
    doc_hit10 = case_result.get("doc_hit_at_10")

    if target_status != "insufficient":
        if doc_hit10 is not None and doc_hit10 == 0.0:
            _mark(
                "retrieval_doc_miss",
                "retrieval",
                "retrieval_doc_miss",
                "目标文献未进入 Top-10（DocHit@10=0）",
                ["app/rag/fusion.py", "app/rag/lexical_index.py"],
                "排查目标文献别名匹配、双语查询扩展及多子查询保护配额",
            )
        elif hit10 is not None and hit10 == 0.0:
            _mark(
                "retrieval_span_miss",
                "retrieval",
                "retrieval_span_miss",
                "目标文献或关键证据片段未进入 Top-10（Hit@10=0）",
                ["app/rag/fusion.py", "app/rag/lexical.py", "app/rag/graph.py"],
                "排查分块召回、TableIndex 匹配与 grade_node 伴随片段保留策略",
            )
        elif hit5 is not None and hit5 == 0.0 and hit10 == 1.0:
            _mark(
                "ranking_or_rerank",
                "ranking",
                "ranking_hit5_miss",
                "证据仅排在 Top-6~10，未进入 Top-5（Hit@5=0）",
                ["app/rag/fusion.py", "app/rag/evidence.py"],
                "优化学术精排权重、单文献多样性抑制或表格优先级排序",
            )
        elif recall10 is not None and recall10 < 1.0:
            _mark(
                "retrieval_incomplete",
                "retrieval",
                "retrieval_incomplete",
                f"Top-10 证据未找全（Recall@10={recall10}）",
                ["app/rag/fusion.py", "app/rag/graph.py"],
                "检查多方面子查询拆分、图+正文混合保留及单文献 top_k 配额",
            )
        elif mrr10 is not None and mrr10 < 0.34:
            _mark(
                "ranking_or_rerank",
                "ranking",
                "ranking_low_mrr",
                f"首个命中片段排序偏靠后（MRR@10={mrr10}）",
                ["app/rag/fusion.py", "app/rag/evidence.py"],
                "提升核心原表/缺省说明/高重合片段在 evidence_priority 中的排序",
            )

    forbidden_hits = case_result.get("forbidden_hits") or []
    if forbidden_hits:
        _mark(
            "forbidden_value_leak",
            "generation",
            "forbidden_value_leak",
            f"回答中出现禁用/串表值：{', '.join(forbidden_hits)}",
            ["app/rag/graph.py", "app/rag/verify_answer.py"],
            "收紧上下文隔离与 Prompt 约束，确保未定位槽位不串读邻近行/表数值",
        )

    citation_issues = case_result.get("citation_issues") or []
    if citation_issues:
        issue_prefix = str(citation_issues[0]).split(":", 1)[0] or "citation_verify"
        _mark(
            "citation_verify",
            "verification",
            issue_prefix,
            f"引用/数值核验告警：{'; '.join(citation_issues[:2])}",
            ["app/rag/verify_answer.py", "app/rag/graph.py"],
            "核查数值/单位/比较符/极性/原表归属核验规则及总结句引用提示",
        )

    ans_text = str(case_result.get("answer") or "")
    effective_refusal = is_effective_refusal(ans_text, answer_status)
    if target_status == "insufficient" and answer_status == "answer" and not effective_refusal:
        _mark(
            "refusal_failure",
            "generation",
            "refusal_failure",
            "无依据题未正确拒答",
            ["app/rag/evidence.py", "app/rag/graph.py"],
            "完善缺失槽位判定与拒答提示，防止模型在无依据时强行作答",
        )
    elif target_status == "answer" and answer_status != "extracts_only" and (
        answer_status == "insufficient" or effective_refusal
    ):
        _mark(
            "false_refusal",
            "generation",
            "false_refusal",
            "可回答问题被误判为证据不足或错误拒答",
            ["app/rag/evidence.py", "app/rag/graph.py"],
            "排查目标文献/槽位误判及 Prompt 过度保守拒答",
        )
    elif target_status == "partial" and answer_status == "answer":
        _mark(
            "partial_status_mismatch",
            "evidence_grounding",
            "partial_status_mismatch",
            "部分覆盖题错误输出为完整 answer 状态（应为 partial）",
            ["app/rag/evidence.py", "app/rag/verify_answer.py"],
            "核查 missing_slots 识别与 coverage_status=partial 状态透传",
        )

    judge = case_result.get("judge") or {}
    ctx_prec = (judge.get("context_precision") or {}).get("score")
    ctx_rec = (judge.get("context_recall") or {}).get("score")
    faith = (judge.get("faithfulness") or {}).get("score")
    rel = (judge.get("relevancy") or {}).get("score")
    corr = (judge.get("answer_correctness") or {}).get("score")

    if judge.get("error") and (faith is None or rel is None or ctx_prec is None):
        _mark(
            "judge_error",
            "evaluation_infra",
            "judge_error",
            f"LLM-as-Judge 调用或解析异常：{judge.get('error')}",
            ["app/rag/evaluation.py", "scripts/evaluate_rag.py"],
            "检查裁判模型连通性、上下文截断长度与 JSON 容错解析",
        )

    if target_status != "insufficient":
        if ctx_rec is not None and ctx_rec < 0.7:
            _mark(
                "context_recall_low",
                "evidence_grounding",
                "context_recall_low",
                f"上下文召回不足（ContextRecall={ctx_rec}）",
                ["app/rag/evidence.py", "app/rag/fusion.py"],
                "扩充召回候选池并避免表格/跨页证据被过早截断",
            )
        if ctx_prec is not None and ctx_prec < 0.6:
            _mark(
                "context_noise",
                "ranking",
                "context_noise",
                f"上下文噪声较多（ContextPrecision={ctx_prec}）",
                ["app/rag/fusion.py", "app/rag/evidence.py"],
                "过滤无关章节噪声并提高目标文献与原表片段排序权重",
            )
    if faith is not None and faith < 0.7:
        _mark(
            "generation_hallucination",
            "generation",
            "generation_hallucination",
            f"回答忠实度偏低（Faithfulness={faith}）",
            ["app/rag/graph.py", "app/rag/verify_answer.py"],
            "强化 Prompt 忠实度约束并检查 Judge 上下文是否包含完整出处头信息",
        )
    if rel is not None and rel < 0.7:
        _mark(
            "generation_off_topic",
            "generation",
            "generation_off_topic",
            f"回答相关性偏低（Relevancy={rel}）",
            ["app/rag/graph.py"],
            "核查问题意图解析与回答结构聚焦度",
        )
    if corr is not None and corr < 0.7:
        _mark(
            "generation_incorrect",
            "generation",
            "generation_incorrect",
            f"与标准答案偏差较大（Correctness={corr}）",
            ["app/rag/graph.py", "app/rag/evidence.py"],
            "对比标准答案核查关键条件、数值口径与多文献综合遗漏",
        )

    return CaseDiagnosis(
        is_badcase=len(reasons) > 0,
        first_failure_stage=first_stage,
        root_cause_l1=root_l1,
        root_cause_l2=root_l2,
        owner_modules=owners,
        fix_pattern=fix_pattern,
        reasons=reasons,
    )


def diagnose_case_failure(case_result: dict[str, Any]) -> tuple[bool, str | None, list[str]]:
    """Classify whether a case is a BadCase, identify the first failure stage, and list reasons."""
    diag = diagnose_case_failure_v2(case_result)
    return diag.is_badcase, diag.first_failure_stage, diag.reasons


@dataclass
class VerifierProbeCase:
    """Adversarial test probe measuring Verifier precision (clean pass) and recall (defect catch)."""

    probe_id: str
    category: str
    complexity: str
    document_title: str
    page_number: int | None
    figure_label: str | None
    question: str
    snippet: str
    answer: str
    expected_verified: bool
    expected_issue_prefix: str = ""
    expected_status: str = ""
    source_badcase: str = ""


def load_verifier_probe_cases(path: Path | None = None) -> list[VerifierProbeCase]:
    """Load verifier adversarial probe cases from JSONL (default: examples/evaluation/verifier_adversarial_probes.jsonl)."""
    target = path or _DEFAULT_PROBE_DATASET
    cases: list[VerifierProbeCase] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        cases.append(
            VerifierProbeCase(
                probe_id=str(raw["probe_id"]),
                category=str(raw.get("category") or "general"),
                complexity=str(raw.get("complexity") or "L2"),
                document_title=str(raw.get("document_title") or "合成标准"),
                page_number=raw.get("page_number"),
                figure_label=raw.get("figure_label"),
                question=str(raw["question"]),
                snippet=str(raw["snippet"]),
                answer=str(raw["answer"]),
                expected_verified=bool(raw["expected_verified"]),
                expected_issue_prefix=str(raw.get("expected_issue_prefix") or ""),
                expected_status=str(raw.get("expected_status") or ""),
                source_badcase=str(raw.get("source_badcase") or ""),
            )
        )
    return cases


def run_verifier_probe(cases: Sequence[VerifierProbeCase] | None = None) -> dict[str, Any]:
    """Execute the deterministic Verifier against adversarial positive/negative probes.

    Positive class = defective answer (`expected_verified == False`):
      - TP: defective answer rejected AND matched `expected_issue_prefix` (when specified)
      - FN: defective answer slipped through OR missed `expected_issue_prefix`
      - TN: clean valid answer passed (`verified == True`)
      - FP: clean valid answer falsely flagged (`verified == False`)
    """
    probe_list = list(cases) if cases is not None else load_verifier_probe_cases()
    tp = fp = tn = fn = 0
    status_hits = 0
    status_total = 0
    failed_probes: list[dict[str, Any]] = []

    for probe in probe_list:
        is_table = "| ---" in probe.snippet or "|---" in probe.snippet
        citation = LiteratureCitation(
            chunk_id=uuid.uuid5(uuid.NAMESPACE_URL, f"probe-{probe.probe_id}-chunk"),
            document_id=uuid.uuid5(uuid.NAMESPACE_URL, f"probe-{probe.probe_id}-doc"),
            document_title=probe.document_title,
            page_number=probe.page_number,
            figure_label=probe.figure_label,
            snippet=probe.snippet,
            chunk_kind="table" if is_table else "text",
            score=1.0,
        )
        bundle = select_evidence(build_query_plan(probe.question), [citation])
        res = verify_answer_against_evidence(probe.answer, bundle.citations, bundle=bundle)

        status_ok = True
        if probe.expected_status:
            status_total += 1
            status_ok = res.answer_status == probe.expected_status
            if status_ok:
                status_hits += 1

        expected_defect = not probe.expected_verified
        predicted_defect = not res.verified
        if expected_defect:
            issue_ok = (not probe.expected_issue_prefix) or any(
                iss.startswith(probe.expected_issue_prefix) for iss in res.issues
            )
            if predicted_defect and issue_ok:
                tp += 1
                if not status_ok:
                    failed_probes.append({
                        "probe_id": probe.probe_id,
                        "category": probe.category,
                        "reason": "status_mismatch",
                        "expected_verified": probe.expected_verified,
                        "actual_verified": res.verified,
                        "expected_issue_prefix": probe.expected_issue_prefix,
                        "actual_issues": list(res.issues),
                        "expected_status": probe.expected_status,
                        "actual_status": res.answer_status,
                        "source_badcase": probe.source_badcase,
                    })
            else:
                fn += 1
                failed_probes.append({
                    "probe_id": probe.probe_id,
                    "category": probe.category,
                    "reason": "missed_defect" if not predicted_defect else "wrong_issue_prefix",
                    "expected_verified": probe.expected_verified,
                    "actual_verified": res.verified,
                    "expected_issue_prefix": probe.expected_issue_prefix,
                    "actual_issues": list(res.issues),
                    "expected_status": probe.expected_status,
                    "actual_status": res.answer_status,
                    "source_badcase": probe.source_badcase,
                })
        else:
            if not predicted_defect:
                tn += 1
                if not status_ok:
                    failed_probes.append({
                        "probe_id": probe.probe_id,
                        "category": probe.category,
                        "reason": "status_mismatch",
                        "expected_verified": probe.expected_verified,
                        "actual_verified": res.verified,
                        "expected_issue_prefix": probe.expected_issue_prefix,
                        "actual_issues": list(res.issues),
                        "expected_status": probe.expected_status,
                        "actual_status": res.answer_status,
                        "source_badcase": probe.source_badcase,
                    })
            else:
                fp += 1
                failed_probes.append({
                    "probe_id": probe.probe_id,
                    "category": probe.category,
                    "reason": "false_positive",
                    "expected_verified": probe.expected_verified,
                    "actual_verified": res.verified,
                    "expected_issue_prefix": probe.expected_issue_prefix,
                    "actual_issues": list(res.issues),
                    "expected_status": probe.expected_status,
                    "actual_status": res.answer_status,
                    "source_badcase": probe.source_badcase,
                })

    total = len(probe_list)
    accuracy = round((tp + tn) / total, 4) if total else None
    precision = round(tp / (tp + fp), 4) if (tp + fp) else None
    recall = round(tp / (tp + fn), 4) if (tp + fn) else None
    if precision is not None and recall is not None:
        f1: float | None = round(2 * precision * recall / (precision + recall), 4) if (precision + recall) > 0 else 0.0
    else:
        f1 = None
    clean_pass_rate = round(tn / (tn + fp), 4) if (tn + fp) else None
    defect_catch_rate = round(tp / (tp + fn), 4) if (tp + fn) else None
    status_accuracy = round(status_hits / status_total, 4) if status_total else None

    return {
        "total": total,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "clean_pass_rate": clean_pass_rate,
        "defect_catch_rate": defect_catch_rate,
        "status_accuracy": status_accuracy,
        "failed_probes": failed_probes,
    }


RELEASE_GATE_PROFILES: dict[str, dict[str, Any]] = {
    "offline_regression": {
        "description": "Deterministic offline regression gate (zero external APIs)",
        "thresholds": {
            "scope_violations": ("<=", 0),
            "forbidden_value_leaks": ("<=", 0),
            "citation_issue_cases": ("<=", 0),
            "hit_at_10": (">=", 0.95),
            "recall_at_10_overall": (">=", 0.95),
            "mrr_at_10": (">=", 0.85),
            "constraint_preservation_rate": (">=", 0.98),
            "table_cell_exact_match_rate": (">=", 0.95),
            "badcase_rate": ("<=", 0.10),
        },
        "verifier_probe": {"recall": 1.0, "precision": 0.95},
        "baseline_max_regression": {
            "hit_at_10": 0.02,
            "recall_at_10_overall": 0.02,
            "mrr_at_10": 0.02,
            "table_cell_exact_match_rate": 0.02,
            "badcase_rate": -0.02,  # negative means candidate must not exceed baseline by > 0.02
        },
        "require_human_review": False,
    },
    "live_pilot": {
        "description": "Live pilot gate with pgvector + Rerank + LLM + LLM-as-Judge",
        "thresholds": {
            "scope_violations": ("<=", 0),
            "forbidden_value_leaks": ("<=", 0),
            "hit_at_10": (">=", 0.95),
            "recall_at_10_overall": (">=", 0.92),
            "mrr_at_10": (">=", 0.80),
            "constraint_preservation_rate": (">=", 0.95),
            "table_cell_exact_match_rate": (">=", 0.90),
            "faithfulness_avg": (">=", 0.90),
            "relevancy_avg": (">=", 0.90),
            "answer_correctness_avg": (">=", 0.85),
            "context_precision_avg": (">=", 0.80),
            "context_recall_avg": (">=", 0.90),
            "correct_refusal_rate": (">=", 0.90),
            "false_refusal_rate": ("<=", 0.05),
            "badcase_rate": ("<=", 0.15),
        },
        "verifier_probe": {"recall": 1.0, "precision": 0.95},
        "baseline_max_regression": {
            "hit_at_10": 0.03,
            "recall_at_10_overall": 0.03,
            "faithfulness_avg": 0.03,
            "answer_correctness_avg": 0.03,
            "badcase_rate": -0.03,
        },
        "require_human_review": False,
    },
    "production_release": {
        "description": "Production release gate requiring live quality, adversarial verifier 100% recall, and human blind review",
        "thresholds": {
            "scope_violations": ("<=", 0),
            "forbidden_value_leaks": ("<=", 0),
            "hit_at_10": (">=", 0.98),
            "recall_at_10_overall": (">=", 0.95),
            "mrr_at_10": (">=", 0.85),
            "constraint_preservation_rate": (">=", 0.98),
            "table_cell_exact_match_rate": (">=", 0.98),
            "faithfulness_avg": (">=", 0.95),
            "relevancy_avg": (">=", 0.93),
            "answer_correctness_avg": (">=", 0.90),
            "context_precision_avg": (">=", 0.85),
            "context_recall_avg": (">=", 0.93),
            "correct_refusal_rate": (">=", 0.95),
            "false_refusal_rate": ("<=", 0.02),
            "citation_issue_rate": ("<=", 0.03),
            "badcase_rate": ("<=", 0.08),
        },
        "verifier_probe": {"recall": 1.0, "precision": 0.98},
        "baseline_max_regression": {
            "hit_at_10": 0.01,
            "recall_at_10_overall": 0.01,
            "faithfulness_avg": 0.01,
            "answer_correctness_avg": 0.01,
            "badcase_rate": -0.01,
        },
        "require_human_review": True,
        "human_review": {
            "missing_review_rate_max": 0.0,
            "grounded_correctness_min": 0.90,
            "citation_support_min": 0.95,
            "correct_refusal_min": 0.95,
            "false_refusal_max": 0.03,
        },
    },
}


def evaluate_release_gates(
    summary: dict[str, Any],
    *,
    profile: str = "offline_regression",
    baseline_summary: dict[str, Any] | None = None,
    human_review_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a run summary against a named release gate profile, optional baseline, and optional human review."""
    if profile not in RELEASE_GATE_PROFILES:
        raise ValueError(f"Unknown release gate profile: {profile!r}")
    spec = RELEASE_GATE_PROFILES[profile]
    checks: list[dict[str, Any]] = []
    warnings: list[str] = []

    def _add_check(name: str, passed: bool, actual: Any, expected: str, detail: str = "") -> None:
        checks.append({
            "name": name,
            "passed": passed,
            "actual": actual,
            "expected": expected,
            "detail": detail,
        })

    # 1. Core metric thresholds
    for metric_key, (op, limit) in spec["thresholds"].items():
        actual = summary.get(metric_key)
        if actual is None:
            warnings.append(f"Metric {metric_key} not scored (skipped)")
            continue
        passed = (float(actual) >= float(limit)) if op == ">=" else (float(actual) <= float(limit))
        _add_check(metric_key, passed, actual, f"{op} {limit}")

    # 2. Verifier adversarial probe gates (when attached to summary)
    probe_stats = summary.get("verifier_probe")
    if isinstance(probe_stats, dict):
        for pkey, min_val in (spec.get("verifier_probe") or {}).items():
            actual = probe_stats.get(pkey)
            if actual is None:
                warnings.append(f"verifier_probe.{pkey} not scored (skipped)")
                continue
            _add_check(
                f"verifier_probe.{pkey}",
                float(actual) >= float(min_val),
                actual,
                f">= {min_val}",
            )

    # 3. Baseline delta regression guards
    if baseline_summary is not None:
        for metric_key, max_drop in (spec.get("baseline_max_regression") or {}).items():
            bv = baseline_summary.get(metric_key)
            cv = summary.get(metric_key)
            if bv is None or cv is None:
                continue
            delta = round(float(cv) - float(bv), 4)
            if max_drop >= 0:
                # Higher is better: candidate must not drop more than max_drop below baseline
                passed = delta >= -float(max_drop) - 1e-9
                expected = f"delta >= {-float(max_drop):+.4f}"
            else:
                # Lower is better (e.g. badcase_rate): candidate must not increase more than abs(max_drop)
                limit_inc = abs(float(max_drop))
                passed = delta <= limit_inc + 1e-9
                expected = f"delta <= +{limit_inc:.4f}"
            _add_check(
                f"baseline_delta.{metric_key}",
                passed,
                delta,
                expected,
                f"baseline={bv}, candidate={cv}",
            )

    # 4. Human blind review integration (scripts/review_rag.py summarize format)
    hr_spec = spec.get("human_review") or {
        "missing_review_rate_max": 0.0,
        "grounded_correctness_min": 0.90,
        "citation_support_min": 0.95,
        "correct_refusal_min": 0.95,
        "false_refusal_max": 0.03,
    }
    if human_review_summary is None:
        if spec.get("require_human_review"):
            _add_check(
                "human_review.attached",
                False,
                None,
                "required",
                "production_release requires summarized blind human review (scripts/review_rag.py summarize)",
            )
    else:
        missing_rate = (human_review_summary.get("missing_review") or {}).get("rate")
        if missing_rate is not None:
            _add_check(
                "human_review.missing_review_rate",
                float(missing_rate) <= float(hr_spec["missing_review_rate_max"]),
                missing_rate,
                f"<= {hr_spec['missing_review_rate_max']}",
            )
        for hr_key, spec_key, op in (
            ("grounded_correctness", "grounded_correctness_min", ">="),
            ("citation_support", "citation_support_min", ">="),
            ("correct_refusal", "correct_refusal_min", ">="),
            ("false_refusal", "false_refusal_max", "<="),
        ):
            rate = (human_review_summary.get(hr_key) or {}).get("rate")
            if rate is None:
                continue
            limit = float(hr_spec[spec_key])
            passed = (float(rate) >= limit) if op == ">=" else (float(rate) <= limit)
            _add_check(f"human_review.{hr_key}", passed, round(float(rate), 4), f"{op} {limit}")

    failed_checks = [c for c in checks if not c["passed"]]
    return {
        "profile": profile,
        "description": spec["description"],
        "passed": len(failed_checks) == 0,
        "total_checks": len(checks),
        "failed_count": len(failed_checks),
        "checks": checks,
        "failed_checks": failed_checks,
        "warnings": warnings,
    }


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
        "complexity",
        "root_cause_l1",
        "root_cause_l2",
        "owner_modules",
        "constraint_preserved",
        "table_cell_exact_match",
        "slot_coverage",
        "forbidden_hits",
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
                    "complexity": c.get("complexity", ""),
                    "root_cause_l1": c.get("root_cause_l1") or "",
                    "root_cause_l2": c.get("root_cause_l2") or "",
                    "owner_modules": " | ".join(c.get("owner_modules") or []),
                    "constraint_preserved": "" if c.get("constraint_preserved") is None else c.get("constraint_preserved"),
                    "table_cell_exact_match": "" if c.get("table_cell_exact_match") is None else c.get("table_cell_exact_match"),
                    "slot_coverage": "" if c.get("slot_coverage") is None else c.get("slot_coverage"),
                    "forbidden_hits": " | ".join(c.get("forbidden_hits") or []),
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
    ("constraint_preservation_rate", "ConstraintPreserv", True),
    ("table_cell_exact_match_rate", "TableCellExact", True),
    ("slot_coverage_avg", "SlotCoverage", True),
    ("faithfulness_avg", "Faithfulness", True),
    ("relevancy_avg", "Relevancy", True),
    ("answer_correctness_avg", "AnswerCorrectness", True),
    ("context_precision_avg", "ContextPrecision", True),
    ("context_recall_avg", "ContextRecall", True),
    ("correct_refusal_rate", "CorrectRefusal", True),
    ("false_refusal_rate", "FalseRefusal", False),
    ("citation_issue_rate", "CitationIssueRate", False),
    ("verified_answer_rate", "VerifiedRate", True),
    ("badcase_rate", "BadCaseRate", False),
    ("latency_p50_ms", "LatencyP50(ms)", False),
    ("latency_p95_ms", "LatencyP95(ms)", False),
]


def _extract_complexity_summary(report: dict[str, Any]) -> dict[str, dict[str, Any]]:
    summary = report.get("summary") or {}
    if isinstance(summary.get("by_complexity"), dict) and summary["by_complexity"]:
        return summary["by_complexity"]
    buckets: dict[str, list[dict[str, Any]]] = {}
    for c in report.get("cases") or []:
        tier = c.get("complexity") or classify_case_complexity(c)
        buckets.setdefault(tier, []).append(c)
    out: dict[str, dict[str, Any]] = {}
    for tier in ("L1", "L2", "L3", "L4"):
        rows = buckets.get(tier) or []
        if not rows:
            continue
        recalls = [float(r["recall_at_10"]) for r in rows if r.get("recall_at_10") is not None]
        bad_cnt = sum(1 for r in rows if r.get("is_badcase"))
        out[tier] = {
            "count": len(rows),
            "recall_at_10": round(sum(recalls) / len(recalls), 4) if recalls else None,
            "badcase_count": bad_cnt,
            "badcase_rate": round(bad_cnt / len(rows), 4),
        }
    return out


def _extract_root_cause_l1_summary(report: dict[str, Any]) -> dict[str, int]:
    summary = report.get("summary") or {}
    if isinstance(summary.get("root_cause_l1_breakdown"), dict) and summary["root_cause_l1_breakdown"]:
        return {str(k): int(v) for k, v in summary["root_cause_l1_breakdown"].items()}
    counts: dict[str, int] = {}
    for c in report.get("cases") or []:
        if not c.get("is_badcase"):
            continue
        l1 = c.get("root_cause_l1") or _LEGACY_STAGE_TO_L1.get(str(c.get("first_failure_stage") or ""), "unknown")
        counts[l1] = counts.get(l1, 0) + 1
    return counts


def compare_eval_runs(
    baseline_path: Path,
    candidate_path: Path,
    *,
    gate_profile: str | None = None,
    human_review_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare two persisted evaluation runs and report metric deltas, complexity/L1 diffs, and case-level flips."""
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

    base_complex = _extract_complexity_summary(base)
    cand_complex = _extract_complexity_summary(cand)
    complexity_diffs: dict[str, dict[str, Any]] = {}
    for tier in ("L1", "L2", "L3", "L4"):
        bc_t = base_complex.get(tier)
        cc_t = cand_complex.get(tier)
        if not bc_t and not cc_t:
            continue
        b_br = bc_t.get("badcase_rate") if bc_t else None
        c_br = cc_t.get("badcase_rate") if cc_t else None
        b_rec = bc_t.get("recall_at_10") if bc_t else None
        c_rec = cc_t.get("recall_at_10") if cc_t else None
        complexity_diffs[tier] = {
            "count": (cc_t or bc_t or {}).get("count", 0),
            "baseline_badcase_rate": b_br,
            "candidate_badcase_rate": c_br,
            "badcase_rate_delta": round(float(c_br) - float(b_br), 4) if (b_br is not None and c_br is not None) else None,
            "baseline_recall_at_10": b_rec,
            "candidate_recall_at_10": c_rec,
            "recall_at_10_delta": round(float(c_rec) - float(b_rec), 4) if (b_rec is not None and c_rec is not None) else None,
        }

    base_l1 = _extract_root_cause_l1_summary(base)
    cand_l1 = _extract_root_cause_l1_summary(cand)
    root_cause_l1_diffs: dict[str, dict[str, int]] = {}
    for stage in sorted(set(base_l1) | set(cand_l1)):
        bv_l1 = base_l1.get(stage, 0)
        cv_l1 = cand_l1.get(stage, 0)
        root_cause_l1_diffs[stage] = {
            "baseline": bv_l1,
            "candidate": cv_l1,
            "delta": cv_l1 - bv_l1,
        }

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

    release_gate: dict[str, Any] | None = None
    if gate_profile:
        release_gate = evaluate_release_gates(
            cs,
            profile=gate_profile,
            baseline_summary=bs,
            human_review_summary=human_review_summary,
        )
    elif isinstance(cand.get("release_gate"), dict):
        release_gate = cand["release_gate"]

    out: dict[str, Any] = {
        "baseline_run_id": base.get("run_id") or baseline_path.stem,
        "candidate_run_id": cand.get("run_id") or candidate_path.stem,
        "baseline_mode": bs.get("mode"),
        "candidate_mode": cs.get("mode"),
        "metrics": metric_diffs,
        "complexity_diffs": complexity_diffs,
        "root_cause_l1_diffs": root_cause_l1_diffs,
        "fixed_cases": fixed_cases,
        "regressed_cases": regressed_cases,
        "still_bad_cases": still_bad_cases,
    }
    if release_gate is not None:
        out["release_gate"] = release_gate
    return out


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
    if diff.get("complexity_diffs"):
        lines.append("")
        lines.append("By Complexity (BadCaseRate / Recall@10):")
        for tier, info in diff["complexity_diffs"].items():
            b_br = "-" if info["baseline_badcase_rate"] is None else f"{info['baseline_badcase_rate']:.4f}"
            c_br = "-" if info["candidate_badcase_rate"] is None else f"{info['candidate_badcase_rate']:.4f}"
            b_rec = "-" if info["baseline_recall_at_10"] is None else f"{info['baseline_recall_at_10']:.4f}"
            c_rec = "-" if info["candidate_recall_at_10"] is None else f"{info['candidate_recall_at_10']:.4f}"
            lines.append(f"  {tier} (n={info['count']}): BadCaseRate {b_br} -> {c_br} | Recall@10 {b_rec} -> {c_rec}")
    if diff.get("root_cause_l1_diffs"):
        lines.append("")
        lines.append("Root Cause L1 Breakdown:")
        for stage, counts in diff["root_cause_l1_diffs"].items():
            lines.append(f"  {stage:<20} {counts['baseline']} -> {counts['candidate']} ({counts['delta']:+d})")
    if diff.get("release_gate"):
        rg = diff["release_gate"]
        verdict = "PASS" if rg.get("passed") else "FAIL"
        lines.append("")
        lines.append(
            f"Release Gate [{rg.get('profile')}]: {verdict} "
            f"({rg.get('total_checks', 0) - rg.get('failed_count', 0)}/{rg.get('total_checks', 0)} checks passed)"
        )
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

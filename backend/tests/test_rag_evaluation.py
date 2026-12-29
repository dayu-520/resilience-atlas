"""Tests for the 4-layer RAG evaluation framework, BadCase attribution, verifier probes, and release gates."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.rag.evaluation import (
    CaseDiagnosis,
    RELEASE_GATE_PROFILES,
    VerifierProbeCase,
    classify_case_complexity,
    compare_eval_runs,
    compute_rank_metrics,
    compute_span_rank_metrics,
    diagnose_case_failure,
    diagnose_case_failure_v2,
    evaluate_constraint_preservation,
    evaluate_release_gates,
    extract_query_constraints,
    find_forbidden_hits,
    format_compare_report,
    is_effective_refusal,
    load_verifier_probe_cases,
    run_verifier_probe,
    save_eval_run,
)
from scripts.evaluate_rag import _is_table_case, _percentile, _summarize_results

EVAL_RUNS_DIR = Path(__file__).resolve().parents[1] / "eval_runs"


def test_layer1_to_4_metrics_and_zero_denominator_none_handling():
    # Zero denominator returns None across retrieval metrics
    empty_rank = compute_rank_metrics(["c1", "c2"], [])
    assert empty_rank == {"mrr": None, "hit_at_5": None, "recall_at_5": None, "hit_at_10": None, "recall_at_10": None}
    empty_span = compute_span_rank_metrics(["c1"], {})
    assert empty_span["recall_at_10"] is None and empty_span["mrr"] is None

    # Nearest-rank percentile accuracy
    assert _percentile([], 0.95) == 0.0
    assert _percentile([10.0, 20.0, 30.0, 40.0, 50.0], 0.50) == 30.0
    assert _percentile([10.0, 20.0, 30.0, 40.0, 50.0], 0.95) == 50.0
    assert _percentile([10.0, 20.0, 30.0, 40.0, 50.0], 0.20) == 10.0

    # Summary zero-denominator handling when no scored cases exist
    summary = _summarize_results(
        results=[],
        mode="lexical_expand",
        is_live=False,
        model_configured=False,
        judge_enabled=False,
        unrun_components=[],
    )
    assert summary["schema_version"] == "2.0"
    assert summary["hit_at_10"] is None
    assert summary["constraint_preservation_rate"] is None
    assert summary["table_cell_exact_match_rate"] is None
    assert summary["correct_refusal_rate"] is None
    assert summary["false_refusal_rate"] is None
    assert summary["citation_issue_rate"] is None
    assert summary["verified_answer_rate"] is None
    assert summary["badcase_rate"] == 0.0


def test_is_table_case_handles_appendix_and_expected_cells():
    assert _is_table_case("表B.1中5G-A基站的配置是什么？")
    assert _is_table_case("Table A.2 values")
    assert _is_table_case("某规范中起降基地面积建议值是多少？", {"expected_cells": [{"table": "表4.1"}]})
    assert _is_table_case("起降基地参数", {"category": "l2_table_single_value"})
    assert not _is_table_case("标准编号是多少？", {"category": "l1_standard_code"})


def test_classify_case_complexity_tiers_l1_to_l4():
    assert classify_case_complexity({"complexity": "L3", "question": "simple"}) == "L3"
    assert classify_case_complexity({"question": "2026年补贴上限是多少？", "status": "insufficient"}) == "L4"
    assert classify_case_complexity({"question": "表2南区及周末覆盖率？", "status": "partial"}) == "L4"
    assert classify_case_complexity({"question": "那起降场呢？", "after": "CX-L2-01"}) == "L3"
    assert classify_case_complexity({"question": "What is the minimum pad count in Table 4.1?"}) == "L3"
    assert classify_case_complexity({"question": "对比《甲》和《乙》的规范差异"}) == "L3"
    assert classify_case_complexity({"question": "表4.1中起降基地的起降位数量是多少？"}) == "L2"
    assert classify_case_complexity({"question": "有声屏障时噪声防护距离是多少？"}) == "L2"
    assert classify_case_complexity({"question": "《云川技术规范》的标准编号是多少？", "category": "l1_standard_code"}) == "L1"


def test_extract_and_evaluate_constraint_preservation():
    orig = "《规范甲》2024年表2中北区工作日不低于500米且未统计的项目是什么？"
    constraints = extract_query_constraints(orig)
    assert "表2" in constraints["exact_refs"]
    assert "2024" in constraints["years"]
    assert "《规范甲》" in constraints["target_docs"]
    assert "北区" in constraints["regions"]
    assert "工作日" in constraints["time_slots"]
    assert constraints["negations"]
    assert constraints["bounds"]

    ok, dropped = evaluate_constraint_preservation(orig, orig)
    assert ok and dropped == []

    bad, dropped = evaluate_constraint_preservation(orig, "南区统计的项目是什么")
    assert not bad
    assert any(item.startswith("exact_refs:表2") for item in dropped)
    assert any(item.startswith("years:2024") for item in dropped)
    assert any(item.startswith("regions:北区") for item in dropped)


def test_find_forbidden_hits_and_effective_refusal():
    assert find_forbidden_hits("起降基地起降位数目为1~3[1]。", ["1~3", "≥4"]) == ["1~3"]
    # Pure digit boundary prevents '50' from falsely hitting '500'
    assert find_forbidden_hits("安全距离不应小于500米[1]。", ["50"]) == []
    assert find_forbidden_hits("安全距离不应小于50米[1]。", ["50"]) == ["50"]
    # Extracts-only raw dumps are skipped
    assert find_forbidden_hits("安全距离不应小于60 m", ["60 m"], is_extracts_only=True) == []
    assert find_forbidden_hits("### 精准切片检索结果（未配置大模型摘要）\n60 m", ["60 m"]) == []

    assert is_effective_refusal("证据不足", "insufficient")
    assert is_effective_refusal("当前提供的文献没有直接提及补贴上限；文献[1]未具体说明[1]。", "answer")
    assert not is_effective_refusal("城市密集区安全距离不应小于300米[1]，未提及噪声监测频次。", "answer")


def test_diagnose_case_failure_v2_covers_all_8_l1_categories_and_legacy_compat():
    cases = [
        ({"scope_violation": True}, "scope_isolation", "scope_violation", "scope_isolation"),
        ({"constraint_preserved": False, "dropped_constraints": ["exact_refs:表2"]}, "query_understanding", "query_rewrite_drop", "query_rewrite_drop"),
        ({"doc_hit_at_10": 0.0, "target_status": "answer"}, "retrieval", "retrieval_doc_miss", "retrieval_doc_miss"),
        ({"hit_at_10": 1.0, "hit_at_5": 0.0, "target_status": "answer"}, "ranking", "ranking_hit5_miss", "ranking_or_rerank"),
        ({"missing_table_cells": [{"table": "表4.1"}]}, "evidence_grounding", "table_cell_miss", "table_cell_miss"),
        ({"target_status": "partial", "answer_status": "answer"}, "evidence_grounding", "partial_status_mismatch", "partial_status_mismatch"),
        ({"target_status": "answer", "answer_status": "insufficient"}, "generation", "false_refusal", "false_refusal"),
        ({"forbidden_hits": ["1~3"]}, "generation", "forbidden_value_leak", "forbidden_value_leak"),
        ({"citation_issues": ["unsupported_number:99"]}, "verification", "unsupported_number", "citation_verify"),
        ({"judge": {"error": "timeout", "faithfulness": {"score": None}}}, "evaluation_infra", "judge_error", "judge_error"),
    ]
    seen_l1 = set()
    for row, exp_l1, exp_l2, exp_legacy_stage in cases:
        diag = diagnose_case_failure_v2(row)
        assert isinstance(diag, CaseDiagnosis)
        assert diag.is_badcase is True
        assert diag.root_cause_l1 == exp_l1
        assert diag.root_cause_l2 == exp_l2
        assert diag.first_failure_stage == exp_legacy_stage
        assert diag.owner_modules
        assert diag.fix_pattern
        seen_l1.add(diag.root_cause_l1)

        # Legacy 3-tuple API must agree identically
        is_bad, stage, reasons = diagnose_case_failure(row)
        assert is_bad is True
        assert stage == exp_legacy_stage
        assert reasons == diag.reasons

    assert seen_l1 == {
        "scope_isolation",
        "query_understanding",
        "retrieval",
        "ranking",
        "evidence_grounding",
        "generation",
        "verification",
        "evaluation_infra",
    }

    # Clean case
    clean = diagnose_case_failure_v2({"hit_at_5": 1.0, "hit_at_10": 1.0, "mrr_at_10": 1.0, "recall_at_10": 1.0})
    assert not clean.is_badcase and clean.root_cause_l1 is None


def test_run_verifier_probe_confusion_matrix_calculation():
    mini_probes = [
        VerifierProbeCase(
            probe_id="P1", category="clean", complexity="L1",
            document_title="指引", page_number=1, figure_label=None,
            question="非城市密集区安全距离是多少？",
            snippet="非城市密集区安全距离不应小于500米。",
            answer="非城市密集区安全距离不应小于500米[1]。",
            expected_verified=True, expected_issue_prefix="", expected_status="answer",
        ),
        VerifierProbeCase(
            probe_id="N1", category="drift", complexity="L1",
            document_title="指引", page_number=1, figure_label=None,
            question="非城市密集区安全距离是多少？",
            snippet="非城市密集区安全距离不应小于500米。",
            answer="非城市密集区安全距离不应小于999米[1]。",
            expected_verified=False, expected_issue_prefix="unsupported_number", expected_status="partial",
        ),
    ]
    res = run_verifier_probe(mini_probes)
    assert res["total"] == 2
    assert (res["tp"], res["fp"], res["tn"], res["fn"]) == (1, 0, 1, 0)
    assert res["precision"] == 1.0
    assert res["recall"] == 1.0
    assert res["f1"] == 1.0
    assert res["clean_pass_rate"] == 1.0
    assert res["defect_catch_rate"] == 1.0
    assert res["status_accuracy"] == 1.0
    assert res["failed_probes"] == []


def test_release_gates_profiles_baseline_deltas_and_human_review():
    assert {"offline_regression", "live_pilot", "production_release"} <= set(RELEASE_GATE_PROFILES)

    good_offline = {
        "scope_violations": 0,
        "forbidden_value_leaks": 0,
        "citation_issue_cases": 0,
        "hit_at_10": 1.0,
        "recall_at_10_overall": 1.0,
        "mrr_at_10": 0.95,
        "constraint_preservation_rate": 1.0,
        "table_cell_exact_match_rate": 1.0,
        "badcase_rate": 0.0,
        "verifier_probe": {"recall": 1.0, "precision": 1.0},
    }
    gate_ok = evaluate_release_gates(good_offline, profile="offline_regression")
    assert gate_ok["passed"] is True and gate_ok["failed_count"] == 0

    # Baseline delta regression caught even when absolute threshold still passes
    stronger_baseline = {**good_offline, "recall_at_10_overall": 1.0}
    regressed_candidate = {**good_offline, "recall_at_10_overall": 0.96}
    gate_reg = evaluate_release_gates(
        regressed_candidate, profile="offline_regression", baseline_summary=stronger_baseline
    )
    assert gate_reg["passed"] is False
    assert any(c["name"] == "baseline_delta.recall_at_10_overall" for c in gate_reg["failed_checks"])

    # live_pilot passing
    good_live = {
        **good_offline,
        "faithfulness_avg": 0.97,
        "relevancy_avg": 0.96,
        "answer_correctness_avg": 0.94,
        "context_precision_avg": 0.90,
        "context_recall_avg": 0.96,
        "correct_refusal_rate": 1.0,
        "false_refusal_rate": 0.0,
        "citation_issue_rate": 0.0,
    }
    assert evaluate_release_gates(good_live, profile="live_pilot")["passed"] is True

    # production_release requires human review summary from scripts/review_rag.py
    prod_no_hr = evaluate_release_gates(good_live, profile="production_release")
    assert prod_no_hr["passed"] is False
    assert any(c["name"] == "human_review.attached" for c in prod_no_hr["failed_checks"])

    human_review_pass = {
        "grounded_correctness": {"passed": 19, "assessed": 20, "missing": 0, "rate": 0.95},
        "citation_support": {"passed": 29, "assessed": 30, "missing": 0, "rate": 0.9667},
        "correct_refusal": {"passed": 4, "assessed": 4, "missing": 0, "rate": 1.0},
        "false_refusal": {"passed": 0, "assessed": 20, "missing": 0, "rate": 0.0},
        "missing_review": {"cases": 0, "rate": 0.0, "review_ids": []},
    }
    prod_with_hr = evaluate_release_gates(
        good_live, profile="production_release", human_review_summary=human_review_pass
    )
    assert prod_with_hr["passed"] is True

    human_review_bad = {
        **human_review_pass,
        "false_refusal": {"passed": 2, "assessed": 20, "missing": 0, "rate": 0.10},
    }
    prod_bad_hr = evaluate_release_gates(
        good_live, profile="production_release", human_review_summary=human_review_bad
    )
    assert prod_bad_hr["passed"] is False
    assert any(c["name"] == "human_review.false_refusal" for c in prod_bad_hr["failed_checks"])


def test_backward_compat_compare_legacy_low_altitude_run(tmp_path: Path):
    legacy_path = EVAL_RUNS_DIR / "low_altitude_v2_hybrid_rerank_judge.json"
    if not legacy_path.exists():
        pytest.skip("Legacy low_altitude_v2_hybrid_rerank_judge.json not present")

    diff = compare_eval_runs(legacy_path, legacy_path)
    assert diff["baseline_run_id"] == "low_altitude_v2_hybrid_rerank_judge"
    assert diff["complexity_diffs"]
    assert "verification" in diff["root_cause_l1_diffs"]
    assert diff["fixed_cases"] == [] and diff["regressed_cases"] == []
    formatted = format_compare_report(diff)
    assert "By Complexity" in formatted
    assert "Root Cause L1 Breakdown" in formatted

    # Save round-trip preserves CSV tail columns cleanly
    loaded = json.loads(legacy_path.read_text(encoding="utf-8"))
    json_p, csv_p = save_eval_run(loaded, tmp_path, run_id="compat-check")
    header = csv_p.read_text(encoding="utf-8-sig").splitlines()[0].split(",")
    assert header[-8:] == [
        "complexity",
        "root_cause_l1",
        "root_cause_l2",
        "owner_modules",
        "constraint_preserved",
        "table_cell_exact_match",
        "slot_coverage",
        "forbidden_hits",
    ]
    assert json_p.exists()

"""Tests for R2: QueryPlan, slot-aware evidence selection, and deterministic answer verification."""
from __future__ import annotations

import uuid

import pytest

from app.rag.evidence import select_evidence
from app.rag.query_plan import build_query_plan, guard_rewrite_constraints
from app.rag.verify_answer import verify_answer_against_evidence
from app.schemas import LiteratureCitation
from scripts.evaluate_rag import evaluate_cases


def _make_cit(title: str, snippet: str, score: float = 0.9) -> LiteratureCitation:
    return LiteratureCitation(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_title=title,
        section_title="研究结果",
        snippet=snippet,
        score=score,
    )


def test_r2_query_plan_compare_crosslang_and_constraint_guard():
    # R04 comparison decomposes into both target docs + comparability subquery
    plan_r04 = build_query_plan("比较模拟甲与模拟乙的距离口径和阈值，能否直接判断年度改善？")
    assert plan_r04.intent == "compare"
    assert plan_r04.target_docs == ["模拟甲", "模拟乙"]
    assert any("模拟甲" in q for q in plan_r04.subqueries)
    assert any("模拟乙" in q for q in plan_r04.subqueries)

    # R10 cross-language expands deterministic Chinese terms without guessing numbers
    plan_r10 = build_query_plan("How many people participated in the Haitang walking survey?")
    assert plan_r10.is_cross_language is True
    assert len(plan_r10.subqueries) >= 2
    assert any("海棠" in q and "步行" in q for q in plan_r10.subqueries)

    # Constraint guard preserves dropped table ref, year, and negation
    guarded = guard_rewrite_constraints("表2中2024年未统计的指标是什么？", "统计指标是什么")
    assert "表2" in guarded and "2024" in guarded and "未" in guarded


def test_r2_evidence_selection_table_cell_and_missing_slots():
    table_snippet = (
        "表2 工作日公园覆盖率\n\n"
        "| 区域 | 覆盖率 | 样本人数 |\n"
        "| --- | --- | --- |\n"
        "| 北区 | 62% | 50 |\n"
        "| 南区 | 70% | 70 |"
    )
    cit_a = _make_cit("海棠片区步行调查（模拟甲，2024）", table_snippet)

    # R01: extracts exact table/row/col/quote
    plan_r01 = build_query_plan("表2中北区工作日公园覆盖率是多少？")
    bundle_r01 = select_evidence(plan_r01, [cit_a])
    assert bundle_r01.coverage_status == "sufficient"
    assert bundle_r01.evidence[0].table == "表2"
    assert bundle_r01.evidence[0].row == "北区"
    assert bundle_r01.evidence[0].quote == "62%"

    # R05: asks for 模拟乙 when only 模拟甲 is in scope -> insufficient + scope_conflict
    plan_r05 = build_query_plan("请根据模拟乙回答北区工作日覆盖率。")
    bundle_r05 = select_evidence(plan_r05, [cit_a])
    assert bundle_r05.coverage_status == "insufficient"
    assert bundle_r05.scope_conflict is not None
    assert "模拟乙" in bundle_r05.scope_conflict

    # R09: asks for 南区 and 周末 when study B explicitly lacks weekend -> partial
    cit_b = _make_cit(
        "海棠片区步行调查（模拟乙，2025）",
        "表2 工作日公园覆盖率\n| 区域 | 覆盖率 |\n| --- | --- |\n| 南区 | 81% |\n两区均未计算周末覆盖率。",
    )
    plan_r09 = build_query_plan("表2中南区覆盖率是多少，周末又是多少？")
    bundle_r09 = select_evidence(plan_r09, [cit_b])
    assert bundle_r09.coverage_status == "partial"
    assert any("周末" in s for s in bundle_r09.missing_slots)


def test_r2_verify_answer_catches_unsupported_numbers_and_oob_citations():
    cit_a = _make_cit("模拟甲", "表2 北区工作日公园覆盖率为 62%，样本人数 50。")

    ok = verify_answer_against_evidence("表2显示北区工作日公园覆盖率为 62% [1]。", [cit_a])
    assert ok.verified is True
    assert ok.answer_status == "answer"
    assert ok.issues == []

    hallucinated = verify_answer_against_evidence("北区工作日公园覆盖率为 76% [1]。", [cit_a])
    assert hallucinated.verified is False
    assert "unsupported_number:76%" in hallucinated.issues

    oob = verify_answer_against_evidence("北区覆盖率为 62% [3]。", [cit_a])
    assert oob.verified is False
    assert "out_of_range_citation:[3]" in oob.issues


@pytest.mark.asyncio
async def test_r2_offline_evaluation_improves_r10_and_refusals():
    report = await evaluate_cases(mode="lexical_expand")
    summary = report["summary"]
    by_id = {c["case_id"]: c for c in report["cases"]}

    assert summary["scope_violations"] == 0
    assert summary["recall_at_10_overall"] == 1.0
    assert summary["recall_at_10_zh"] == 1.0
    assert summary["recall_at_10_cross_language"] == 1.0
    assert by_id["R10"]["recall_at_10"] == 1.0
    assert by_id["R05"]["answer_status"] == "insufficient"
    assert by_id["R06"]["answer_status"] == "insufficient"
    assert by_id["R09"]["answer_status"] == "partial"
    assert summary["hit_at_10"] == 1.0
    assert summary["mrr_at_10"] >= 0.8


def test_r2_doc_ref_normalization_and_target_doc_isolation():
    cit_target = _make_cit(
        "T_CICC_27003-2025_低空无人驾驶航空器起降场地安全通用要求",
        "9.1 起降枢纽：场地面积不小于300000平方米，坡度小于5%，停机位不少于20个。",
    )
    cit_other = _make_cit(
        "广州市低空垂直起降设施场址选择及建设技术指引（试行）",
        "安全区应向外延伸5米或0.5D。",
    )
    plan = build_query_plan("《T_CICC_27003-2025 低空无人驾驶航空器起降场地安全通用要求》对起降枢纽有什么要求？")
    bundle = select_evidence(plan, [cit_other, cit_target, cit_target], max_items=4)
    assert bundle.coverage_status == "sufficient"
    assert bundle.missing_slots == []
    # Explicit single-doc query should prefer matching target doc without polluting unrelated norms
    assert bundle.citations[0].document_title == cit_target.document_title


def test_r2_multi_aspect_comparison_subqueries():
    plan = build_query_plan(
        "对比《规范甲》和《规范乙》中对监控视频存储周期以及应急照明持续供电时间的不同规定。"
    )
    assert plan.intent == "compare"
    assert any("《规范甲》" in q and "监控视频存储周期" in q for q in plan.subqueries)
    assert any("《规范甲》" in q and "应急照明持续供电时间" in q for q in plan.subqueries)
    assert any("《规范乙》" in q and "应急照明持续供电时间" in q for q in plan.subqueries)


def test_r2_verify_answer_ignores_standard_codes_recap_numbers_and_refusals():
    cit = _make_cit(
        "低空飞行器垂直起降点噪声控制规范",
        "垂直起降点的场界线外扩50 m，有声屏障时减少至30 m。",
    )
    ans = (
        "根据《低空飞行器垂直起降点噪声控制规范》（DB3205/T 1181—2025）第5.1.2条规定：\n"
        "- 常规外扩50 m，有声屏障时减少至30 m [1]。\n"
        "因此，实际应用中可减少至30 m。"
    )
    res = verify_answer_against_evidence(ans, [cit])
    assert res.verified is True
    assert res.issues == []

    refusal = verify_answer_against_evidence(
        "根据当前提供的文献资料，北京市2026年对个人购买eVTOL的购置税补贴比例并未提及，无法从现有文献中得出。",
        [cit],
    )
    assert refusal.issues == []

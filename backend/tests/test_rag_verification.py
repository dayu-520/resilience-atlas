from uuid import uuid4

import pytest

from app.rag.evidence import select_evidence
from app.rag.query_plan import build_query_plan, guard_rewrite_constraints
from app.rag.verify_answer import verify_answer_against_evidence
from app.schemas import LiteratureCitation


def make_citation(snippet: str, **metadata) -> LiteratureCitation:
    return LiteratureCitation(
        chunk_id=uuid4(), document_id=uuid4(), document_title="设施调查", snippet=snippet, score=1, **metadata,
    )


@pytest.mark.parametrize("answer", [
    "北区最小距离为50米[1]。",
    "北区最小距离为500千米[1]。",
    "北区最小距离为300米，南区最小距离为500米[1]。",
    "北区最大距离为500米[1]。",
    "北区最大距离为500米。南区最小距离为300米[1]。",
    "北区最小距离为500米。南区最小距离为300米[1]。",
])
def test_number_disagreements_or_lack_of_citation_downgrade_answer(answer):
    cited = make_citation("北区最小距离为500米，南区最小距离为300米。")
    check = verify_answer_against_evidence(answer, [cited])
    assert check.answer_status == "partial"
    assert check.verified is False
    assert {issue.split(":", 1)[0] for issue in check.issues} & {"unsupported_number", "uncited_numeric_claim"}


@pytest.mark.parametrize("claim,verified", [
    ("坡度不得超过5%", True),
    ("坡度低于5%", False),
    ("坡度≥5%", False),
    ("有声屏障时，距离为30米", True),
    ("距离为30米", False),
    ("无声屏障时，距离为30米", False),
    ("地下室允许充电", False),
    ("地下室禁止充电", True),
    ("取得许可后，样本数为5", True),
    ("取得许可后，样本数为4", False),
])
def test_comparison_bound_conditions_polarity_and_single_digit_counts(claim, verified):
    cited = make_citation("坡度不超过5%。当有声屏障时，距离为30m。地下室不得充电。取得许可后，样本数为5。")
    result = verify_answer_against_evidence(f"{claim}[1]。", [cited])
    assert result.verified is verified
    assert result.answer_status == ("answer" if verified else "partial")


def test_multiple_citations_bind_locally_and_keep_supported_ids():
    north = make_citation("北区距离为500米。")
    south = make_citation("南区距离为300米。")
    result = verify_answer_against_evidence("北区距离为500m[1]，南区距离为300米[2]。", [north, south])
    assert [claim.evidence_ids for claim in result.claims] == [["e1"], ["e2"]]
    assert result.verified
    wrong_refs = verify_answer_against_evidence("北区距离为500m[2]，南区距离为300米[1]。", [north, south])
    assert not wrong_refs.verified


def test_target_table_required_not_prefix_and_explicit_columns_and_rows():
    cited = make_citation(
        "表20 概况\n| 区域 | 覆盖率 | 样本人数 |\n| --- | --- | --- |\n| 北区 | 88% | 75 |\n"
        "表2 调查结果\n| 区域 | 覆盖率 | 样本人数 |\n| --- | --- | --- |\n| 北区 | 62% | 50 |\n| 南区 | 70% | 5 |",
        document_version="revision-3",
    )
    plan = build_query_plan("表2中北区和南区的样本人数分别是多少？")
    bundle = select_evidence(plan, [cited])
    assert [(item.table, item.row, item.column, item.quote) for item in bundle.evidence] == [
        ("表2", "北区", "样本人数", "50"), ("表2", "南区", "样本人数", "5"),
    ]
    assert {item.document_version for item in bundle.evidence} == {"revision-3"}
    result = verify_answer_against_evidence("北区样本人数为50，南区样本人数为5[1]。", bundle.citations, bundle=bundle)
    assert result.verified
    assert [claim.evidence_ids for claim in result.claims] == [["e1"], ["e1-2"]]
    for wrong in ("北区样本人数为75[1]", "北区样本人数为62%[1]", "北区样本人数为5，南区人数为50[1]"):
        assert not verify_answer_against_evidence(wrong, bundle.citations, bundle=bundle).verified

    only_wrong_table = make_citation(cited.snippet.split("表2 调查结果")[0])
    other_bundle = select_evidence(plan, [only_wrong_table])
    assert "表2" in other_bundle.missing_slots
    assert not any(item.row for item in other_bundle.evidence)


def test_table_metadata_and_unit_are_used_and_missing_column_is_flagged():
    cited = make_citation(
        "| 站点 | 距离（米） | 人数 |\n| --- | --- | --- |\n| 林湾站 | 50 | 4 |", figure_label="表3",
    )
    bundle = select_evidence(build_query_plan("表3中林湾站的距离是多少？"), [cited])
    assert bundle.evidence[0].column == "距离（米）"
    assert verify_answer_against_evidence("林湾站的距离为50米[1]。", bundle.citations, bundle=bundle).verified
    unknown = select_evidence(build_query_plan("表3中林湾站的费用是多少？"), [cited])
    assert "表3目标行列未定位" in unknown.missing_slots
    assert unknown.evidence[0].column is None


def test_empty_and_uncited_answers_report_issues():
    result = verify_answer_against_evidence("结论是12人。", [])
    assert set(result.issues) == {"missing_citations", "uncited_numeric_claim:12人"}
    assert result.answer_status == "insufficient" and not result.verified


def test_bare_four_digit_count_is_checked_as_a_number():
    cited = make_citation("2026年调查的样本数为2024。")
    result = verify_answer_against_evidence("2026年调查的样本数为2025[1]。", [cited])
    assert result.issues == ["unsupported_number:2025"]


def test_extracts_only_is_controlled_by_caller_and_not_answer_text():
    cited = make_citation("样本人数为50。")
    answer = "LLM_API_KEY。样本人数为5[1]。"
    generated = verify_answer_against_evidence(answer, [cited])
    extracts = verify_answer_against_evidence(answer, [cited], is_extracts_only=True)
    assert generated.answer_status == "partial" and generated.issues == ["unsupported_number:5"]
    assert extracts.answer_status == "extracts_only"


def test_rewrite_preserves_area_time_bounds_and_conditional_query():
    original = "周末北区有声屏障时距离上限是多少？"
    rewritten = "周末南区距离下限是多少？"
    assert original in guard_rewrite_constraints(original, rewritten)
    assert ("表", "3-2") in build_query_plan("表３—２记录了什么？").exact_refs

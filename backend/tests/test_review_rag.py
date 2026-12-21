import json

import pytest

from scripts.review_rag import prepare_review, summarize_review


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def review_files(tmp_path):
    def case(case_id, status, answer):
        return {
            "case_id": case_id, "question": f"合成问题 {case_id}", "target_status": status,
            "answer": answer, "judge": {"score": 0.73}, "answer_status": "partial",
            "ground_truth_answer": "HIDDEN STANDARD ANSWER", "recall_at_10": 0.8,
            "cited_spans": [{"document_title": "测试资料", "document_version": "v4", "snippet": "合成引文", "score": 0.5}],
        }

    report = {"summary": {"model": "HIDDEN MODEL"}, "cases": [
        case("answer", "answer", "数字为 3[1]。[1, 9]。"),
        case("partial", "partial", "资料不足。"),
        case("refuse", "insufficient", "没有足够证据。"),
        case("missing", "answer", "数字为 7[1]。"),
    ]}
    output = tmp_path / "review"
    prepare_review(report, output)
    return output, _read(output / "manifest.private.json"), _read(output / "ratings.json")


def test_review_pack_hides_run_labels_scores_and_answers_but_preserves_source_context(review_files):
    output, manifest, ratings = review_files
    public_text = (output / "blind.json").read_text(encoding="utf-8")
    template_text = (output / "ratings.json").read_text(encoding="utf-8")
    for hidden in ("HIDDEN MODEL", "HIDDEN STANDARD ANSWER", "case_id", "recall_at_10", "target_status", "answer_status", '"score"'):
        assert hidden not in public_text
        assert hidden not in template_text
    info = json.loads(public_text)["cases"]
    assert all(row["citations"] == [{
        "index": 1, "document_title": "测试资料", "document_version": "v4", "snippet": "合成引文",
    }] for row in info)
    assert {row["review_id"] for row in manifest["cases"]} == {row["review_id"] for row in info}
    assert all(row["grounded_correct"] is None for row in ratings["ratings"])


def test_summary_uses_applicable_reviewed_units_and_counts_missing_cases(review_files):
    _, manifest, ratings = review_files
    by_case_id = {item["review_id"]: item["case_id"] for item in manifest["cases"]}
    follow = {by_case_id[row["review_id"]]: row for row in ratings["ratings"]}
    follow["answer"].update({"grounded_correct": True, "refused": False, "citation_support": {"1": True, "9": False}})
    follow["partial"]["refused"] = True
    follow["refuse"]["refused"] = True
    ratings["ratings"].remove(follow["missing"])
    observed = summarize_review(manifest, ratings)
    assert observed["grounded_correctness"] == {"passed": 1, "assessed": 2, "missing": 1, "rate": 0.5}
    assert observed["citation_support"] == {"passed": 1, "assessed": 2, "missing": 1, "rate": 0.5}
    assert observed["correct_refusal"] == {"passed": 1, "assessed": 1, "missing": 0, "rate": 1}
    assert observed["false_refusal"] == {"passed": 1, "assessed": 2, "missing": 1, "rate": 0.5}
    assert observed["missing_review"] == {"cases": 1, "review_ids": [follow["missing"]["review_id"]], "rate": 0.25}


@pytest.mark.parametrize("mutation,error", [
    (lambda doc: doc.update(pack_id="other-run"), "pack_id"),
    (lambda doc: doc["ratings"][0].update(review_id="unknown"), "unknown or duplicate"),
    (lambda doc: doc["ratings"].append(doc["ratings"][0]), "unknown or duplicate"),
    (lambda doc: doc["ratings"][0].update(refused=1), "true, false, or null"),
    (lambda doc: doc["ratings"][0].update(citation_support={"17": True}), "unknown citation"),
    (lambda doc: doc["ratings"][0].update(grounded_correct=True, refused=True), "both a refusal"),
    (lambda doc: doc["ratings"][0].update(accuracy=0.8), "unknown rating field"),
])
def test_invalid_rating_is_rejected(review_files, mutation, error):
    _, manifest, ratings = review_files
    mutation(ratings)
    with pytest.raises(ValueError, match=error):
        summarize_review(manifest, ratings)


def test_unreviewed_rates_have_no_denominator(review_files):
    _, manifest, ratings = review_files
    observed = summarize_review(manifest, ratings)
    assert observed["false_refusal"] == {"passed": 0, "assessed": 0, "missing": 3, "rate": None}
    assert observed["missing_review"]["cases"] == 4

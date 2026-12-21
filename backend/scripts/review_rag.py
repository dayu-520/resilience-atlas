"""Prepare and summarize a local, blind RAG review from evaluate_rag JSON."""
from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from uuid import uuid4


_REFERENCE = re.compile(r"\[(\d{1,8}(?:\s*[,，]\s*\d{1,8})*)\]")
_SOURCE_FIELDS = ("document_title", "document_version", "section_title", "page_number", "snippet")
_TARGETS = {"answer", "partial", "insufficient"}


def _referenced_indices(answer: str) -> list[int]:
    return sorted({int(value) for group in _REFERENCE.findall(answer) for value in re.split(r"[,，]", group)})


def _rows(document: dict, name: str) -> list[dict]:
    rows = document.get(name)
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"{name} must be an array of objects")
    return rows


def _read_json(path: Path) -> dict:
    def reject_duplicate_keys(items: list[tuple[str, object]]) -> dict:
        result = dict(items)
        if len(result) != len(items):
            raise ValueError(f"duplicate JSON key in {path}")
        return result

    value = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=reject_duplicate_keys)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _write_json(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as output:
        json.dump(data, output, ensure_ascii=False, indent=2)
        output.write("\n")


def prepare_review(report: dict, output_dir: Path) -> None:
    """Create the reviewer files and a separate coordinator-only manifest."""
    cases = _rows(report, "cases")
    if not cases:
        raise ValueError("evaluation has no cases")

    public_cases = []
    private_cases = []
    ratings = []
    seen = set()
    shuffled = list(cases)
    random.SystemRandom().shuffle(shuffled)
    for case in shuffled:
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or not case_id or case_id in seen:
            raise ValueError("evaluation case_id must be nonempty and unique")
        seen.add(case_id)
        target = case.get("target_status")
        if not isinstance(target, str) or target not in _TARGETS:
            raise ValueError(f"invalid target_status in {case_id}")
        question, answer = case.get("question"), case.get("answer")
        if not isinstance(question, str) or not question.strip() or not isinstance(answer, str):
            raise ValueError(f"missing question or answer text in {case_id}")
        sources = _rows(case, "cited_spans")
        if not all(isinstance(source.get("snippet"), str) for source in sources):
            raise ValueError(f"citation missing snippet in {case_id}")

        review_id = uuid4().hex
        used_indices = _referenced_indices(answer)
        public_cases.append({
            "review_id": review_id,
            "question": question,
            "answer": answer,
            "citations": [
                {"index": index, **{
                    field: source[field] for field in _SOURCE_FIELDS
                    if isinstance(source.get(field), str) or (field == "page_number" and type(source.get(field)) is int)
                }}
                for index, source in enumerate(sources, start=1)
            ],
        })
        private_cases.append({
            "review_id": review_id,
            "case_id": case_id,
            "target_status": target,
            "citation_count": len(sources),
            "used_indices": used_indices,
        })
        ratings.append({
            "review_id": review_id,
            "grounded_correct": None,
            "refused": None,
            "citation_support": {str(index): None for index in used_indices},
        })

    pack = {"pack_id": uuid4().hex}
    output_dir.mkdir()
    _write_json(output_dir / "blind.json", {**pack, "cases": public_cases})
    _write_json(output_dir / "ratings.json", {**pack, "ratings": ratings})
    _write_json(output_dir / "manifest.private.json", {**pack, "cases": private_cases})


def _boolean_or_blank(value: object, field: str) -> bool | None:
    if value is not None and type(value) is not bool:
        raise ValueError(f"{field} must be true, false, or null")
    return value


def _rate(values: list[bool | None]) -> dict:
    assessed = sum(value is not None for value in values)
    passed = sum(value is True for value in values)
    return {"passed": passed, "assessed": assessed, "missing": len(values) - assessed,
            "rate": passed / assessed if assessed else None}


def summarize_review(manifest: dict, ratings_document: dict) -> dict:
    """Count only applicable assessments and retain missing counts for every denominator."""
    pack_id = manifest.get("pack_id")
    if not isinstance(pack_id, str) or not pack_id or pack_id != ratings_document.get("pack_id"):
        raise ValueError("ratings pack_id does not match the manifest")
    cases: dict[str, dict] = {}
    for case in _rows(manifest, "cases"):
        review_id = case.get("review_id")
        target = case.get("target_status")
        indices = case.get("used_indices")
        count = case.get("citation_count")
        if (not isinstance(review_id, str) or not review_id or review_id in cases
                or not isinstance(target, str) or target not in _TARGETS
                or not isinstance(indices, list) or any(type(index) is not int or index < 0 for index in indices)
                or len(set(indices)) != len(indices) or type(count) is not int or count < 0):
            raise ValueError("invalid private manifest case")
        cases[review_id] = case
    if not cases:
        raise ValueError("private manifest has no cases")

    ratings = {}
    for row in _rows(ratings_document, "ratings"):
        review_id = row.get("review_id")
        if not isinstance(review_id, str) or review_id not in cases or review_id in ratings:
            raise ValueError("unknown or duplicate review_id in ratings")
        if row.keys() - {"review_id", "grounded_correct", "refused", "citation_support"}:
            raise ValueError(f"unknown rating field for {review_id}")
        ratings[review_id] = row

    grounded = []
    citations = []
    refusals = []
    false_refusals = []
    missing_ids = []
    for review_id, case in cases.items():
        row = ratings.get(review_id, {})
        correct = _boolean_or_blank(row.get("grounded_correct"), "grounded_correct")
        refused = _boolean_or_blank(row.get("refused"), "refused")
        no_answer = case["target_status"] == "insufficient"
        if refused and correct:
            raise ValueError(f"{review_id} records both a refusal and a grounded answer")
        all_indices = case["used_indices"]
        if correct and not any(1 <= index <= case["citation_count"] for index in all_indices):
            raise ValueError(f"{review_id} records a grounded answer without a valid citation")
        support = row.get("citation_support", {})
        if not isinstance(support, dict) or support.keys() - {str(index) for index in all_indices}:
            raise ValueError(f"unknown citation rating for {review_id}")
        citation_scores = []
        for index in all_indices:
            rating = _boolean_or_blank(support.get(str(index)), "citation_support")
            if rating and not 1 <= index <= case["citation_count"]:
                raise ValueError(f"{review_id} marks a nonexistent citation as supported")
            citation_scores.append(rating)
        citations.extend(citation_scores)

        if no_answer:
            refusals.append(refused)
        else:
            correct = False if refused else correct
            grounded.append(correct)
            false_refusals.append(refused)
        if refused is None or (not no_answer and correct is None) or None in citation_scores:
            missing_ids.append(review_id)

    return {
        "pack_id": pack_id,
        "cases": len(cases),
        "grounded_correctness": _rate(grounded),
        "citation_support": _rate(citations),
        "correct_refusal": _rate(refusals),
        "false_refusal": _rate(false_refusals),
        "missing_review": {"cases": len(missing_ids), "rate": len(missing_ids) / len(cases), "review_ids": missing_ids},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("report", type=Path)
    prepare.add_argument("output_dir", type=Path)
    summarize = commands.add_parser("summarize")
    summarize.add_argument("manifest", type=Path)
    summarize.add_argument("ratings", type=Path)
    summarize.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            prepare_review(_read_json(args.report), args.output_dir)
        else:
            summary = summarize_review(_read_json(args.manifest), _read_json(args.ratings))
            if args.output:
                _write_json(args.output, summary)
            else:
                print(json.dumps(summary, ensure_ascii=False, indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()

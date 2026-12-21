"""Compare normalized Markdown with original PDFs (live workspace OR local tableaudit mirror). Read only, offline."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import uuid
from collections import Counter
from pathlib import Path

import pymupdf
from sqlalchemy import select

from app.database import SessionLocal
from app.models import Document, DocumentChunk
from app.services.markdown_tables import split_markdown_table_row, unescape_markdown_table_cell
from app.services.pdf_tables import extract_pdf_tables
from app.storage import get_storage

_PAGE = re.compile(r"(?m)^<!--\s*page:\s*(\d+)\s*-->[ \t]*$")
_GRID = re.compile(
    r"(?m)^(?:(?P<caption>(?:续\s*)?(?:附?表|Table)[^\n]{1,150})\n(?:[ \t]*\n)*)?"
    r"(?P<body>\|[^\n]+\n\|[ :|\t-]+\n(?:^\|[^\n]+(?:\n|$))+)",
    re.I,
)
_CAPTION = re.compile(
    r"^(?:续\s*)?(?:附?表|Table\s+)\s*(?:[A-Z][.-]?)?\d+(?:[.-]\d+)*\s*(?!中|所示|可见|所列)",
    re.I,
)


def compact(s: str) -> str:
    return "".join(s.split())


def _ordered_subsequence(needles: list[str], haystack: list[str]) -> bool:
    """Verify every nonempty old cell appears in order across the new row's columns (catches swapped columns)."""
    pos = 0
    for needle in needles:
        found = False
        while pos < len(haystack):
            if needle in haystack[pos]:
                found = True
                break
            pos += 1
        if not found:
            return False
    return True


def compare_page(page, old: str) -> tuple[dict, str]:
    """Only propose replacements with matching captions, physical rows, ordered cell alignment, and source text."""
    previous = list(_GRID.finditer(old))
    native = page.get_text("text")
    current = extract_pdf_tables(page)
    record = {
        "page": page.number + 1,
        "old": len(previous),
        "detected": len(current),
        "issues": [],
        "merged": sum(any(c.column_span > 1 or c.row_span > 1 for c in t.cells) for t in current),
        "methods": [getattr(t, "method", "ruled") for t in current],
        "labels": [t.label for t in current],
        "captions": [t.caption for t in current],
        "quality_issues": [list(t.quality_issues) for t in current if t.quality_issues],
    }
    issues = record["issues"]
    if len(compact(native)) < 20 and page.get_images():
        issues.append("image_page")
    if len(previous) != len(current):
        issues.append("table_count_changed")
    if not current and any(_CAPTION.match(line.strip()) and len(line) < 64 for line in native.splitlines()):
        issues.append("possible_missing_grid")
    if issues or not current:
        return record, old
    updated = old
    for match, table in reversed(list(zip(previous, current, strict=True))):
        caption = match["caption"] or ""
        if not caption or (
            compact(caption) != compact(table.caption or "")
            and not (table.label and table.label in compact(caption))
        ):
            issues.append("caption_unresolved")
            continue
        fresh = table.to_markdown()
        if "待核" in fresh or getattr(table, "quality_issues", ()):
            issues.append("uncertain_cells")
            continue
        if old.startswith(fresh, match.start()):
            continue
        original_rows = match["body"].strip().splitlines()
        expected_rows = len(original_rows) - 1 - len(table.header_rows) - len(table.notes)
        if expected_rows != len(table.rows):
            issues.append("row_count_changed")
            continue
        old_cells = [
            compact(unescape_markdown_table_cell(cell))
            for line in original_rows
            if "---" not in line
            for cell in (split_markdown_table_row(line) or [])
            if cell.strip()
        ]
        new_body = compact(fresh)
        if any(value not in new_body for value in old_cells):
            issues.append("source_text_changed")
            continue
        first_data = len(table.header_rows) + 1
        for old_line, new_row in zip(original_rows[first_data : first_data + len(table.rows)], table.rows, strict=True):
            before = [
                compact(unescape_markdown_table_cell(c))
                for c in (split_markdown_table_row(old_line) or [])
                if c.strip()
            ]
            after_cols = [compact(c) for c in new_row]
            if not _ordered_subsequence(before, after_cols):
                issues.append("row_alignment_changed")
                break
        updated = updated[: match.start()] + fresh + "\n" + updated[match.end() :]
    return record, old if issues else updated


def audit_document(source: bytes, markdown: str, counts: Counter) -> dict:
    markers = list(_PAGE.finditer(markdown))
    parts = {
        int(m[1]): markdown[m.end() : markers[i + 1].start() if i + 1 < len(markers) else None]
        for i, m in enumerate(markers)
    }
    pages = []
    with pymupdf.open(stream=source, filetype="pdf") as pdf:
        for page in pdf:
            p = page.number + 1
            old = parts.get(p, "")
            record, revised = compare_page(page, old)
            if record["old"] != counts[p]:
                record["issues"].append("chunk_count_differs")
            record["indexed"] = counts[p]
            record["eligible"] = not record["issues"] and revised != old
            if record["eligible"]:
                record["digest"] = hashlib.sha256(revised.encode()).hexdigest()
            pages.append(record)
    return {"pages": pages}


def summarize_report(report: list[dict]) -> dict:
    pages = [p for doc in report for p in doc.get("pages", [])]
    totals = {key: sum(p.get(key, 0) for p in pages) for key in ["indexed", "old", "detected", "merged", "eligible"]}
    methods = Counter(m for p in pages for m in p.get("methods", []))
    issues = Counter(issue for p in pages for issue in p.get("issues", []))
    return {
        "documents": len(report),
        "pages": len(pages),
        "totals": totals,
        "methods": dict(methods),
        "issues": dict(issues),
    }


def diff_reports(baseline: list[dict], candidate: list[dict]) -> dict:
    base_by_doc = {d["document_id"]: d for d in baseline}
    cand_by_doc = {d["document_id"]: d for d in candidate}
    gained_tables: list[dict] = []
    lost_tables: list[dict] = []
    fixed_issues: Counter[str] = Counter()
    new_issues: Counter[str] = Counter()
    for doc_id, c_doc in cand_by_doc.items():
        b_doc = base_by_doc.get(doc_id)
        if not b_doc:
            continue
        b_pages = {p["page"]: p for p in b_doc.get("pages", [])}
        for cp in c_doc.get("pages", []):
            bp = b_pages.get(cp["page"])
            if not bp:
                continue
            delta = cp["detected"] - bp["detected"]
            if delta > 0:
                gained_tables.append(
                    {
                        "document_id": doc_id,
                        "title": c_doc["title"],
                        "page": cp["page"],
                        "before": bp["detected"],
                        "after": cp["detected"],
                        "methods": cp.get("methods", []),
                        "captions": cp.get("captions", []),
                    }
                )
            elif delta < 0:
                lost_tables.append(
                    {
                        "document_id": doc_id,
                        "title": c_doc["title"],
                        "page": cp["page"],
                        "before": bp["detected"],
                        "after": cp["detected"],
                    }
                )
            b_iss = set(bp.get("issues", []))
            c_iss = set(cp.get("issues", []))
            for iss in b_iss - c_iss:
                fixed_issues[iss] += 1
            for iss in c_iss - b_iss:
                new_issues[iss] += 1
    return {
        "baseline_summary": summarize_report(baseline),
        "candidate_summary": summarize_report(candidate),
        "gained_table_pages": len(gained_tables),
        "lost_table_pages": len(lost_tables),
        "gained_examples": gained_tables[:25],
        "lost_examples": lost_tables[:25],
        "fixed_issues": dict(fixed_issues),
        "new_issues": dict(new_issues),
    }


def audit_local(local_dir: Path, output: Path, baseline_path: Path | None = None) -> list[dict]:
    manifest = json.loads((local_dir / "manifest.json").read_text(encoding="utf-8"))
    baseline_counts: dict[str, Counter[int]] = {}
    if baseline_path and baseline_path.exists():
        base_data = json.loads(baseline_path.read_text(encoding="utf-8"))
        for doc_row in base_data:
            c: Counter[int] = Counter()
            for p in doc_row.get("pages", []):
                if p.get("indexed"):
                    c[int(p["page"])] = int(p["indexed"])
            baseline_counts[doc_row["document_id"]] = c

    report: list[dict] = []
    for meta in manifest:
        idx = meta["idx"]
        pdf_path = local_dir / f"{idx}.pdf"
        md_path = local_dir / f"{idx}.old.md"
        counts = baseline_counts.get(meta["id"], Counter())
        row = {
            "idx": idx,
            "document_id": meta["id"],
            "title": meta["title"],
            "revision": meta.get("index_revision", 1),
        }
        try:
            source = pdf_path.read_bytes()
            md = md_path.read_text(encoding="utf-8")
            row.update(audit_document(source, md, counts))
        except Exception as exc:
            row["error"] = f"{type(exc).__name__}: {exc}"
        report.append(row)
        print(f"{len(report)}/{len(manifest)} [{idx}] {meta['title'][:36]} -> {row.get('error', 'ok')}", flush=True)

    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = summarize_report(report)
    print("SUMMARY:", json.dumps(summary, ensure_ascii=False))
    if baseline_path and baseline_path.exists():
        base_data = json.loads(baseline_path.read_text(encoding="utf-8"))
        diff = diff_reports(base_data, report)
        diff_path = output.with_name(output.stem + "-diff.json")
        diff_path.write_text(json.dumps(diff, ensure_ascii=False, indent=2), encoding="utf-8")
        print("DIFF:", json.dumps({k: v for k, v in diff.items() if not k.endswith("_examples")}, ensure_ascii=False))
    return report


async def audit(workspace: uuid.UUID, output: Path, baseline_path: Path | None = None) -> None:
    storage = get_storage()
    report = []
    async with SessionLocal() as db:
        docs = (
            await db.scalars(
                select(Document)
                .where(
                    Document.workspace_id == workspace,
                    Document.status == "ready",
                    Document.source_filename.ilike("%.pdf"),
                )
                .order_by(Document.title, Document.id)
            )
        ).all()
        for doc in docs:
            counts = Counter(
                (
                    await db.scalars(
                        select(DocumentChunk.page_number).where(
                            DocumentChunk.document_id == doc.id,
                            DocumentChunk.chunk_level == "child",
                            DocumentChunk.chunk_kind == "table",
                        )
                    )
                ).all()
            )
            row = {"document_id": str(doc.id), "title": doc.title, "revision": doc.index_revision}
            try:
                source = storage.get_bytes(doc.source_key)
                md = storage.get_bytes(doc.markdown_key).decode()
                row.update(audit_document(source, md, counts))
            except Exception as exc:
                row["error"] = type(exc).__name__
            report.append(row)
            output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(len(report), "/", len(docs), doc.id, row.get("error", "ok"), flush=True)
    summary = summarize_report(report)
    print("SUMMARY:", json.dumps(summary, ensure_ascii=False))
    if baseline_path and baseline_path.exists():
        base_data = json.loads(baseline_path.read_text(encoding="utf-8"))
        diff = diff_reports(base_data, report)
        diff_path = output.with_name(output.stem + "-diff.json")
        diff_path.write_text(json.dumps(diff, ensure_ascii=False, indent=2), encoding="utf-8")
        print("DIFF:", json.dumps({k: v for k, v in diff.items() if not k.endswith("_examples")}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=uuid.UUID, default=None)
    parser.add_argument("--local-dir", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.local_dir is not None:
        audit_local(args.local_dir, args.output, args.baseline)
    elif args.workspace is not None:
        asyncio.run(audit(args.workspace, args.output, args.baseline))
    else:
        raise SystemExit("Provide either --workspace <UUID> or --local-dir <path>")

"""Offline checks on synthetic evaluation documents. No external services."""
import json
import uuid
from pathlib import Path

from app.rag.graph import grade_node
from app.rag.lexical import score_lexical_chunks
from app.schemas import LiteratureCitation
from app.services.markdown_converter import chunk_standard_markdown, convert_to_standard_markdown

ROOT = Path(__file__).resolve().parents[2] / "examples" / "evaluation"


def inspect_retrieval():
    docs = {}
    for key in ("A", "B"):
        path = ROOT / f"study-{key}.md"
        converted = convert_to_standard_markdown(path.name, path.read_bytes())
        chunks = chunk_standard_markdown(converted.markdown, doc_type=converted.detected_doc_type)
        docs[key] = [c for c in chunks if c.chunk_level == "child"]
        assert docs[key], path
    cases = (ROOT / "questions.jsonl").read_text(encoding="utf8").splitlines()
    for row in map(json.loads, cases):
        pool = [(key, c) for key in row["scope"] for c in docs[key]]
        ranked = score_lexical_chunks(row["question"], pool, text_getter=lambda pair: pair[1].content)
        hits = [
            LiteratureCitation(
                chunk_id=uuid.uuid4(), document_id=uuid.uuid5(uuid.NAMESPACE_URL, key),
                document_title=key, section_title=c.section_title,
                snippet=c.content, score=score, figure_label=c.figure_label,
            )
            for (key, c), score in ranked[:5]
        ]
        graded = grade_node({"question": row["question"], "candidates": hits})
        selected = graded["citations"]
        contents = " ".join(c.snippet for c in selected)
        missed = [v for v in row["expected_meaning"] if any(d.isdigit() for d in v) and v not in contents]
        sources = sorted({c.document_title for c in selected})
        print(row["id"], "target", row["status"], "docs", sources, "missing numeric strings", missed)
    print("Lexical diagnostic only. No history rewrite, vector search, rerank or answer scoring.")


if __name__ == "__main__":
    inspect_retrieval()

import asyncio
import uuid
from types import SimpleNamespace

import pytest

from app.rag.evaluation import compute_span_rank_metrics
from app.rag.graph import (
    citation_check_node,
    prepare_literature_qa,
    rewrite_followup_query,
    run_rag,
)
from app.rag.scope import (
    ResolvedScope,
    compute_document_version_tag,
    filter_authorized_history,
    history_payload,
)
from app.schemas import LiteratureCitation
from app.telemetry import measure, metrics_snapshot, record_call
from scripts.evaluate_rag import ROOT, evaluate_cases


class Generator:
    is_configured = True

    def __init__(self, answer):
        self.answer = answer
        self.calls = 0

    async def complete(self, *args, **kwargs):
        self.calls += 1
        return SimpleNamespace(content=self.answer)


@pytest.mark.parametrize(
    "question, expected",
    [
        ("请根据模拟乙回答北区工作日覆盖率。", "insufficient"),
        ("北区工作日覆盖率是多少？", "partial"),
    ],
)
async def test_stream_and_answer_share_decision_and_evidence(question, expected):
    client = Generator("北区工作日覆盖率是82%[1]。")
    cit = LiteratureCitation(
        document_id=uuid.uuid4(),
        chunk_id=uuid.uuid4(),
        document_version="fixture-v2",
        document_title="模拟甲",
        snippet="北区工作日覆盖率为62%。",
        score=0.9,
    )

    async def search(*args, **kwargs):
        return [cit], "lexical"

    args = {
        "db": None,
        "workspace_id": uuid.uuid4(),
        "question": question,
        "llm_client": client,
        "search_fn": search,
    }
    result = await run_rag(**args, mode="answer")
    prepared = await prepare_literature_qa(**args)
    checked = citation_check_node(
        {
            "answer": prepared.fallback_answer or client.answer,
            "citations": prepared.citations,
            "evidence_bundle": prepared.evidence_bundle,
            "answer_status": prepared.answer_status,
        }
    )
    assert result.answer_status == checked["answer_status"] == expected
    assert result.citation_issues == checked["citation_issues"]
    assert result.missing_slots == checked["missing_slots"]
    assert result.evidence == checked["evidence"]
    if expected == "insufficient":
        assert not prepared.messages and prepared.fallback_answer == result.answer
        assert client.calls == 0 and not prepared.citations
    else:
        assert result.evidence[0]["document_version"] == "fixture-v2"
        assert result.citation_issues and client.calls == 1


async def test_followup_does_not_lose_table_or_override_new_target():
    client = Generator("错误的改写")
    history = [{"role": "user", "content": "《云湾设施指南》2025年表4.1-1的地面面积是多少？"}]
    query = await rewrite_followup_query("那高架场地面积分别是多少？", history, client)
    assert all(term in query for term in ("《云湾设施指南》", "表4.1-1", "2025", "高架"))
    query = await rewrite_followup_query("《新规》表3呢？", history, client)
    assert query == "《新规》表3呢？" and client.calls == 0


def test_equal_size_reindex_invalidates_history():
    doc = SimpleNamespace(
        id=uuid.uuid4(),
        doc_type="report",
        chunk_count=3,
        source_key="same",
        markdown_key="same",
        index_revision=1,
    )
    did = str(doc.id)
    scope = ResolvedScope(
        uuid.uuid4(), None, "selected", [doc.id], [doc.id], {did: compute_document_version_tag(doc)}
    )
    snap = scope.to_snapshot()
    msg = SimpleNamespace(
        scope_snapshot=snap,
        content="旧原文",
        rewritten_query="旧改写",
        role="assistant",
        answer_status="answer",
        verification={},
        citations=[{"document_id": did}],
        graph_context={"summary_text": "旧摘要"},
        evidence=[{"document_id": did}],
    )
    assert history_payload(msg, scope, set())["content"] == msg.content
    doc.index_revision += 1
    scope.doc_versions[did] = compute_document_version_tag(doc)
    masked = history_payload(msg, scope, set())
    assert not masked["citations"] and not masked["graph_context"] and not masked["evidence"]
    assert "旧" not in str(masked)
    assert not filter_authorized_history(
        [vars(msg)], current_scope_snapshot=scope.to_snapshot(), visible_doc_ids=[doc.id]
    )


async def test_separate_trace_contexts_and_unmapped_denominators():
    async def trace(n):
        with measure("unit") as t:
            for _ in range(n):
                record_call("llm")
                await asyncio.sleep(0)
            t.status = "answer"
            return t.counts["calls_llm"]

    assert await asyncio.gather(trace(1), trace(3)) == [1, 3]
    assert metrics_snapshot()["channels"]["unit"]["counts"]["calls_llm"] == 4
    assert compute_span_rank_metrics(["c"], {"found": ["c"], "missing": []})["recall_at_10"] == 0.5


async def test_additional_corpus_refusals_and_scope_switches():
    report = await evaluate_cases(questions_path=ROOT / "phase2.jsonl")
    assert report["summary"]["recall_scored_cases"] == 15
    assert report["summary"]["scope_violations"] == 0
    for row in report["cases"]:
        if row["target_status"] == "insufficient":
            assert row["answer_status"] == "insufficient"
        else:
            assert row["recall_at_10"] == 1.0
            assert row["answer_status"] != "insufficient"

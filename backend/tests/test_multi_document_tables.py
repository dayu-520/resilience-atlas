"""Source table selection uses only synthetic documents and local test infrastructure."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import update

from app.models import DocumentChunk
from app.rag import fusion
from app.rag.evidence import select_evidence
from app.rag.graph import grade_node, retrieve_node, route_node
from app.rag.query_plan import build_query_plan, retrieval_topic, wants_tables
from app.schemas import LiteratureCitation
from app.telemetry import measure

pytest_plugins = ["tests.test_indexed_retrieval"]

QUESTION = "对比《公交场站管理指引（试行）》和《公交通行与换乘标准》对中心站停车位数量的规定，请分别给出表号、原文和出处。"


def test_source_names_with_conjunctions_and_request_for_original_text():
    plan = build_query_plan(QUESTION)
    assert plan.subqueries == [
        QUESTION,
        "《公交场站管理指引（试行）》 中心站停车位数量",
        "《公交通行与换乘标准》 中心站停车位数量",
    ]
    assert retrieval_topic("比较《甲》和《乙》的表3-1中北区距离") == "表3-1中北区距离"
    assert wants_tables(QUESTION)
    assert not wants_tables("请用表格展示两份报告的结论")
    assert wants_tables("表格中的里程分别是多少？")


def test_complete_source_table_and_footnotes():
    body = "表6-2 站点\n|区域|里程|\n|---|---|\n" + "|乙站|5公里|\n" * 250 + "注：不含支线。"
    assert len(body) > 2200
    assert fusion._build_snippet(body) == body


def test_original_rows_keep_counterexamples_and_missing_data_notes():
    plan = build_query_plan(QUESTION)
    candidates = []
    for name in plan.target_docs:
        doc_id = uuid.uuid4()
        for snippet in (
            "表5 车位配置\n|车站|停车位数量|\n|---|---|\n|中心站|18|",
            "中心站停车位至少18个。",
            "目录：中心站停车位及配套。",
            "中心站停车位另有规定，特殊工况未给出停车位数量。",
        ):
            candidates.append(
                LiteratureCitation(
                    document_id=doc_id,
                    chunk_id=uuid.uuid4(),
                    document_title=name,
                    snippet=snippet,
                    score=1.0,
                )
            )
    result = select_evidence(plan, candidates)
    assert sum("未给出" in c.snippet for c in result.citations) == 2
    assert all("目录" not in c.snippet for c in result.citations)


def test_target_row_beats_references_and_repeated_header_fragments():
    one, two = uuid.uuid4(), uuid.uuid4()

    def cite(doc, snippet):
        return LiteratureCitation(
            document_id=doc,
            chunk_id=uuid.uuid4(),
            document_title=str(doc),
            snippet=snippet,
            score=1,
        )

    header = "表2 停车位配置\n| 区域 | 停车位 |\n| --- | --- |\n"
    first = cite(one, header + "| 西站 | 15 |")
    second = cite(two, header + "| 西站 | 8 |")
    plan = build_query_plan("两份文件表2中西站停车位分别是多少？")
    candidates = [cite(one, "停车位详见表2。"), cite(one, header + "| 南站 | 3 |"), first, second]
    bundle = select_evidence(plan, candidates, max_items=2)
    assert bundle.citations == [first, second]
    assert [item.quote for item in bundle.evidence] == ["15", "8"]


@pytest.mark.parametrize("explicit", [True, False])
async def test_both_sources_survive_global_cutoff_and_reranker(monkeypatch, corpus, explicit):
    db, ws, _, add = corpus
    a = add("公交场站管理指引（试行）", "### [插图索引] 中心站停车位数量 见说明。", n=85)
    b = add("公交通行与换乘标准", "### [插图索引] 中心站停车位数量 详见目录。", n=60)
    add("公交通行与换乘标准", "表2\n|中心站|停车位数量|\n|---|---|\n|甲|99|", review="pending")
    for doc, table, number in ((a, "表3.2", 12), (b, "表4-1", 18)):
        for index, kind, text in [
            (40, "table", f"{table} 站点配置\n|车站|停车位数量|\n|---|---|\n|中心站|{number}|"),
            (41, "clause", f"中心站至少{number}个停车位。"),
        ]:
            db.session.execute(
                update(DocumentChunk)
                .where(
                    DocumentChunk.document_id == doc,
                    DocumentChunk.chunk_index == index,
                )
                .values(content=text, chunk_kind=kind)
            )

    async def distract(query, passages):
        return [0.0 if "|车站|" in text or "至少" in text else 1.0 for text in passages]

    fake = AsyncMock(side_effect=distract)
    monkeypatch.setattr(fusion, "_call_external_rerank", fake)
    monkeypatch.setattr(fusion, "settings", SimpleNamespace(rerank_configured=True))
    question = QUESTION if explicit else "两份文件对中心站停车位数量如何规定？请提供表号和出处。"
    state = {"question": question, "top_k": 4}
    state.update(route_node(state))
    with measure("test_tables") as trace:
        state.update(
            await retrieve_node(
                state,
                {
                    "configurable": {
                        "db": db,
                        "workspace_id": ws,
                        "scope_doc_ids": None if explicit else [a, b],
                        "top_k": 4,
                        "embedding_client": SimpleNamespace(is_configured=False),
                    }
                },
            )
        )
    result = grade_node(state)
    assert trace.counts["retrieval_candidate_rows"] <= 30
    assert fake.await_count == 1
    assert not any("99|" in p for p in fake.await_args.args[1])
    first, second, *clauses = result["citations"]
    assert {first.document_id, second.document_id} == {a, b}
    assert {first.chunk_kind, second.chunk_kind} == {"table"}
    assert {r.document_id for r in clauses if "至少" in r.snippet} == {a, b}
    assert {item["quote"] for item in result["evidence"] if item["table"]} == {"12", "18"}

import uuid

import pytest

from app.llm import ChatCompletionResult, LLMNotConfiguredError
from app.rag import (
    RagResult,
    citation_check_node,
    route_node,
    run_rag,
)
from app.schemas import LiteratureCitation
from app.services import literature as lit_service


def _make_citation(
    title: str = "城市内涝韧性评估研究",
    score: float = 0.85,
    snippet: str = "采用水动力模型与GIS空间分析评估城市内涝韧性。",
) -> LiteratureCitation:
    return LiteratureCitation(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        document_title=title,
        authors="张三",
        year=2024,
        page_number=3,
        section_title="研究方法",
        snippet=snippet,
        score=score,
    )


class _FakeUnconfiguredLLM:
    is_configured = False

    async def complete(self, messages, tools=None, temperature=0.2):
        raise LLMNotConfiguredError("LLM_API_KEY missing")


class _FakeConfiguredLLM:
    is_configured = True

    def __init__(self, answer_text: str = "基于文献分析，城市内涝韧性评估采用水动力耦合模型 [1]。") -> None:
        self.answer_text = answer_text
        self.calls: list[list[dict[str, str]]] = []

    async def complete(self, messages, tools=None, temperature=0.2):
        self.calls.append(messages)
        if "查询扩展" in messages[0]["content"]:
            return ChatCompletionResult(
                content='["城市内涝 韧性评估", "urban flood resilience assessment"]'
            )
        if "指代消解" in messages[0]["content"]:
            return ChatCompletionResult(content="城市内涝韧性评估指标体系")
        return ChatCompletionResult(content=self.answer_text)


def test_route_node_rules() -> None:
    hybrid_res = route_node({"rewritten_query": "如何计算城市内涝韧性指数？"})
    assert hybrid_res["route"] == "hybrid"

    decompose_res = route_node({"rewritten_query": "对比分析SWMM与MIKE模型的适用场景以及优缺点"})
    assert decompose_res["route"] == "decompose"
    assert len(decompose_res["queries"]) >= 1

    kg_res = route_node({"rewritten_query": "降雨强度与地表径流之间的影响机制和关联是什么？"})
    assert kg_res["route"] == "kg"


@pytest.mark.asyncio
async def test_grade_expand_retrieve_loop_on_low_score_and_empty() -> None:
    ws_id = uuid.uuid4()
    low_hit = _make_citation(title="低相关片段", score=0.1)
    high_hit = _make_citation(
        title="Urban Flood Resilience Metrics",
        score=0.92,
        snippet="Stormwater resilience integrates drainage capacity and shelter accessibility.",
    )

    calls: list[str] = []

    async def fake_search_low_then_high(_db, _ws, query, **_kwargs):
        calls.append(query)
        if "urban flood" in query.lower() or len(calls) > 1:
            return [high_hit], "hybrid"
        return [low_hit], "lexical"

    res: RagResult = await run_rag(
        None,
        ws_id,
        "城市内涝韧性评估",
        mode="evidence",
        llm_client=_FakeConfiguredLLM(),  # type: ignore[arg-type]
        search_fn=fake_search_low_then_high,
        score_threshold=0.25,
    )

    assert res.attempts == 2
    assert len(calls) >= 2
    assert res.top_score == pytest.approx(0.92)
    assert res.citations[0].chunk_id == high_hit.chunk_id
    assert res.answer == ""

    # Empty initial results should also trigger expand -> retrieve (capped at 2 attempts)
    empty_calls: list[str] = []

    async def fake_always_empty(_db, _ws, query, **_kwargs):
        empty_calls.append(query)
        return [], "lexical"

    empty_res = await run_rag(
        None,
        ws_id,
        "火星地质构造",
        mode="answer",
        llm_client=_FakeUnconfiguredLLM(),  # type: ignore[arg-type]
        search_fn=fake_always_empty,
    )
    assert empty_res.attempts == 2
    assert len(empty_calls) >= 2
    assert empty_res.citations == []
    assert "尚未检索到" in empty_res.answer


def test_citation_check_catches_out_of_range_and_missing() -> None:
    c1 = _make_citation()
    oob = citation_check_node(
        {
            "answer": "根据研究结果 [1] 以及其他文献 [99]，韧性指数提升明显。",
            "citations": [c1],
        }
    )
    assert "out_of_range_citation:[99]" in oob["citation_issues"]

    missing = citation_check_node(
        {
            "answer": "根据研究结果，韧性指数提升明显。",
            "citations": [c1],
        }
    )
    assert "missing_citations" in missing["citation_issues"]

    valid = citation_check_node(
        {
            "answer": "根据研究结果 [1]，韧性指数提升明显。",
            "citations": [c1],
        }
    )
    assert valid["citation_issues"] == []


@pytest.mark.asyncio
async def test_run_rag_answer_mode_flags_oob_citation() -> None:
    ws_id = uuid.uuid4()
    c1 = _make_citation(score=0.88)

    async def fake_search(_db, _ws, _query, **_kwargs):
        return [c1], "hybrid"

    res = await run_rag(
        None,
        ws_id,
        "如何评估城市内涝韧性？",
        mode="answer",
        llm_client=_FakeConfiguredLLM(answer_text="综合评估方法见 [1] 与 [99]。"),  # type: ignore[arg-type]
        search_fn=fake_search,
    )
    assert res.attempts == 1
    assert "out_of_range_citation:[99]" in res.citation_issues
    assert len(res.citations) == 1


def test_services_literature_backwards_compatible_exports() -> None:
    expected_symbols = [
        "DEFAULT_CHUNK_MAX_CHARS",
        "DEFAULT_CHUNK_OVERLAP_CHARS",
        "DOCUMENT_MEDIA_TYPES",
        "SUPPORTED_DOCUMENT_EXTENSIONS",
        "DocumentTooLargeError",
        "ParsedSegment",
        "ParsedDocument",
        "ChunkData",
        "PreparedLiteratureQA",
        "parse_document_bytes",
        "chunk_document_segments",
        "format_chunk_context_header",
        "tokenize_bilingual",
        "score_lexical_chunks",
        "cosine_similarity",
        "reciprocal_rank_fusion",
        "ingest_document",
        "ensure_document_markdown",
        "rechunk_document",
        "search_literature_chunks",
        "extract_deterministic_subqueries",
        "expand_academic_queries",
        "rewrite_followup_query",
        "prepare_literature_qa",
        "answer_literature_question",
        "run_rag",
    ]
    for sym in expected_symbols:
        assert hasattr(lit_service, sym), f"Missing backwards-compatible export: {sym}"


@pytest.mark.parametrize(("question", "wrong", "right"), [
    ("表2给出的参数是多少？", "表20 参数为10", "Table 2 参数为4"),
    ("图 3 展示了什么？", "表3 交通流量", "Fig. 3 路网结构"),
    ("第十二条的范围", "第十二章 第一百二十条", "第十二条 本规定适用于城区"),
    ("火星地质构造", "地球科学概览", "火星地质分区"),
])
def test_relative_rank_cannot_override_missing_terms(question, wrong, right):
    from app.rag.graph import grade_node

    bad = LiteratureCitation(
        chunk_id=uuid.uuid4(), document_id=uuid.uuid4(),
        document_title="城市规划", snippet=wrong, score=1.8,
    )
    good = LiteratureCitation(
        chunk_id=uuid.uuid4(), document_id=uuid.uuid4(),
        document_title="城市规划", snippet=right, score=1.8,
    )
    weak = grade_node({"question": question, "candidates": [bad]})
    assert weak["needs_expansion"] and not weak["citations"]
    filtered = grade_node({"question": question, "candidates": [bad, good]})
    assert filtered["citations"] == [good]

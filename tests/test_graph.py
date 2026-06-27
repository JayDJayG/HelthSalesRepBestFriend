"""Tests for the LangGraph agent graph: refusal gate, retrieval loops, reflection."""

from __future__ import annotations

from helpers import FakeLLM, FakeRetrieveTool, build_test_graph, chunk, make_settings

from medical_device_agent.models import (
    GradeDecision,
    IntentDecision,
    ReflectionDecision,
    RewriteDecision,
)


def test_refusal_gate_clinical_advice() -> None:
    llm = FakeLLM(structured_responses=[])
    retrieve_tool = FakeRetrieveTool(results_by_call=[])
    graph = build_test_graph(llm, retrieve_tool, make_settings())

    result = graph.invoke(
        {"messages": [], "query": "Should I use this catheter on my patient?"},
        config={"configurable": {"thread_id": "t1"}},
    )

    assert result["intent"] == "clinical_advice"
    assert "outside the scope" in result["final_answer"]
    assert retrieve_tool.calls == []


def test_happy_path_generates_grounded_answer() -> None:
    llm = FakeLLM(
        structured_responses=[
            IntentDecision(intent="technical_data", reason="spec lookup", sub_queries=[]),
            GradeDecision(relevant=True, confidence=0.9, missing_aspects=[]),
            ReflectionDecision(grounded=True, all_claims_cited=True, issues=[]),
        ],
        text_responses=[
            "The catheter gauge is 18G [Source: ifu.pdf, page 1, chunk abc123] [EXPLICIT]",
        ],
    )
    retrieve_tool = FakeRetrieveTool(results_by_call=[[chunk("abc123")]])
    graph = build_test_graph(llm, retrieve_tool, make_settings())

    result = graph.invoke(
        {"messages": [], "query": "What is the gauge of the catheter?"},
        config={"configurable": {"thread_id": "t2"}},
    )

    assert result["route"] == "grounded"
    assert "18G" in result["final_answer"]
    assert len(result["citations"]) == 1
    assert result["citations"][0].chunk_id == "abc123"


def test_self_correction_retries_then_succeeds() -> None:
    llm = FakeLLM(
        structured_responses=[
            IntentDecision(intent="technical_data", reason="spec lookup", sub_queries=[]),
            GradeDecision(relevant=False, confidence=0.2, missing_aspects=["working length"]),
            RewriteDecision(queries=["catheter working length mm"]),
            GradeDecision(relevant=True, confidence=0.9, missing_aspects=[]),
            ReflectionDecision(grounded=True, all_claims_cited=True, issues=[]),
        ],
        text_responses=[
            "Working length is 100mm [Source: ifu.pdf, page 2, chunk xyz789] [EXPLICIT]",
        ],
    )
    retrieve_tool = FakeRetrieveTool(results_by_call=[[], [chunk("xyz789", page=2)]])
    graph = build_test_graph(llm, retrieve_tool, make_settings())

    result = graph.invoke(
        {"messages": [], "query": "What is the working length?"},
        config={"configurable": {"thread_id": "t3"}},
    )

    assert result["retrieval_attempts"] == 2
    assert "100mm" in result["final_answer"]
    assert len(retrieve_tool.calls) == 2


def test_retrieval_exhaustion_returns_not_found() -> None:
    settings = make_settings()
    llm = FakeLLM(
        structured_responses=[
            IntentDecision(intent="technical_data", reason="spec lookup", sub_queries=[]),
            GradeDecision(relevant=False, confidence=0.1, missing_aspects=["model number"]),
            RewriteDecision(queries=["alternate query 1"]),
            GradeDecision(relevant=False, confidence=0.1, missing_aspects=["model number"]),
            RewriteDecision(queries=["alternate query 2"]),
            GradeDecision(relevant=False, confidence=0.1, missing_aspects=["model number"]),
        ],
    )
    retrieve_tool = FakeRetrieveTool(results_by_call=[[], [], []])
    graph = build_test_graph(llm, retrieve_tool, settings)

    result = graph.invoke(
        {"messages": [], "query": "What is the gauge of the FooBar-9000?"},
        config={"configurable": {"thread_id": "t4"}},
    )

    assert result["retrieval_attempts"] == settings.max_retrieval_attempts
    assert result["final_answer"].startswith("[NOT FOUND]")
    assert len(retrieve_tool.calls) == settings.max_retrieval_attempts


def test_reflection_loop_retries_then_ships() -> None:
    settings = make_settings()
    llm = FakeLLM(
        structured_responses=[
            IntentDecision(intent="technical_data", reason="spec lookup", sub_queries=[]),
            GradeDecision(relevant=True, confidence=0.9, missing_aspects=[]),
            ReflectionDecision(grounded=False, all_claims_cited=False, issues=["missing citation"]),
            ReflectionDecision(grounded=True, all_claims_cited=True, issues=[]),
        ],
        text_responses=[
            "Draft one [Source: ifu.pdf, page 1, chunk c1] [EXPLICIT]",
            "Draft two [Source: ifu.pdf, page 1, chunk c1] [EXPLICIT]",
        ],
    )
    retrieve_tool = FakeRetrieveTool(results_by_call=[[chunk("c1")]])
    graph = build_test_graph(llm, retrieve_tool, settings)

    result = graph.invoke(
        {"messages": [], "query": "What is the catheter made of?"},
        config={"configurable": {"thread_id": "t5"}},
    )

    assert result["reflection_attempts"] == 2
    assert result["final_answer"].startswith("Draft two")
    assert len(retrieve_tool.calls) == 1

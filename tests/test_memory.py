"""Tests for agent memory: checkpointer persistence, episodic write policy, and recall."""

from __future__ import annotations

from helpers import FakeLLM, FakeRetrieveTool, build_test_graph, chunk, make_settings
from langchain_core.messages import HumanMessage
from langgraph.store.memory import InMemoryStore

from medical_device_agent.agent.memory import (
    build_checkpointer,
    build_store,
    recall_episodic,
    write_episodic,
)
from medical_device_agent.models import (
    GradeDecision,
    IntentDecision,
    ReflectionDecision,
    RewriteDecision,
)


def test_checkpointer_persists_across_simulated_restart(tmp_path) -> None:
    settings = make_settings(memory_backend="sqlite", memory_db_path=tmp_path / "memory.sqlite")
    config = {"configurable": {"thread_id": "t1"}}

    checkpointer1 = build_checkpointer(settings)
    llm1 = FakeLLM(
        structured_responses=[
            IntentDecision(intent="technical_data", reason="spec lookup", sub_queries=[]),
            GradeDecision(relevant=True, confidence=0.9, missing_aspects=[]),
            ReflectionDecision(grounded=True, all_claims_cited=True, issues=[]),
        ],
        text_responses=["18G [Source: ifu.pdf, page 1, chunk c1] [EXPLICIT]"],
    )
    graph1 = build_test_graph(
        llm1,
        FakeRetrieveTool(results_by_call=[[chunk("c1")]]),
        settings,
        checkpointer=checkpointer1,
    )
    result1 = graph1.invoke(
        {"messages": [HumanMessage(content="What is the gauge?")], "query": "What is the gauge?"},
        config=config,
    )
    assert len(result1["messages"]) == 2
    checkpointer1.conn.close()

    # Simulate a process restart: fresh checkpointer reading the same SQLite file.
    checkpointer2 = build_checkpointer(settings)
    llm2 = FakeLLM(
        structured_responses=[
            IntentDecision(intent="technical_data", reason="spec lookup", sub_queries=[]),
            GradeDecision(relevant=True, confidence=0.9, missing_aspects=[]),
            ReflectionDecision(grounded=True, all_claims_cited=True, issues=[]),
        ],
        text_responses=["100mm [Source: ifu.pdf, page 2, chunk c2] [EXPLICIT]"],
    )
    graph2 = build_test_graph(
        llm2,
        FakeRetrieveTool(results_by_call=[[chunk("c2", page=2)]]),
        settings,
        checkpointer=checkpointer2,
    )
    result2 = graph2.invoke(
        {
            "messages": [HumanMessage(content="What about the working length?")],
            "query": "What about the working length?",
        },
        config=config,
    )
    checkpointer2.conn.close()

    # Both turns' messages survived the "restart" in the same thread.
    assert len(result2["messages"]) == 4


def test_episodic_write_policy_grounded_only() -> None:
    settings = make_settings()
    store = InMemoryStore()
    user_config = {"configurable": {"thread_id": "t1", "user_id": "u1"}}

    # Refusal: no episodic write.
    refuse_graph = build_test_graph(
        FakeLLM(structured_responses=[]),
        FakeRetrieveTool(results_by_call=[]),
        settings,
        store=store,
    )
    refuse_graph.invoke(
        {"messages": [], "query": "Should I use this on my patient?"}, config=user_config
    )
    assert store.search(("episodic", "u1")) == []

    # [NOT FOUND]: retrieval exhausted, no episodic write.
    not_found_graph = build_test_graph(
        FakeLLM(
            structured_responses=[
                IntentDecision(intent="technical_data", reason="spec lookup", sub_queries=[]),
                GradeDecision(relevant=False, confidence=0.1, missing_aspects=["model number"]),
                RewriteDecision(queries=["alternate query 1"]),
                GradeDecision(relevant=False, confidence=0.1, missing_aspects=["model number"]),
                RewriteDecision(queries=["alternate query 2"]),
                GradeDecision(relevant=False, confidence=0.1, missing_aspects=["model number"]),
            ]
        ),
        FakeRetrieveTool(results_by_call=[[], [], []]),
        settings,
        store=store,
    )
    not_found_graph.invoke(
        {"messages": [], "query": "What is the gauge of the FooBar-9000?"}, config=user_config
    )
    assert store.search(("episodic", "u1")) == []

    # Grounded: episodic write happens.
    grounded_graph = build_test_graph(
        FakeLLM(
            structured_responses=[
                IntentDecision(intent="technical_data", reason="spec lookup", sub_queries=[]),
                GradeDecision(relevant=True, confidence=0.9, missing_aspects=[]),
                ReflectionDecision(grounded=True, all_claims_cited=True, issues=[]),
            ],
            text_responses=["18G [Source: ifu.pdf, page 1, chunk c1] [EXPLICIT]"],
        ),
        FakeRetrieveTool(results_by_call=[[chunk("c1")]]),
        settings,
        store=store,
    )
    grounded_graph.invoke({"messages": [], "query": "What is the gauge?"}, config=user_config)

    items = store.search(("episodic", "u1"))
    assert len(items) == 1
    assert "18G" in items[0].value["text"]


def test_recall_returns_relevant_memory_for_paraphrase() -> None:
    settings = make_settings()
    store = build_store(settings)

    write_episodic(store, "u1", "What is the gauge of the CatheterX?", "The gauge is 18G.")
    write_episodic(store, "u1", "What is the shelf life of the StentY?", "36 months.")

    recalled = recall_episodic(store, "u1", "Remind me, what gauge was that catheter again?", k=2)

    assert any("18G" in memory for memory in recalled)


def test_recalled_memories_flow_into_classify_state() -> None:
    settings = make_settings()
    store = build_store(settings)
    write_episodic(store, "u1", "What is the gauge of the CatheterX?", "The gauge is 18G.")

    llm = FakeLLM(
        structured_responses=[
            IntentDecision(intent="technical_data", reason="spec lookup", sub_queries=[]),
            GradeDecision(relevant=True, confidence=0.9, missing_aspects=[]),
            ReflectionDecision(grounded=True, all_claims_cited=True, issues=[]),
        ],
        text_responses=["100mm [Source: ifu.pdf, page 2, chunk c2] [EXPLICIT]"],
    )
    graph = build_test_graph(
        llm, FakeRetrieveTool(results_by_call=[[chunk("c2", page=2)]]), settings, store=store
    )

    result = graph.invoke(
        {"messages": [], "query": "What about its working length?"},
        config={"configurable": {"thread_id": "t1", "user_id": "u1"}},
    )

    assert any("18G" in memory for memory in result["recalled_memories"])

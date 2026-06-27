"""Graph assembly for the medical device technical-data agent."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore
from langgraph.types import Checkpointer

from ..config import Settings
from ..llm import build_llm
from ..models import AgentState
from ..tools import register_tools
from .nodes import build_nodes
from .routing import make_route_after_grade, make_route_after_reflect, route_after_classify


def build_graph(
    settings: Settings,
    *,
    checkpointer: Checkpointer = None,
    store: BaseStore | None = None,
) -> CompiledStateGraph[AgentState, None, AgentState, AgentState]:
    """Assemble and compile the agent graph.

    Args:
        settings: Application settings (LLM config, retrieval/reflection caps).
        checkpointer: Optional LangGraph checkpointer for thread-scoped persistence.
        store: Optional LangGraph store for cross-thread episodic/semantic memory.
    """
    llm = build_llm(settings)
    tools = register_tools(settings)
    retrieve_tool = next(t for t in tools if t.name == "retrieve_technical_data")

    # classify_intent/format_output read/write episodic memory via the store, so
    # the graph always has one (even if no persistent store was configured).
    if store is None:
        store = InMemoryStore()

    # dict[str, Any]: mypy's StateGraph.add_node overloads don't resolve against a
    # Callable[[AgentState], dict[str, Any]] value type for a TypedDict state.
    nodes: dict[str, Any] = build_nodes(settings, llm, retrieve_tool)

    graph: StateGraph[AgentState, None, AgentState, AgentState] = StateGraph(AgentState)
    for name, fn in nodes.items():
        graph.add_node(name, fn)

    graph.add_edge(START, "classify_intent")
    graph.add_conditional_edges(
        "classify_intent", route_after_classify, ["plan_query", "refuse"]
    )
    graph.add_edge("plan_query", "retrieve")
    graph.add_edge("retrieve", "grade_documents")
    graph.add_conditional_edges(
        "grade_documents",
        make_route_after_grade(settings),
        ["generate_answer", "rewrite_query", "not_found"],
    )
    graph.add_edge("rewrite_query", "retrieve")
    graph.add_edge("not_found", "format_output")
    graph.add_edge("generate_answer", "reflect")
    graph.add_conditional_edges(
        "reflect",
        make_route_after_reflect(settings),
        ["format_output", "generate_answer"],
    )
    graph.add_edge("refuse", END)
    graph.add_edge("format_output", END)

    return graph.compile(checkpointer=checkpointer, store=store)

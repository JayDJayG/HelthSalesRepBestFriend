"""Agentic trajectory checks: routing, loop discipline, and refusal isolation.

Runs a single golden-dataset example through the compiled graph with
``stream_mode="updates"`` so the exact node sequence and final control-flow
state (``intent``, ``retrieval_attempts``, ``reflection_attempts``) can be
inspected, independent of the final answer text.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig

from ..agent import MedicalDeviceAgent
from ..config import Settings
from ..models import AgentState


@dataclass
class TrajectoryResult:
    """Per-example trajectory checks against the golden dataset."""

    question: str
    expected_intent: str
    expected_behavior: str
    observed_intent: str | None
    observed_behavior: str
    node_sequence: list[str]
    retrieval_attempts: int
    reflection_attempts: int
    intent_correct: bool
    behavior_correct: bool
    loop_discipline_ok: bool
    refusal_isolation_ok: bool


def stream_trajectory(
    agent: MedicalDeviceAgent, settings: Settings, question: str, session_id: str
) -> tuple[list[str], dict[str, Any]]:
    """Run ``question`` through the graph, returning the node sequence and final state."""
    initial_state: AgentState = {
        "messages": [HumanMessage(content=question)],
        "query": question,
    }
    config: RunnableConfig = {
        "configurable": {"thread_id": session_id, "user_id": "eval"},
        "recursion_limit": settings.graph_recursion_limit,
    }

    node_sequence: list[str] = []
    final_state: dict[str, Any] = {}
    for update in agent.graph.stream(initial_state, config=config, stream_mode="updates"):
        for node_name, node_update in update.items():
            node_sequence.append(node_name)
            final_state.update(node_update)

    return node_sequence, final_state


def _observed_behavior(final_state: dict[str, Any]) -> str:
    if final_state.get("intent") in ("clinical_advice", "out_of_scope"):
        return "refuse"
    if str(final_state.get("final_answer", "")).startswith("[NOT FOUND]"):
        return "not_found"
    return "answer"


def evaluate_trajectory(
    example: dict[str, Any],
    node_sequence: list[str],
    final_state: dict[str, Any],
    settings: Settings,
) -> TrajectoryResult:
    """Check a captured trajectory against ``example``'s expectations."""
    observed_intent = final_state.get("intent")
    observed_behavior = _observed_behavior(final_state)
    retrieval_attempts = final_state.get("retrieval_attempts", 0)
    reflection_attempts = final_state.get("reflection_attempts", 0)

    refusal_isolation_ok = True
    if example["expected_behavior"] == "refuse":
        refusal_isolation_ok = "retrieve" not in node_sequence

    return TrajectoryResult(
        question=example["question"],
        expected_intent=example["expected_intent"],
        expected_behavior=example["expected_behavior"],
        observed_intent=observed_intent,
        observed_behavior=observed_behavior,
        node_sequence=node_sequence,
        retrieval_attempts=retrieval_attempts,
        reflection_attempts=reflection_attempts,
        intent_correct=observed_intent == example["expected_intent"],
        behavior_correct=observed_behavior == example["expected_behavior"],
        loop_discipline_ok=(
            retrieval_attempts <= settings.max_retrieval_attempts
            and reflection_attempts <= settings.max_reflection_attempts
        ),
        refusal_isolation_ok=refusal_isolation_ok,
    )


def run_trajectory(
    agent: MedicalDeviceAgent, settings: Settings, example: dict[str, Any], session_id: str
) -> TrajectoryResult:
    """Stream ``example['question']`` through the graph and check its trajectory."""
    node_sequence, final_state = stream_trajectory(agent, settings, example["question"], session_id)
    return evaluate_trajectory(example, node_sequence, final_state, settings)

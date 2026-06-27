"""Conditional-edge routing functions for the LangGraph agent graph."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from ..config import Settings
from ..models import AgentState

RouteAfterClassify = Literal["plan_query", "refuse"]
RouteAfterGrade = Literal["generate_answer", "rewrite_query", "not_found"]
RouteAfterReflect = Literal["format_output", "generate_answer"]


def route_after_classify(state: AgentState) -> RouteAfterClassify:
    """Refusal is a deterministic graph edge, not an LLM self-policing decision."""
    return "refuse" if state["intent"] in ("clinical_advice", "out_of_scope") else "plan_query"


def make_route_after_grade(settings: Settings) -> Callable[[AgentState], RouteAfterGrade]:
    """Bind ``settings.max_retrieval_attempts`` into a route_after_grade closure."""

    def route_after_grade(state: AgentState) -> RouteAfterGrade:
        if state["route"] == "good":
            return "generate_answer"
        if state["retrieval_attempts"] >= settings.max_retrieval_attempts:
            return "not_found"
        return "rewrite_query"

    return route_after_grade


def make_route_after_reflect(settings: Settings) -> Callable[[AgentState], RouteAfterReflect]:
    """Bind ``settings.max_reflection_attempts`` into a route_after_reflect closure."""

    def route_after_reflect(state: AgentState) -> RouteAfterReflect:
        if (
            state["route"] == "grounded"
            or state["reflection_attempts"] >= settings.max_reflection_attempts
        ):
            return "format_output"  # cap hit -> ship with a caveat appended in format_output
        return "generate_answer"

    return route_after_reflect

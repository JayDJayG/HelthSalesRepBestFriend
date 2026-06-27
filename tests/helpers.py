"""Shared fakes for agent graph tests (not collected by pytest)."""

from __future__ import annotations

from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage

from medical_device_agent import agent as agent_package
from medical_device_agent.agent import MedicalDeviceAgent
from medical_device_agent.agent.graph import build_graph
from medical_device_agent.config import Settings


def make_settings(**overrides: Any) -> Settings:
    return Settings(deepseek_api_key="test-key", **overrides)


class _FakeStructuredOutput:
    def __init__(self, value: Any) -> None:
        self._value = value

    def invoke(self, messages: Any) -> Any:
        return self._value


class FakeLLM:
    """Returns canned structured/text responses in call order."""

    def __init__(self, structured_responses: list[Any], text_responses: list[str] | None = None):
        self._structured = list(structured_responses)
        self._text = list(text_responses or [])

    def with_structured_output(self, schema: Any) -> _FakeStructuredOutput:
        return _FakeStructuredOutput(self._structured.pop(0))

    def invoke(self, messages: Any) -> AIMessage:
        return AIMessage(content=self._text.pop(0))


class FakeRetrieveTool:
    name = "retrieve_technical_data"

    def __init__(self, results_by_call: list[list[dict[str, Any]]]):
        self._results_by_call = list(results_by_call)
        self.calls: list[dict[str, Any]] = []

    def invoke(self, args: dict[str, Any]) -> list[dict[str, Any]]:
        self.calls.append(args)
        if not self._results_by_call:
            return []
        return self._results_by_call.pop(0)


def chunk(
    chunk_id: str, document_name: str = "ifu.pdf", page: int = 1, score: float = 0.8
) -> dict[str, Any]:
    return {
        "content": f"Chunk {chunk_id} content.",
        "document_name": document_name,
        "page": page,
        "chunk_id": chunk_id,
        "relevance_score": score,
    }


def build_test_graph(
    llm: FakeLLM, retrieve_tool: FakeRetrieveTool, settings: Settings, **build_kwargs: Any
) -> Any:
    with (
        patch.object(agent_package.graph, "build_llm", return_value=llm),
        patch.object(agent_package.graph, "register_tools", return_value=[retrieve_tool]),
    ):
        return build_graph(settings, **build_kwargs)


def build_test_agent(
    llm: FakeLLM, retrieve_tool: FakeRetrieveTool, settings: Settings
) -> MedicalDeviceAgent:
    """Build a ``MedicalDeviceAgent`` whose graph uses ``llm``/``retrieve_tool``."""
    with (
        patch.object(agent_package.graph, "build_llm", return_value=llm),
        patch.object(agent_package.graph, "register_tools", return_value=[retrieve_tool]),
    ):
        return MedicalDeviceAgent(settings)

"""LangGraph-based medical device technical-data agent."""

from __future__ import annotations

import asyncio
from types import TracebackType
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver

from ..config import Settings, get_settings
from ..models import AgentState
from ..observability import build_run_config, configure_tracing, tag_run
from .graph import build_graph
from .memory import build_checkpointer, build_store

__all__ = ["MedicalDeviceAgent", "create_agent"]


class MedicalDeviceAgent:
    """Thin wrapper around the compiled graph for the CLI and MCP server."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._tracing_enabled = configure_tracing(self.settings)
        self._checkpointer = build_checkpointer(self.settings)
        self._store = build_store(self.settings)
        self.graph = build_graph(
            self.settings, checkpointer=self._checkpointer, store=self._store
        )

    def _build_invocation(
        self, question: str, session_id: str, user_id: str
    ) -> tuple[AgentState, Any]:
        initial_state: AgentState = {
            "messages": [HumanMessage(content=question)],
            "query": question,
        }
        config, run_id = build_run_config(session_id, user_id)
        config["configurable"] = {"thread_id": session_id, "user_id": user_id}
        config["recursion_limit"] = self.settings.graph_recursion_limit
        return initial_state, (config, run_id)

    def invoke(
        self, question: str, session_id: str = "default", user_id: str = "default"
    ) -> dict[str, Any]:
        """Run the graph for one turn and return ``{"answer": ..., "context": ...}``."""
        initial_state, (config, run_id) = self._build_invocation(question, session_id, user_id)
        result = self.graph.invoke(initial_state, config=config)
        if self._tracing_enabled:
            tag_run(run_id, result)
        return {"answer": result["final_answer"], "context": result.get("retrieved", [])}

    async def ainvoke(
        self, question: str, session_id: str = "default", user_id: str = "default"
    ) -> dict[str, Any]:
        """Async counterpart of :meth:`invoke`, used by the MCP server.

        ``SqliteSaver`` (the default checkpointer) only implements synchronous
        checkpoint methods, so ``graph.ainvoke`` would raise. In that case run
        the sync graph in a worker thread instead of blocking the event loop.
        """
        if isinstance(self._checkpointer, SqliteSaver):
            return await asyncio.to_thread(self.invoke, question, session_id, user_id)

        initial_state, (config, run_id) = self._build_invocation(question, session_id, user_id)
        result = await self.graph.ainvoke(initial_state, config=config)
        if self._tracing_enabled:
            tag_run(run_id, result)
        return {"answer": result["final_answer"], "context": result.get("retrieved", [])}

    def clear_history(self, session_id: str = "default") -> None:
        """Drop persisted checkpoints for ``session_id``."""
        self._checkpointer.delete_thread(session_id)

    def close(self) -> None:
        """Release the SQLite connection backing the checkpointer, if any."""
        if isinstance(self._checkpointer, SqliteSaver):
            self._checkpointer.conn.close()

    def __enter__(self) -> MedicalDeviceAgent:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()


def create_agent(settings: Settings | None = None) -> MedicalDeviceAgent:
    """Factory function used by the CLI and MCP server."""
    return MedicalDeviceAgent(settings)

"""LangChain tools exposed to the agent and the MCP server."""

from __future__ import annotations

from langchain_core.tools import BaseTool

from ..config import Settings
from .retrieval_tools import make_retrieval_tools
from .scope_tool import check_scope
from .units_tool import convert_units

__all__ = ["check_scope", "convert_units", "make_retrieval_tools", "register_tools"]


def register_tools(settings: Settings) -> list[BaseTool]:
    """Build the full tool list bound to ``settings``, for the agent and MCP server."""
    return [*make_retrieval_tools(settings), convert_units, check_scope]

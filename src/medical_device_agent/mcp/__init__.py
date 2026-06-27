"""MCP server exposing the agent graph and selected tools to MCP clients."""

from __future__ import annotations

from .server import build_server

__all__ = ["build_server"]

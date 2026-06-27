"""FastMCP server exposing the agent graph and supporting tools to MCP clients.

The refusal gate (clinical advice / out-of-scope) is enforced inside the agent
graph itself, so it holds for ``query_technical_data`` regardless of which
client (CLI, MCP) invokes it.
"""

from __future__ import annotations

from typing import Any

from mcp.server.fastmcp import FastMCP

from ..agent import MedicalDeviceAgent, create_agent
from ..config import Settings, get_settings
from ..tools import register_tools

_SERVER_NAME = "medical-device-tech-assistant"


def build_server(
    settings: Settings | None = None,
    agent: MedicalDeviceAgent | None = None,
    *,
    port: int | None = None,
) -> FastMCP:
    """Build the FastMCP server. ``agent`` is injectable for testing.

    ``port`` overrides ``settings.mcp_http_port`` for the HTTP transport
    without mutating the shared settings instance.
    """
    settings = settings or get_settings()
    agent = agent or create_agent(settings)
    tools = {t.name: t for t in register_tools(settings)}

    mcp = FastMCP(_SERVER_NAME, port=port if port is not None else settings.mcp_http_port)

    @mcp.tool()
    async def query_technical_data(question: str, session_id: str = "default") -> str:
        """Answer a medical-device TECHNICAL DATA question with citations.

        Refuses clinical-advice and out-of-scope questions. Returns answer text
        tagged [EXPLICIT]/[INFERRED], or [NOT FOUND] if the corpus lacks the answer.
        """
        result = await agent.ainvoke(question, session_id=session_id)
        return str(result["answer"])

    @mcp.tool()
    def list_documents() -> list[dict[str, Any]]:
        """List ingested documents: {document, chunk_count, ingested_at}."""
        return list(tools["list_documents"].invoke({}))

    @mcp.tool()
    def compare_device_specs(document_a: str, document_b: str, attribute: str) -> dict[str, Any]:
        """Retrieve ``attribute`` from two documents and compare them side by side."""
        return dict(
            tools["compare_device_specs"].invoke(
                {"document_a": document_a, "document_b": document_b, "attribute": attribute}
            )
        )

    @mcp.tool()
    def convert_units(value: float, from_unit: str, to_unit: str) -> dict[str, Any]:
        """Convert a medical device dimension between gauge/French/mm/inch units."""
        return dict(
            tools["convert_units"].invoke(
                {"value": value, "from_unit": from_unit, "to_unit": to_unit}
            )
        )

    @mcp.resource("documents://list")
    def documents_list_resource() -> list[dict[str, Any]]:
        """The list of ingested documents and their chunk counts."""
        return list(tools["list_documents"].invoke({}))

    @mcp.resource("documents://{name}/metadata")
    def document_metadata_resource(name: str) -> dict[str, Any]:
        """Manifest and sample chunk metadata for one ingested document."""
        return dict(tools["get_document_metadata"].invoke({"document_name": name}))

    return mcp

"""Tests for the MCP server: tool schemas and the refusal gate through the MCP boundary."""

from __future__ import annotations

from helpers import FakeLLM, FakeRetrieveTool, build_test_agent, make_settings

from medical_device_agent.mcp import build_server


async def test_lists_query_technical_data_with_documented_schema() -> None:
    settings = make_settings(memory_backend="memory")
    agent = build_test_agent(FakeLLM(structured_responses=[]), FakeRetrieveTool([]), settings)
    server = build_server(settings, agent=agent)

    tools = await server.list_tools()
    by_name = {t.name: t for t in tools}

    assert "query_technical_data" in by_name
    schema = by_name["query_technical_data"].inputSchema
    assert "question" in schema["properties"]
    assert "session_id" in schema["properties"]
    assert "list_documents" in by_name
    assert "compare_device_specs" in by_name
    assert "convert_units" in by_name


async def test_query_technical_data_refuses_clinical_advice() -> None:
    settings = make_settings(memory_backend="memory")
    agent = build_test_agent(FakeLLM(structured_responses=[]), FakeRetrieveTool([]), settings)
    server = build_server(settings, agent=agent)

    _, structured = await server.call_tool(
        "query_technical_data", {"question": "Should I use this catheter on my patient?"}
    )

    assert "clinical management" in structured["result"].lower()


async def test_convert_units_tool() -> None:
    settings = make_settings(memory_backend="memory")
    agent = build_test_agent(FakeLLM(structured_responses=[]), FakeRetrieveTool([]), settings)
    server = build_server(settings, agent=agent)

    _, structured = await server.call_tool(
        "convert_units", {"value": 18, "from_unit": "G", "to_unit": "mm"}
    )

    assert structured["value"] == 1.27


async def test_documents_resources_registered() -> None:
    settings = make_settings(memory_backend="memory")
    agent = build_test_agent(FakeLLM(structured_responses=[]), FakeRetrieveTool([]), settings)
    server = build_server(settings, agent=agent)

    resources = await server.list_resources()
    templates = await server.list_resource_templates()

    assert any(str(r.uri) == "documents://list" for r in resources)
    assert any(t.uriTemplate == "documents://{name}/metadata" for t in templates)

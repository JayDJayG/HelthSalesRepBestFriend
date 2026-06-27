"""Tests for env-gated LangSmith tracing configuration and run tagging."""

from __future__ import annotations

import os
import uuid

from helpers import make_settings

from medical_device_agent.observability import build_run_config, configure_tracing, tag_run


def test_configure_tracing_disabled_by_default(monkeypatch) -> None:
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)
    settings = make_settings(langsmith_tracing=False)

    assert configure_tracing(settings) is False
    assert "LANGCHAIN_TRACING_V2" not in os.environ


def test_configure_tracing_enabled_sets_env(monkeypatch) -> None:
    monkeypatch.delenv("LANGCHAIN_TRACING_V2", raising=False)
    monkeypatch.delenv("LANGCHAIN_API_KEY", raising=False)
    monkeypatch.delenv("LANGCHAIN_PROJECT", raising=False)
    settings = make_settings(langsmith_tracing=True, langsmith_api_key="ls-key")

    assert configure_tracing(settings) is True
    assert os.environ["LANGCHAIN_TRACING_V2"] == "true"
    assert os.environ["LANGCHAIN_API_KEY"] == "ls-key"
    assert os.environ["LANGCHAIN_PROJECT"] == "medical-device-agent"


def test_build_run_config_includes_run_id_and_metadata() -> None:
    config, run_id = build_run_config("session-1", "user-1")

    assert config["run_id"] is run_id
    assert config["metadata"] == {"session_id": "session-1", "user_id": "user-1"}
    assert "medical-device-agent" in config["tags"]


def test_tag_run_never_raises_without_langsmith() -> None:
    # No LangSmith client/credentials configured: must be a silent no-op.
    tag_run(uuid.uuid4(), {"intent": "technical_data", "final_answer": "[NOT FOUND] ..."})

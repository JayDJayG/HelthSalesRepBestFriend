"""Env-gated LangSmith tracing configuration and post-hoc run tagging.

With ``settings.langsmith_tracing`` unset (the default), this module is a
no-op and the agent runs with zero tracing overhead. With it set, LangChain's
built-in LangSmith integration picks up the ``LANGCHAIN_*`` env vars
automatically; ``tag_run`` additionally annotates each completed run with the
agentic outcome (intent, refusal, loop attempts) so runs can be sliced in the
LangSmith UI.
"""

from __future__ import annotations

import os
import uuid
from typing import Any

from langchain_core.runnables import RunnableConfig

from ..config import Settings

_DEFAULT_PROJECT = "medical-device-agent"


def configure_tracing(settings: Settings) -> bool:
    """Enable LangSmith tracing via env vars if ``settings.langsmith_tracing``.

    Returns ``True`` if tracing was enabled, ``False`` otherwise.
    """
    if not settings.langsmith_tracing:
        return False
    if settings.langsmith_api_key:
        os.environ["LANGCHAIN_API_KEY"] = settings.langsmith_api_key
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ.setdefault("LANGCHAIN_PROJECT", _DEFAULT_PROJECT)
    return True


def build_run_config(session_id: str, user_id: str) -> tuple[RunnableConfig, uuid.UUID]:
    """Build base run metadata/tags plus a pre-assigned ``run_id`` for tagging."""
    run_id = uuid.uuid4()
    config: RunnableConfig = {
        "run_id": run_id,
        "tags": ["medical-device-agent"],
        "metadata": {"session_id": session_id, "user_id": user_id},
    }
    return config, run_id


def tag_run(run_id: uuid.UUID, result: dict[str, Any]) -> None:
    """Best-effort: annotate the LangSmith run with the agentic outcome.

    Never raises: a tracing backend hiccup must not fail the user's request.
    """
    try:
        from langsmith import Client
    except ImportError:
        return

    tags = [f"intent:{result.get('intent', 'unknown')}"]
    if result.get("intent") in ("clinical_advice", "out_of_scope"):
        tags.append("refused")
    if str(result.get("final_answer", "")).startswith("[NOT FOUND]"):
        tags.append("not_found")

    try:
        Client().update_run(
            run_id,
            tags=tags,
            extra={
                "retrieval_attempts": result.get("retrieval_attempts"),
                "reflection_attempts": result.get("reflection_attempts"),
            },
        )
    except Exception:
        pass

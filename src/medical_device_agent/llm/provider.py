"""DeepSeek LLM provider via the OpenAI-compatible API, with structured-output helpers."""

from __future__ import annotations

import json
from typing import Any, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr, ValidationError

from ..config import Settings

DEEPSEEK_BASE_URL = "https://api.deepseek.com"

ModelT = TypeVar("ModelT", bound=BaseModel)

_REPAIR_INSTRUCTION = (
    "\n\nRespond with ONLY a single JSON object matching this JSON schema, "
    "with no markdown code fences and no commentary:\n{schema}"
)


def build_llm(
    settings: Settings,
    *,
    model: str | None = None,
    streaming: bool = False,
) -> ChatOpenAI:
    """Build a DeepSeek chat model via the OpenAI-compatible endpoint.

    Args:
        settings: Application settings (provides API key, default model, temperature).
        model: Override model name (e.g. "deepseek-reasoner" for hard comparisons).
        streaming: Enable token streaming.

    Returns:
        Configured ``ChatOpenAI`` instance pointed at the DeepSeek API.
    """
    return ChatOpenAI(
        model=model or settings.deepseek_model,
        api_key=SecretStr(settings.deepseek_api_key),
        base_url=DEEPSEEK_BASE_URL,
        temperature=settings.deepseek_temperature,
        max_completion_tokens=settings.deepseek_max_tokens,
        max_retries=2,
        streaming=streaming,
    )


def structured_call(
    llm: BaseChatModel,
    messages: list[BaseMessage],
    schema: type[ModelT],
) -> ModelT:
    """Get a structured Pydantic response from ``llm``.

    Tries ``llm.with_structured_output(schema)`` first (native tool-calling /
    JSON-schema mode). If that raises or returns something that doesn't
    validate against ``schema``, falls back to a plain JSON-mode prompt with
    one repair retry.
    """
    try:
        structured_llm = llm.with_structured_output(schema)
        result = structured_llm.invoke(messages)
        if isinstance(result, schema):
            return result
        return schema.model_validate(result)
    except Exception:
        return _json_fallback(llm, messages, schema)


def _json_fallback(
    llm: BaseChatModel,
    messages: list[BaseMessage],
    schema: type[ModelT],
    *,
    retries: int = 1,
) -> ModelT:
    schema_json = json.dumps(schema.model_json_schema())
    conversation: list[BaseMessage] = [
        *messages,
        SystemMessage(content=_REPAIR_INSTRUCTION.format(schema=schema_json)),
    ]

    last_error: Exception | None = None
    for _ in range(retries + 1):
        response = llm.invoke(conversation)
        content = response.content if isinstance(response.content, str) else str(response.content)
        try:
            payload = _extract_json(content)
            return schema.model_validate(payload)
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            last_error = exc
            conversation = [
                *conversation,
                response,
                HumanMessage(
                    content=(
                        f"That was invalid: {exc}. "
                        "Return ONLY corrected JSON matching the schema."
                    )
                ),
            ]

    raise ValueError(f"Could not get structured output for {schema.__name__}: {last_error}")


def _extract_json(content: str) -> dict[str, Any]:
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:]
    result: dict[str, Any] = json.loads(text.strip())
    return result

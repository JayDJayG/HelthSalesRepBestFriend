"""LLM provider layer (DeepSeek via the OpenAI-compatible API)."""

from .provider import build_llm, structured_call

__all__ = ["build_llm", "structured_call"]

"""Per-node prompt templates for the LangGraph agent."""

from __future__ import annotations

from .classify import CLASSIFY_PROMPT
from .generate import GENERATE_PROMPT_TEMPLATE
from .grade import GRADE_PROMPT
from .reflect import REFLECT_PROMPT
from .rewrite import REWRITE_PROMPT
from .system import CITATION_RULES, SCOPE_RULES, SYSTEM_PERSONA

__all__ = [
    "CITATION_RULES",
    "CLASSIFY_PROMPT",
    "GENERATE_PROMPT_TEMPLATE",
    "GRADE_PROMPT",
    "REFLECT_PROMPT",
    "REWRITE_PROMPT",
    "SCOPE_RULES",
    "SYSTEM_PERSONA",
]

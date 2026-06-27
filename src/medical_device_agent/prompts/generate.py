"""Prompt template for the generate_answer node."""

from __future__ import annotations

from .system import CITATION_RULES, SCOPE_RULES, SYSTEM_PERSONA

GENERATE_PROMPT_TEMPLATE = (
    f"{SYSTEM_PERSONA}\n\n{SCOPE_RULES}\n\n{CITATION_RULES}\n\n"
    "## RETRIEVED CONTEXT\n{context}\n\n---\n"
    "Answer the user's question using only the context above and the rules stated."
)

"""Prompt for the grade_documents node."""

from __future__ import annotations

GRADE_PROMPT = """Given the user's query and the retrieved context chunks below, decide
whether the chunks are sufficient to answer the query accurately.

Return JSON with fields:
- relevant: true if the chunks let you answer the query (even partially, for the parts
  they cover); false if they are about a different product/topic or too sparse.
- confidence: 0.0-1.0 confidence in that judgment.
- missing_aspects: short phrases describing what information is still missing, if any."""

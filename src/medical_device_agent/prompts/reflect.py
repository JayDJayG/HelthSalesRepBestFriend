"""Prompt for the reflect node."""

from __future__ import annotations

REFLECT_PROMPT = """Verify the draft answer below against the retrieved context.

Return JSON with fields:
- grounded: true if every factual claim in the draft is supported by the retrieved
  context (no invented values).
- all_claims_cited: true if every factual claim ends with a [Source: ...] citation that
  matches a chunk in the retrieved context.
- issues: short phrases describing any ungrounded or uncited claims found."""

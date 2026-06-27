"""Prompt for the rewrite_query node."""

from __future__ import annotations

REWRITE_PROMPT = """The previous retrieval did not return enough information. The original
query and what's missing are given below.

Rewrite the query into improved search queries that are more likely to find the missing
information: try synonyms, manufacturer spec terminology, model/reference numbers, and
units (mm, Fr, gauge).

Return JSON with a single field `queries`: a list of 1-3 improved search query strings."""

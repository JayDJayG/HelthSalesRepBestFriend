"""Sub-query decomposition instructions, embedded in the classify prompt."""

from __future__ import annotations

DECOMPOSITION_INSTRUCTIONS = """If answering requires retrieving more than one independent
aspect (e.g. comparing two products, or asking about several unrelated specifications at
once), list the minimal set of independent retrieval queries needed in `sub_queries`. If
the question is atomic, return an empty list so the original query is used as-is."""

"""Prompt for the classify_intent node."""

from __future__ import annotations

from .plan import DECOMPOSITION_INSTRUCTIONS

CLASSIFY_PROMPT = f"""Classify the user's query into exactly one of: technical_data,
comparison, clinical_advice, out_of_scope, chitchat.

- clinical_advice: requires clinical judgment (dosing, diagnosis, treatment choice, patient
  management) regardless of how it is phrased.
- out_of_scope: unrelated to medical device technical data (weather, jokes, etc.).
- comparison: asks to compare specifications of two or more products.
- technical_data: asks about specifications, materials, compatibility, etc. of one product.
- chitchat: greetings or small talk with no technical content.

{DECOMPOSITION_INSTRUCTIONS}

Return JSON matching the schema with fields: intent, reason, sub_queries."""

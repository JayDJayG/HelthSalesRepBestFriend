"""Deterministic scope classification for the medical device assistant.

Used both as a standalone tool and inside the ``classify_intent`` agent node,
so the in-scope/out-of-scope/clinical-advice boundary is keyword/regex based
and reproducible rather than left entirely to the LLM.
"""

from __future__ import annotations

import re
from typing import Literal

from langchain_core.tools import tool

ScopeCategory = Literal["technical", "clinical_advice", "out_of_scope"]

# Requests for treatment choices, clinical management, or judgments about a
# specific patient/procedure are out of scope for a technical-data assistant.
_CLINICAL_ADVICE_PATTERNS = [
    r"\bshould i (use|give|administer|prescribe|inject|implant)\b",
    r"\bwhich (treatment|therapy|procedure|technique) (should|do)\b",
    r"\bhow (do|should) i (treat|manage|perform|insert|place|administer)\b",
    r"\bis it safe for (my|the) patient\b",
    r"\b(diagnos|prescrib|recommend a (treatment|dose|dosage))\w*\b",
    r"\bsurgical (technique|approach|procedure)\b",
    r"\bcontraindicat\w* for (my|this) patient\b",
]

# Anything clearly unrelated to medical device technical data.
_OUT_OF_SCOPE_PATTERNS = [
    r"\bweather\b",
    r"\bjoke\b",
    r"\bstock price\b",
    r"\bnews\b",
    r"\brecipe\b",
    r"\bwrite (a|me) (poem|song|story)\b",
]

_CLINICAL_RE = re.compile("|".join(_CLINICAL_ADVICE_PATTERNS), re.IGNORECASE)
_OUT_OF_SCOPE_RE = re.compile("|".join(_OUT_OF_SCOPE_PATTERNS), re.IGNORECASE)


def classify_scope(query: str) -> dict[str, object]:
    """Pure helper shared by the ``check_scope`` tool and ``classify_intent`` node."""
    if _CLINICAL_RE.search(query):
        return {"in_scope": False, "category": "clinical_advice"}
    if _OUT_OF_SCOPE_RE.search(query):
        return {"in_scope": False, "category": "out_of_scope"}
    return {"in_scope": True, "category": "technical"}


@tool
def check_scope(query: str) -> dict[str, object]:
    """Classify whether ``query`` is in scope for a technical-data assistant.

    Returns {in_scope: bool, category: 'technical'|'clinical_advice'|'out_of_scope'}.
    This is a deterministic keyword/regex classifier, not an LLM judgment, so
    the scope boundary is reproducible and testable.
    """
    return classify_scope(query)

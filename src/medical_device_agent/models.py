"""Shared Pydantic models and LangGraph state contracts."""

from __future__ import annotations

from typing import Annotated, Any, Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

# ---------- value objects ----------


class Citation(BaseModel):
    """A single citation pointing back to a source document chunk."""

    document_name: str
    page: int | None = None
    chunk_id: str
    # Chroma's cosine relevance score (1 - cosine distance) is not clamped to
    # [0, 1] like GradeDecision.confidence; it can fall slightly outside that
    # range, so it is intentionally left unbounded here.
    relevance_score: float


class RetrievedChunk(BaseModel):
    """A retrieved document chunk with its similarity/relevance score."""

    content: str
    metadata: dict[str, Any]
    # See Citation.relevance_score: intentionally unbounded.
    relevance_score: float

    @classmethod
    def from_document(cls, doc: Document, score: float) -> RetrievedChunk:
        """Build a RetrievedChunk from a LangChain Document and its score."""
        return cls(content=doc.page_content, metadata=doc.metadata, relevance_score=score)


Intent = Literal["technical_data", "comparison", "clinical_advice", "out_of_scope", "chitchat"]


class IntentDecision(BaseModel):
    """Structured output of the classify_intent node."""

    intent: Intent
    reason: str = Field(description="One sentence justification, for tracing.")
    sub_queries: list[str] = Field(
        default_factory=list, description="Empty unless decomposition is needed."
    )


class GradeDecision(BaseModel):
    """Structured output of the grade_documents node."""

    relevant: bool
    confidence: float = Field(ge=0.0, le=1.0)
    missing_aspects: list[str] = Field(default_factory=list)


class ReflectionDecision(BaseModel):
    """Structured output of the reflect node."""

    grounded: bool
    all_claims_cited: bool
    issues: list[str] = Field(default_factory=list)


class RewriteDecision(BaseModel):
    """Structured output of the rewrite_query node."""

    queries: list[str] = Field(
        min_length=1, max_length=3, description="1-3 improved search queries."
    )


# ---------- graph state ----------

Route = Literal["refuse", "plan_query", "good", "low", "grounded", "ungrounded"]


class AgentState(TypedDict, total=False):
    """Shared state threaded through the LangGraph agent graph."""

    # conversation (full chat history, reducer-merged)
    messages: Annotated[list[AnyMessage], add_messages]
    # current turn
    query: str
    intent: Intent
    sub_queries: list[str]
    retrieved: list[RetrievedChunk]
    citations: list[Citation]
    draft_answer: str
    final_answer: str
    # control
    route: Route
    retrieval_attempts: int
    reflection_attempts: int
    missing_aspects: list[str]
    # memory
    recalled_memories: list[str]

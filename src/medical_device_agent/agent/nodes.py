"""Node functions for the LangGraph agent graph.

Each node is a callable ``(state: AgentState) -> dict[str, Any]`` returning a partial
state update, per the LangGraph reducer convention.
"""

from __future__ import annotations

from typing import Any, cast

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.store.base import BaseStore

from ..config import Settings
from ..llm.provider import structured_call
from ..models import (
    AgentState,
    Citation,
    GradeDecision,
    Intent,
    IntentDecision,
    ReflectionDecision,
    RetrievedChunk,
    RewriteDecision,
)
from ..prompts import GENERATE_PROMPT_TEMPLATE, GRADE_PROMPT, REFLECT_PROMPT, REWRITE_PROMPT
from ..prompts.classify import CLASSIFY_PROMPT
from ..tools.scope_tool import classify_scope
from .memory import recall_episodic, write_episodic

_CLINICAL_REFUSAL = (
    "This is outside the scope of technical data; I can only provide product "
    "specifications. I can't advise on treatment, dosing, or clinical management "
    "for a specific patient."
)
_OUT_OF_SCOPE_REFUSAL = (
    "This is outside the scope of this assistant. I can only answer questions about "
    "medical device technical data."
)
_NOT_FOUND_ANSWER = (
    "[NOT FOUND] I couldn't find information about this in the vectorized document "
    "database after multiple search attempts."
)
_UNVERIFIED_CAVEAT = (
    "(Note: this answer could not be fully verified against the retrieved sources.)"
)


def _format_context(chunks: list[RetrievedChunk]) -> str:
    """Render retrieved chunks with citation headers the LLM can echo verbatim."""
    if not chunks:
        return "(no relevant context retrieved)"

    parts = []
    for chunk in chunks:
        document_name = chunk.metadata.get("document_name", "unknown")
        page = chunk.metadata.get("page")
        chunk_id = chunk.metadata.get("chunk_id", "unknown")
        header = f"[Source: {document_name}, page {page}, chunk {chunk_id}]"
        parts.append(f"{header}\n{chunk.content}")
    return "\n\n".join(parts)


def _extract_citations(draft_answer: str, retrieved: list[RetrievedChunk]) -> list[Citation]:
    """Collect citations for retrieved chunks whose chunk_id was echoed in the draft."""
    citations = []
    for chunk in retrieved:
        chunk_id = chunk.metadata.get("chunk_id")
        if chunk_id and chunk_id in draft_answer:
            citations.append(
                Citation(
                    document_name=chunk.metadata.get("document_name", "unknown"),
                    page=chunk.metadata.get("page"),
                    chunk_id=chunk_id,
                    relevance_score=chunk.relevance_score,
                )
            )
    return citations


def _message_text(message: BaseMessage) -> str:
    content = message.content
    return content if isinstance(content, str) else str(content)


def _user_id(config: RunnableConfig) -> str:
    return cast(str, config.get("configurable", {}).get("user_id", "default"))


def _format_memories(memories: list[str]) -> str:
    if not memories:
        return ""
    bullets = "\n".join(f"- {memory}" for memory in memories)
    return f"\n\n## RELEVANT PAST CONVERSATIONS\n{bullets}"


def build_nodes(settings: Settings, llm: BaseChatModel, retrieve_tool: BaseTool) -> dict[str, Any]:
    """Build the node functions, bound to ``settings``, ``llm``, and the retrieval tool."""

    def classify_intent(
        state: AgentState, *, config: RunnableConfig, store: BaseStore
    ) -> dict[str, Any]:
        query = state["query"]

        # Deterministic gate: clinical-advice / out-of-scope refusal never depends on
        # the LLM's self-policing.
        scope = classify_scope(query)
        if not scope["in_scope"]:
            intent = cast(Intent, scope["category"])
            return {"intent": intent, "sub_queries": [], "route": "refuse"}

        recalled: list[str] = []
        if settings.memory_enabled:
            recalled = recall_episodic(store, _user_id(config), query, settings.memory_recall_k)

        classify_content = CLASSIFY_PROMPT + _format_memories(recalled)
        messages: list[BaseMessage] = [
            SystemMessage(content=classify_content),
            HumanMessage(content=query),
        ]
        decision = structured_call(llm, messages, IntentDecision)
        if decision.intent in ("clinical_advice", "out_of_scope"):
            return {
                "intent": decision.intent,
                "sub_queries": [],
                "route": "refuse",
                "recalled_memories": recalled,
            }
        return {
            "intent": decision.intent,
            "sub_queries": decision.sub_queries,
            "route": "plan_query",
            "recalled_memories": recalled,
        }

    def refuse(state: AgentState) -> dict[str, Any]:
        if state["intent"] == "clinical_advice":
            answer = _CLINICAL_REFUSAL
        else:
            answer = _OUT_OF_SCOPE_REFUSAL
        return {"final_answer": answer, "messages": [AIMessage(content=answer)]}

    def plan_query(state: AgentState) -> dict[str, Any]:
        sub_queries = state.get("sub_queries") or [state["query"]]
        return {"sub_queries": sub_queries, "retrieval_attempts": 0}

    def retrieve(state: AgentState) -> dict[str, Any]:
        retrieved = list(state.get("retrieved", []))
        seen_chunk_ids = {chunk.metadata.get("chunk_id") for chunk in retrieved}

        for sub_query in state["sub_queries"]:
            results = retrieve_tool.invoke({"query": sub_query})
            for item in results:
                chunk_id = item.get("chunk_id")
                if chunk_id in seen_chunk_ids:
                    continue
                seen_chunk_ids.add(chunk_id)
                retrieved.append(
                    RetrievedChunk(
                        content=item["content"],
                        metadata={
                            "document_name": item.get("document_name"),
                            "page": item.get("page"),
                            "chunk_id": chunk_id,
                        },
                        relevance_score=item["relevance_score"],
                    )
                )

        attempts = state.get("retrieval_attempts", 0) + 1
        return {"retrieved": retrieved, "retrieval_attempts": attempts}

    def grade_documents(state: AgentState) -> dict[str, Any]:
        context = _format_context(state.get("retrieved", []))
        messages: list[BaseMessage] = [
            SystemMessage(content=GRADE_PROMPT),
            HumanMessage(content=f"Query: {state['query']}\n\nContext:\n{context}"),
        ]
        decision = structured_call(llm, messages, GradeDecision)
        route = "good" if decision.relevant and decision.confidence >= 0.5 else "low"
        return {"route": route, "missing_aspects": decision.missing_aspects}

    def rewrite_query(state: AgentState) -> dict[str, Any]:
        missing = ", ".join(state.get("missing_aspects", [])) or "more specific details"
        messages: list[BaseMessage] = [
            SystemMessage(content=REWRITE_PROMPT),
            HumanMessage(content=f"Original query: {state['query']}\nMissing: {missing}"),
        ]
        decision = structured_call(llm, messages, RewriteDecision)
        sub_queries = decision.queries or [state["query"]]
        return {"sub_queries": sub_queries}

    def generate_answer(state: AgentState) -> dict[str, Any]:
        context = _format_context(state.get("retrieved", []))
        prompt = GENERATE_PROMPT_TEMPLATE.format(context=context)
        messages: list[BaseMessage] = [
            SystemMessage(content=prompt),
            HumanMessage(content=state["query"]),
        ]
        response = llm.invoke(messages)
        draft = _message_text(response)
        citations = _extract_citations(draft, state.get("retrieved", []))
        return {"draft_answer": draft, "citations": citations}

    def not_found(state: AgentState) -> dict[str, Any]:
        return {"draft_answer": _NOT_FOUND_ANSWER, "citations": []}

    def reflect(state: AgentState) -> dict[str, Any]:
        context = _format_context(state.get("retrieved", []))
        messages: list[BaseMessage] = [
            SystemMessage(content=REFLECT_PROMPT),
            HumanMessage(
                content=f"Draft answer:\n{state['draft_answer']}\n\nContext:\n{context}"
            ),
        ]
        decision = structured_call(llm, messages, ReflectionDecision)
        attempts = state.get("reflection_attempts", 0) + 1
        route = "grounded" if decision.grounded and decision.all_claims_cited else "ungrounded"
        return {"route": route, "reflection_attempts": attempts}

    def format_output(
        state: AgentState, *, config: RunnableConfig, store: BaseStore
    ) -> dict[str, Any]:
        final = state["draft_answer"]
        if state.get("route") == "ungrounded":
            final = f"{final}\n\n{_UNVERIFIED_CAVEAT}"

        # Write policy: only store turns that ended in a grounded answer, so
        # refusals and [NOT FOUND] never poison episodic recall.
        if settings.memory_enabled and state.get("route") == "grounded":
            write_episodic(store, _user_id(config), state["query"], final)

        return {"final_answer": final, "messages": [AIMessage(content=final)]}

    return {
        "classify_intent": classify_intent,
        "refuse": refuse,
        "plan_query": plan_query,
        "retrieve": retrieve,
        "grade_documents": grade_documents,
        "rewrite_query": rewrite_query,
        "generate_answer": generate_answer,
        "not_found": not_found,
        "reflect": reflect,
        "format_output": format_output,
    }

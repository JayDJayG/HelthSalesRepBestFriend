"""Checkpointer and cross-thread memory-store helpers for the agent graph.

Short-term (thread-scoped) memory uses a LangGraph checkpointer, persisted to
SQLite so conversations survive process restarts. Long-term (cross-thread)
episodic memory uses a LangGraph ``BaseStore``; only ``InMemoryStore`` is
available (no sqlite/postgres store backend is installed), so episodic recall
does not persist across restarts even when ``memory_backend == "sqlite"``.
"""

from __future__ import annotations

import sqlite3
import uuid

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from ..config import Settings
from ..models import Citation, RetrievedChunk
from ..rag.vectorstore import get_embeddings

# all-MiniLM-L6-v2 output dimensionality, used for the episodic memory index.
_EMBEDDING_DIMS = 384

EPISODIC_NAMESPACE = "episodic"


def build_checkpointer(settings: Settings) -> BaseCheckpointSaver[str]:
    """Build the thread-scoped checkpointer for short-term conversation memory."""
    if settings.memory_backend == "sqlite":
        settings.memory_db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(settings.memory_db_path), check_same_thread=False)
        serde = JsonPlusSerializer(allowed_msgpack_modules=[RetrievedChunk, Citation])
        return SqliteSaver(conn, serde=serde)
    return InMemorySaver()


def build_store(settings: Settings) -> BaseStore:
    """Build the cross-thread episodic/semantic memory store with semantic search."""
    return InMemoryStore(index={"dims": _EMBEDDING_DIMS, "embed": get_embeddings()})


def recall_episodic(store: BaseStore, user_id: str, query: str, k: int) -> list[str]:
    """Return up to ``k`` past Q&A summaries relevant to ``query``."""
    if k <= 0:
        return []
    items = store.search((EPISODIC_NAMESPACE, user_id), query=query, limit=k)
    return [item.value["text"] for item in items]


def write_episodic(store: BaseStore, user_id: str, question: str, answer: str) -> None:
    """Persist a resolved (grounded) Q&A turn for future recall."""
    key = uuid.uuid4().hex
    text = f"Q: {question}\nA: {answer}"
    store.put((EPISODIC_NAMESPACE, user_id), key, {"text": text})

"""Retriever configuration for RAG pipeline."""

from langchain_chroma import Chroma
from langchain_core.retrievers import BaseRetriever

from ..config import Settings
from .vectorstore import get_vectorstore


def create_retriever(settings: Settings, vector_store: Chroma | None = None) -> BaseRetriever:
    """Create a retriever for the RAG pipeline.

    Args:
        settings: Application settings.
        vector_store: Optional existing vector store. If None, loads from disk.

    Returns:
        Configured retriever instance.
    """
    if vector_store is None:
        vector_store = get_vectorstore(settings)

    # Create retriever with similarity search
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={
            "k": settings.retrieval_k,
        },
    )

    return retriever


def create_retriever_with_scores(
    settings: Settings,
    vector_store: Chroma | None = None,
) -> Chroma:
    """Create a vector store that can return similarity scores.

    This is useful for implementing RULE 3 about flagging low-relevance results.

    Args:
        settings: Application settings.
        vector_store: Optional existing vector store. If None, loads from disk.

    Returns:
        Chroma vector store that supports similarity_search_with_score.
    """
    if vector_store is None:
        vector_store = get_vectorstore(settings)

    return vector_store

"""Retrieval-backed tools: search, document listing/metadata, and comparison."""

from __future__ import annotations

from typing import Any

from langchain_chroma import Chroma
from langchain_core.tools import BaseTool, tool

from ..config import Settings
from ..rag.ingestion import DocumentIngestion
from ..rag.vectorstore import get_vectorstore


def _search(
    vector_store: Chroma,
    settings: Settings,
    query: str,
    *,
    document_name: str | None = None,
    k: int = 6,
) -> list[dict[str, Any]]:
    """Run similarity search and filter out chunks below the relevance threshold."""
    filter_ = {"document_name": document_name} if document_name else None
    results = vector_store.similarity_search_with_relevance_scores(query, k=k, filter=filter_)

    chunks: list[dict[str, Any]] = []
    for doc, score in results:
        if score < settings.retrieval_score_threshold:
            continue
        chunks.append(
            {
                "content": doc.page_content,
                "document_name": doc.metadata.get("document_name"),
                "page": doc.metadata.get("page"),
                "chunk_id": doc.metadata.get("chunk_id"),
                "relevance_score": score,
            }
        )
    return chunks


def make_retrieval_tools(settings: Settings) -> list[BaseTool]:
    """Build the retrieval-backed tools, bound to the shared vector store/manifest."""
    vector_store = get_vectorstore(settings)
    ingestion = DocumentIngestion(settings)

    @tool
    def retrieve_technical_data(
        query: str, document_name: str | None = None, k: int = 6
    ) -> list[dict[str, Any]]:
        """Search the medical-device technical corpus.

        Optionally filter to one document by its exact name (as returned by
        ``list_documents``). Returns chunks above the relevance threshold with
        {content, document_name, page, chunk_id, relevance_score}. Returns []
        if nothing clears the threshold (caller must then answer [NOT FOUND]).
        """
        return _search(vector_store, settings, query, document_name=document_name, k=k)

    @tool
    def list_documents() -> list[dict[str, Any]]:
        """List ingested documents: {document, chunk_count, ingested_at}."""
        return ingestion.list_documents()

    @tool
    def get_document_metadata(document_name: str) -> dict[str, Any]:
        """Return manifest + sample chunk metadata for one document.

        Returns {error: ...} if ``document_name`` has not been ingested.
        """
        manifest = ingestion.load_manifest()
        entry = manifest.get(document_name)
        if entry is None:
            return {"error": f"{document_name!r} has not been ingested."}

        sample = vector_store.get(
            where={"document_name": document_name}, limit=1, include=["metadatas"]
        )
        metadatas = sample.get("metadatas") or []
        sample_metadata = metadatas[0] if metadatas else {}

        return {
            "document_name": document_name,
            "chunk_count": len(entry.get("chunk_ids", [])),
            "ingested_at": entry.get("ingested_at"),
            "sample_metadata": {
                k: v
                for k, v in sample_metadata.items()
                if k not in {"document_name", "chunk_id", "chunk_index"}
            },
        }

    @tool
    def compare_device_specs(document_a: str, document_b: str, attribute: str) -> dict[str, Any]:
        """Retrieve ``attribute`` (e.g. 'gauge', 'working length') from two documents.

        Returns a structured side-by-side: for each document, either the
        matching chunks (with citations) or {missing: true} if nothing about
        ``attribute`` clears the relevance threshold for that document.
        """
        result: dict[str, Any] = {}
        for label, document_name in (("document_a", document_a), ("document_b", document_b)):
            matches = _search(vector_store, settings, attribute, document_name=document_name, k=3)
            if matches:
                result[label] = {"document_name": document_name, "matches": matches}
            else:
                result[label] = {"document_name": document_name, "missing": True}
        return result

    return [retrieve_technical_data, list_documents, get_document_metadata, compare_device_specs]

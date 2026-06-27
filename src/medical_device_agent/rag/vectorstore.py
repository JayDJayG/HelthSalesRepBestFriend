"""Shared ChromaDB vector store factory."""

from __future__ import annotations

import os
from functools import lru_cache

# The embedding model is downloaded once and cached under ~/.cache/huggingface.
# Default to offline mode so repeated runs (and sandboxed environments without
# outbound network access) don't try to re-validate the model files over the
# network. Set HF_HUB_OFFLINE=0 to allow re-checking. This must run before
# huggingface_hub (imported transitively below) reads these env vars at import
# time, so it comes before any other imports.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from chromadb.config import Settings as ChromaSettings  # noqa: E402
from langchain_chroma import Chroma  # noqa: E402
from langchain_huggingface import HuggingFaceEmbeddings  # noqa: E402

from ..config import Settings  # noqa: E402

_EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    """Return the (cached) embedding model shared by chunking and the vector store."""
    return HuggingFaceEmbeddings(
        model_name=_EMBEDDING_MODEL_NAME,
        # sentence-transformers passes local_files_only=False to hf_hub_download
        # by default regardless of HF_HUB_OFFLINE, which still attempts a network
        # call for metadata. Force it so the cached model is used directly.
        model_kwargs={"device": "cpu", "local_files_only": True},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vectorstore(settings: Settings) -> Chroma:
    """Single source of truth for the persisted Chroma collection.

    Shared by ingestion and retrieval so both operate on the same collection
    with the same embedding function.
    """
    return Chroma(
        collection_name=settings.chroma_collection_name,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_persist_directory),
        # Telemetry calls out via httpx, which chokes on the sandbox's SOCKS
        # proxy env vars (no socksio installed). Disable it outright.
        client_settings=ChromaSettings(anonymized_telemetry=False),
        # Embeddings are normalized, so cosine distance gives a [0, 1]
        # relevance score (1 - distance) usable against retrieval_score_threshold.
        collection_configuration={"hnsw": {"space": "cosine"}},
    )

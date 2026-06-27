"""Incremental, manifest-driven document ingestion into ChromaDB."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader, UnstructuredWordDocumentLoader
from langchain_core.documents import Document

from ..config import Settings
from .chunking import chunk_documents
from .pdf_tables import load_pdf
from .vectorstore import get_vectorstore

# PDFs are loaded via the table-aware ``load_pdf`` (see pdf_tables.py); the
# other formats use plain LangChain loaders.
_LOADERS: dict[str, type] = {
    ".txt": TextLoader,
    ".docx": UnstructuredWordDocumentLoader,
}
_SUPPORTED_EXTENSIONS = {".pdf", *_LOADERS}


class DocumentIngestion:
    """Incremental, idempotent ingestion of documents into ChromaDB.

    Tracks a manifest (``settings.ingestion_manifest_path``) mapping each
    source file to its content hash and the deterministic ``chunk_id``s it
    produced, so that unchanged files are skipped, changed files have their
    old chunks replaced, and deleted files have their chunks removed.
    """

    def __init__(self, settings: Settings):
        self.settings = settings

    # ---------- vector store ----------

    def get_vector_store(self) -> Chroma:
        """Return the shared Chroma vector store."""
        return get_vectorstore(self.settings)

    # ---------- manifest ----------

    def load_manifest(self) -> dict[str, dict[str, Any]]:
        """Load the ingestion manifest, or an empty dict if none exists."""
        path = self.settings.ingestion_manifest_path
        if not path.exists():
            return {}
        with open(path, encoding="utf-8") as f:
            manifest: dict[str, dict[str, Any]] = json.load(f)
        return manifest

    def save_manifest(self, manifest: dict[str, dict[str, Any]]) -> None:
        """Atomically write the ingestion manifest."""
        path = self.settings.ingestion_manifest_path
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
        os.replace(tmp_path, path)

    # ---------- file discovery / loading ----------

    @staticmethod
    def _file_hash(path: Path) -> str:
        digest = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(65536), b""):
                digest.update(block)
        return f"sha256:{digest.hexdigest()}"

    @staticmethod
    def _load_file(path: Path) -> list[Document]:
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            return load_pdf(path)
        loader_cls = _LOADERS.get(suffix)
        if loader_cls is None:
            return []
        documents: list[Document] = loader_cls(str(path)).load()
        return documents

    def _discover_files(self, directory: Path) -> list[Path]:
        return sorted(
            p
            for p in directory.rglob("*")
            if p.is_file() and p.suffix.lower() in _SUPPORTED_EXTENSIONS
        )

    # ---------- ingestion ----------

    def ingest(
        self,
        directory: Path | None = None,
        *,
        full_rebuild: bool = False,
        remove: str | None = None,
    ) -> dict[str, int]:
        """Run incremental ingestion over ``directory``.

        Args:
            directory: Documents directory. Defaults to ``settings.documents_directory``.
            full_rebuild: If True, wipe the collection and manifest before ingesting.
            remove: If set, remove a single document (by its manifest key, i.e. the
                path relative to ``directory``) and return immediately.

        Returns:
            Summary counts: ``added``, ``updated``, ``removed``, ``unchanged``.
        """
        docs_dir = directory or self.settings.documents_directory
        vector_store = self.get_vector_store()
        manifest = self.load_manifest()

        if remove is not None:
            return self._remove_document(vector_store, manifest, remove)

        if full_rebuild:
            self._reset_collection(vector_store)
            manifest = {}

        docs_dir.mkdir(parents=True, exist_ok=True)

        summary = {"added": 0, "updated": 0, "removed": 0, "unchanged": 0}

        current_files = self._discover_files(docs_dir)
        current_keys = {str(p.relative_to(docs_dir).as_posix()) for p in current_files}

        # Files removed from disk since the last ingestion.
        for key in list(manifest.keys()):
            if key not in current_keys:
                old_ids = manifest[key].get("chunk_ids", [])
                if old_ids:
                    vector_store.delete(ids=old_ids)
                del manifest[key]
                summary["removed"] += 1

        # New, changed, and unchanged files.
        for path in current_files:
            key = str(path.relative_to(docs_dir).as_posix())
            file_hash = self._file_hash(path)
            existing = manifest.get(key)

            if existing is not None and existing.get("file_hash") == file_hash:
                summary["unchanged"] += 1
                continue

            docs = self._load_file(path)
            chunks = chunk_documents(docs, self.settings)
            chunk_ids = [c.metadata["chunk_id"] for c in chunks]

            if existing is not None:
                old_ids = existing.get("chunk_ids", [])
                if old_ids:
                    vector_store.delete(ids=old_ids)
                summary["updated"] += 1
            else:
                summary["added"] += 1

            if chunks:
                vector_store.add_documents(chunks, ids=chunk_ids)

            manifest[key] = {
                "file_hash": file_hash,
                "chunk_ids": chunk_ids,
                "ingested_at": datetime.now(timezone.utc).isoformat(),
            }

        self.save_manifest(manifest)
        return summary

    def list_documents(self) -> list[dict[str, Any]]:
        """Return manifest entries as a list of summary dicts."""
        manifest = self.load_manifest()
        return [
            {
                "document": key,
                "chunk_count": len(entry.get("chunk_ids", [])),
                "ingested_at": entry.get("ingested_at"),
            }
            for key, entry in sorted(manifest.items())
        ]

    # ---------- internal helpers ----------

    def _remove_document(
        self, vector_store: Chroma, manifest: dict[str, dict[str, Any]], key: str
    ) -> dict[str, int]:
        entry = manifest.pop(key, None)
        if entry is None:
            return {"added": 0, "updated": 0, "removed": 0, "unchanged": 0}
        old_ids = entry.get("chunk_ids", [])
        if old_ids:
            vector_store.delete(ids=old_ids)
        self.save_manifest(manifest)
        return {"added": 0, "updated": 0, "removed": 1, "unchanged": 0}

    def _reset_collection(self, vector_store: Chroma) -> None:
        """Delete all vectors currently in the collection."""
        existing = vector_store.get()
        ids = existing.get("ids", [])
        if ids:
            vector_store.delete(ids=ids)

"""Tests for incremental, manifest-driven document ingestion."""

from pathlib import Path
from unittest.mock import patch

from medical_device_agent.config import Settings
from medical_device_agent.rag.ingestion import DocumentIngestion


def _make_settings(tmp_path: Path, collection: str) -> Settings:
    return Settings(
        deepseek_api_key="test-key",
        documents_directory=tmp_path / "documents",
        chroma_persist_directory=tmp_path / "chroma_db",
        ingestion_manifest_path=tmp_path / "manifest.json",
        chroma_collection_name=collection,
        semantic_chunking_enabled=False,
        min_chunk_size=10,
        max_chunk_size=500,
        chunk_size=200,
        chunk_overlap=20,
    )


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_ingest_two_files_creates_manifest_and_vectors(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, "test_ingest_basic")
    docs_dir = settings.documents_directory
    _write(docs_dir / "a.txt", "Document A content. " * 5)
    _write(docs_dir / "b.txt", "Document B content. " * 5)

    ingestion = DocumentIngestion(settings)
    summary = ingestion.ingest(docs_dir)

    assert summary["added"] == 2
    manifest = ingestion.load_manifest()
    assert set(manifest.keys()) == {"a.txt", "b.txt"}

    total_chunks = sum(len(e["chunk_ids"]) for e in manifest.values())
    store = ingestion.get_vector_store()
    assert len(store.get()["ids"]) == total_chunks


def test_modify_one_file_only_changes_its_chunks(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, "test_ingest_modify")
    docs_dir = settings.documents_directory
    _write(docs_dir / "a.txt", "Document A content. " * 5)
    _write(docs_dir / "b.txt", "Document B content. " * 5)

    ingestion = DocumentIngestion(settings)
    ingestion.ingest(docs_dir)
    manifest_before = ingestion.load_manifest()

    _write(docs_dir / "a.txt", "Completely different content for A. " * 5)
    summary = ingestion.ingest(docs_dir)
    manifest_after = ingestion.load_manifest()

    assert summary["updated"] == 1
    assert summary["unchanged"] == 1
    assert manifest_after["b.txt"]["chunk_ids"] == manifest_before["b.txt"]["chunk_ids"]
    assert manifest_after["a.txt"]["chunk_ids"] != manifest_before["a.txt"]["chunk_ids"]


def test_delete_file_removes_chunks(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, "test_ingest_delete")
    docs_dir = settings.documents_directory
    _write(docs_dir / "a.txt", "Document A content. " * 5)
    _write(docs_dir / "b.txt", "Document B content. " * 5)

    ingestion = DocumentIngestion(settings)
    ingestion.ingest(docs_dir)

    (docs_dir / "b.txt").unlink()
    summary = ingestion.ingest(docs_dir)
    manifest = ingestion.load_manifest()

    assert summary["removed"] == 1
    assert "b.txt" not in manifest

    total_chunks = sum(len(e["chunk_ids"]) for e in manifest.values())
    store = ingestion.get_vector_store()
    assert len(store.get()["ids"]) == total_chunks


def test_remove_command_drops_document(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, "test_ingest_remove_cmd")
    docs_dir = settings.documents_directory
    _write(docs_dir / "a.txt", "Document A content. " * 5)

    ingestion = DocumentIngestion(settings)
    ingestion.ingest(docs_dir)

    summary = ingestion.ingest(docs_dir, remove="a.txt")
    manifest = ingestion.load_manifest()

    assert summary["removed"] == 1
    assert manifest == {}
    store = ingestion.get_vector_store()
    assert store.get()["ids"] == []


def test_reingest_unchanged_skips_embedding(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, "test_ingest_noop")
    docs_dir = settings.documents_directory
    _write(docs_dir / "a.txt", "Document A content. " * 5)

    ingestion = DocumentIngestion(settings)
    ingestion.ingest(docs_dir)

    from medical_device_agent.rag import vectorstore as vs_module

    embeddings = vs_module.get_embeddings()
    # Pydantic v2 models forbid setting non-field attributes on an instance,
    # so patch the bound method on the class instead.
    with patch.object(
        type(embeddings), "embed_documents", wraps=embeddings.embed_documents
    ) as spy:
        summary = ingestion.ingest(docs_dir)

    assert summary == {"added": 0, "updated": 0, "removed": 0, "unchanged": 1}
    spy.assert_not_called()

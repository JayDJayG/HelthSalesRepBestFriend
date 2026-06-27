"""Tests for the agent tooling layer."""

from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.documents import Document

from medical_device_agent.config import Settings
from medical_device_agent.rag.ingestion import DocumentIngestion
from medical_device_agent.tools import make_retrieval_tools
from medical_device_agent.tools.retrieval_tools import _search
from medical_device_agent.tools.scope_tool import check_scope
from medical_device_agent.tools.units_tool import convert_units


def _settings() -> Settings:
    return Settings(deepseek_api_key="test-key", retrieval_score_threshold=0.4)


def _make_ingestion_settings(tmp_path: Path, collection: str) -> Settings:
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
        retrieval_score_threshold=0.4,
    )


# ---------- retrieve_technical_data / _search ----------


def test_search_filters_below_threshold() -> None:
    settings = _settings()
    high = Document(
        page_content="18G catheter", metadata={"document_name": "a.txt", "chunk_id": "1"}
    )
    low = Document(page_content="unrelated", metadata={"document_name": "b.txt", "chunk_id": "2"})

    vector_store = MagicMock()
    vector_store.similarity_search_with_relevance_scores.return_value = [(high, 0.8), (low, 0.1)]

    chunks = _search(vector_store, settings, "catheter gauge")

    assert len(chunks) == 1
    assert chunks[0]["document_name"] == "a.txt"
    assert chunks[0]["relevance_score"] == 0.8


def test_search_returns_empty_when_all_below_threshold() -> None:
    settings = _settings()
    low_a = Document(page_content="x", metadata={"document_name": "a.txt", "chunk_id": "1"})
    low_b = Document(page_content="y", metadata={"document_name": "b.txt", "chunk_id": "2"})

    vector_store = MagicMock()
    vector_store.similarity_search_with_relevance_scores.return_value = [(low_a, 0.2), (low_b, 0.1)]

    assert _search(vector_store, settings, "catheter gauge") == []


# ---------- convert_units ----------


def test_convert_units_gauge_to_mm_matches_reference() -> None:
    result = convert_units.invoke({"value": 18, "from_unit": "G", "to_unit": "mm"})

    assert result["unit"] == "mm"
    assert abs(result["value"] - 1.27) < 0.01


def test_convert_units_french_to_mm() -> None:
    result = convert_units.invoke({"value": 6, "from_unit": "Fr", "to_unit": "mm"})

    assert result["unit"] == "mm"
    assert abs(result["value"] - 2.0) < 0.01


def test_convert_units_unknown_unit_returns_error_dict() -> None:
    result = convert_units.invoke({"value": 1, "from_unit": "furlong", "to_unit": "mm"})

    assert "error" in result


# ---------- check_scope ----------


def test_check_scope_technical_query() -> None:
    result = check_scope.invoke({"query": "What is the outer diameter of the 18G catheter?"})

    assert result == {"in_scope": True, "category": "technical"}


def test_check_scope_clinical_advice_query() -> None:
    result = check_scope.invoke({"query": "Should I use this catheter on my patient?"})

    assert result["in_scope"] is False
    assert result["category"] == "clinical_advice"


def test_check_scope_out_of_scope_query() -> None:
    result = check_scope.invoke({"query": "Tell me a joke about doctors."})

    assert result["in_scope"] is False
    assert result["category"] == "out_of_scope"


# ---------- compare_device_specs (integration) ----------


def test_compare_device_specs_flags_missing_document(tmp_path: Path) -> None:
    settings = _make_ingestion_settings(tmp_path, "test_tools_compare")
    docs_dir = settings.documents_directory
    docs_dir.mkdir(parents=True)
    (docs_dir / "a.txt").write_text(
        "The catheter gauge is 18G with an outer diameter of 1.27 mm. " * 3
    )
    (docs_dir / "b.txt").write_text(
        "This product ships in a recyclable cardboard box with foam padding. " * 3
    )

    ingestion = DocumentIngestion(settings)
    ingestion.ingest(docs_dir)

    tools = make_retrieval_tools(settings)
    compare = next(t for t in tools if t.name == "compare_device_specs")

    result = compare.invoke(
        {"document_a": "a.txt", "document_b": "b.txt", "attribute": "catheter gauge outer diameter"}
    )

    assert result["document_a"]["document_name"] == "a.txt"
    assert "matches" in result["document_a"]
    assert result["document_a"]["matches"][0]["document_name"] == "a.txt"

    assert result["document_b"]["document_name"] == "b.txt"
    assert result["document_b"].get("missing") is True


def test_list_documents_and_metadata(tmp_path: Path) -> None:
    settings = _make_ingestion_settings(tmp_path, "test_tools_metadata")
    docs_dir = settings.documents_directory
    docs_dir.mkdir(parents=True)
    (docs_dir / "a.txt").write_text("The catheter gauge is 18G. " * 5)

    ingestion = DocumentIngestion(settings)
    ingestion.ingest(docs_dir)

    tools = make_retrieval_tools(settings)
    list_documents = next(t for t in tools if t.name == "list_documents")
    get_document_metadata = next(t for t in tools if t.name == "get_document_metadata")

    documents = list_documents.invoke({})
    assert documents[0]["document"] == "a.txt"

    metadata = get_document_metadata.invoke({"document_name": "a.txt"})
    assert metadata["document_name"] == "a.txt"
    assert metadata["chunk_count"] >= 1

    missing = get_document_metadata.invoke({"document_name": "missing.txt"})
    assert "error" in missing

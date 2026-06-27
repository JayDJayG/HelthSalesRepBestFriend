"""Tests for hybrid structure-aware + semantic chunking."""

from langchain_core.documents import Document

from medical_device_agent.config import Settings
from medical_device_agent.rag.chunking import _split_into_sections, chunk_documents


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "deepseek_api_key": "test-key",
        "semantic_chunking_enabled": False,
        "min_chunk_size": 50,
        "max_chunk_size": 1000,
        "chunk_overlap": 50,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def test_split_into_sections_markdown_headings() -> None:
    text = (
        "# Section One\n"
        "This is the body of section one with enough text to matter.\n\n"
        "# Section Two\n"
        "This is the body of section two with different content entirely."
    )
    sections = _split_into_sections(text)

    assert [heading for heading, _ in sections] == ["# Section One", "# Section Two"]
    assert "section one" in sections[0][1].lower()
    assert "section two" in sections[1][1].lower()


def test_split_into_sections_numbered_and_caps_headings() -> None:
    text = (
        "3.2 Technical Specifications\n"
        "Outer diameter is 1.2mm and length is 120cm for this device.\n\n"
        "INDICATIONS FOR USE\n"
        "Indicated for use in adult patients requiring vascular access."
    )
    sections = _split_into_sections(text)

    assert sections[0][0] == "3.2 Technical Specifications"
    assert sections[1][0] == "INDICATIONS FOR USE"


def test_split_into_sections_no_heading_keeps_content() -> None:
    text = "Just a plain paragraph with no heading-like lines at all here."
    sections = _split_into_sections(text)

    assert len(sections) == 1
    assert sections[0][0] is None
    assert sections[0][1] == text


def test_chunk_documents_respects_section_boundaries() -> None:
    body_one = "Alpha content. " * 10  # ~150 chars
    body_two = "Beta content. " * 10  # ~140 chars
    text = f"# Section One\n{body_one}\n\n# Section Two\n{body_two}"

    doc = Document(page_content=text, metadata={"source": "spec.pdf"})
    chunks = chunk_documents([doc], _settings())

    assert len(chunks) == 2
    assert chunks[0].metadata["section_heading"] == "# Section One"
    assert chunks[1].metadata["section_heading"] == "# Section Two"
    assert chunks[0].metadata["document_name"] == "spec.pdf"
    assert chunks[0].metadata["chunk_index"] == 0
    assert chunks[1].metadata["chunk_index"] == 1

    for chunk in chunks:
        assert _settings().min_chunk_size <= len(chunk.page_content) <= _settings().max_chunk_size


def test_chunk_id_is_deterministic_and_content_sensitive() -> None:
    doc = Document(page_content="Catheter gauge: 18G. " * 5, metadata={"source": "ifu.pdf"})
    settings = _settings()

    chunks_a = chunk_documents([doc], settings)
    chunks_b = chunk_documents([doc], settings)

    assert [c.metadata["chunk_id"] for c in chunks_a] == [c.metadata["chunk_id"] for c in chunks_b]

    other_doc = Document(
        page_content="Different content entirely. " * 5, metadata={"source": "ifu.pdf"}
    )
    other_chunks = chunk_documents([other_doc], settings)
    assert chunks_a[0].metadata["chunk_id"] != other_chunks[0].metadata["chunk_id"]


def test_oversized_section_is_hard_split() -> None:
    # A long, unbroken "table" with no sentence punctuation or newlines.
    table_text = "VAL," * 1250  # 5000 chars, no '.', '!', '?', or '\n'
    doc = Document(page_content=table_text, metadata={"source": "table.pdf"})

    settings = _settings(max_chunk_size=500, min_chunk_size=100, chunk_overlap=20)
    chunks = chunk_documents([doc], settings)

    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk.page_content) <= settings.max_chunk_size


def test_undersized_sections_are_merged() -> None:
    text = (
        "# A\nshort\n\n"
        "# B\nalso short\n\n"
        "# C\n" + ("padding content here. " * 10)
    )
    doc = Document(page_content=text, metadata={"source": "small.pdf"})

    settings = _settings(min_chunk_size=80, max_chunk_size=1000)
    chunks = chunk_documents([doc], settings)

    # The two tiny sections should have been folded into the following
    # section's chunk rather than producing standalone sub-threshold chunks.
    assert len(chunks) == 1
    assert len(chunks[0].page_content) >= settings.min_chunk_size
    assert "short" in chunks[0].page_content
    assert "also short" in chunks[0].page_content
    assert "padding" in chunks[0].page_content

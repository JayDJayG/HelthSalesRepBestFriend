"""Hybrid structure-aware + semantic chunking for medical device documentation."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain_text_splitters import RecursiveCharacterTextSplitter

from ..config import Settings
from .vectorstore import get_embeddings

# Heading-like line patterns used for structure-aware pre-splitting.
_MARKDOWN_HEADING = re.compile(r"^#{1,6}\s+\S.*$")
_NUMBERED_SECTION = re.compile(r"^\d+(?:\.\d+){0,3}\s+[A-Z][^\n]{0,100}$")
_ALL_CAPS_HEADING = re.compile(r"^[A-Z][A-Z0-9 \-/&,()]{3,80}$")

# Minimum number of sentence-like breaks for semantic chunking to be worthwhile.
_MIN_SENTENCES_FOR_SEMANTIC = 3


def _is_heading(line: str) -> bool:
    """Return True if a line looks like a section heading."""
    stripped = line.strip()
    if not stripped or len(stripped) > 120:
        return False
    return bool(
        _MARKDOWN_HEADING.match(stripped)
        or _NUMBERED_SECTION.match(stripped)
        or _ALL_CAPS_HEADING.match(stripped)
    )


def _split_into_sections(text: str) -> list[tuple[str | None, str]]:
    """Split text into (heading, body) pairs based on heading-like lines.

    The first section may have ``heading is None`` if content precedes the
    first detected heading. Sections with empty bodies are dropped.
    """
    lines = text.split("\n")
    raw_sections: list[tuple[str | None, list[str]]] = []
    current_heading: str | None = None
    current_body: list[str] = []

    for line in lines:
        if _is_heading(line):
            raw_sections.append((current_heading, current_body))
            current_heading = line.strip()
            current_body = []
        else:
            current_body.append(line)
    raw_sections.append((current_heading, current_body))

    sections: list[tuple[str | None, str]] = []
    for heading, body_lines in raw_sections:
        body_text = "\n".join(body_lines).strip()
        if body_text:
            sections.append((heading, body_text))
    return sections


def _semantic_split(text: str, settings: Settings) -> list[str]:
    """Split a section's text into semantically-coherent pieces."""
    sentence_breaks = len(re.findall(r"[.!?]\s+|\n", text))
    if not settings.semantic_chunking_enabled or sentence_breaks < _MIN_SENTENCES_FOR_SEMANTIC:
        return [text]

    chunker = SemanticChunker(
        get_embeddings(),
        breakpoint_threshold_type=settings.semantic_breakpoint_threshold_type,  # type: ignore[arg-type]
        breakpoint_threshold_amount=settings.semantic_breakpoint_threshold_amount,
    )
    pieces = [p for p in chunker.split_text(text) if p.strip()]
    return pieces or [text]


def _hard_split(text: str, settings: Settings) -> list[str]:
    """Split oversized text with a fixed-size fallback splitter."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.max_chunk_size,
        chunk_overlap=settings.chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_text(text)


# A (section_heading, text) pair carried through the guardrail pipeline.
_Piece = tuple[str | None, str]


def _apply_size_guardrails(pieces: list[_Piece], settings: Settings) -> list[_Piece]:
    """Merge undersized pieces into neighbors and hard-split oversized ones.

    Operates across section boundaries within a document so that short
    sections (e.g. a one-line "Gauge: 18G" section) get folded into adjacent
    content rather than producing tiny standalone chunks. When pieces are
    merged, the heading of the *later* piece is kept (it best describes the
    bulk of the merged content); a trailing undersized remainder is folded
    into the previous chunk, keeping that chunk's heading.
    """
    # Hard-split anything too large.
    split_pieces: list[_Piece] = []
    for heading, text in pieces:
        if len(text) > settings.max_chunk_size:
            split_pieces.extend((heading, part) for part in _hard_split(text, settings))
        else:
            split_pieces.append((heading, text))

    # Merge anything too small with the following piece(s).
    merged: list[_Piece] = []
    buffer_text = ""
    for heading, text in split_pieces:
        combined_text = f"{buffer_text}\n\n{text}" if buffer_text else text
        if len(combined_text) < settings.min_chunk_size:
            buffer_text = combined_text
            continue
        merged.append((heading, combined_text))
        buffer_text = ""
    if buffer_text:
        if merged:
            prev_heading, prev_text = merged[-1]
            merged[-1] = (prev_heading, f"{prev_text}\n\n{buffer_text}")
        else:
            merged.append((None, buffer_text))

    # A merge could push a piece back over the max size; re-split if needed.
    final: list[_Piece] = []
    for heading, text in merged:
        if len(text) > settings.max_chunk_size:
            final.extend((heading, part) for part in _hard_split(text, settings))
        else:
            final.append((heading, text))
    return final


def _document_name(doc: Document) -> str:
    source = doc.metadata.get("source")
    if source:
        return Path(source).name
    return str(doc.metadata.get("document_name", "unknown"))


def _chunk_id(document_name: str, chunk_index: int, text: str) -> str:
    """Deterministic id for a chunk, used for idempotent vector store upserts.

    Includes ``chunk_index`` so that repeated boilerplate text (e.g. running
    headers/footers appearing on multiple pages) doesn't collide on the same id.
    """
    digest = hashlib.sha256(f"{document_name}:{chunk_index}:{text}".encode())
    return digest.hexdigest()[:16]


def chunk_documents(docs: list[Document], settings: Settings) -> list[Document]:
    """Hybrid structure-aware + semantic chunker.

    Splits each document on heading-like boundaries, semantically chunks the
    text within each section (when enabled and worthwhile), applies min/max
    size guardrails, and enriches metadata with ``document_name``,
    ``section_heading``, deterministic ``chunk_id``, and ``chunk_index``.
    """
    chunks: list[Document] = []
    next_chunk_index: dict[str, int] = {}

    for doc in docs:
        document_name = _document_name(doc)

        pieces: list[_Piece]
        if doc.metadata.get("content_type") == "table":
            # Each row was rendered as its own "column: value" piece by the
            # PDF loader; feed them through the same size guardrails as
            # prose pieces (small adjacent rows get merged, oversized rows
            # get hard-split) instead of re-splitting their text.
            pieces = [(None, row) for row in doc.page_content.split("\n\n") if row.strip()]
        else:
            pieces = []
            for heading, body in _split_into_sections(doc.page_content):
                for text in _semantic_split(body, settings):
                    pieces.append((heading, text))

        for heading, text in _apply_size_guardrails(pieces, settings):
            chunk_index = next_chunk_index.get(document_name, 0)
            next_chunk_index[document_name] = chunk_index + 1

            metadata = dict(doc.metadata)
            metadata["document_name"] = document_name
            if heading:
                metadata["section_heading"] = heading
            metadata["chunk_index"] = chunk_index
            metadata["chunk_id"] = _chunk_id(document_name, chunk_index, text)
            chunks.append(Document(page_content=text, metadata=metadata))

    return chunks

"""Table-aware PDF loading via pdfplumber.

``PyPDFLoader``'s plain text extraction reads multi-column tables in a
column-major order, scattering each row's label, test level, and guidance
text across the page (and often across chunk boundaries). This loader
extracts tables separately and renders each row as a self-contained
"column: value" sentence, so a row's label stays attached to its value and
embeds well against natural-language queries about that specific row.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pdfplumber
from langchain_core.documents import Document

# Rows from the same table are joined with a blank line so chunking.py can
# split them back into individual pieces for its size guardrails.
_ROW_SEPARATOR = "\n\n"


def _cell(value: str | None) -> str:
    return " ".join(value.split()) if value else ""


def _render_row(header: list[str | None], row: list[str | None]) -> str:
    """Render one table row as "column: value" sentences, skipping empty cells."""
    parts = []
    for column, value in zip(header, row):
        value_text = _cell(value)
        if not value_text:
            continue
        column_text = _cell(column)
        parts.append(f"{column_text}: {value_text}" if column_text else value_text)
    return ". ".join(parts) + ("." if parts else "")


def load_pdf(path: Path) -> list[Document]:
    """Load a PDF, splitting each page into prose text and table rows.

    Tables are extracted via ``pdfplumber.Page.find_tables`` and removed from
    the page before extracting the surrounding prose text, so table content
    isn't duplicated between the two. Each table becomes one Document whose
    ``page_content`` is its data rows rendered as "column: value" sentences
    (one per row, joined by blank lines) and tagged with ``content_type:
    "table"``, so ``chunk_documents`` can split it back into per-row pieces
    for its size guardrails instead of re-splitting the raw table text.
    """
    documents: list[Document] = []

    with pdfplumber.open(path) as pdf:
        total_pages = len(pdf.pages)
        for page_index, page in enumerate(pdf.pages):
            base_metadata: dict[str, Any] = {
                "source": str(path),
                "page": page_index,
                "page_label": str(page_index + 1),
                "total_pages": total_pages,
            }

            tables = page.find_tables()
            text_page = page
            for table in tables:
                text_page = text_page.outside_bbox(table.bbox)
            text = (text_page.extract_text() or "").strip()
            if text:
                documents.append(Document(page_content=text, metadata=dict(base_metadata)))

            for table_index, table in enumerate(tables):
                rows = table.extract()
                if len(rows) < 2:
                    continue
                header, *body = rows
                row_texts = [t for r in body if (t := _render_row(header, r))]
                if not row_texts:
                    continue
                metadata = dict(base_metadata)
                metadata["content_type"] = "table"
                metadata["table_index"] = table_index
                documents.append(
                    Document(page_content=_ROW_SEPARATOR.join(row_texts), metadata=metadata)
                )

    return documents

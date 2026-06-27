"""Tests for table-aware PDF loading."""

from pathlib import Path

from medical_device_agent.rag.pdf_tables import _render_row, load_pdf

_SAMPLE_PDF = Path("data/documents/PillCam_Genius.pdf")


def test_render_row_pairs_column_with_value() -> None:
    header = ["Immunity test", "IEC 60601 test level", "Electromagnetic environment - guidance"]
    row = ["IEC 61000-4-3\nRadiated RF", "10 V/m\n80 MHz to 2.7 GHz", "[E] = 10 V/m"]

    text = _render_row(header, row)

    assert "Immunity test: IEC 61000-4-3 Radiated RF." in text
    assert "IEC 60601 test level: 10 V/m 80 MHz to 2.7 GHz." in text
    assert "Electromagnetic environment - guidance: [E] = 10 V/m." in text


def test_render_row_skips_empty_cells() -> None:
    header = ["Immunity test", "IEC 60601 test level", "Electromagnetic environment - guidance"]
    row = [None, "385 MHz", "27 V/m"]

    text = _render_row(header, row)

    assert "Immunity test" not in text
    assert text == "IEC 60601 test level: 385 MHz. Electromagnetic environment - guidance: 27 V/m."


def test_load_pdf_keeps_table_rows_coherent() -> None:
    documents = load_pdf(_SAMPLE_PDF)

    table_docs = [d for d in documents if d.metadata.get("content_type") == "table"]
    assert table_docs

    # The radiated-RF immunity row's test level ("10 V/m") and its guidance
    # value ("[E] = 10 V/m") must land in the same row -- previously, plain
    # text extraction scattered them across separate chunks.
    matches = [
        row
        for doc in table_docs
        for row in doc.page_content.split("\n\n")
        if "Radiated RF" in row
    ]
    assert matches
    assert any("10 V/m" in row and "[E] = 10 V/m" in row for row in matches)

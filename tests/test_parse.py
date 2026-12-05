from __future__ import annotations

import logging

import pytest

from app.ingest.parse import (
    Section,
    TextBlock,
    build_sections,
    looks_like_heading,
    order_blocks,
    parse_pdf,
    remove_repeated_margin_text,
    repeated_margin_text,
)


def make_block(
    page_number: int,
    text: str,
    *,
    x0: float = 50,
    y0: float = 100,
    x1: float = 250,
    y1: float = 120,
    font_size: float = 10,
    bold: bool = False,
) -> TextBlock:
    return TextBlock(page_number, text, x0, y0, x1, y1, font_size, bold)


def test_order_blocks_reads_two_columns_top_to_bottom() -> None:
    blocks = [
        make_block(1, "right lower", x0=320, y0=200),
        make_block(1, "left lower", x0=50, y0=200),
        make_block(1, "right upper", x0=320, y0=100),
        make_block(1, "left upper", x0=50, y0=100),
    ]

    ordered = order_blocks(blocks, {1: 600})

    assert [block.text for block in ordered] == [
        "left upper",
        "left lower",
        "right upper",
        "right lower",
    ]


def test_repeated_margin_text_is_removed() -> None:
    blocks = [
        make_block(1, "Paper title", y0=20),
        make_block(2, "Paper title", y0=20),
        make_block(1, "Body text", y0=200),
        make_block(2, "Body text", y0=200),
    ]

    repeated = repeated_margin_text(blocks, {1: 800, 2: 800})
    filtered = remove_repeated_margin_text(blocks, repeated)

    assert repeated == {"paper title"}
    assert [block.text for block in filtered] == ["Body text", "Body text"]


def test_build_sections_stops_at_references_and_keeps_page_ranges() -> None:
    blocks = [
        make_block(1, "1 Introduction", font_size=14, bold=True),
        make_block(1, "Introduction text."),
        make_block(2, "2 Method", font_size=14, bold=True),
        make_block(2, "Method text."),
        make_block(3, "References", font_size=14, bold=True),
        make_block(3, "A paper citation."),
    ]

    sections = build_sections(blocks, page_count=3)

    assert sections == (
        Section("1 Introduction", 1, 1, "Introduction text."),
        Section("2 Method", 2, 2, "Method text."),
    )


def test_table_row_is_not_treated_as_a_section_heading() -> None:
    block = make_block(
        1,
        "0.0 5.77 24.6 0.2 4.95 25.5",
        font_size=12,
    )

    assert not looks_like_heading(block, median_font_size=10, markdown_headings=set())


def test_parse_pdf_preserves_pages_and_warns_for_low_text_pages(
    tmp_path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fitz = pytest.importorskip("pymupdf")
    path = tmp_path / "sample.pdf"

    document = fitz.open()
    page = document.new_page(width=600, height=800)
    page.insert_text((50, 100), "1 Introduction", fontsize=16, fontname="hebo")
    page.insert_text((50, 140), "This is enough text to establish a section and page mapping.")
    page.insert_text((50, 180), "More text makes the test document readable.")
    page = document.new_page(width=600, height=800)
    page.insert_text((50, 100), "References", fontsize=16, fontname="hebo")
    page.insert_text((50, 140), "A citation that should be removed.")
    document.save(path)
    document.close()

    with caplog.at_level(logging.WARNING):
        parsed = parse_pdf(path, low_text_threshold=80)

    assert parsed.page_count == 2
    assert parsed.sections[0].title == "1 Introduction"
    assert parsed.sections[0].page_start == 1
    assert "References" not in " ".join(section.title for section in parsed.sections)
    assert parsed.low_text_pages == (2,)
    assert any("page 2 has only" in record.message for record in caplog.records)


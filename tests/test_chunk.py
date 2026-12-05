from uuid import UUID

from app.ingest.chunk import ChunkSettings, chunk_sections
from app.ingest.parse import Section
from app.models import PaperMetadata


def test_chunks_do_not_cross_section_boundaries() -> None:
    paper = PaperMetadata(
        arxiv_id="1234.5678",
        title="A Paper",
        authors=[],
        abstract="",
        year=2024,
    )
    sections = [
        Section("1 Introduction", 1, 1, " ".join(["intro"] * 8)),
        Section("2 Method", 2, 3, " ".join(["method"] * 8)),
    ]

    chunks = chunk_sections(
        paper,
        sections,
        ChunkSettings(target_words=5, overlap_words=2),
    )

    assert [chunk.section for chunk in chunks] == [
        "1 Introduction",
        "1 Introduction",
        "2 Method",
        "2 Method",
    ]
    assert all("intro" not in chunk.text or chunk.section == "1 Introduction" for chunk in chunks)
    assert all("method" not in chunk.text or chunk.section == "2 Method" for chunk in chunks)


def test_chunk_ids_are_stable_and_embed_text_contains_context() -> None:
    paper = PaperMetadata(arxiv_id="1234.5678", title="A Paper", authors=[], abstract="")
    section = Section("1 Introduction", 1, 1, "one two three four five")

    first = chunk_sections(paper, [section], ChunkSettings(target_words=3, overlap_words=1))
    second = chunk_sections(paper, [section], ChunkSettings(target_words=3, overlap_words=1))

    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    UUID(first[0].chunk_id)
    assert first[0].embed_text.startswith("A Paper > 1 Introduction\n")


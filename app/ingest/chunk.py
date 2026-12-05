from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass
from typing import Iterable

from app.ingest.parse import Section
from app.models import ChunkRecord, PaperMetadata


@dataclass(frozen=True)
class ChunkSettings:
    target_words: int = 300
    overlap_words: int = 38

    def __post_init__(self) -> None:
        if self.target_words <= 0:
            raise ValueError("target_words must be positive")
        if self.overlap_words < 0:
            raise ValueError("overlap_words cannot be negative")
        if self.overlap_words >= self.target_words:
            raise ValueError("overlap_words must be smaller than target_words")


def _words(text: str) -> list[str]:
    return re.findall(r"\S+", text)


def _chunk_id(paper_id: str, section: str, index: int, text: str) -> str:
    value = f"{paper_id}|{section}|{index}|{text}".encode("utf-8")
    return str(uuid.UUID(bytes=hashlib.sha1(value).digest()[:16]))


def chunk_sections(
    paper: PaperMetadata,
    sections: Iterable[Section],
    settings: ChunkSettings | None = None,
) -> list[ChunkRecord]:
    settings = settings or ChunkSettings()
    chunks: list[ChunkRecord] = []
    chunk_index = 0

    for section in sections:
        words = _words(section.text)
        if not words:
            continue

        start = 0
        while start < len(words):
            end = min(start + settings.target_words, len(words))
            text = " ".join(words[start:end])
            chunks.append(
                ChunkRecord(
                    chunk_id=_chunk_id(paper.arxiv_id, section.title, chunk_index, text),
                    paper_id=paper.arxiv_id,
                    paper_title=paper.title,
                    section=section.title,
                    page_start=section.page_start,
                    page_end=section.page_end,
                    text=text,
                    embed_text=f"{paper.title} > {section.title}\n{text}",
                    chunk_index=chunk_index,
                )
            )
            chunk_index += 1

            if end == len(words):
                break
            start = max(start + 1, end - settings.overlap_words)

    return chunks


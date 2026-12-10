from __future__ import annotations

import re

from app.models import Citation, RetrievedChunk


CITATION_MARKER = re.compile(r"\[cite:([a-zA-Z0-9_-]+)\]")


def parse_citations(
    answer: str,
    chunks: list[RetrievedChunk],
) -> tuple[str, list[Citation], list[str]]:
    by_id = {chunk.chunk_id: chunk for chunk in chunks}
    by_id.update({str(index): chunk for index, chunk in enumerate(chunks, start=1)})
    citations: list[Citation] = []
    invalid: list[str] = []

    def replace(match: re.Match[str]) -> str:
        chunk_id = match.group(1)
        chunk = by_id.get(chunk_id)
        if chunk is None:
            invalid.append(chunk_id)
            return ""
        if chunk_id not in {citation.chunk_id for citation in citations}:
            citations.append(
                Citation(
                    chunk_id=chunk.chunk_id,
                    paper_id=chunk.paper_id,
                    section=chunk.section,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                )
            )
        return f"[p. {chunk.page_start}]"

    cleaned = CITATION_MARKER.sub(replace, answer).strip()
    return cleaned, citations, invalid

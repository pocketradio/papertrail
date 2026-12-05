from __future__ import annotations

from pydantic import BaseModel, Field


class PaperMetadata(BaseModel):
    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    year: int | None = None


class ChunkRecord(BaseModel):
    chunk_id: str
    paper_id: str
    paper_title: str
    section: str
    page_start: int
    page_end: int
    text: str
    embed_text: str
    chunk_index: int


class SubmitPapersRequest(BaseModel):
    arxiv_ids: list[str] = Field(min_length=1)


class PaperJob(BaseModel):
    arxiv_id: str
    status: str


class SubmitPapersResponse(BaseModel):
    jobs: list[PaperJob]


class PaperSummary(BaseModel):
    paper_id: str
    paper_title: str
    chunk_count: int


class JobStatusResponse(BaseModel):
    arxiv_id: str
    status: str
    error: str | None = None


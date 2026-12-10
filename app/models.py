from __future__ import annotations

from typing import Literal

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


class UploadPaperResponse(BaseModel):
    paper_id: str
    title: str
    status: str


class PaperSummary(BaseModel):
    paper_id: str
    paper_title: str
    chunk_count: int


class JobStatusResponse(BaseModel):
    arxiv_id: str
    status: str
    error: str | None = None


RetrievalMode = Literal["dense", "bm25", "hybrid", "hybrid-rerank"]


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    mode: RetrievalMode = "hybrid-rerank"
    top_k: int = Field(default=5, ge=1, le=100)
    paper_ids: list[str] | None = None
    generate: bool = False


class RetrievedChunk(BaseModel):
    chunk_id: str
    paper_id: str
    paper_title: str
    section: str
    page_start: int
    page_end: int
    text: str
    score: float
    source: str


class Citation(BaseModel):
    chunk_id: str
    paper_id: str
    section: str
    page_start: int
    page_end: int


class QueryResponse(BaseModel):
    question: str
    mode: RetrievalMode
    chunks: list[RetrievedChunk]
    timings_ms: dict[str, float]
    answer: str | None = None
    citations: list[Citation] = Field(default_factory=list)


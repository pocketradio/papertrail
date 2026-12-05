from __future__ import annotations

from pydantic import BaseModel, Field


class EvalQuestion(BaseModel):
    question_id: str
    question: str = Field(min_length=1)
    question_type: str
    paper_ids: list[str] = Field(min_length=1)
    gold_chunk_ids: list[str] = Field(default_factory=list)
    gold_pages: list[int] = Field(default_factory=list)
    answerable: bool = True
    verified: bool = False


class EvalCaseResult(BaseModel):
    question_id: str
    retrieved_chunk_ids: list[str]
    latency_ms: float
    recall_at_5: float
    reciprocal_rank_at_10: float
    refused: bool
    refusal_correct: bool
    citation_accuracy: float


class EvalSummary(BaseModel):
    question_count: int
    recall_at_5: float
    mrr_at_10: float
    mean_latency_ms: float
    refusal_accuracy: float
    citation_accuracy: float
    threshold: float | None = None
    cases: list[EvalCaseResult]

from __future__ import annotations

from pydantic import BaseModel, Field


class EvalQuestion(BaseModel):
    question_id: str
    question: str = Field(min_length=1)
    question_type: str
    paper_ids: list[str] = Field(min_length=1)
    gold_chunk_ids: list[str] = Field(default_factory=list)
    gold_pages: list[int] = Field(default_factory=list)
    gold_sections: list[str] = Field(default_factory=list)
    reference_answer: str | None = None
    required_terms: list[str] = Field(default_factory=list)
    answerable: bool = True
    verified: bool = False


class EvalCaseResult(BaseModel):
    question_id: str
    retrieved_chunk_ids: list[str]
    latency_ms: float
    recall_at_5: float
    precision_at_5: float
    reciprocal_rank_at_10: float
    ndcg_at_5: float
    refused: bool
    refusal_correct: bool
    citation_accuracy: float
    citation_precision: float
    citation_recall: float
    generation_success: bool
    answer: str | None = None
    answer_keyword_recall: float = 0.0
    answer_rubric_pass: bool = False
    error: str | None = None


class EvalSummary(BaseModel):
    question_count: int
    recall_at_5: float
    precision_at_5: float
    mrr_at_10: float
    ndcg_at_5: float
    mean_latency_ms: float
    p50_latency_ms: float
    p95_latency_ms: float
    refusal_accuracy: float
    citation_accuracy: float
    citation_precision: float
    citation_recall: float
    generation_success_rate: float
    answer_keyword_recall: float
    answer_rubric_pass_rate: float
    errors: int
    threshold: float | None = None
    cases: list[EvalCaseResult]

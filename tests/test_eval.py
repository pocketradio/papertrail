from __future__ import annotations

import asyncio

import pytest

from eval.draft_questions import draft_questions
from eval.metrics import calibrate_threshold, citation_accuracy, reciprocal_rank, recall_at_k
from eval.run_eval import run_evaluation
from eval.run_eval import _answer_keyword_recall
from eval.schema import EvalQuestion


def test_retrieval_metrics_use_ranked_chunk_ids() -> None:
    retrieved = ["other", "gold", "late"]
    gold = {"gold"}

    assert recall_at_k(retrieved, gold, 5) == 1.0
    assert reciprocal_rank(retrieved, gold, 10) == 0.5


def test_metrics_handle_missing_gold_and_citations() -> None:
    assert recall_at_k(["one"], set()) == 0.0
    assert reciprocal_rank(["one"], set()) == 0.0
    assert citation_accuracy([], set()) == 1.0
    assert citation_accuracy([4, 5], {4}) == 0.5


def test_threshold_calibration_chooses_best_boundary() -> None:
    threshold = calibrate_threshold([(0.9, True), (0.8, False), (0.2, False)])

    assert threshold == 0.9


def test_threshold_calibration_requires_samples() -> None:
    assert calibrate_threshold([]) is None


def test_answer_rubric_measures_required_term_coverage() -> None:
    assert _answer_keyword_recall("Dense retrieval uses semantic similarity.", ["dense", "semantic", "sparse"]) == 2 / 3
    assert _answer_keyword_recall("NOT_FOUND", ["dense"]) == 0.0


def test_question_drafts_are_unverified_until_human_review() -> None:
    questions = draft_questions("1234.5678", "A Paper", "2 Method")

    assert len(questions) == 3
    assert all(question.verified is False for question in questions)
    assert questions[-1].answerable is False


def test_question_schema_rejects_missing_paper_ids() -> None:
    with pytest.raises(ValueError):
        EvalQuestion(question_id="q1", question="What?", question_type="fact", paper_ids=[])


class FakeResponse:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, object]:
        return {
            "chunks": [{"chunk_id": "gold", "score": 0.9}],
            "timings_ms": {"total": 42.0},
            "answer": "NOT_FOUND",
            "citations": [],
        }


class FakeClient:
    def __init__(self, *args, **kwargs) -> None:
        return None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args) -> None:
        return None

    async def post(self, *args, **kwargs) -> FakeResponse:
        return FakeResponse()


def test_evaluation_writes_json_summary(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr("eval.run_eval.httpx.AsyncClient", FakeClient)
    input_path = tmp_path / "questions.json"
    output_path = tmp_path / "results.json"
    input_path.write_text(
        '[{"question_id":"q1","question":"What?","question_type":"fact",'
        '"paper_ids":["1234.5678"],"gold_chunk_ids":["gold"],"gold_pages":[],"answerable":true}]',
        encoding="utf-8",
    )

    summary = asyncio.run(run_evaluation(input_path, output_path, "http://test"))

    assert summary.recall_at_5 == 1.0
    assert summary.threshold == 0.9
    assert output_path.exists()

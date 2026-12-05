from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from pathlib import Path

import httpx

from eval.metrics import calibrate_threshold, citation_accuracy, reciprocal_rank, recall_at_k
from eval.schema import EvalCaseResult, EvalQuestion, EvalSummary


async def run_evaluation(input_path: Path, output_path: Path, base_url: str) -> EvalSummary:
    questions = [EvalQuestion.model_validate(item) for item in json.loads(input_path.read_text(encoding="utf-8"))]
    cases: list[EvalCaseResult] = []
    scores_and_labels: list[tuple[float, bool]] = []
    async with httpx.AsyncClient(base_url=base_url, timeout=180.0) as client:
        for question in questions:
            response = await client.post(
                "/query",
                json={"question": question.question, "mode": "hybrid-rerank", "top_k": 10, "paper_ids": question.paper_ids, "generate": True},
            )
            response.raise_for_status()
            payload = response.json()
            retrieved = [chunk["chunk_id"] for chunk in payload["chunks"]]
            scores_and_labels.extend(
                (float(chunk["score"]), chunk["chunk_id"] in set(question.gold_chunk_ids))
                for chunk in payload["chunks"]
            )
            citations = [citation["page_start"] for citation in payload["citations"]]
            refused = payload.get("answer") == "NOT_FOUND"
            cases.append(
                EvalCaseResult(
                    question_id=question.question_id,
                    retrieved_chunk_ids=retrieved,
                    latency_ms=float(payload["timings_ms"]["total"]),
                    recall_at_5=recall_at_k(retrieved, set(question.gold_chunk_ids)),
                    reciprocal_rank_at_10=reciprocal_rank(retrieved, set(question.gold_chunk_ids)),
                    refused=refused,
                    refusal_correct=refused == (not question.answerable),
                    citation_accuracy=citation_accuracy(citations, set(question.gold_pages)),
                )
            )
    count = len(cases)
    summary = EvalSummary(
        question_count=count,
        recall_at_5=statistics.mean(case.recall_at_5 for case in cases) if cases else 0.0,
        mrr_at_10=statistics.mean(case.reciprocal_rank_at_10 for case in cases) if cases else 0.0,
        mean_latency_ms=statistics.mean(case.latency_ms for case in cases) if cases else 0.0,
        refusal_accuracy=statistics.mean(case.refusal_correct for case in cases) if cases else 0.0,
        citation_accuracy=statistics.mean(case.citation_accuracy for case in cases) if cases else 0.0,
        threshold=calibrate_threshold(scores_and_labels),
        cases=cases,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("eval/questions.json"))
    parser.add_argument("--output", type=Path, default=Path("eval/results.json"))
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()
    asyncio.run(run_evaluation(args.input, args.output, args.base_url))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
from pathlib import Path

import httpx

from eval.metrics import calibrate_threshold, citation_accuracy, citation_recall, ndcg_at_k, precision_at_k, reciprocal_rank, recall_at_k
from eval.schema import EvalCaseResult, EvalQuestion, EvalSummary


def _relevance_labels(question: EvalQuestion, chunks: list[dict[str, object]]) -> tuple[list[str], set[str]]:
    if question.gold_sections:
        return [str(chunk.get("section", "")) for chunk in chunks], set(question.gold_sections)
    return [str(chunk["chunk_id"]) for chunk in chunks], set(question.gold_chunk_ids)


def _unique_in_rank_order(labels: list[str]) -> list[str]:
    return list(dict.fromkeys(labels))


def _answer_keyword_recall(answer: object, required_terms: list[str]) -> float:
    if not required_terms:
        return 0.0
    if not isinstance(answer, str) or answer == "NOT_FOUND":
        return 0.0
    text = answer.casefold()
    return sum(term.casefold() in text for term in required_terms) / len(required_terms)


async def run_evaluation(
    input_path: Path,
    output_path: Path,
    base_url: str,
    mode: str = "hybrid-rerank",
    repeats: int = 1,
    generate: bool = True,
) -> EvalSummary:
    questions = [EvalQuestion.model_validate(item) for item in json.loads(input_path.read_text(encoding="utf-8"))]
    cases: list[EvalCaseResult] = []
    scores_and_labels: list[tuple[float, bool]] = []
    async with httpx.AsyncClient(base_url=base_url, timeout=180.0) as client:
        for _ in range(repeats):
            for question in questions:
                try:
                    response = await client.post(
                        "/query",
                        json={"question": question.question, "mode": mode, "top_k": 10, "paper_ids": question.paper_ids, "generate": generate},
                    )
                    response.raise_for_status()
                    payload = response.json()
                    chunks = payload.get("chunks", [])
                    retrieved = [str(chunk["chunk_id"]) for chunk in chunks]
                    relevance_labels, gold = _relevance_labels(question, chunks)
                    raw_relevance_labels = relevance_labels
                    relevance_labels = _unique_in_rank_order(relevance_labels)
                    scores_and_labels.extend(
                        (float(chunk.get("score", 0.0)), label in gold)
                        for chunk, label in zip(chunks, raw_relevance_labels, strict=True)
                    )
                    citations = [citation["page_start"] for citation in payload.get("citations", [])]
                    answer = payload.get("answer")
                    refused = answer == "NOT_FOUND"
                    keyword_recall = _answer_keyword_recall(answer, question.required_terms)
                    timings = payload.get("timings_ms", {})
                    retrieval_latency = float(timings.get("total", 0.0))
                    generation_latency = float(timings.get("generation", 0.0))
                    cases.append(EvalCaseResult(
                        question_id=question.question_id,
                        retrieved_chunk_ids=retrieved,
                        latency_ms=retrieval_latency + generation_latency,
                        recall_at_5=recall_at_k(relevance_labels, gold),
                        precision_at_5=precision_at_k(relevance_labels, gold),
                        reciprocal_rank_at_10=reciprocal_rank(relevance_labels, gold),
                        ndcg_at_5=ndcg_at_k(relevance_labels, gold),
                        refused=refused,
                        refusal_correct=refused == (not question.answerable),
                        citation_accuracy=citation_accuracy(citations, set(question.gold_pages)),
                        citation_precision=citation_accuracy(citations, set(question.gold_pages)),
                        citation_recall=citation_recall(citations, set(question.gold_pages)),
                        generation_success=not generate or isinstance(answer, str) and bool(answer.strip()),
                        answer=answer if isinstance(answer, str) else None,
                        answer_keyword_recall=keyword_recall,
                        answer_rubric_pass=keyword_recall >= 0.6 if question.answerable else refused,
                    ))
                except Exception as exc:
                    cases.append(EvalCaseResult(
                        question_id=question.question_id,
                        retrieved_chunk_ids=[], latency_ms=0.0, recall_at_5=0.0, precision_at_5=0.0,
                        reciprocal_rank_at_10=0.0, ndcg_at_5=0.0, refused=False, refusal_correct=False,
                        citation_accuracy=0.0, citation_precision=0.0, citation_recall=0.0,
                        generation_success=False, error=type(exc).__name__,
                    ))
    latencies = [case.latency_ms for case in cases if case.latency_ms > 0]
    ordered = sorted(latencies)
    p95_index = max(0, min(len(ordered) - 1, int(len(ordered) * 0.95) - 1)) if ordered else 0
    question_by_id = {question.question_id: question for question in questions}
    answerable_cases = [case for case in cases if question_by_id[case.question_id].answerable]
    summary = EvalSummary(
        question_count=len(cases),
        recall_at_5=statistics.mean(case.recall_at_5 for case in cases) if cases else 0.0,
        precision_at_5=statistics.mean(case.precision_at_5 for case in cases) if cases else 0.0,
        mrr_at_10=statistics.mean(case.reciprocal_rank_at_10 for case in cases) if cases else 0.0,
        ndcg_at_5=statistics.mean(case.ndcg_at_5 for case in cases) if cases else 0.0,
        mean_latency_ms=statistics.mean(latencies) if latencies else 0.0,
        p50_latency_ms=statistics.median(latencies) if latencies else 0.0,
        p95_latency_ms=ordered[p95_index] if ordered else 0.0,
        refusal_accuracy=statistics.mean(case.refusal_correct for case in cases) if generate and cases else 0.0,
        citation_accuracy=statistics.mean(case.citation_accuracy for case in cases) if generate and cases else 0.0,
        citation_precision=statistics.mean(case.citation_precision for case in cases) if generate and cases else 0.0,
        citation_recall=statistics.mean(case.citation_recall for case in cases) if generate and cases else 0.0,
        generation_success_rate=statistics.mean(case.generation_success for case in cases) if generate and cases else 0.0,
        answer_keyword_recall=statistics.mean(case.answer_keyword_recall for case in answerable_cases) if generate and answerable_cases else 0.0,
        answer_rubric_pass_rate=statistics.mean(case.answer_rubric_pass for case in answerable_cases) if generate and answerable_cases else 0.0,
        errors=sum(case.error is not None for case in cases), cases=cases,
        threshold=calibrate_threshold(scores_and_labels),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(summary.model_dump_json(indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("eval/questions.json"))
    parser.add_argument("--output", type=Path, default=Path("eval/results.json"))
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--mode", choices=["dense", "bm25", "hybrid", "hybrid-rerank"], default="hybrid-rerank")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--no-generate", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    asyncio.run(run_evaluation(args.input, args.output, args.base_url, args.mode, args.repeats, not args.no_generate))


if __name__ == "__main__":
    main()

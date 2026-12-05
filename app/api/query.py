from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
import time

from app.metrics import (
    answer_refusals_total,
    citation_results_total,
    query_latency_seconds,
    query_requests_total,
    query_retrieved_chunks,
)
from app.models import QueryRequest, QueryResponse
from app.retrieval.service import RetrievalService


router = APIRouter(prefix="/query", tags=["query"])


@router.post("", response_model=QueryResponse)
async def query_papers(body: QueryRequest, request: Request) -> QueryResponse:
    started = time.perf_counter()
    outcome = "success"
    runtime = request.app.state.runtime
    try:
        if runtime.embedder is None:
            raise HTTPException(status_code=503, detail="retrieval is not ready")
        service = RetrievalService(runtime.embedder, runtime.store)
        result = await service.search(body.question, body.mode, body.top_k, body.paper_ids)
        query_retrieved_chunks.labels(mode=body.mode).observe(len(result.chunks))
        if not body.generate:
            return result
        if runtime.generator is None:
            raise HTTPException(status_code=503, detail="generation is not ready")
        generated = await runtime.generator.generate(body.question, result.chunks)
        result.answer = generated.answer
        result.citations = generated.citations
        if generated.answer == "NOT_FOUND":
            answer_refusals_total.inc()
        for _ in generated.citations:
            citation_results_total.labels(status="valid").inc()
        for _ in generated.invalid_citations:
            citation_results_total.labels(status="invalid").inc()
        if generated.invalid_citations:
            result.timings_ms["invalid_citations"] = float(len(generated.invalid_citations))
        return result
    except HTTPException as exc:
        outcome = f"http_{exc.status_code}"
        raise
    except Exception:
        outcome = "error"
        raise
    finally:
        query_requests_total.labels(mode=body.mode, outcome=outcome).inc()
        query_latency_seconds.labels(mode=body.mode).observe(time.perf_counter() - started)

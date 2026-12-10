from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
import time

from app.metrics import (
    answer_refusals_total,
    citation_results_total,
    generation_latency_seconds,
    generation_requests_total,
    generation_timeouts_total,
    generation_tokens_total,
    no_match_refusals_total,
    query_latency_seconds,
    query_requests_total,
    query_retrieved_chunks,
)
from app.models import QueryRequest, QueryResponse
from app.generation.evidence import has_relevant_evidence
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
        if not has_relevant_evidence(body.question, result.chunks):
            result.answer = "NOT_FOUND"
            answer_refusals_total.inc()
            no_match_refusals_total.inc()
            return result
        generation_started = time.perf_counter()
        try:
            generated = await runtime.generator.generate(body.question, result.chunks)
            generation_requests_total.labels(outcome="success").inc()
        except RuntimeError as exc:
            if str(exc) == "Ollama request timed out":
                generation_requests_total.labels(outcome="timeout").inc()
                generation_timeouts_total.inc()
            else:
                generation_requests_total.labels(outcome="error").inc()
            raise
        except Exception:
            generation_requests_total.labels(outcome="error").inc()
            raise
        finally:
            generation_elapsed = time.perf_counter() - generation_started
            generation_latency_seconds.observe(generation_elapsed)
            result.timings_ms["generation"] = round(generation_elapsed * 1000, 3)
        result.answer = generated.answer
        result.citations = generated.citations
        generation_tokens_total.labels(kind="prompt").inc(getattr(generated, "prompt_tokens", 0))
        generation_tokens_total.labels(kind="completion").inc(getattr(generated, "completion_tokens", 0))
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
    except RuntimeError as exc:
        if str(exc) == "Ollama request timed out":
            outcome = "generation_timeout"
            raise HTTPException(
                status_code=504,
                detail="generation timed out",
            ) from exc
        outcome = "error"
        raise
    except Exception:
        outcome = "error"
        raise
    finally:
        query_requests_total.labels(mode=body.mode, outcome=outcome).inc()
        query_latency_seconds.labels(mode=body.mode).observe(time.perf_counter() - started)

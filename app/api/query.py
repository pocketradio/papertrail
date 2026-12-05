from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.models import QueryRequest, QueryResponse
from app.retrieval.service import RetrievalService


router = APIRouter(prefix="/query", tags=["query"])


@router.post("", response_model=QueryResponse)
async def query_papers(body: QueryRequest, request: Request) -> QueryResponse:
    runtime = request.app.state.runtime
    if runtime.embedder is None:
        raise HTTPException(status_code=503, detail="retrieval is not ready")
    service = RetrievalService(runtime.embedder, runtime.store)
    result = await service.search(body.question, body.mode, body.top_k, body.paper_ids)
    if not body.generate:
        return result
    if runtime.generator is None:
        raise HTTPException(status_code=503, detail="generation is not ready")
    generated = await runtime.generator.generate(body.question, result.chunks)
    result.answer = generated.answer
    result.citations = generated.citations
    if generated.invalid_citations:
        result.timings_ms["invalid_citations"] = float(len(generated.invalid_citations))
    return result

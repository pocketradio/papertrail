from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request

from app.models import QueryRequest, QueryResponse
from app.retrieval.service import RetrievalService


router = APIRouter(prefix="/query", tags=["query"])


@router.post("", response_model=QueryResponse)
async def query_papers(body: QueryRequest, request: Request) -> QueryResponse:
    if body.generate:
        raise HTTPException(status_code=400, detail="generation is not available yet")
    runtime = request.app.state.runtime
    if runtime.embedder is None:
        raise HTTPException(status_code=503, detail="retrieval is not ready")
    service = RetrievalService(runtime.embedder, runtime.store)
    return await service.search(body.question, body.mode, body.top_k, body.paper_ids)

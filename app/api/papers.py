from __future__ import annotations

from arq import create_pool
from arq.connections import RedisSettings
from fastapi import APIRouter, HTTPException, Request, status

from app.ingest.pipeline import get_job_status, set_job_status
from app.models import (
    JobStatusResponse,
    PaperSummary,
    SubmitPapersRequest,
    SubmitPapersResponse,
)

router = APIRouter(prefix="/papers", tags=["papers"])


@router.post("", response_model=SubmitPapersResponse, status_code=status.HTTP_202_ACCEPTED)
async def submit_papers(body: SubmitPapersRequest, request: Request) -> SubmitPapersResponse:
    runtime = request.app.state.runtime
    queue = await create_pool(RedisSettings.from_dsn(runtime.settings.redis_url))
    try:
        jobs = []
        for arxiv_id in body.arxiv_ids:
            await set_job_status(runtime.redis, arxiv_id, "queued")
            await queue.enqueue_job("ingest_paper_job", arxiv_id)
            jobs.append({"arxiv_id": arxiv_id, "status": "queued"})
    finally:
        queue.close()

    return SubmitPapersResponse(jobs=jobs)


@router.get("", response_model=list[PaperSummary])
async def list_papers(request: Request) -> list[PaperSummary]:
    papers = await request.app.state.runtime.store.list_papers()
    return [PaperSummary.model_validate(paper) for paper in papers]


@router.get("/{arxiv_id}/status", response_model=JobStatusResponse)
async def paper_status(arxiv_id: str, request: Request) -> JobStatusResponse:
    result = await get_job_status(request.app.state.runtime.redis, arxiv_id)
    if result is None:
        raise HTTPException(status_code=404, detail="paper job not found")
    return result


@router.delete("/{arxiv_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_paper(arxiv_id: str, request: Request) -> None:
    runtime = request.app.state.runtime
    await runtime.store.delete_paper(arxiv_id)
    await runtime.redis.delete(f"papertrail:paper:{arxiv_id}:status")


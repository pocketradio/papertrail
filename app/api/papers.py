from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from arq import create_pool
from arq.connections import RedisSettings
from fastapi import APIRouter, File, HTTPException, Request, UploadFile, status

from app.ingest.pipeline import get_job_status, set_job_status
from app.models import (
    JobStatusResponse,
    PaperSummary,
    SubmitPapersRequest,
    SubmitPapersResponse,
    UploadPaperResponse,
)

router = APIRouter(prefix="/papers", tags=["papers"])
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 1024 * 1024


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


@router.post("/upload", response_model=UploadPaperResponse, status_code=status.HTTP_202_ACCEPTED)
async def upload_paper(request: Request, file: UploadFile = File(...)) -> UploadPaperResponse:
    filename = Path(file.filename or "").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="only PDF files are supported")

    runtime = request.app.state.runtime
    paper_id = f"upload-{uuid4().hex}"
    target_dir = runtime.settings.paper_storage_dir / "uploads"
    target_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = target_dir / f"{paper_id}.pdf"
    size = 0
    first_chunk = True
    try:
        with pdf_path.open("wb") as output:
            while chunk := await file.read(UPLOAD_CHUNK_BYTES):
                if first_chunk and not chunk.startswith(b"%PDF-"):
                    raise HTTPException(status_code=415, detail="uploaded file is not a PDF")
                first_chunk = False
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="PDF must be 25 MB or smaller")
                output.write(chunk)
    except HTTPException:
        pdf_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    await set_job_status(runtime.redis, paper_id, "queued")
    queue = await create_pool(RedisSettings.from_dsn(runtime.settings.redis_url))
    try:
        await queue.enqueue_job("ingest_local_paper_job", paper_id, filename, str(pdf_path))
    finally:
        queue.close()
    return UploadPaperResponse(paper_id=paper_id, title=filename, status="queued")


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


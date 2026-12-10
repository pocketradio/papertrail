from __future__ import annotations

import asyncio
import time
from pathlib import Path

from redis.asyncio import Redis

from app.ingest.chunk import ChunkSettings, chunk_sections
from app.ingest.parse import parse_pdf
from app.metrics import ingest_duration_seconds, ingest_jobs_total
from app.models import JobStatusResponse, PaperMetadata
from app.runtime import Runtime


async def set_job_status(
    redis: Redis,
    arxiv_id: str,
    status: str,
    error: str | None = None,
) -> None:
    values: dict[str, str] = {"status": status}
    if error:
        values["error"] = error
    else:
        values["error"] = ""
    await redis.hset(f"papertrail:paper:{arxiv_id}:status", mapping=values)


async def get_job_status(redis: Redis, arxiv_id: str) -> JobStatusResponse | None:
    values = await redis.hgetall(f"papertrail:paper:{arxiv_id}:status")
    if not values:
        return None
    return JobStatusResponse(
        arxiv_id=arxiv_id,
        status=str(values.get("status", "unknown")),
        error=str(values.get("error") or "") or None,
    )


async def ingest_paper(arxiv_id: str, runtime: Runtime) -> None:
    await set_job_status(runtime.redis, arxiv_id, "downloading")
    metadata = await runtime.arxiv.fetch_metadata(arxiv_id)
    pdf_path = await runtime.arxiv.download_pdf(arxiv_id)
    await ingest_local_paper(metadata, pdf_path, runtime)


async def ingest_local_paper(metadata: PaperMetadata, pdf_path: str | Path, runtime: Runtime) -> None:
    paper_id = metadata.arxiv_id
    started_at = time.perf_counter()
    try:
        await set_job_status(runtime.redis, paper_id, "parsing")

        parsed = await asyncio.to_thread(
            parse_pdf,
            pdf_path,
            runtime.settings.low_text_threshold,
        )

        await set_job_status(runtime.redis, paper_id, "chunking")
        chunks = chunk_sections(
            metadata,
            parsed.sections,
            ChunkSettings(
                target_words=runtime.settings.chunk_target_words,
                overlap_words=runtime.settings.chunk_overlap_words,
            ),
        )

        await set_job_status(runtime.redis, paper_id, "embedding")
        vectors = await runtime.embedder.embed(chunk.embed_text for chunk in chunks)

        await set_job_status(runtime.redis, paper_id, "indexing")
        await runtime.store.replace_paper(paper_id, chunks, vectors)
        await set_job_status(runtime.redis, paper_id, "done")
        ingest_jobs_total.labels(status="done").inc()
    except Exception as exc:
        await set_job_status(runtime.redis, paper_id, "failed", str(exc))
        ingest_jobs_total.labels(status="failed").inc()
        raise
    finally:
        ingest_duration_seconds.observe(time.perf_counter() - started_at)


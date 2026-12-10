from __future__ import annotations

from arq.connections import RedisSettings

from app.config import Settings
from app.ingest.arxiv import ArxivClient
from app.ingest.pipeline import ingest_local_paper, ingest_paper
from app.models import PaperMetadata
from app.retrieval.embed import LocalEmbedder
from app.retrieval.store import QdrantStore
from app.runtime import Runtime
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis


async def startup(ctx: dict[str, object]) -> None:
    settings = Settings()
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    qdrant = AsyncQdrantClient(url=settings.qdrant_url)
    store = QdrantStore(qdrant, settings.qdrant_collection, settings.dense_dimensions)
    await store.ensure_collection()
    ctx["runtime"] = Runtime(
        settings=settings,
        redis=redis,
        store=store,
        arxiv=ArxivClient(settings.paper_storage_dir, settings.arxiv_min_interval_seconds),
        embedder=LocalEmbedder(settings.dense_model, settings.sparse_model),
    )


async def shutdown(ctx: dict[str, object]) -> None:
    runtime = ctx.get("runtime")
    if runtime is None:
        return
    await runtime.redis.aclose()
    await runtime.store.client.close()


async def ingest_paper_job(ctx: dict[str, object], arxiv_id: str) -> None:
    await ingest_paper(arxiv_id, ctx["runtime"])


async def ingest_local_paper_job(
    ctx: dict[str, object],
    paper_id: str,
    title: str,
    pdf_path: str,
) -> None:
    await ingest_local_paper(
        PaperMetadata(arxiv_id=paper_id, title=title, authors=[], abstract=""),
        pdf_path,
        ctx["runtime"],
    )


class WorkerSettings:
    functions = [ingest_paper_job, ingest_local_paper_job]
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(Settings().redis_url)


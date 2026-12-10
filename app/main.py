from __future__ import annotations

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis

from app.api.health import router as health_router
from app.api.metrics import router as metrics_router
from app.api.papers import router as papers_router
from app.api.query import router as query_router
from app.config import Settings
from app.ingest.arxiv import ArxivClient
from app.generation.ollama import OllamaGenerator
from app.retrieval.embed import LocalEmbedder
from app.retrieval.store import QdrantStore
from app.runtime import Runtime


LOGGER = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()
    redis = Redis.from_url(settings.redis_url, decode_responses=True)
    qdrant = AsyncQdrantClient(url=settings.qdrant_url)
    try:
        store = QdrantStore(qdrant, settings.qdrant_collection, settings.dense_dimensions)
        try:
            await store.ensure_collection()
            await store.refresh_counts()
        except Exception:
            LOGGER.warning("qdrant collection is not ready", exc_info=True)
        app.state.runtime = Runtime(
            settings=settings,
            redis=redis,
            store=store,
            arxiv=ArxivClient(settings.paper_storage_dir, settings.arxiv_min_interval_seconds),
            embedder=LocalEmbedder(settings.dense_model, settings.sparse_model),
            generator=OllamaGenerator(
                settings.ollama_url,
                settings.ollama_model,
                settings.ollama_timeout_seconds,
                settings.ollama_retries,
                settings.ollama_max_tokens,
                settings.ollama_temperature,
                max_request_seconds=settings.ollama_timeout_seconds,
            ),
        )
        yield
    finally:
        await redis.aclose()
        await qdrant.close()


app = FastAPI(title="PaperTrail", lifespan=lifespan)
app.include_router(health_router)
app.include_router(metrics_router)
app.include_router(papers_router)
app.include_router(query_router)


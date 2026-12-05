from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence

from app.models import QueryResponse, RetrievalMode, RetrievedChunk
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.rerank import rerank_hits


class RetrievalService:
    def __init__(self, embedder: object, store: object) -> None:
        self.embedder = embedder
        self.store = store

    async def search(
        self,
        question: str,
        mode: RetrievalMode,
        top_k: int,
        paper_ids: Sequence[str] | None = None,
    ) -> QueryResponse:
        timings: dict[str, float] = {}
        started = time.perf_counter()
        vectors = await self.embedder.embed([question])
        timings["embedding"] = _elapsed_ms(started)
        dense, sparse = vectors[0]

        if mode == "dense":
            hits = await self.store.search(dense, "dense", top_k, paper_ids)
        elif mode == "bm25":
            hits = await self.store.search(sparse, "sparse", top_k, paper_ids)
        else:
            stage_started = time.perf_counter()
            dense_hits, sparse_hits = await asyncio.gather(
                self.store.search(dense, "dense", top_k * 2, paper_ids),
                self.store.search(sparse, "sparse", top_k * 2, paper_ids),
            )
            timings["retrieval"] = _elapsed_ms(stage_started)
            hits = reciprocal_rank_fusion([dense_hits, sparse_hits], top_k * 2)
            timings["fusion"] = _elapsed_ms(stage_started)
            if mode == "hybrid-rerank":
                stage_started = time.perf_counter()
                hits = rerank_hits(question, hits, top_k)
                timings["rerank"] = _elapsed_ms(stage_started)

        if mode in {"dense", "bm25"}:
            timings["retrieval"] = _elapsed_ms(started) - timings["embedding"]
        timings["total"] = _elapsed_ms(started)
        return QueryResponse(
            question=question,
            mode=mode,
            chunks=[RetrievedChunk.model_validate(hit.__dict__) for hit in hits[:top_k]],
            timings_ms=timings,
        )


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 3)

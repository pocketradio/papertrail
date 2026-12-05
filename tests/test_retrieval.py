from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from app.main import app
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.rerank import rerank_hits
from app.retrieval.service import RetrievalService
from app.retrieval.types import SearchHit


def hit(chunk_id: str, text: str, score: float = 1.0, source: str = "dense") -> SearchHit:
    return SearchHit(
        chunk_id=chunk_id,
        paper_id="1234.5678",
        paper_title="A Paper",
        section="1 Introduction",
        page_start=1,
        page_end=1,
        text=text,
        score=score,
        source=source,
    )


def test_fusion_deduplicates_and_records_sources() -> None:
    result = reciprocal_rank_fusion(
        [[hit("same", "first"), hit("dense-only", "second")], [hit("same", "first", source="sparse")]],
        limit=3,
    )

    assert [item.chunk_id for item in result] == ["same", "dense-only"]
    assert result[0].source == "dense+sparse"


def test_fusion_rejects_invalid_limits() -> None:
    with pytest.raises(ValueError, match="limit"):
        reciprocal_rank_fusion([], 0)
    with pytest.raises(ValueError, match="rank_constant"):
        reciprocal_rank_fusion([], 1, 0)


def test_reranking_prioritizes_question_terms() -> None:
    result = rerank_hits(
        "optimizer momentum",
        [hit("generic", "the model uses a neural network"), hit("specific", "optimizer momentum improves training")],
        limit=1,
    )

    assert [item.chunk_id for item in result] == ["specific"]


class FakeEmbedder:
    async def embed(self, texts: list[str]):
        return [([0.1, 0.2], "sparse-vector")]


class FakeStore:
    def __init__(self) -> None:
        self.calls: list[str] = []
        self.paper_ids: list[list[str] | None] = []

    async def search(self, vector, using: str, limit: int, paper_ids):
        self.calls.append(using)
        self.paper_ids.append(paper_ids)
        return [hit(f"{using}-one", f"{using} result", source=using)]


def test_hybrid_search_runs_both_modes_and_reports_timings() -> None:
    store = FakeStore()
    service = RetrievalService(FakeEmbedder(), store)

    result = asyncio.run(service.search("training", "hybrid", 2, ["1234.5678"]))

    assert store.calls == ["dense", "sparse"]
    assert store.paper_ids == [["1234.5678"], ["1234.5678"]]
    assert len(result.chunks) == 2
    assert set(result.timings_ms) == {"embedding", "retrieval", "fusion", "total"}


def request(method: str, path: str, json: dict | None = None) -> httpx.Response:
    async def run() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, path, json=json)

    return asyncio.run(run())


def test_query_rejects_generation_until_phase_four() -> None:
    app.state.runtime = SimpleNamespace(embedder=None, store=None)

    response = request("POST", "/query", {"question": "What happened?", "generate": True})

    assert response.status_code == 400
    assert response.json()["detail"] == "generation is not available yet"


def test_query_reports_retrieval_unavailable() -> None:
    app.state.runtime = SimpleNamespace(embedder=None, store=None)

    response = request("POST", "/query", {"question": "What happened?"})

    assert response.status_code == 503

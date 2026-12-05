from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx

from app.main import app


class FakeRedis:
    async def ping(self) -> bool:
        return True

    async def hgetall(self, key: str) -> dict[str, str]:
        return {"status": "queued", "error": ""}


class FakeQdrantClient:
    async def get_collection(self, collection_name: str) -> dict[str, str]:
        return {"name": collection_name}


class FakeStore:
    collection_name = "papertrail_chunks"
    client = FakeQdrantClient()


def request(method: str, path: str) -> httpx.Response:
    async def run() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, path)

    return asyncio.run(run())


def setup_runtime() -> None:
    app.state.runtime = SimpleNamespace(
        redis=FakeRedis(),
        store=FakeStore(),
    )


def test_health_reports_dependency_status() -> None:
    setup_runtime()

    response = request("GET", "/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "checks": {"redis": "ok", "qdrant": "ok"},
    }


def test_status_returns_queued_job() -> None:
    setup_runtime()

    response = request("GET", "/papers/1706.03762/status")

    assert response.status_code == 200
    assert response.json() == {
        "arxiv_id": "1706.03762",
        "status": "queued",
        "error": None,
    }

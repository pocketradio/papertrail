from __future__ import annotations

import asyncio

import pytest

from app.ingest.arxiv import ArxivClient
from app.ingest.pipeline import get_job_status, set_job_status
from app.ingest.parse import Section
from app.ingest.chunk import ChunkSettings, chunk_sections
from app.models import PaperMetadata
from app.retrieval.store import QdrantStore


class FakeResponse:
    def __init__(self, text: str) -> None:
        self.text = text

    def raise_for_status(self) -> None:
        return None


class FakeRedis:
    def __init__(self) -> None:
        self.values: dict[str, dict[str, str]] = {}

    async def hset(self, key: str, mapping: dict[str, str]) -> None:
        self.values[key] = mapping

    async def hgetall(self, key: str) -> dict[str, str]:
        return self.values.get(key, {})


class FakeQdrantClient:
    async def delete(self, collection_name: str, points_selector: object, wait: bool) -> None:
        return None

    async def upsert(self, collection_name: str, points: list[object], wait: bool) -> None:
        return None


def test_arxiv_metadata_requires_an_entry(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    client = ArxivClient(tmp_path, min_interval_seconds=0)

    async def fake_get(url: str, params: dict[str, str] | None = None) -> FakeResponse:
        return FakeResponse('<feed xmlns="http://www.w3.org/2005/Atom" />')

    monkeypatch.setattr(client, "_get", fake_get)

    with pytest.raises(ValueError, match="paper not found"):
        asyncio.run(client.fetch_metadata("9999.99999"))


def test_arxiv_request_retries_transient_http_failure(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    class RetryClient:
        calls = 0

        def __init__(self, *args, **kwargs) -> None:
            return None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args) -> None:
            return None

        async def get(self, url: str, params=None):
            type(self).calls += 1
            if self.calls == 1:
                raise OSError("temporary network failure")
            return FakeResponse('<feed xmlns="http://www.w3.org/2005/Atom" />')

    async def no_sleep(seconds: float) -> None:
        return None

    client = ArxivClient(tmp_path, min_interval_seconds=0)
    monkeypatch.setattr("app.ingest.arxiv.httpx.AsyncClient", RetryClient)
    monkeypatch.setattr("app.ingest.arxiv.asyncio.sleep", no_sleep)

    with pytest.raises(ValueError, match="paper not found"):
        asyncio.run(client.fetch_metadata("9999.99999"))

    assert RetryClient.calls == 2


def test_job_status_round_trip_preserves_failure_reason() -> None:
    redis = FakeRedis()
    asyncio.run(set_job_status(redis, "1234.5678", "failed", "download failed"))

    result = asyncio.run(get_job_status(redis, "1234.5678"))

    assert result is not None
    assert result.status == "failed"
    assert result.error == "download failed"


def test_missing_job_status_returns_none() -> None:
    assert asyncio.run(get_job_status(FakeRedis(), "1234.5678")) is None


def test_chunking_rejects_non_positive_target() -> None:
    paper = PaperMetadata(arxiv_id="1234.5678", title="A Paper", authors=[], abstract="")
    section = Section("1 Introduction", 1, 1, "one two three")

    with pytest.raises(ValueError):
        chunk_sections(paper, [section], ChunkSettings(target_words=0, overlap_words=0))


def test_store_rejects_mismatched_vectors() -> None:
    paper = PaperMetadata(arxiv_id="1234.5678", title="A Paper", authors=[], abstract="")
    chunks = chunk_sections(
        paper,
        [Section("1 Introduction", 1, 1, "one two three")],
        ChunkSettings(target_words=3, overlap_words=0),
    )
    store = QdrantStore(FakeQdrantClient(), "chunks", 3)

    with pytest.raises(ValueError, match="counts differ"):
        asyncio.run(store.replace_paper("1234.5678", chunks, []))

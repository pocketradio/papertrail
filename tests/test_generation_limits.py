import asyncio

import httpx
import pytest

from app.generation.ollama import MAX_CHUNK_CHARS, MAX_CONTEXT_CHARS, OllamaGenerator, _bounded_chunks
from app.models import RetrievedChunk


def make_chunk(text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="chunk-1",
        paper_id="paper-1",
        paper_title="Paper",
        section="Section",
        page_start=1,
        page_end=1,
        text=text,
        score=1.0,
        source="vector",
    )


def test_generation_context_is_bounded_per_chunk_and_total() -> None:
    chunks = [make_chunk("x" * 4000) for _ in range(10)]

    bounded = _bounded_chunks(chunks)

    assert len(bounded) == MAX_CONTEXT_CHARS // MAX_CHUNK_CHARS
    assert all(len(chunk.text) <= MAX_CHUNK_CHARS for chunk in bounded)
    assert sum(len(chunk.text) for chunk in bounded) <= MAX_CONTEXT_CHARS


def test_ollama_timeout_fails_without_retrying(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    async def stalled_post(*args: object, **kwargs: object) -> httpx.Response:
        nonlocal calls
        calls += 1
        await asyncio.sleep(1)
        return httpx.Response(200, json={})

    monkeypatch.setattr(httpx.AsyncClient, "post", stalled_post)
    generator = OllamaGenerator(
        base_url="http://ollama:11434",
        model="qwen3.5:4b",
        timeout=30,
        retries=3,
        max_request_seconds=0.01,
    )

    async def run() -> None:
        with pytest.raises(RuntimeError, match="timed out"):
            await generator._request({})

    asyncio.run(run())

    assert calls == 1

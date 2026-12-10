from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import httpx

from app.api import papers
from app.main import app


class FakeRedis:
    def __init__(self) -> None:
        self.statuses: dict[str, dict[str, str]] = {}

    async def hset(self, key: str, mapping: dict[str, str]) -> None:
        self.statuses[key] = mapping


class FakeQueue:
    def __init__(self) -> None:
        self.jobs: list[tuple[str, tuple[object, ...]]] = []

    async def enqueue_job(self, name: str, *args: object) -> None:
        self.jobs.append((name, args))

    def close(self) -> None:
        return None


class FakeStore:
    async def list_papers(self) -> list[dict[str, object]]:
        return []


def upload_request(filename: str, content: bytes) -> httpx.Response:
    async def run() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.post(
                "/papers/upload",
                files={"file": (filename, content, "application/pdf")},
            )

    return asyncio.run(run())


def setup_runtime(tmp_path: Path) -> None:
    app.state.runtime = SimpleNamespace(
        redis=FakeRedis(),
        store=FakeStore(),
        settings=SimpleNamespace(paper_storage_dir=tmp_path, redis_url="redis://test"),
    )


def test_upload_stores_pdf_and_enqueues_local_ingestion(monkeypatch, tmp_path: Path) -> None:
    queue = FakeQueue()
    setup_runtime(tmp_path)

    async def fake_create_pool(_settings: object) -> FakeQueue:
        return queue

    monkeypatch.setattr(papers, "create_pool", fake_create_pool)
    response = upload_request("sample.pdf", b"%PDF-1.7 sample")

    assert response.status_code == 202
    payload = response.json()
    assert payload["title"] == "sample.pdf"
    assert payload["status"] == "queued"
    assert payload["paper_id"].startswith("upload-")
    assert queue.jobs[0][0] == "ingest_local_paper_job"
    stored_path = Path(queue.jobs[0][1][2])
    assert stored_path.read_bytes() == b"%PDF-1.7 sample"


def test_upload_rejects_non_pdf_filename(tmp_path: Path) -> None:
    setup_runtime(tmp_path)

    response = upload_request("notes.txt", b"%PDF-1.7 sample")

    assert response.status_code == 415
    assert response.json()["detail"] == "only PDF files are supported"


def test_upload_rejects_non_pdf_content(tmp_path: Path) -> None:
    setup_runtime(tmp_path)

    response = upload_request("notes.pdf", b"plain text")

    assert response.status_code == 415
    assert response.json()["detail"] == "uploaded file is not a PDF"

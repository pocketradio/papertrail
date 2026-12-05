from __future__ import annotations

import asyncio
import re
from pathlib import Path
from xml.etree import ElementTree

import httpx

from app.models import PaperMetadata


class ArxivClient:
    def __init__(self, storage_dir: Path, min_interval_seconds: float = 3.0) -> None:
        self.storage_dir = storage_dir
        self.min_interval_seconds = min_interval_seconds
        self._request_lock = asyncio.Lock()
        self._last_request_at = 0.0

    async def _wait_for_rate_limit(self) -> None:
        async with self._request_lock:
            loop = asyncio.get_running_loop()
            elapsed = loop.time() - self._last_request_at
            if elapsed < self.min_interval_seconds:
                await asyncio.sleep(self.min_interval_seconds - elapsed)
            self._last_request_at = loop.time()

    async def _get(self, url: str, params: dict[str, str] | None = None) -> httpx.Response:
        for attempt in range(3):
            await self._wait_for_rate_limit()
            try:
                async with httpx.AsyncClient(timeout=60.0, follow_redirects=True) as client:
                    response = await client.get(url, params=params)
                    response.raise_for_status()
                    return response
            except (httpx.HTTPError, OSError):
                if attempt == 2:
                    raise
                await asyncio.sleep(2**attempt)
        raise RuntimeError("unreachable")

    async def fetch_metadata(self, arxiv_id: str) -> PaperMetadata:
        response = await self._get(
            "https://export.arxiv.org/api/query",
            params={"id_list": arxiv_id},
        )

        root = ElementTree.fromstring(response.text)
        namespace = {"atom": "http://www.w3.org/2005/Atom"}
        entry = root.find("atom:entry", namespace)
        if entry is None:
            raise ValueError(f"arXiv paper not found: {arxiv_id}")

        title = " ".join((entry.findtext("atom:title", default="", namespaces=namespace)).split())
        abstract = " ".join((entry.findtext("atom:summary", default="", namespaces=namespace)).split())
        published = entry.findtext("atom:published", default="", namespaces=namespace)
        authors = [
            " ".join((author.findtext("atom:name", default="", namespaces=namespace)).split())
            for author in entry.findall("atom:author", namespace)
        ]
        year_match = re.match(r"(\d{4})", published)
        return PaperMetadata(
            arxiv_id=arxiv_id,
            title=title,
            authors=authors,
            abstract=abstract,
            year=int(year_match.group(1)) if year_match else None,
        )

    async def download_pdf(self, arxiv_id: str) -> Path:
        response = await self._get(f"https://arxiv.org/pdf/{arxiv_id}.pdf")
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        target = self.storage_dir / f"{arxiv_id.replace('/', '_')}.pdf"
        target.write_bytes(response.content)
        return target


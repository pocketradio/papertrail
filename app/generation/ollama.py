from __future__ import annotations

import asyncio
from dataclasses import dataclass

import httpx

from app.generation.citations import parse_citations
from app.generation.prompt import SYSTEM_PROMPT, build_prompt
from app.models import Citation, RetrievedChunk


@dataclass(frozen=True)
class GenerationResult:
    answer: str
    citations: list[Citation]
    invalid_citations: list[str]


class OllamaGenerator:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float,
        retries: int,
        max_tokens: int = 256,
        temperature: float = 0.1,
    ) -> None:
        self.url = f"{base_url.rstrip('/')}/api/chat"
        self.model = model
        self.timeout = timeout
        self.retries = retries
        self.max_tokens = max_tokens
        self.temperature = temperature

    async def generate(self, question: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        if not chunks:
            return GenerationResult("NOT_FOUND", [], [])

        payload = {
            "model": self.model,
            "stream": False,
            "think": False,
            "options": {
                "num_predict": self.max_tokens,
                "temperature": self.temperature,
            },
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, chunks)},
            ],
        }
        response = await self._request(payload)
        content = response.get("message", {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Ollama returned no answer")
        answer, citations, invalid = parse_citations(content, chunks)
        if not citations and answer != "NOT_FOUND":
            return GenerationResult("NOT_FOUND", [], invalid)
        return GenerationResult(answer, citations, invalid)

    async def _request(self, payload: dict[str, object]) -> dict[str, object]:
        for attempt in range(self.retries + 1):
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    response = await client.post(self.url, json=payload)
                    response.raise_for_status()
                    data = response.json()
                    if not isinstance(data, dict):
                        raise ValueError("Ollama returned an invalid response")
                    return data
            except (httpx.HTTPError, OSError) as exc:
                if attempt == self.retries:
                    raise RuntimeError("Ollama request failed") from exc
                await asyncio.sleep(2**attempt)
        raise RuntimeError("Ollama request failed")

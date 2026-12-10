from __future__ import annotations

import asyncio
from dataclasses import dataclass

import httpx

from app.generation.citations import parse_citations
from app.generation.prompt import SYSTEM_PROMPT, build_prompt
from app.models import Citation, RetrievedChunk


MAX_CONTEXT_CHARS = 6000
MAX_CHUNK_CHARS = 1200


def _bounded_chunks(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    bounded: list[RetrievedChunk] = []
    remaining = MAX_CONTEXT_CHARS
    for chunk in chunks:
        if remaining <= 0:
            break
        text = chunk.text[: min(MAX_CHUNK_CHARS, remaining)]
        bounded.append(chunk.model_copy(update={"text": text}))
        remaining -= len(text)
    return bounded


@dataclass(frozen=True)
class GenerationResult:
    answer: str
    citations: list[Citation]
    invalid_citations: list[str]
    prompt_tokens: int = 0
    completion_tokens: int = 0


class OllamaGenerator:
    def __init__(
        self,
        base_url: str,
        model: str,
        timeout: float,
        retries: int,
        max_tokens: int = 256,
        temperature: float = 0.1,
        max_request_seconds: float = 60.0,
    ) -> None:
        self.url = f"{base_url.rstrip('/')}/api/chat"
        self.model = model
        self.timeout = timeout
        self.retries = retries
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.max_request_seconds = max_request_seconds

    async def generate(self, question: str, chunks: list[RetrievedChunk]) -> GenerationResult:
        if not chunks:
            return GenerationResult("NOT_FOUND", [], [])

        prompt_chunks = _bounded_chunks(chunks)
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
                    {"role": "user", "content": build_prompt(question, prompt_chunks)},
            ],
        }
        response = await self._request(payload)
        content = response.get("message", {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Ollama returned no answer")
        answer, citations, invalid = parse_citations(content, chunks)
        if not citations and answer != "NOT_FOUND":
            answer = "NOT_FOUND"
            citations = []
        return GenerationResult(
            answer,
            citations,
            invalid,
            prompt_tokens=_response_count(response, "prompt_eval_count"),
            completion_tokens=_response_count(response, "eval_count"),
        )

    async def _request(self, payload: dict[str, object]) -> dict[str, object]:
        timeout = min(self.timeout, self.max_request_seconds)
        for attempt in range(self.retries + 1):
            try:
                async with asyncio.timeout(timeout):
                    async with httpx.AsyncClient(timeout=timeout) as client:
                        response = await client.post(self.url, json=payload)
                    response.raise_for_status()
                    data = response.json()
                    if not isinstance(data, dict):
                        raise ValueError("Ollama returned an invalid response")
                    return data
            except (httpx.TimeoutException, TimeoutError) as exc:
                raise RuntimeError("Ollama request timed out") from exc
            except (httpx.HTTPError, OSError) as exc:
                if attempt == self.retries:
                    raise RuntimeError("Ollama request failed") from exc
                await asyncio.sleep(2**attempt)
        raise RuntimeError("Ollama request failed")


def _response_count(response: dict[str, object], key: str) -> int:
    value = response.get(key, 0)
    return value if isinstance(value, int) and value >= 0 else 0

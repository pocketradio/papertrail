from __future__ import annotations

import re

from app.retrieval.types import SearchHit


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def rerank_hits(question: str, hits: list[SearchHit], limit: int) -> list[SearchHit]:
    if limit <= 0:
        raise ValueError("limit must be positive")
    question_tokens = _tokens(question)
    if not question_tokens:
        return hits[:limit]

    scored = []
    for hit in hits:
        overlap = len(question_tokens & _tokens(hit.text)) / len(question_tokens)
        scored.append((overlap + hit.score * 0.1, hit))
    scored.sort(key=lambda item: (-item[0], item[1].chunk_id))
    return [hit for _, hit in scored[:limit]]

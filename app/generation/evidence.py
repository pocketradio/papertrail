from __future__ import annotations

import re
from collections.abc import Sequence

from app.models import RetrievedChunk


_STOP_WORDS = {
    "about", "after", "current", "does", "every", "from", "main", "paper", "provide", "question",
    "stock", "what", "when", "where", "which", "while", "with", "would",
}


def has_relevant_evidence(question: str, chunks: Sequence[RetrievedChunk]) -> bool:
    terms = {
        term for term in re.findall(r"[a-z]{4,}", question.lower())
        if term not in _STOP_WORDS
    }
    if not terms:
        return False
    context = " ".join(chunk.text.lower() for chunk in chunks)
    overlap = {term for term in terms if term in context}
    return len(overlap) >= 2 or any(len(term) >= 8 for term in overlap)

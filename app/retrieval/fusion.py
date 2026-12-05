from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence

from app.retrieval.types import SearchHit


def reciprocal_rank_fusion(
    result_sets: Sequence[Iterable[SearchHit]],
    limit: int,
    rank_constant: int = 60,
) -> list[SearchHit]:
    if limit <= 0:
        raise ValueError("limit must be positive")
    if rank_constant <= 0:
        raise ValueError("rank_constant must be positive")

    scores: dict[str, float] = defaultdict(float)
    hits: dict[str, SearchHit] = {}
    sources: dict[str, set[str]] = defaultdict(set)
    for result_set in result_sets:
        for rank, hit in enumerate(result_set, start=1):
            scores[hit.chunk_id] += 1 / (rank_constant + rank)
            hits.setdefault(hit.chunk_id, hit)
            sources[hit.chunk_id].add(hit.source)

    fused: list[SearchHit] = []
    for chunk_id, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:limit]:
        hit = hits[chunk_id]
        fused.append(
            SearchHit(
                chunk_id=hit.chunk_id,
                paper_id=hit.paper_id,
                paper_title=hit.paper_title,
                section=hit.section,
                page_start=hit.page_start,
                page_end=hit.page_end,
                text=hit.text,
                score=score,
                source="+".join(sorted(sources[chunk_id])),
            )
        )
    return fused

from __future__ import annotations

from collections import defaultdict
from typing import Iterable

from qdrant_client import AsyncQdrantClient, models

from app.metrics import indexed_chunks, indexed_papers
from app.models import ChunkRecord


class QdrantStore:
    def __init__(self, client: AsyncQdrantClient, collection_name: str, dense_dimensions: int) -> None:
        self.client = client
        self.collection_name = collection_name
        self.dense_dimensions = dense_dimensions

    async def ensure_collection(self) -> None:
        try:
            await self.client.get_collection(self.collection_name)
            return
        except Exception:
            pass

        await self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=self.dense_dimensions,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )

    async def replace_paper(
        self,
        paper_id: str,
        chunks: Iterable[ChunkRecord],
        vectors: Iterable[tuple[list[float], models.SparseVector]],
    ) -> None:
        chunk_list = list(chunks)
        vector_list = list(vectors)
        if len(chunk_list) != len(vector_list):
            raise ValueError("chunk and vector counts differ")

        await self.delete_paper(paper_id)
        points = [
            models.PointStruct(
                id=chunk.chunk_id,
                vector={"dense": dense, "sparse": sparse},
                payload=chunk.model_dump(),
            )
            for chunk, (dense, sparse) in zip(chunk_list, vector_list, strict=True)
        ]
        if points:
            await self.client.upsert(self.collection_name, points=points, wait=True)
        await self.refresh_counts()

    async def delete_paper(self, paper_id: str) -> None:
        await self.client.delete(
            self.collection_name,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="paper_id",
                            match=models.MatchValue(value=paper_id),
                        )
                    ]
                )
            ),
            wait=True,
        )
        await self.refresh_counts()

    async def list_papers(self) -> list[dict[str, object]]:
        counts: dict[str, int] = defaultdict(int)
        titles: dict[str, str] = {}
        offset = None
        while True:
            points, offset = await self.client.scroll(
                self.collection_name,
                offset=offset,
                limit=256,
                with_payload=["paper_id", "paper_title"],
                with_vectors=False,
            )
            for point in points:
                paper_id = str(point.payload.get("paper_id", ""))
                counts[paper_id] += 1
                titles[paper_id] = str(point.payload.get("paper_title", ""))
            if offset is None:
                break

        return [
            {"paper_id": paper_id, "paper_title": titles[paper_id], "chunk_count": count}
            for paper_id, count in sorted(counts.items())
        ]

    async def refresh_counts(self) -> None:
        papers = await self.list_papers()
        indexed_papers.set(len(papers))
        indexed_chunks.set(sum(int(paper["chunk_count"]) for paper in papers))


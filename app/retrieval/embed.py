from __future__ import annotations

import asyncio
from typing import Iterable

from qdrant_client import models


class LocalEmbedder:
    def __init__(self, dense_model: str, sparse_model: str) -> None:
        from fastembed import SparseTextEmbedding, TextEmbedding

        self.dense = TextEmbedding(model_name=dense_model)
        self.sparse = SparseTextEmbedding(model_name=sparse_model)

    def _embed_sync(self, texts: list[str]) -> list[tuple[list[float], models.SparseVector]]:
        dense_vectors = list(self.dense.embed(texts))
        sparse_vectors = list(self.sparse.embed(texts))
        return [
            (
                dense.tolist(),
                models.SparseVector(
                    indices=sparse.indices.tolist(),
                    values=sparse.values.tolist(),
                ),
            )
            for dense, sparse in zip(dense_vectors, sparse_vectors, strict=True)
        ]

    async def embed(self, texts: Iterable[str]) -> list[tuple[list[float], models.SparseVector]]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self._embed_sync, list(texts))


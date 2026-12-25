"""In-memory FAISS vector store holding chunk embeddings and citations."""

from __future__ import annotations

from dataclasses import dataclass

import faiss
import numpy as np

from .document import Chunk


@dataclass(frozen=True)
class RetrievalResult:
    """A retrieved passage together with its cosine similarity score."""

    chunk: Chunk
    score: float


class FAISSVectorStore:
    """Flat inner-product index over L2-normalized embeddings (cosine search)."""

    def __init__(self, dimension: int) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive.")
        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.chunks: list[Chunk] = []

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, embeddings: np.ndarray, chunks: Sequence[Chunk]) -> None:
        vectors = np.ascontiguousarray(embeddings, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Expected embeddings of shape (n, {self.dimension}), got {vectors.shape}."
            )
        if len(vectors) != len(chunks):
            raise ValueError("Number of embeddings and chunks must match.")
        if not len(chunks):
            return
        self.index.add(vectors)
        self.chunks.extend(chunks)

    def search(self, query_embedding: np.ndarray, k: int = 4) -> list[RetrievalResult]:
        if not self.chunks or k <= 0:
            return []
        query = np.ascontiguousarray(query_embedding, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self.dimension:
            raise ValueError(
                f"Expected query embedding of dimension {self.dimension}, got {query.shape[1]}."
            )
        scores, indices = self.index.search(query, min(k, len(self.chunks)))
        return [
            RetrievalResult(chunk=self.chunks[int(idx)], score=float(score))
            for score, idx in zip(scores[0], indices[0])
            if idx != -1
        ]

    def clear(self) -> None:
        self.index.reset()
        self.chunks.clear()

"""
Retrieval module: turns both the "user's mood description" and the "quote library"
into vectors, and uses cosine similarity to find the most relevant few.

At this project's scale (tens to a few hundred quotes), a dedicated vector database
(FAISS/Milvus etc.) is unnecessary overhead -- computing cosine similarity with numpy
is millisecond-fast at this data size, so a full vector-database setup would be
over-engineering here.
"""

from dataclasses import dataclass
from typing import List

import numpy as np

from .data_loader import Quote
from .embedding_backend import EmbeddingBackend


@dataclass
class RetrievalResult:
    quote: Quote
    score: float


class QuoteIndex:
    def __init__(self, quotes: List[Quote], backend: EmbeddingBackend):
        self.quotes = quotes
        self.backend = backend
        self._embeddings = None  # computed lazily in build(), to leave room for caching later

    def build(self) -> None:
        texts = [q.text for q in self.quotes]
        self.backend.fit(texts)          # meaningful for TF-IDF (fits the vocabulary); a no-op for pretrained models
        self._embeddings = self.backend.embed(texts)
        # Normalize to unit vectors so the dot product below equals cosine similarity
        # directly, without dividing by the magnitude every time.
        self._embeddings = _normalize(self._embeddings)

    def search(self, query: str, top_k: int = 3, exclude_ids: set = None) -> List[RetrievalResult]:
        """
        exclude_ids: a set of quote ids to skip (e.g. quotes already cited earlier in
        this same conversation). Search keeps going past skipped ones, so excluding a
        few doesn't reduce the result count -- unless the remaining pool of quotes is
        itself smaller than top_k, in which case fewer than top_k are returned.
        """
        if self._embeddings is None:
            raise RuntimeError("Index hasn't been built yet -- call index.build() first")

        query_vec = self.backend.embed([query])
        query_vec = _normalize(query_vec)

        scores = self._embeddings @ query_vec[0]  # after normalization, dot product = cosine similarity
        order = np.argsort(scores)[::-1]

        results = []
        for i in order:
            if exclude_ids and self.quotes[i].id in exclude_ids:
                continue
            results.append(RetrievalResult(quote=self.quotes[i], score=float(scores[i])))
            if len(results) >= top_k:
                break
        return results


def _normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0  # avoid division by zero (e.g. TF-IDF gives an all-zero vector for text with no overlapping words)
    return mat / norms

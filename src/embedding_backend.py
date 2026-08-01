"""
Two implementations for turning text into vectors, sharing the same interface so the
layer above (retrieval.py) doesn't need to care which one is actually in use.

- TfidfBackend: classic bag-of-words approach, only needs scikit-learn, no model
  download required -- good for getting the pipeline running end-to-end, offline
  development, or situations where you don't want to install torch. The downside is
  it only catches literal word/character overlap; phrasings that mean the same thing
  but use different words (e.g. "I'm so anxious" vs. "I feel unsettled inside") are
  essentially invisible to TF-IDF.

- SentenceTransformerBackend: uses a pretrained multilingual semantic embedding model,
  much stronger, able to understand "different wording, similar meaning" -- this is
  the option that should actually be used in a real deployment. Requires installing
  torch + sentence-transformers, and downloads model weights (~470MB) on first run.

Which one is used is configured via EMBEDDING_BACKEND in src/config.py.
"""

from abc import ABC, abstractmethod
from typing import List

import numpy as np


class EmbeddingBackend(ABC):
    @abstractmethod
    def fit(self, corpus: List[str]) -> None:
        """Some backends (e.g. TF-IDF) need to "fit" a vocabulary on the corpus first;
        others (pretrained models) don't need this and can leave it empty."""

    @abstractmethod
    def embed(self, texts: List[str]) -> np.ndarray:
        """Returns a dense matrix of shape (len(texts), embedding_dim)."""


class TfidfBackend(EmbeddingBackend):
    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        # analyzer="char_wb" + ngram (2,4): a more Chinese-friendly choice --
        # sklearn's default word-level tokenizer splits on whitespace, which barely
        # works for Chinese text (no spaces between words). Character-level n-grams
        # can still catch word-level overlap even without a dedicated Chinese
        # tokenizer.
        self._vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        self._fitted = False

    def fit(self, corpus: List[str]) -> None:
        self._vectorizer.fit(corpus)
        self._fitted = True

    def embed(self, texts: List[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfBackend hasn't been fit yet -- call fit(corpus) first")
        return self._vectorizer.transform(texts).toarray()


class SentenceTransformerBackend(EmbeddingBackend):
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer  # lazy import, so the whole module doesn't fail to import when torch isn't installed
        self._model = SentenceTransformer(model_name)

    def fit(self, corpus: List[str]) -> None:
        pass  # pretrained model, no need to refit on your own corpus

    def embed(self, texts: List[str]) -> np.ndarray:
        return np.asarray(self._model.encode(texts, show_progress_bar=False))


def get_embedding_backend(name: str, **kwargs) -> EmbeddingBackend:
    if name == "tfidf":
        return TfidfBackend()
    elif name == "sentence_transformer":
        model_name = kwargs.get("model_name", "paraphrase-multilingual-MiniLM-L12-v2")
        return SentenceTransformerBackend(model_name)
    else:
        raise ValueError(f"Unknown embedding backend: {name!r}, expected 'tfidf' or 'sentence_transformer'")

"""Retrievers. BM25 runs anywhere; the dense retriever needs sentence-transformers
and is used in Colab. Both return one raw score per memory item."""
from __future__ import annotations

import re
from typing import List

import numpy as np

from .data import MemoryItem

_tok = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> List[str]:
    return _tok.findall(text.lower())


class BM25:
    name = "bm25"

    def __init__(self, k1: float = 1.2, b: float = 0.75):
        self.k1, self.b = k1, b

    def scores(self, query: str, items: List[MemoryItem]) -> np.ndarray:
        from rank_bm25 import BM25Okapi
        corpus = [tokenize(it.text) for it in items]
        bm = BM25Okapi(corpus, k1=self.k1, b=self.b)
        return np.asarray(bm.get_scores(tokenize(query)), dtype=float)


class Dense:
    name = "dense"

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", device: str | None = None):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(model, device=device)
        self.cache = {}

    def _emb(self, items: List[MemoryItem]) -> np.ndarray:
        todo = [it for it in items if it.mid not in self.cache]
        if todo:
            E = self.m.encode([it.text for it in todo], batch_size=128, normalize_embeddings=True,
                              show_progress_bar=False)
            for it, e in zip(todo, E):
                self.cache[it.mid] = e
        return np.stack([self.cache[it.mid] for it in items])

    def scores(self, query: str, items: List[MemoryItem]) -> np.ndarray:
        q = self.m.encode(["Represent this sentence for searching relevant passages: " + query],
                          normalize_embeddings=True, show_progress_bar=False)[0]
        return self._emb(items) @ q

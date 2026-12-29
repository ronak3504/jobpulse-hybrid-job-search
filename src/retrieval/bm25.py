"""Okapi BM25 over an inverted index with precomputed term weights."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np

from .text import tokenize


class BM25Index:
    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.size = len(texts)
        counts = [Counter(tokenize(text)) for text in texts]
        lengths = np.array([sum(c.values()) for c in counts], dtype=np.float32)
        average = float(lengths.mean()) if self.size and lengths.any() else 1.0
        norm = k1 * (1 - b + b * lengths / average)

        postings: dict[str, tuple[list[int], list[int]]] = {}
        for doc, counter in enumerate(counts):
            for term, freq in counter.items():
                docs, freqs = postings.setdefault(term, ([], []))
                docs.append(doc)
                freqs.append(freq)

        self._postings: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for term, (doc_list, freq_list) in postings.items():
            docs = np.array(doc_list, dtype=np.int64)
            tf = np.array(freq_list, dtype=np.float32)
            idf = np.log(1 + (self.size - len(docs) + 0.5) / (len(docs) + 0.5))
            weights = (idf * tf * (k1 + 1) / (tf + norm[docs])).astype(np.float32)
            self._postings[term] = (docs, weights)

    def search(
        self, query: str, k: int, mask: np.ndarray | None = None
    ) -> list[tuple[int, float]]:
        """Top ``k`` (doc, score) pairs with a positive score; ties go to the lower index."""
        scores = np.zeros(self.size, dtype=np.float32)
        for term in set(tokenize(query)):
            if term in self._postings:
                docs, weights = self._postings[term]
                scores[docs] += weights
        if mask is not None:
            scores[~mask] = 0.0
        found = np.flatnonzero(scores)
        if k <= 0 or not len(found):
            return []
        order = found[np.lexsort((found, -scores[found]))][:k]
        return [(int(i), float(scores[i])) for i in order]

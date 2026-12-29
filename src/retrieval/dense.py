"""Exact inner-product search over normalised embeddings with FAISS."""

from __future__ import annotations

import faiss
import numpy as np


class DenseIndex:
    def __init__(self, vectors: np.ndarray) -> None:
        self.size, dim = vectors.shape
        self._index = faiss.IndexFlatIP(dim)
        self._index.add(np.ascontiguousarray(vectors, dtype=np.float32))

    def search(
        self, vector: np.ndarray, k: int, mask: np.ndarray | None = None
    ) -> list[tuple[int, float]]:
        """Filtering happens inside FAISS, so a narrow filter never starves the pool."""
        k = min(k, self.size)
        if k <= 0 or not np.any(vector):
            return []
        params = None
        if mask is not None:
            bitmap = np.packbits(mask, bitorder="little")
            selector = faiss.IDSelectorBitmap(bitmap)
            params = faiss.SearchParameters(sel=selector)
        scores, ids = self._index.search(vector.reshape(1, -1).astype(np.float32), k, params=params)
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0], strict=True) if i >= 0]

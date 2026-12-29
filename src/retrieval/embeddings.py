"""Embedding providers: local MiniLM, and an offline feature-hashing fallback."""

from __future__ import annotations

import hashlib
import logging
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

import numpy as np

from .models import EmbeddingName
from .text import tokenize

log = logging.getLogger(__name__)
MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder(Protocol):
    name: EmbeddingName
    dim: int
    version: str

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return L2-normalised float32 vectors of shape (len(texts), dim)."""


@lru_cache(maxsize=200_000)
def _slot(feature: str, dim: int) -> tuple[int, float]:
    digest = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "big")
    return digest % dim, 1.0 if digest >> 63 else -1.0


class HashEmbedder:
    """Signed feature hashing of words, word pairs and character trigrams.

    Deterministic and dependency-free. It captures shared spelling, not meaning:
    use it to run the pipeline offline, not to judge semantic quality.
    """

    name: EmbeddingName = "local-hash"
    version = "hash-v1"

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            words = tokenize(text)
            features: Counter[str] = Counter()
            for word in words:
                features["w:" + word] += 1.0
                padded = f"^{word}$"
                for i in range(len(padded) - 2):
                    features["c:" + padded[i:i + 3]] += 0.3
            for left, right in zip(words, words[1:], strict=False):
                features[f"b:{left} {right}"] += 0.7
            for feature, weight in features.items():
                index, sign = _slot(feature, self.dim)
                out[row, index] += sign * math.log1p(weight)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1.0, norms)


class MiniLMEmbedder:
    name: EmbeddingName = "minilm"
    version = MINILM_MODEL

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(MINILM_MODEL, device="cpu")
        self.dim = int(self._model.encode(["probe"], show_progress_bar=False).shape[1])

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.encode(
            list(texts), batch_size=64, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32).reshape(len(texts), self.dim)


@dataclass(frozen=True)
class EmbedderChoice:
    embedder: Embedder
    requested: EmbeddingName
    fallback_reason: str | None = None


def load_embedder(requested: EmbeddingName) -> EmbedderChoice:
    """Load the requested provider, falling back to hashing if MiniLM is unavailable."""
    if requested == "local-hash":
        return EmbedderChoice(HashEmbedder(), requested)
    if requested != "minilm":
        raise ValueError(f"unknown EMBEDDING_PROVIDER {requested!r}; use minilm or local-hash")
    try:
        return EmbedderChoice(MiniLMEmbedder(), requested)
    except Exception as exc:  # missing package, no network, corrupt cache, ...
        log.warning("MiniLM unavailable (%s); falling back to local-hash", exc)
        return EmbedderChoice(HashEmbedder(), requested, f"{type(exc).__name__}: MiniLM unavailable")

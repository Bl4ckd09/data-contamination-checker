"""Lightweight CPU-only semantic similarity based on hashed TF-IDF vectors."""

from __future__ import annotations

import math
from collections import Counter
from hashlib import md5

from .text_utils import word_tokens

SparseVector = dict[int, float]


class SemanticEmbedder:
    """Hashed TF-IDF embedding and cosine similarity for short texts."""

    def __init__(self, dimension: int = 16384) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")

        self.dimension = dimension
        self._idf: dict[int, float] = {}
        self._default_idf = 1.0
        self._fitted = False

    def _feature_index(self, token: str) -> int:
        digest = md5(token.encode("utf-8", errors="ignore")).digest()
        return int.from_bytes(digest[:4], "big") % self.dimension

    def fit(self, texts: list[str]) -> None:
        """Fit IDF weights on a reference corpus."""
        doc_freq: Counter[int] = Counter()
        doc_count = max(1, len(texts))

        for text in texts:
            token_set = set(word_tokens(text))
            feature_set = {self._feature_index(token) for token in token_set}
            for idx in feature_set:
                doc_freq[idx] += 1

        self._idf = {
            idx: math.log((1.0 + doc_count) / (1.0 + freq)) + 1.0
            for idx, freq in doc_freq.items()
        }
        self._default_idf = math.log(1.0 + doc_count) + 1.0
        self._fitted = True

    def transform(self, text: str) -> SparseVector:
        """Convert text to a normalized sparse TF-IDF feature vector."""
        if not self._fitted:
            self.fit([])

        tokens = word_tokens(text)
        if not tokens:
            return {}

        tf: Counter[int] = Counter(self._feature_index(token) for token in tokens)
        weights: SparseVector = {}
        norm_sq = 0.0

        for idx, count in tf.items():
            weight = float(count) * self._idf.get(idx, self._default_idf)
            weights[idx] = weight
            norm_sq += weight * weight

        if norm_sq == 0.0:
            return {}

        norm = math.sqrt(norm_sq)
        return {idx: value / norm for idx, value in weights.items()}

    @staticmethod
    def cosine_similarity(vec_a: SparseVector, vec_b: SparseVector) -> float:
        """Compute cosine similarity between sparse vectors."""
        if not vec_a or not vec_b:
            return 0.0

        if len(vec_a) > len(vec_b):
            vec_a, vec_b = vec_b, vec_a

        return sum(value * vec_b.get(idx, 0.0) for idx, value in vec_a.items())

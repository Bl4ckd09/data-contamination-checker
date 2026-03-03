"""Core contamination detection logic."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .minhash import MinHasher
from .semantic import SemanticEmbedder
from .text_utils import char_ngrams, normalize_text, short_snippet


@dataclass(slots=True)
class ContaminationConfig:
    num_hashes: int = 128
    ngram_size: int = 5
    semantic_dimension: int = 16384
    minhash_threshold: float = 0.8
    semantic_threshold: float = 0.75
    combined_threshold: float = 0.78
    minhash_weight: float = 0.6
    semantic_weight: float = 0.4
    top_k: int = 5
    lowercase: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ContaminationDetector:
    """Detect likely overlap between train and benchmark corpora."""

    def __init__(self, config: ContaminationConfig | None = None) -> None:
        self.config = config or ContaminationConfig()
        self._validate_config()

    def _validate_config(self) -> None:
        cfg = self.config
        if cfg.num_hashes <= 0:
            raise ValueError("num_hashes must be positive")
        if cfg.ngram_size <= 0:
            raise ValueError("ngram_size must be positive")
        if cfg.semantic_dimension <= 0:
            raise ValueError("semantic_dimension must be positive")
        if cfg.top_k <= 0:
            raise ValueError("top_k must be positive")

    def _combined_score(self, minhash_score: float, semantic_score: float) -> float:
        total_weight = self.config.minhash_weight + self.config.semantic_weight
        if total_weight <= 0:
            return (minhash_score + semantic_score) / 2.0
        score = (
            minhash_score * self.config.minhash_weight
            + semantic_score * self.config.semantic_weight
        ) / total_weight
        return max(0.0, min(1.0, score))

    def _is_triggered(
        self, minhash_score: float, semantic_score: float, combined_score: float
    ) -> bool:
        signal = (
            minhash_score >= self.config.minhash_threshold
            or semantic_score >= self.config.semantic_threshold
        )
        return signal and combined_score >= self.config.combined_threshold

    def _normalize(self, text: str) -> str:
        return normalize_text(text, lowercase=self.config.lowercase)

    def detect(self, train_texts: list[str], benchmark_texts: list[str]) -> dict[str, Any]:
        """Run contamination checks and return structured report data."""
        minhasher = MinHasher(num_hashes=self.config.num_hashes)
        semantic = SemanticEmbedder(dimension=self.config.semantic_dimension)

        normalized_train = [self._normalize(text) for text in train_texts]
        normalized_benchmark = [self._normalize(text) for text in benchmark_texts]

        semantic.fit(normalized_train)
        train_signatures = [
            minhasher.signature(char_ngrams(text, self.config.ngram_size))
            for text in normalized_train
        ]
        train_vectors = [semantic.transform(text) for text in normalized_train]

        results: list[dict[str, Any]] = []
        contaminated_items = 0

        for bench_idx, benchmark_text in enumerate(normalized_benchmark):
            bench_sig = minhasher.signature(
                char_ngrams(benchmark_text, self.config.ngram_size)
            )
            bench_vec = semantic.transform(benchmark_text)

            matches: list[dict[str, Any]] = []
            contaminated = False

            for train_idx, (train_sig, train_vec) in enumerate(
                zip(train_signatures, train_vectors)
            ):
                minhash_score = MinHasher.similarity(bench_sig, train_sig)
                semantic_score = SemanticEmbedder.cosine_similarity(bench_vec, train_vec)
                combined_score = self._combined_score(minhash_score, semantic_score)
                triggered = self._is_triggered(
                    minhash_score=minhash_score,
                    semantic_score=semantic_score,
                    combined_score=combined_score,
                )
                if triggered:
                    contaminated = True

                matches.append(
                    {
                        "train_index": train_idx,
                        "train_text": short_snippet(train_texts[train_idx]),
                        "minhash_similarity": round(minhash_score, 6),
                        "semantic_similarity": round(semantic_score, 6),
                        "combined_score": round(combined_score, 6),
                        "triggered": triggered,
                    }
                )

            matches.sort(key=lambda item: item["combined_score"], reverse=True)
            top_matches = matches[: self.config.top_k]

            if contaminated:
                contaminated_items += 1

            results.append(
                {
                    "benchmark_index": bench_idx,
                    "benchmark_text": short_snippet(benchmark_texts[bench_idx]),
                    "contaminated": contaminated,
                    "matches": top_matches,
                }
            )

        benchmark_count = len(benchmark_texts)
        contamination_rate = (
            contaminated_items / benchmark_count if benchmark_count else 0.0
        )

        return {
            "config": self.config.to_dict(),
            "summary": {
                "train_size": len(train_texts),
                "benchmark_size": benchmark_count,
                "contaminated_benchmark_items": contaminated_items,
                "contamination_rate": round(contamination_rate, 6),
            },
            "results": results,
        }

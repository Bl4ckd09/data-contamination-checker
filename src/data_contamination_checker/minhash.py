"""Simple MinHash implementation for near-duplicate estimation."""

from __future__ import annotations

from hashlib import blake2b

MAX_HASH = (1 << 64) - 1


class MinHasher:
    """Compute MinHash signatures and approximate Jaccard similarity."""

    def __init__(self, num_hashes: int = 128, seed: int = 17) -> None:
        if num_hashes <= 0:
            raise ValueError("num_hashes must be positive")

        self.num_hashes = num_hashes
        self._salts = [f"{seed}:{idx}".encode("utf-8") for idx in range(num_hashes)]

    def signature(self, shingles: set[str]) -> list[int]:
        """Compute MinHash signature for a set of shingles."""
        if not shingles:
            return [MAX_HASH] * self.num_hashes

        signature = [MAX_HASH] * self.num_hashes
        for shingle in shingles:
            encoded = shingle.encode("utf-8", errors="ignore")
            for idx, salt in enumerate(self._salts):
                hashed = int.from_bytes(
                    blake2b(encoded, digest_size=8, key=salt).digest(), "big"
                )
                if hashed < signature[idx]:
                    signature[idx] = hashed

        return signature

    @staticmethod
    def similarity(sig_a: list[int], sig_b: list[int]) -> float:
        """Estimate Jaccard similarity as fraction of matching hash positions."""
        if len(sig_a) != len(sig_b):
            raise ValueError("Signature lengths must match")

        if not sig_a:
            return 0.0

        equal_positions = sum(1 for left, right in zip(sig_a, sig_b) if left == right)
        return equal_positions / len(sig_a)

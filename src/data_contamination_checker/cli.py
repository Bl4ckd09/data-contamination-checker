"""Command-line interface for contamination detection."""

from __future__ import annotations

import argparse
import json
from typing import Sequence

from .detector import ContaminationConfig, ContaminationDetector
from .io_utils import load_texts, write_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="dccheck",
        description=(
            "Detect overlap between training corpora and evaluation benchmarks "
            "using MinHash near-duplicate detection and semantic similarity."
        ),
    )
    parser.add_argument("--train", required=True, help="Path to train corpus (.txt/.jsonl/.json)")
    parser.add_argument(
        "--benchmark",
        required=True,
        help="Path to benchmark corpus (.txt/.jsonl/.json)",
    )
    parser.add_argument(
        "--train-field",
        default="text",
        help="Text field for train .json/.jsonl entries",
    )
    parser.add_argument(
        "--benchmark-field",
        default="text",
        help="Text field for benchmark .json/.jsonl entries",
    )
    parser.add_argument(
        "--output",
        default="contamination_report.json",
        help="Output report path",
    )
    parser.add_argument("--num-hashes", type=int, default=128)
    parser.add_argument("--ngram-size", type=int, default=5)
    parser.add_argument("--semantic-dimension", type=int, default=16384)
    parser.add_argument("--minhash-threshold", type=float, default=0.8)
    parser.add_argument("--semantic-threshold", type=float, default=0.75)
    parser.add_argument("--combined-threshold", type=float, default=0.78)
    parser.add_argument("--minhash-weight", type=float, default=0.6)
    parser.add_argument("--semantic-weight", type=float, default=0.4)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--keep-case",
        action="store_true",
        help="Do not lowercase text before processing",
    )
    return parser


def run_from_args(args: argparse.Namespace) -> dict:
    train_texts = load_texts(args.train, field=args.train_field)
    benchmark_texts = load_texts(args.benchmark, field=args.benchmark_field)

    config = ContaminationConfig(
        num_hashes=args.num_hashes,
        ngram_size=args.ngram_size,
        semantic_dimension=args.semantic_dimension,
        minhash_threshold=args.minhash_threshold,
        semantic_threshold=args.semantic_threshold,
        combined_threshold=args.combined_threshold,
        minhash_weight=args.minhash_weight,
        semantic_weight=args.semantic_weight,
        top_k=args.top_k,
        lowercase=not args.keep_case,
    )

    detector = ContaminationDetector(config)
    report = detector.detect(train_texts=train_texts, benchmark_texts=benchmark_texts)
    write_report(args.output, report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    report = run_from_args(args)
    print(json.dumps(report["summary"], indent=2))
    print(f"Report written to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

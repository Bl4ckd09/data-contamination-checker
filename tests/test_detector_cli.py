import json
from pathlib import Path

from data_contamination_checker.cli import main
from data_contamination_checker.detector import ContaminationConfig, ContaminationDetector


def test_detector_flags_obvious_contamination() -> None:
    config = ContaminationConfig(
        num_hashes=64,
        ngram_size=4,
        minhash_threshold=0.7,
        semantic_threshold=0.7,
        combined_threshold=0.72,
    )
    detector = ContaminationDetector(config)

    train = [
        "the capital of france is paris",
        "gradient descent optimizes neural network parameters",
    ]
    benchmark = [
        "the capital city of france is paris",
        "penguins live in the southern hemisphere",
    ]

    report = detector.detect(train, benchmark)

    assert report["summary"]["benchmark_size"] == 2
    assert report["summary"]["contaminated_benchmark_items"] == 1
    assert report["results"][0]["contaminated"] is True
    assert report["results"][1]["contaminated"] is False


def test_cli_writes_report_file(tmp_path: Path) -> None:
    train_path = tmp_path / "train.txt"
    benchmark_path = tmp_path / "benchmark.txt"
    output_path = tmp_path / "report.json"

    train_path.write_text(
        "the answer is forty two\n"
        "transformers are sequence models\n",
        encoding="utf-8",
    )
    benchmark_path.write_text(
        "the answer is forty-two\n"
        "basketball teams play five-on-five\n",
        encoding="utf-8",
    )

    exit_code = main(
        [
            "--train",
            str(train_path),
            "--benchmark",
            str(benchmark_path),
            "--output",
            str(output_path),
            "--num-hashes",
            "64",
            "--ngram-size",
            "4",
            "--minhash-threshold",
            "0.7",
            "--semantic-threshold",
            "0.7",
            "--combined-threshold",
            "0.72",
        ]
    )

    assert exit_code == 0
    assert output_path.exists()

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload["summary"]["benchmark_size"] == 2
    assert payload["summary"]["contaminated_benchmark_items"] == 1

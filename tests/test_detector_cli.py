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


def test_exact_copy_flagged_in_non_english() -> None:
    copies = [
        "서울은 대한민국의 수도이다",
        "Москва является столицей России",
        "القاهرة هي عاصمة مصر",
        "北京是中国的首都",
        "Paris est la capitale de la France et le café est fermé",
    ]
    detector = ContaminationDetector()
    for text in copies:
        report = detector.detect([text], [text])
        assert report["results"][0]["contaminated"] is True, text


def test_unrelated_korean_sentences_are_not_flagged() -> None:
    detector = ContaminationDetector()
    report = detector.detect(
        ["서울은 대한민국의 수도이다"],
        ["고양이는 창가에서 잠을 잔다"],
    )
    assert report["results"][0]["contaminated"] is False


def test_default_case_folding_scores_identical() -> None:
    detector = ContaminationDetector()
    report = detector.detect(
        ["the capital of france"],
        ["The Capital Of France"],
    )
    match = report["results"][0]["matches"][0]
    assert match["minhash_similarity"] == 1.0
    assert match["semantic_similarity"] == 1.0


def test_lowercase_false_keeps_case_distinct() -> None:
    detector = ContaminationDetector(ContaminationConfig(lowercase=False))
    report = detector.detect(
        ["the capital of france"],
        ["The Capital Of France"],
    )
    match = report["results"][0]["matches"][0]
    assert match["minhash_similarity"] < 1.0
    assert match["semantic_similarity"] < 1.0


def test_cli_keep_case_keeps_scores_below_one(tmp_path: Path) -> None:
    train_path = tmp_path / "train.txt"
    benchmark_path = tmp_path / "benchmark.txt"
    output_path = tmp_path / "report.json"

    train_path.write_text("the capital of france\n", encoding="utf-8")
    benchmark_path.write_text("The Capital Of France\n", encoding="utf-8")

    exit_code = main(
        [
            "--train",
            str(train_path),
            "--benchmark",
            str(benchmark_path),
            "--output",
            str(output_path),
            "--keep-case",
        ]
    )

    assert exit_code == 0
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    match = payload["results"][0]["matches"][0]
    assert match["minhash_similarity"] < 1.0
    assert match["semantic_similarity"] < 1.0

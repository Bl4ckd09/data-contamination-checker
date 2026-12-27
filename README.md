# Data contamination checker

A command line tool that looks for overlap between a training corpus and an evaluation benchmark. It combines MinHash with a lightweight similarity score.

## Usage

```sh
pip install -e .
dccheck --train train.txt --benchmark benchmark.txt --output report.json
```

The report lists each benchmark item, whether it was flagged, and its closest training samples with their scores.

Input files:

- `.txt`: one sample per line
- `.json` or `.jsonl`: strings, or objects with a text field (`--train-field` and `--benchmark-field`, default `text`)

| Option | Default |
|---|---|
| `--output` | `contamination_report.json` |
| `--num-hashes` | 128 |
| `--ngram-size` | 5 |
| `--minhash-threshold` | 0.8 |
| `--semantic-threshold` | 0.75 |
| `--combined-threshold` | 0.78 |
| `--top-k` | 5 |
| `--keep-case` | off (has no effect on scores today) |

## Limits

- **English and other unaccented Latin text only.** The word score reads only A to Z, digits, `_` and `'`. An exact copy in Korean or Russian scores 0.6 and is not flagged at the default settings.
- **Small rewrites can pass.** With the defaults, "the capital city of france is paris" is not flagged against "the capital of france is paris". Lower the thresholds to catch it.
- The word score compares shared words. It does not understand meaning, so it misses paraphrases.
- Every benchmark item is compared with every training sample, so large corpora are slow.

## Tests

```sh
pip install pytest
python3 -m pytest -q
```

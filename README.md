# Data contamination checker

A command line tool that looks for overlap between a training corpus and an evaluation benchmark. It combines MinHash with a lightweight similarity score.

> **Status, December 2026: this does not run.** `io_utils.py` has a syntax error, so the `dccheck` command stops on import. One test file has the same kind of error. The usage below describes the intended behaviour.

## Usage

```sh
pip install -e .
dccheck --train train.txt --benchmark benchmark.txt --output report.json
```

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
| `--keep-case` | off, so text is lowercased |

## Tests

```sh
python3 -m pytest -q
```

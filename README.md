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
| `--keep-case` | off, so text is lowercased |

## Limits

- **Chinese, Japanese and Thai catch exact copies only.** The word score splits on spaces and punctuation. These languages do not put spaces between words, so a one-character edit can drop that score to 0.
- **Small rewrites can pass.** With the defaults, "the capital city of france is paris" is not flagged against "the capital of france is paris". Lower the thresholds to catch it.
- The word score compares shared words. It does not understand meaning, so it misses paraphrases.
- Every benchmark item is compared with every training sample, so large corpora are slow.
- Text with no letters or digits, such as emoji, is never flagged at the default settings.
- Text is not Unicode-normalized. The same accented or Korean text stored in two Unicode forms (NFC and NFD) can be missed.

## Tests

```sh
pip install pytest
python3 -m pytest -q
```

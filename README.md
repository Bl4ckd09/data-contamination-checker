Data Contamination Checker

CLI tool for detecting overlap between training corpora and evaluation benchmarks using MinHash and lightweight semantic similarity.

Run tests with: python3 -m pytest -q

Usage:
  dccheck --train train.txt --benchmark benchmark.txt --output report.json

Input formats:
- txt: one sample per line
- jsonl/json: strings or objects with a text field

Main options:
- --num-hashes
- --ngram-size
- --minhash-threshold
- --semantic-threshold
- --combined-threshold

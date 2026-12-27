"""Input/output helpers for loading corpora and writing reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _extract_record_text(record: Any, field: str, line_num: int) -> str:
    if isinstance(record, str):
        return record
    if isinstance(record, dict) and isinstance(record.get(field), str):
        return record[field]
    raise ValueError(
        f"Invalid record at line/item {line_num}: expected string or object with string field '{field}'"
    )


def load_texts(path: str | Path, field: str = "text") -> list[str]:
    """Load text samples from .txt, .jsonl, or .json files."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Input file not found: {source}")

    suffix = source.suffix.lower()
    texts: list[str] = []

    if suffix == ".jsonl":
        with source.open("r", encoding="utf-8") as handle:
            for line_num, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                payload = json.loads(stripped)
                value = _extract_record_text(payload, field, line_num)
                if value.strip():
                    texts.append(value)
    elif suffix == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError("JSON corpus must be a list of strings or objects")
        for item_num, item in enumerate(payload, start=1):
            value = _extract_record_text(item, field, item_num)
            if value.strip():
                texts.append(value)
    else:
        with source.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped:
                    texts.append(stripped)

    return texts


def write_report(path: str | Path, payload: dict[str, Any]) -> None:
    """Write JSON report to disk."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, indent=2, ensure_ascii=False)
    destination.write_text(f"{content}\n", encoding="utf-8")

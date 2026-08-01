"""Reads the quote data file (jsonl format, one JSON object per line)."""

import json
from dataclasses import dataclass
from typing import List


@dataclass
class Quote:
    id: str
    book: str
    author: str
    text: str
    themes: List[str]


def load_quotes(path: str) -> List[Quote]:
    """
    Reads a .jsonl file where each line looks like:
        {"id": "...", "book": "...", "author": "...", "text": "...", "themes": ["..."]}

    When curating your own real quotes, keep the same field structure so you don't
    need to change any downstream code.
    """
    quotes = []
    with open(path, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path} line {line_num} is not valid JSON: {e}") from e

            missing = [k for k in ("id", "book", "author", "text") if k not in obj]
            if missing:
                raise ValueError(f"{path} line {line_num} is missing fields: {missing}")

            quotes.append(Quote(
                id=obj["id"],
                book=obj["book"],
                author=obj["author"],
                text=obj["text"],
                themes=obj.get("themes", []),
            ))

    if not quotes:
        raise ValueError(f"No valid quotes were read from {path} -- please check the file contents")

    return quotes

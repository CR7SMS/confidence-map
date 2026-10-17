"""Banking77 intent classification (classifier / labeling agent).

Data: PolyAI's public Banking77 test split (3,080 customer messages, 77
intents, 40 per intent), CC-BY-4.0. Downloaded once from the PolyAI GitHub
repo and cached under data/. (The HF copy "PolyAI/banking77" still uses a
loading script, which recent `datasets` versions refuse to run, so we read the
CSV directly.) Item ids are the 0-based row index in test.csv.

`Banking77(k=5, subset=1)` gives a label-subsampled variant (see intent.py).
"""

from __future__ import annotations

import csv
import io
import urllib.request
from functools import lru_cache
from pathlib import Path

from .intent import IntentTask

TEST_URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "banking77"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = urllib.request.urlopen(url, timeout=60).read()
    dest.write_bytes(data)


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[str, str], ...]:
    path = DATA_DIR / "test.csv"
    if not path.exists():
        _download(TEST_URL, path)
    return tuple((r["text"], r["category"]) for r in csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))


class Banking77(IntentTask):
    name = "banking77"
    instruction = "You are a customer-support intent classifier for a bank."
    input_name = "Customer message"

    def _rows(self):
        return _load()

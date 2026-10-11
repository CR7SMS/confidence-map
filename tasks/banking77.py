"""Banking77 intent classification (classifier / labeling agent).

Data: PolyAI's public Banking77 test split (3,080 customer messages, 77
intents), CC-BY-4.0. Downloaded once from the PolyAI GitHub repo and cached
under data/. (The HF copy "PolyAI/banking77" still uses a loading script,
which recent `datasets` versions refuse to run, so we read the CSV directly.)
Item ids are the 0-based row index in test.csv.
"""

from __future__ import annotations

import csv
import io
import re
import urllib.request
from functools import cached_property
from pathlib import Path
from typing import Any

from .base import Item, Task

TEST_URL = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "banking77"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = urllib.request.urlopen(url, timeout=60).read()
    dest.write_bytes(data)


class Banking77(Task):
    name = "banking77"
    agent_type = "classifier"
    answer_field = "label"

    @cached_property
    def _rows(self) -> list[dict[str, str]]:
        path = DATA_DIR / "test.csv"
        if not path.exists():
            _download(TEST_URL, path)
        return list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))

    @cached_property
    def labels(self) -> list[str]:
        return sorted({r["category"] for r in self._rows})

    def all_items(self) -> list[Item]:
        return [Item(id=str(i), input=r["text"], gold=r["category"]) for i, r in enumerate(self._rows)]

    def build_prompt(self, item: Item) -> str:
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        return (
            "You are a customer-support intent classifier for a bank.\n"
            "Classify the customer message into exactly one of the following "
            f"{len(self.labels)} intent labels. Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"Customer message:\n\"\"\"{item.input}\"\"\""
        )

    def answer_description(self) -> str:
        return "one intent label from the list, copied exactly"

    @cached_property
    def _canonical(self) -> dict[str, str]:
        # Case-insensitive lookup: the dataset has one capitalized label
        # ("Refund_not_showing_up"), which models may or may not reproduce.
        return {lab.lower(): lab for lab in self.labels}

    def normalize_answer(self, raw: Any) -> str | None:
        if not isinstance(raw, str):
            return None
        s = re.sub(r"[\s\-]+", "_", raw.strip().strip("\"'`").lower())
        return self._canonical.get(s)

    def grade(self, prediction: Any, item: Item) -> bool:
        return prediction is not None and prediction == item.gold

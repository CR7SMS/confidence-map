"""BoolQ yes/no reading comprehension (classifier agent, k = 2).

Data: Clark et al. 2019 BoolQ (CC-BY-SA-3.0), HF "google/boolq" validation
split (3,270 questions with a Wikipedia passage), downloaded as parquet and
cached under data/boolq/. Labels: yes / no. Item ids are the 0-based row index
in the validation split. The run samples a seeded subset (`--n 1000 --seed 0`)
via Task.load_items. The item input is the passage followed by the question.
"""

from __future__ import annotations

import urllib.request
from functools import lru_cache
from pathlib import Path

from .intent import IntentTask

DATA_URL = "https://huggingface.co/datasets/google/boolq/resolve/main/data/validation-00000-of-00001.parquet"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "boolq"


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[str, str], ...]:
    import pandas as pd
    path = DATA_DIR / "validation.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(DATA_URL, timeout=120).read())
    df = pd.read_parquet(path)
    return tuple((f"Passage: {str(r.passage).strip()}\n\nQuestion: {str(r.question).strip()}?",
                  "yes" if bool(r.answer) else "no") for r in df.itertuples())


class BoolQ(IntentTask):
    name = "boolq"
    instruction = "You are a reading-comprehension classifier."
    input_name = "Passage and question"
    label_noun = "answer"

    def _rows(self):
        return _load()

    def build_prompt(self, item):
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        return (
            f"{self.instruction}\n"
            "Using the passage, answer the yes/no question with exactly one of the following "
            f"{len(self.labels)} answer labels. Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )

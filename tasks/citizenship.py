"""LegalBench international_citizenship_questions: closed-book yes/no questions on national citizenship law
(classifier agent, k = 2). HELD-OUT-2 task family (preregistration/heldout2_datasets.md).

Data: Guha et al. 2023 LegalBench, task international_citizenship_questions (built from the GLOBALCIT Citizenship
Law Dataset; CC-BY-4.0 per the LegalBench task table and the HF card), HF "nguha/legalbench" pinned at revision
daec8237410aa23e3faf4bc41ad8b3a7e1696826, file data/international_citizenship_questions/test.tsv (9,306 questions).
Labels: Yes -> yes, No -> no. Item ids are the 0-based row index in test.tsv. The run samples `--n 1000 --seed 0`.
"""

from __future__ import annotations

import urllib.request
from functools import lru_cache
from pathlib import Path

from .intent import IntentTask

REVISION = "daec8237410aa23e3faf4bc41ad8b3a7e1696826"
DATA_URL = (f"https://huggingface.co/datasets/nguha/legalbench/resolve/{REVISION}"
            "/data/international_citizenship_questions/test.tsv")
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "citizenship"


def rows_from_frame(df) -> tuple[tuple[str, str], ...]:
    return tuple((str(r.question).strip(), str(r.answer).strip().lower()) for r in df.itertuples())


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[str, str], ...]:
    import pandas as pd
    path = DATA_DIR / "test.tsv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(DATA_URL, timeout=300).read())
    rows = rows_from_frame(pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False))
    if {g for _, g in rows} != {"yes", "no"}:
        raise ValueError("unexpected labels in international_citizenship_questions")
    return rows


class Citizenship(IntentTask):
    name = "citizenship"
    instruction = "You are a legal question-answering classifier for yes/no questions about citizenship law."
    input_name = "Question"
    label_noun = "answer"

    def _rows(self):
        return _load()

    def normalize_answer(self, raw):
        if isinstance(raw, bool):
            return "yes" if raw else "no"
        return super().normalize_answer(raw)

    def build_prompt(self, item):
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        return (
            f"{self.instruction}\n"
            "Using your own knowledge of the country's citizenship law, answer the yes/no question with exactly one "
            f"of the following {len(self.labels)} answer labels. Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )

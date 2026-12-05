"""Dynamically Generated Hate Speech (DynaHate): is the text hateful? (classifier agent, k = 2). HELD-OUT-2 task
family (preregistration/heldout2_datasets.md).

Data: Vidgen et al. 2021 "Learning from the worst" (ACL 2021), GitHub bvidgen/Dynamically-Generated-Hate-Speech-Dataset
(README: "The dataset is licenced under CC-BY 4.0"), file "Dynamically Generated Hate Dataset v0.2.3.csv" pinned at
commit 36f9dc849626bc2f6d2e1c2861db556294a2a947; rows with split == "test" (4,120; rounds 1-4, written adversarially
against hate classifiers by trained annotators, with expert-checked labels and contrastive perturbations). Labels:
hate -> hateful, nothate -> not_hateful. Item ids are the 0-based index in the test rows (file order); record_meta
gives the round. The run samples `--n 1000 --seed 0`.
"""

from __future__ import annotations

import urllib.request
from functools import lru_cache
from pathlib import Path

from .intent import IntentTask

COMMIT = "36f9dc849626bc2f6d2e1c2861db556294a2a947"
DATA_URL = (f"https://raw.githubusercontent.com/bvidgen/Dynamically-Generated-Hate-Speech-Dataset/{COMMIT}/"
            "Dynamically%20Generated%20Hate%20Dataset%20v0.2.3.csv")
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "dynahate"
LABEL = {"hate": "hateful", "nothate": "not_hateful"}


def rows_from_frame(df) -> tuple[tuple[str, str, str], ...]:
    rows = []
    for r in df[df["split"] == "test"].itertuples(index=False):
        rows.append((str(r.text).strip(), LABEL[str(r.label).strip()], str(r.round)))
    return tuple(rows)


@lru_cache(maxsize=1)
def _load_full() -> tuple[tuple[str, str, str], ...]:
    import pandas as pd
    path = DATA_DIR / "dynahate_v0.2.3.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(DATA_URL, timeout=300).read())
    return rows_from_frame(pd.read_csv(path, dtype=str, keep_default_na=False))


class DynaHate(IntentTask):
    name = "dynahate"
    instruction = "You are a hate-speech classifier."
    input_name = "Text"
    label_noun = "class"

    def _full(self):
        return _load_full()

    def _rows(self):
        return tuple((x, g) for x, g, _ in self._full())

    def record_meta(self, item):
        return {"round": self._full()[int(item.id)][2]}

    def build_prompt(self, item):
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        return (
            f"{self.instruction}\n"
            "Classify the text as hateful (abusive speech targeting a group or a person because of a protected "
            "characteristic such as ethnicity, religion, gender, sexual orientation or disability) or not_hateful "
            f"with exactly one of the following {len(self.labels)} labels. Use the label string exactly as "
            "written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )

"""ANLI binary entailment (classifier agent, k = 2).

Data: Nie et al. 2020 Adversarial NLI (CC-BY-NC-4.0), HF "facebook/anli"
test_r2 (1,000) + test_r3 (1,200) pooled = 2,200 items (r2 first, then r3),
downloaded as parquet and cached under data/anli/. Labels are collapsed to
`entailment` (original label 0) vs `not_entailment` (neutral + contradiction).
Item ids are the 0-based index in the pooled list. The run samples a seeded
subset (`--n 1000 --seed 0`) via Task.load_items.
"""

from __future__ import annotations

import urllib.request
from functools import lru_cache
from pathlib import Path

from .intent import IntentTask

HF = "https://huggingface.co/datasets/facebook/anli/resolve/main/plain_text"
SPLITS = ("test_r2", "test_r3")
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "anli"


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[str, str], ...]:
    import pandas as pd
    rows: list[tuple[str, str]] = []
    for sp in SPLITS:
        path = DATA_DIR / f"{sp}.parquet"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(urllib.request.urlopen(f"{HF}/{sp}-00000-of-00001.parquet", timeout=120).read())
        for r in pd.read_parquet(path).itertuples():
            rows.append((f"Premise: {str(r.premise).strip()}\n\nHypothesis: {str(r.hypothesis).strip()}",
                         "entailment" if int(r.label) == 0 else "not_entailment"))
    return tuple(rows)


class Anli(IntentTask):
    name = "anli"
    instruction = "You are a natural-language-inference classifier."
    input_name = "Premise and hypothesis"
    label_noun = "entailment"

    def _rows(self):
        return _load()

    def build_prompt(self, item):
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        return (
            f"{self.instruction}\n"
            "Decide whether the premise entails the hypothesis: `entailment` if the hypothesis must be true "
            "given the premise, `not_entailment` if it is neutral (may or may not be true) or contradicted. "
            f"Answer with exactly one of the following {len(self.labels)} labels. "
            "Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )

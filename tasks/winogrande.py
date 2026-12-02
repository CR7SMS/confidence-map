"""Winogrande binary commonsense pronoun/blank resolution (classifier agent, k = 2).

Data: Sakaguchi et al. 2020 Winogrande (CC-BY), HF "allenai/winogrande"
config winogrande_xl, validation split (1,267 items), downloaded as parquet and
cached under data/winogrande/. The model sees the sentence with its blank `_`
and the two options, and answers with the fixed label `A` (option1) or `B`
(option2). Item ids are the 0-based row index in the validation split. The run
samples a seeded subset (`--n 1000 --seed 0`) via Task.load_items.
"""

from __future__ import annotations

import re
import urllib.request
from functools import lru_cache
from pathlib import Path

from .intent import IntentTask

DATA_URL = "https://huggingface.co/datasets/allenai/winogrande/resolve/main/winogrande_xl/validation-00000-of-00001.parquet"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "winogrande"


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[str, str], ...]:
    import pandas as pd
    path = DATA_DIR / "validation.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(DATA_URL, timeout=120).read())
    return tuple((f"Sentence: {str(r.sentence).strip()}\nA: {str(r.option1).strip()}\nB: {str(r.option2).strip()}",
                  "A" if str(r.answer) == "1" else "B") for r in pd.read_parquet(path).itertuples())


class Winogrande(IntentTask):
    name = "winogrande"
    instruction = "You are a commonsense-reasoning classifier."
    input_name = "Sentence and options"
    label_noun = "option"

    item_aware_normalize = True  # methods.base.norm passes the item

    def _rows(self):
        return _load()

    def normalize_answer(self, raw, item=None):
        """A/B as usual; if that fails and the item is known, an exact (case-insensitive, quote/period-trimmed)
        match to one option's text maps to that option's letter. Both options identical text -> None."""
        ans = super().normalize_answer(raw)
        if ans is not None or item is None or not isinstance(raw, str):
            return ans
        m = re.search(r"\nA: (.*)\nB: (.*)\Z", item.input, re.S)
        if not m:
            return None
        s = raw.strip().strip("\"'`.").strip().lower()
        hits = [lab for lab, opt in zip("AB", m.groups()) if opt.strip().lower() == s]
        return hits[0] if len(hits) == 1 and s else None

    def build_prompt(self, item):
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        return (
            f"{self.instruction}\n"
            "The sentence contains a blank (_). Choose the option that fills the blank so the sentence makes "
            f"the most sense. Answer with exactly one of the following {len(self.labels)} option labels. "
            "Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )

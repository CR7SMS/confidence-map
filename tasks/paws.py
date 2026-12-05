"""PAWS paraphrase identification (classifier agent, k = 2). HELD-OUT task family (preregistration/heldout_datasets.md).

Data: Zhang et al. 2019 PAWS (PAWS-Wiki "labeled_final"), HF "google-research-datasets/paws" pinned at revision
161ece9501cf0a11f3e48bd356eaa82de46d6a09, test split (8,000 human-labeled sentence pairs; 3,536 paraphrase /
4,464 not), downloaded as parquet and cached under data/paws/. Labels: `paraphrase` (label 1) / `not_paraphrase`
(label 0). The text is kept exactly as released (PAWS-Wiki is tokenized: spaces before punctuation). Item ids are
the 0-based row index in the test split. The run samples a seeded subset (`--n 1000 --seed 0`) via Task.load_items.
"""

from __future__ import annotations

import urllib.request
from functools import lru_cache
from pathlib import Path

from .intent import IntentTask

REVISION = "161ece9501cf0a11f3e48bd356eaa82de46d6a09"
DATA_URL = (f"https://huggingface.co/datasets/google-research-datasets/paws/resolve/{REVISION}"
            "/labeled_final/test-00000-of-00001.parquet")
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "paws"
LABEL_NAMES = {0: "not_paraphrase", 1: "paraphrase"}


def rows_from_frame(df) -> tuple[tuple[str, str], ...]:
    """(input text, gold label) per row, in file order."""
    return tuple((f"Sentence 1: {str(r.sentence1).strip()}\nSentence 2: {str(r.sentence2).strip()}",
                  LABEL_NAMES[int(r.label)]) for r in df.itertuples())


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[str, str], ...]:
    import pandas as pd
    path = DATA_DIR / "test.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(DATA_URL, timeout=300).read())
    return rows_from_frame(pd.read_parquet(path))


class Paws(IntentTask):
    name = "paws"
    instruction = "You are a paraphrase-identification classifier."
    input_name = "Sentence pair"
    label_noun = "paraphrase"

    def _rows(self):
        return _load()

    def build_prompt(self, item):
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        return (
            f"{self.instruction}\n"
            "Decide whether the two sentences are paraphrases, i.e. have exactly the same meaning. "
            f"Answer with exactly one of the following {len(self.labels)} labels. "
            "Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )

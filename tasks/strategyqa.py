"""StrategyQA yes/no multi-step (implicit) reasoning, closed-book (classifier agent, k = 2).
HELD-OUT task family (preregistration/heldout_datasets.md).

Data: Geva et al. 2021 StrategyQA (MIT), as packaged by HF "ChilleD/StrategyQA" pinned at revision
705562638fe1d8ca6bb98c66fc8f94d45fda8c83: the original labeled StrategyQA train set (2,290 questions; the official
test set has no public answers) split there into train (1,603) and test (687) parquet files. We pool test then train
(2,290 questions, disjoint qids) and sample from the pool. The model sees the question only (no `facts`, `term` or
`description` fields). Labels: yes (answer True) / no (answer False). Item ids are the 0-based index in the pooled
list (test first, then train). The run samples a seeded subset (`--n 1000 --seed 0`) via Task.load_items.
"""

from __future__ import annotations

import urllib.request
from functools import lru_cache
from pathlib import Path

from .intent import IntentTask

REVISION = "705562638fe1d8ca6bb98c66fc8f94d45fda8c83"
HF = f"https://huggingface.co/datasets/ChilleD/StrategyQA/resolve/{REVISION}/data"
FILES = {"test": "test-00000-of-00001-bae602f3ee37f4ca.parquet", "train": "train-00000-of-00001-506370352f622815.parquet"}
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "strategyqa"


def rows_from_frames(frames) -> tuple[tuple[str, str], ...]:
    """(question, yes/no) over the frames in order; a qid seen before is skipped."""
    seen, rows = set(), []
    for df in frames:
        for r in df.itertuples():
            if r.qid in seen:
                continue
            seen.add(r.qid)
            rows.append((str(r.question).strip(), "yes" if bool(r.answer) else "no"))
    return tuple(rows)


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[str, str], ...]:
    import pandas as pd
    frames = []
    for split, fn in FILES.items():
        path = DATA_DIR / f"{split}.parquet"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(urllib.request.urlopen(f"{HF}/{fn}", timeout=300).read())
        frames.append(pd.read_parquet(path))
    return rows_from_frames(frames)


class StrategyQA(IntentTask):
    name = "strategyqa"
    instruction = "You are a question-answering classifier for yes/no questions that need multi-step reasoning."
    input_name = "Question"
    label_noun = "answer"

    def _rows(self):
        return _load()

    def normalize_answer(self, raw):
        if isinstance(raw, bool):  # {"label": true} -> yes
            return "yes" if raw else "no"
        return super().normalize_answer(raw)

    def build_prompt(self, item):
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        return (
            f"{self.instruction}\n"
            "Using your own knowledge and reasoning, answer the yes/no question with exactly one of the following "
            f"{len(self.labels)} answer labels. Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )

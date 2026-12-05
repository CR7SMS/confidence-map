"""PubMedQA yes/no (classifier agent, k = 2). HELD-OUT-2 task family (preregistration/heldout2_datasets.md).

Data: Jin et al. 2019 PubMedQA (MIT), expert-labeled subset PQA-L, HF "qiaojin/PubMedQA" pinned at revision
9001f2853fb87cab8d220904e0de81ac6973b318, file pqa_labeled/train-00000-of-00001.parquet (1,000 questions:
552 yes / 338 no / 110 maybe). `maybe` items are dropped -> 890 items. The model sees the question and the abstract
WITHOUT its conclusion (the `contexts` sections with their section labels; the `long_answer` = conclusion is never
shown, as in the PubMedQA "reasoning-required" setting). Labels: yes / no. Item ids are the 0-based index among the
kept rows (file order). The run samples `--n 1000 --seed 0` (= all 890 items, seeded order).
"""

from __future__ import annotations

import urllib.request
from functools import lru_cache
from pathlib import Path

from .intent import IntentTask

REVISION = "9001f2853fb87cab8d220904e0de81ac6973b318"
DATA_URL = (f"https://huggingface.co/datasets/qiaojin/PubMedQA/resolve/{REVISION}"
            "/pqa_labeled/train-00000-of-00001.parquet")
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "pubmedqa"


def render_context(ctx) -> str:
    texts, labels = list(ctx["contexts"]), list(ctx["labels"])
    if len(labels) != len(texts):
        labels = [""] * len(texts)
    return "\n".join(f"{lab.strip().upper()}: {txt.strip()}" if str(lab).strip() else txt.strip()
                     for lab, txt in zip(labels, texts))


def rows_from_frame(df) -> tuple[tuple[str, str], ...]:
    rows = []
    for r in df.itertuples():
        d = str(r.final_decision).strip().lower()
        if d not in ("yes", "no"):
            continue
        rows.append((f"Question: {str(r.question).strip()}\nAbstract (without conclusions):\n{render_context(r.context)}", d))
    return tuple(rows)


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[str, str], ...]:
    import pandas as pd
    path = DATA_DIR / "pqa_labeled.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(DATA_URL, timeout=300).read())
    return rows_from_frame(pd.read_parquet(path))


class PubMedQA(IntentTask):
    name = "pubmedqa"
    instruction = "You are a biomedical research question-answering classifier."
    input_name = "Question and abstract"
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
            "Based on the study described in the abstract (its conclusions are not shown) and your biomedical "
            "knowledge, answer the yes/no research question with exactly one of the following "
            f"{len(self.labels)} answer labels. Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )

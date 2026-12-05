"""Conversational implicature (LUDWIG): does the indirect response mean yes or no? (classifier agent, k = 2).
HELD-OUT-2 task family (preregistration/heldout2_datasets.md).

Data: Ruis et al. 2023 "The Goldilocks of Pragmatic Understanding" (NeurIPS 2023), LUDWIG dataset (GitHub
ucl-dark/ludwig, MIT; HF card UCL-DARK/ludwig CC-BY-4.0), pinned at commit db7fb3827205ff0fac04ab8f7fefa8b7b95e0cd8,
files test_conversational_implicatures.csv (600) and dev_conversational_implicatures.csv (118), pooled test then dev
(all items are used zero-shot; nothing is trained on). Columns: context utterance (a yes/no question), response
utterance (an indirect answer), implicature ("Yes." / "No.", sometimes followed by a gloss). Binarization: the first
word of the implicature, lower-cased, must be yes or no (the gloss is dropped); rows whose first word is neither, and
the one row "No wonder ..." (not a no-answer), are skipped. Item ids are the 0-based index in the kept list. The run
samples `--n 1000 --seed 0` (= all kept items, seeded order).
"""

from __future__ import annotations

import re
import urllib.request
from functools import lru_cache
from pathlib import Path

from .intent import IntentTask

COMMIT = "db7fb3827205ff0fac04ab8f7fefa8b7b95e0cd8"
BASE = f"https://raw.githubusercontent.com/ucl-dark/ludwig/{COMMIT}"
FILES = ["test_conversational_implicatures.csv", "dev_conversational_implicatures.csv"]
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "implicature"


def implicature_label(s: str) -> str | None:
    s = str(s).strip().lower()
    if s.startswith("no wonder"):
        return None
    m = re.match(r"(yes|no)\b", s)
    return m.group(1) if m else None


def rows_from_frames(frames) -> tuple[tuple[str, str], ...]:
    rows = []
    for df in frames:
        for r in df.itertuples(index=False):
            g = implicature_label(r[2])
            if g is None:
                continue
            rows.append((f"Speaker 1: {str(r[0]).strip()}\nSpeaker 2: {str(r[1]).strip()}", g))
    return tuple(rows)


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[str, str], ...]:
    import pandas as pd
    frames = []
    for f in FILES:
        path = DATA_DIR / f
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(urllib.request.urlopen(f"{BASE}/{f}", timeout=300).read())
        frames.append(pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8"))
    return rows_from_frames(frames)


class Implicature(IntentTask):
    name = "implicature"
    instruction = "You are a pragmatics classifier for indirect answers."
    input_name = "Exchange"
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
            "Speaker 1 asks a question and Speaker 2 answers indirectly. Does Speaker 2's response mean yes or no? "
            f"Answer with exactly one of the following {len(self.labels)} answer labels. Use the label string "
            "exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )

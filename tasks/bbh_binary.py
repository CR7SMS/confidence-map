"""BIG-Bench Hard binary subtasks, pooled (classifier agent, k = 2). HELD-OUT-2 task family (preregistration/heldout2_datasets.md).

Data: Suzgun et al. 2022 BIG-Bench Hard (MIT; derived from BIG-bench, Apache-2.0), as packaged by HF "lukaemon/bbh"
pinned at revision 982bb89fd79532a8ac676a61fc42eb1aeec63f99 (one test parquet per subtask). Pooled, in this order:
causal_judgement (187), formal_fallacies (250), navigate (250), web_of_lies (250), sports_understanding (250) =
1,187 items, all with yes/no-type answers. Binarization to the common labels yes / no:
- Yes/No/yes/no targets -> yes / no;
- formal_fallacies: the closing question "... deductively valid or invalid?" is rewritten to "... deductively
  valid?" and valid -> yes, invalid -> no;
- a trailing "Options:" block (BBH's answer list) is removed (our prompt lists the labels).
Item ids are the 0-based index in the pooled list; record_meta gives the subtask. The model answers directly (no
chain-of-thought exemplars), as on every other task. The run samples `--n 1000 --seed 0`.
"""

from __future__ import annotations

import re
import urllib.request
from functools import lru_cache
from pathlib import Path

from .intent import IntentTask

REVISION = "982bb89fd79532a8ac676a61fc42eb1aeec63f99"
HF = f"https://huggingface.co/datasets/lukaemon/bbh/resolve/{REVISION}"
SUBTASKS = ["causal_judgement", "formal_fallacies", "navigate", "web_of_lies", "sports_understanding"]
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "bbh_binary"
FF_Q = "Is the argument, given the explicitly stated premises, deductively valid or invalid?"
FF_Q_NEW = "Is the argument, given the explicitly stated premises, deductively valid?"
TARGET = {"yes": "yes", "no": "no", "valid": "yes", "invalid": "no"}


def clean_input(text: str, subtask: str) -> str:
    s = re.sub(r"\s*\nOptions:\s*\n(?:- .*(?:\n|$))+\s*$", "", str(text).rstrip()).strip()
    if subtask == "formal_fallacies":
        if FF_Q not in s:
            raise ValueError("unexpected formal_fallacies question")
        s = s.replace(FF_Q, FF_Q_NEW)
    return s


def rows_from_frames(frames: dict) -> tuple[tuple[str, str, str], ...]:
    """(input, yes/no, subtask) over SUBTASKS in order, file order within a subtask."""
    rows = []
    for st in SUBTASKS:
        for r in frames[st].itertuples():
            rows.append((clean_input(r.input, st), TARGET[str(r.target).strip().lower()], st))
    return tuple(rows)


@lru_cache(maxsize=1)
def _load_full() -> tuple[tuple[str, str, str], ...]:
    import pandas as pd
    frames = {}
    for st in SUBTASKS:
        path = DATA_DIR / f"{st}.parquet"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(urllib.request.urlopen(f"{HF}/{st}/test-00000-of-00001.parquet", timeout=300).read())
        frames[st] = pd.read_parquet(path)
    return rows_from_frames(frames)


class BbhBinary(IntentTask):
    name = "bbh_binary"
    instruction = "You are a reasoning classifier for yes/no questions."
    input_name = "Question"
    label_noun = "answer"

    def _full(self):
        return _load_full()

    def _rows(self):
        return tuple((x, g) for x, g, _ in self._full())

    def record_meta(self, item):
        return {"subtask": self._full()[int(item.id)][2]}

    def normalize_answer(self, raw):
        if isinstance(raw, bool):
            return "yes" if raw else "no"
        return super().normalize_answer(raw)

    def build_prompt(self, item):
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        return (
            f"{self.instruction}\n"
            "Read the problem and answer its yes/no question with exactly one of the following "
            f"{len(self.labels)} answer labels. Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )

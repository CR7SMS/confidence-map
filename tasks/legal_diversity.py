"""LegalBench diversity jurisdiction (diversity_1 .. diversity_6 pooled): apply the federal diversity-jurisdiction rule
to a short fact pattern (classifier agent, k = 2). HELD-OUT-2 task family (preregistration/heldout2_datasets.md).

Data: Guha et al. 2023 LegalBench, tasks diversity_1 .. diversity_6 (written for LegalBench; CC-BY-4.0 per the
LegalBench task table and the HF card), HF "nguha/legalbench" pinned at revision
daec8237410aa23e3faf4bc41ad8b3a7e1696826, files data/diversity_<k>/test.tsv (300 each, pooled in order k = 1..6 =
1,800 items). The six variants differ in the number of parties/claims (and so in the amount-in-controversy
arithmetic). Labels: Yes -> yes, No -> no. The rule is stated in the prompt (as in LegalBench's own prompt): diversity
jurisdiction exists iff (1) complete diversity (no plaintiff is a citizen of the same state as any defendant) and
(2) the amount in controversy exceeds $75,000. A different legal skill from `citizenship` (rule application to
facts, not recall of foreign law). Item ids are the 0-based index in the pooled list; record_meta gives the variant.
The run samples `--n 1000 --seed 0`.
"""

from __future__ import annotations

import urllib.request
from functools import lru_cache
from pathlib import Path

from .intent import IntentTask

REVISION = "daec8237410aa23e3faf4bc41ad8b3a7e1696826"
HF = f"https://huggingface.co/datasets/nguha/legalbench/resolve/{REVISION}/data"
SUBTASKS = [f"diversity_{k}" for k in range(1, 7)]
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "legal_diversity"


def rows_from_frames(frames: dict) -> tuple[tuple[str, str, str], ...]:
    """(fact pattern, yes/no, subtask) over SUBTASKS in order, file order within a subtask."""
    rows = []
    for st in SUBTASKS:
        for r in frames[st].itertuples():
            g = str(r.answer).strip().lower()
            if g not in ("yes", "no"):
                raise ValueError(f"unexpected label {r.answer!r} in {st}")
            rows.append((str(r.text).strip(), g, st))
    return tuple(rows)


@lru_cache(maxsize=1)
def _load_full() -> tuple[tuple[str, str, str], ...]:
    import pandas as pd
    frames = {}
    for st in SUBTASKS:
        path = DATA_DIR / f"{st}.tsv"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(urllib.request.urlopen(f"{HF}/{st}/test.tsv", timeout=300).read())
        frames[st] = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    return rows_from_frames(frames)


class LegalDiversity(IntentTask):
    name = "legal_diversity"
    instruction = "You are a legal reasoning classifier for yes/no questions about federal diversity jurisdiction."
    input_name = "Facts"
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
            "Diversity jurisdiction exists when (1) there is complete diversity between plaintiffs and defendants "
            "(no plaintiff is a citizen of the same state as any defendant), and (2) the amount in controversy "
            "exceeds $75,000. Based on the facts, is there diversity jurisdiction? Answer with exactly one of the "
            f"following {len(self.labels)} answer labels. Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )

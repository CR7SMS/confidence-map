"""ProcessBench (GSM8K + MATH subsets): is every step of this step-by-step math solution correct? (classifier agent,
k = 2). HELD-OUT-2 task family (preregistration/heldout2_datasets.md).

Data: Zheng et al. 2024 ProcessBench (Apache-2.0), HF "Qwen/ProcessBench" pinned at revision
3bdcd5371ed567559a78f559c01c13a6deee7604, files gsm8k.json (400) and math.json (1,000), pooled in that order (1,400).
Each item is a competition/grade-school problem with a model-generated solution split into steps and an
expert-annotated `label` = index of the earliest erroneous step, or -1 if all steps are correct. Binarization:
label == -1 -> yes (every step correct), otherwise no. The solution is shown as numbered steps ("Step 1: ...").
Item ids are the 0-based index in the pooled list; record_meta gives the subset (gsm8k / math). The run samples
`--n 1000 --seed 0`.
"""

from __future__ import annotations

import json
import urllib.request
from functools import lru_cache
from pathlib import Path

from .intent import IntentTask

REVISION = "3bdcd5371ed567559a78f559c01c13a6deee7604"
HF = f"https://huggingface.co/datasets/Qwen/ProcessBench/resolve/{REVISION}"
SUBSETS = ["gsm8k", "math"]
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "processbench"


def render(rec: dict) -> str:
    steps = "\n\n".join(f"Step {j + 1}: {str(s).strip()}" for j, s in enumerate(rec["steps"]))
    return f"Problem: {str(rec['problem']).strip()}\n\nSolution:\n{steps}"


def rows_from_records(recs_by_subset: dict) -> tuple[tuple[str, str, str], ...]:
    """(problem + numbered steps, yes/no, subset) over SUBSETS in order, file order within a subset."""
    rows = []
    for ss in SUBSETS:
        for rec in recs_by_subset[ss]:
            rows.append((render(rec), "yes" if int(rec["label"]) == -1 else "no", ss))
    return tuple(rows)


@lru_cache(maxsize=1)
def _load_full() -> tuple[tuple[str, str, str], ...]:
    recs = {}
    for ss in SUBSETS:
        path = DATA_DIR / f"{ss}.json"
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(urllib.request.urlopen(f"{HF}/{ss}.json", timeout=300).read())
        recs[ss] = json.loads(path.read_text(encoding="utf-8"))
    return rows_from_records(recs)


class ProcessBench(IntentTask):
    name = "processbench"
    instruction = "You are a math-solution verification classifier."
    input_name = "Problem and solution"
    label_noun = "answer"

    def _full(self):
        return _load_full()

    def _rows(self):
        return tuple((x, g) for x, g, _ in self._full())

    def record_meta(self, item):
        return {"subset": self._full()[int(item.id)][2]}

    def normalize_answer(self, raw):
        if isinstance(raw, bool):
            return "yes" if raw else "no"
        return super().normalize_answer(raw)

    def build_prompt(self, item):
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        return (
            f"{self.instruction}\n"
            "Check the step-by-step solution. Is every step correct (no calculation, logical or conceptual error in "
            "any step)? Answer with exactly one of the following "
            f"{len(self.labels)} answer labels (yes = all steps correct). Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )

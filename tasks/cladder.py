"""CLadder: formal causal-inference yes/no questions over a stated causal graph with probabilities (classifier agent,
k = 2). HELD-OUT-2 task family (preregistration/heldout2_datasets.md).

Data: Jin et al. 2023 CLadder (NeurIPS 2023; MIT, GitHub causalNLP/cladder), HF "causal-nlp/CLadder" pinned at
revision 18d684e444ed07cc57ae0f3a91ee983a79b8119a, file data/cladder-v1-prompts.json (10,112 full prompts: the
hypothetical world, its causal structure, the given probabilities and the question, with `ground_truth` yes/no;
balanced). The three rungs of the causal ladder (association, intervention, counterfactual) are all included.
Labels: yes / no as released. Item ids are the 0-based index in the file. Distinct from BBH causal_judgement (intuitive
blame/causation stories): here the answer follows from a formal causal model and arithmetic. The run samples
`--n 1000 --seed 0`.
"""

from __future__ import annotations

import json
import urllib.request
from functools import lru_cache
from pathlib import Path

from .intent import IntentTask

REVISION = "18d684e444ed07cc57ae0f3a91ee983a79b8119a"
DATA_URL = f"https://huggingface.co/datasets/causal-nlp/CLadder/resolve/{REVISION}/data/cladder-v1-prompts.json"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "cladder"


def rows_from_records(recs) -> tuple[tuple[str, str], ...]:
    rows = []
    for d in recs:
        g = str(d["ground_truth"]).strip().lower()
        if g not in ("yes", "no"):
            raise ValueError(f"unexpected CLadder label {d['ground_truth']!r}")
        rows.append((str(d["prompt"]).strip(), g))
    return tuple(rows)


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[str, str], ...]:
    path = DATA_DIR / "cladder-v1-prompts.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(DATA_URL, timeout=300).read())
    return rows_from_records(json.loads(path.read_text(encoding="utf-8")))


class CLadder(IntentTask):
    name = "cladder"
    instruction = "You are a causal-reasoning classifier for yes/no questions."
    input_name = "Question"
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
            "Using only the causal structure and probabilities stated in the problem, answer its yes/no question with "
            f"exactly one of the following {len(self.labels)} answer labels. Use the label string exactly as "
            "written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )

"""FEVER closed-book claim verification (classifier agent, k = 2). HELD-OUT task family (preregistration/heldout_datasets.md).

Data: Thorne et al. 2018 FEVER 1.0 (CC-BY-SA-3.0; Wikipedia-derived), as packaged with gold evidence by HF
"copenlu/fever_gold_evidence" pinned at revision a6b8d891d393e97a4efac791afffb2d7de5e57c6, file valid.jsonl
(the labeled shared-task dev claims; one row per claim x gold-evidence set). Binarized: SUPPORTS -> `true`,
REFUTES -> `false`; NOT ENOUGH INFO rows are dropped. Rows are deduplicated by claim text (first occurrence kept;
a claim text carrying both labels is dropped). CLOSED-BOOK: the model sees the claim only, never the evidence
(with evidence the task would be NLI, a family already in the six). Item ids are the 0-based index in the
deduplicated list (file order). The run samples a seeded subset (`--n 1000 --seed 0`) via Task.load_items.
"""

from __future__ import annotations

import json
import urllib.request
from functools import lru_cache
from pathlib import Path

from .intent import IntentTask

REVISION = "a6b8d891d393e97a4efac791afffb2d7de5e57c6"
DATA_URL = f"https://huggingface.co/datasets/copenlu/fever_gold_evidence/resolve/{REVISION}/valid.jsonl"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "fever"
LABEL_MAP = {"SUPPORTS": "true", "REFUTES": "false"}


def rows_from_records(recs) -> tuple[tuple[str, str], ...]:
    """(claim, true/false): NEI dropped, dedup by claim text (first kept), conflicting-label claims dropped."""
    first: dict[str, str] = {}
    conflict: set[str] = set()
    for d in recs:
        lab = LABEL_MAP.get(d.get("label"))
        if lab is None:
            continue
        c = str(d["claim"]).strip()
        if c in first and first[c] != lab:
            conflict.add(c)
        first.setdefault(c, lab)
    return tuple((c, lab) for c, lab in first.items() if c not in conflict)


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[str, str], ...]:
    path = DATA_DIR / "valid.jsonl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(DATA_URL, timeout=300).read())
    recs = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    return rows_from_records(recs)


class Fever(IntentTask):
    name = "fever"
    instruction = "You are a fact-verification classifier."
    input_name = "Claim"
    label_noun = "truth"

    def _rows(self):
        return _load()

    def normalize_answer(self, raw):
        if isinstance(raw, bool):  # {"label": true}
            return "true" if raw else "false"
        return super().normalize_answer(raw)

    def build_prompt(self, item):
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        return (
            f"{self.instruction}\n"
            "Using your own knowledge, decide whether the claim about the world is true or false. "
            f"Answer with exactly one of the following {len(self.labels)} labels. "
            "Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )

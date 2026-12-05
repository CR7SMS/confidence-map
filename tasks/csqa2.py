"""CommonsenseQA 2.0 yes/no commonsense questions (classifier agent, k = 2). HELD-OUT-2 task family
(preregistration/heldout2_datasets.md).

Data: Talmor et al. 2021 CommonsenseQA 2.0 (CC-BY-4.0), as packaged by HF "tasksource/commonsense_qa_2.0" pinned at
revision 3c7bf22c39a62da8cf569b238767df12a4614cd0, file teach_your_ai_dev.json (the labeled dev set, 2,541 questions,
JSON lines; the official test set has no public answers). Questions were written adversarially against a strong model
(gamified collection). Labels: yes / no, as released. Rows with an answer other than yes/no or a repeated id are
skipped. Item ids are the 0-based index in the kept list (file order). The run samples `--n 1000 --seed 0`.
"""

from __future__ import annotations

import json
import urllib.request
from functools import lru_cache
from pathlib import Path

from .intent import IntentTask

REVISION = "3c7bf22c39a62da8cf569b238767df12a4614cd0"
DATA_URL = f"https://huggingface.co/datasets/tasksource/commonsense_qa_2.0/resolve/{REVISION}/teach_your_ai_dev.json"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "csqa2"


def rows_from_records(recs) -> tuple[tuple[str, str], ...]:
    """(question, yes/no) in file order; non-yes/no answers and repeated ids skipped."""
    seen, rows = set(), []
    for d in recs:
        a = str(d.get("answer", "")).strip().lower()
        if a not in ("yes", "no") or d.get("id") in seen:
            continue
        seen.add(d.get("id"))
        rows.append((str(d["question"]).strip(), a))
    return tuple(rows)


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[str, str], ...]:
    path = DATA_DIR / "dev.jsonl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(DATA_URL, timeout=300).read())
    return rows_from_records(json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


class Csqa2(IntentTask):
    name = "csqa2"
    instruction = "You are a commonsense-reasoning classifier for yes/no questions."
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
            "Using your own commonsense knowledge, answer the yes/no question (some are phrased as statements: "
            "answer yes if the statement is true, no if it is false) with exactly one of the following "
            f"{len(self.labels)} answer labels. Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )

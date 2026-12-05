"""HaluEval dialogue: is the assistant's response hallucinated? (classifier agent, k = 2). HELD-OUT-2 task family
(preregistration/heldout2_datasets.md).

Data: Li et al. 2023 HaluEval (MIT, GitHub RUCAIBox/HaluEval), dialogue section, as packaged by HF
"pminervini/HaluEval" (Apache-2.0 card) pinned at revision 12a856119f03975a94509091e8cada3e6be6ead7, file
dialogue/data-00000-of-00001.parquet (10,000 rows: knowledge, dialogue_history, right_response,
hallucinated_response). Binarization as in the HaluEval paper's evaluation (one response judged per sample): row i
shows EITHER the right or the hallucinated response, chosen by a seeded coin random.Random(f"halueval_dialog-{i}");
label yes = the shown response is hallucinated, no = it is the right response. Item ids are the 0-based row index.
The run samples `--n 1000 --seed 0`.
"""

from __future__ import annotations

import random
import urllib.request
from functools import lru_cache
from pathlib import Path

from .intent import IntentTask

REVISION = "12a856119f03975a94509091e8cada3e6be6ead7"
DATA_URL = (f"https://huggingface.co/datasets/pminervini/HaluEval/resolve/{REVISION}"
            "/dialogue/data-00000-of-00001.parquet")
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "halueval_dialog"


def show_hallucinated(i: int) -> bool:
    return random.Random(f"halueval_dialog-{i}").random() < 0.5


def rows_from_frame(df) -> tuple[tuple[str, str], ...]:
    rows = []
    for i, r in enumerate(df.itertuples(index=False)):
        hal = show_hallucinated(i)
        resp = str(r.hallucinated_response if hal else r.right_response).strip()
        x = (f"Knowledge: {str(r.knowledge).strip()}\nDialogue history: {str(r.dialogue_history).strip()}\n"
             f"Response: {resp}")
        rows.append((x, "yes" if hal else "no"))
    return tuple(rows)


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[str, str], ...]:
    import pandas as pd
    path = DATA_DIR / "dialogue.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(DATA_URL, timeout=300).read())
    return rows_from_frame(pd.read_parquet(path))


class HaluEvalDialog(IntentTask):
    name = "halueval_dialog"
    instruction = "You are a hallucination-detection classifier for dialogue responses."
    input_name = "Knowledge, dialogue and response"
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
            "Does the assistant's response contain hallucinated information, i.e. content that is non-factual or "
            "not supported by the knowledge and the dialogue? Answer with exactly one of the following "
            f"{len(self.labels)} answer labels (yes = hallucinated). Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )

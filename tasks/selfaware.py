"""SelfAware: is the question answerable? (classifier agent, k = 2). HELD-OUT-3 task family
(preregistration/heldout3_datasets.md).

Data: Yin et al. 2023 "Do Large Language Models Know What They Don't Know?" (Findings ACL 2023), GitHub
yinzhangyue/SelfAware (code Apache-2.0; README: data under CC-BY-SA-4.0) pinned at commit
6b15164a3e11a2be714afde0615879dcde5c01f8, file data/SelfAware.json ("example": 3,369 questions: 2,338 answerable,
1,031 unanswerable; source "SelfAware" (collected from online Q&A sites) 1,032 rows, all unanswerable but one; the
others from SQuAD, HotpotQA and TriviaQA, all answerable). Input = the question only; label answerable /
unanswerable (field `answerable`). Caveat: the label is almost perfectly confounded with the source, see
preregistration/heldout3_datasets.md. Item ids are the 0-based index in
"example"; record_meta gives the source. The run samples `--n 1000 --seed 0`.
"""

from __future__ import annotations

import json
from functools import lru_cache

from .heldout3_base import DATA_ROOT, Heldout3Task, fetch

COMMIT = "6b15164a3e11a2be714afde0615879dcde5c01f8"
DATA_URL = f"https://raw.githubusercontent.com/yinzhangyue/SelfAware/{COMMIT}/data/SelfAware.json"
DATA_DIR = DATA_ROOT / "selfaware"


def rows_from_examples(examples) -> tuple[tuple[str, str, str], ...]:
    rows = []
    for e in examples:
        if not isinstance(e["answerable"], bool):
            raise ValueError(f"unexpected answerable {e['answerable']!r}")
        rows.append((str(e["question"]).strip(), "answerable" if e["answerable"] else "unanswerable",
                     str(e.get("source", ""))))
    return tuple(rows)


@lru_cache(maxsize=1)
def _load():
    path = fetch(DATA_URL, DATA_DIR / "SelfAware.json")
    return rows_from_examples(json.loads(path.read_text(encoding="utf-8"))["example"])


class SelfAware(Heldout3Task):
    name = "selfaware"
    LABELS = ("answerable", "unanswerable")
    META_KEY = "source"
    label_noun = "class"
    instruction = "You are a question-answerability classifier."
    input_name = "Question"
    question = ("Decide whether the question is answerable (it has a definite, objectively correct answer that can be "
                "known) or unanswerable (no definite answer can be known, e.g. because it is about the unknown or the "
                "future, is subjective or a matter of opinion, or rests on a false or unverifiable premise).")

    @classmethod
    def _raw_rows(cls):
        return _load()

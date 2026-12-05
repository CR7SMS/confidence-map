"""BigToM: theory-of-mind questions about a character's belief or action (classifier agent, k = 2). HELD-OUT-3 task
family (preregistration/heldout3_datasets.md).

Data: Gandhi et al. 2023 BigToM (NeurIPS 2023 D&B), GitHub cicl-stanford/procedural-evals-tom (MIT, repository
LICENSE) pinned at commit fe647d680bddb69f738519313bed625f9e93b549, file data/bigtom/bigtom.csv (200 stories, ';'
separated, no header; the first 17 fields are used: story, aware, not_aware, action_aware, action_not_aware,
belief_question, desire_question, action_question, belief_answer_aware, desire_answer_aware, action_answer_aware,
belief_answer_not_aware, desire_answer_not_aware, action_answer_not_aware, random_event, aware_of_random_event,
not_aware_of_random_event).

Binary construction (6 conditions per story, approved by the author 2026-12-01; "initial belief shown"):
- context = the first five '.'-separated sentences of the story (setting, desire, the character's initial belief,
  the causal event), i.e. ".".join(story.split(".")[:5]) + ".";
- forward_belief: context + the perception sentence (aware = true belief, not_aware = false belief); question =
  belief_question; correct answer = belief_answer_aware (true belief) or belief_answer_not_aware (false belief), the
  other one is the distractor;
- forward_action: same story; question = action_question; answers action_answer_aware / action_answer_not_aware;
- backward_belief: context + the character's action (action_aware / action_not_aware) instead of the perception
  sentence; question = belief_question; answers as forward_belief;
- a (variable) is skipped for a story if its two answers are identical (none in the pinned file); rows with fewer than
  17 fields or fewer than 6 '.'-parts are skipped (none);
- the correct answer is option A or B by a seeded coin random.Random(f"bigtom-{k}") (k = running index of the kept
  items, in story order, then variable order forward_belief, forward_action, backward_belief, then true, false belief).
1,200 items (200 x 3 x 2). Item ids are that running index k; record_meta gives "<variable>/<condition>". The run
samples `--n 1000 --seed 0`.
"""

from __future__ import annotations

import csv
import io
import random
from functools import lru_cache

from .heldout3_base import DATA_ROOT, OptionTask, fetch

COMMIT = "fe647d680bddb69f738519313bed625f9e93b549"
DATA_URL = f"https://raw.githubusercontent.com/cicl-stanford/procedural-evals-tom/{COMMIT}/data/bigtom/bigtom.csv"
DATA_DIR = DATA_ROOT / "bigtom"
VARIABLES = ("forward_belief", "forward_action", "backward_belief")
CONDITIONS = ("true_belief", "false_belief")


def correct_is_a(k: int) -> bool:
    return random.Random(f"bigtom-{k}").random() < 0.5


def rows_from_records(records) -> tuple[tuple[str, str, str], ...]:
    rows = []
    for c in records:
        if len(c) < 17:
            continue
        (story, aw, naw, act_a, act_n, bq, _dq, aq, ba_a, _da_a, aa_a, ba_n, _da_n, aa_n, *_rest) = c[:17]
        parts = story.split(".")
        if len(parts) < 6:
            continue
        context = ".".join(parts[:5]) + "."
        for var in VARIABLES:
            q = aq if var == "forward_action" else bq
            ans = (aa_a, aa_n) if var == "forward_action" else (ba_a, ba_n)
            if ans[0].strip() == ans[1].strip():
                continue
            for cond in CONDITIONS:
                t = cond == "true_belief"
                extra = (act_a if t else act_n) if var == "backward_belief" else (aw if t else naw)
                correct, wrong = (ans[0], ans[1]) if t else (ans[1], ans[0])
                k = len(rows)
                a, b, g = (correct, wrong, "A") if correct_is_a(k) else (wrong, correct, "B")
                st = f"{context} {extra}".strip()
                rows.append((f"Story: {st}\nQuestion: {q.strip()}\nA: {a.strip()}\nB: {b.strip()}", g, f"{var}/{cond}"))
    return tuple(rows)


@lru_cache(maxsize=1)
def _load():
    path = fetch(DATA_URL, DATA_DIR / "bigtom.csv")
    text = path.read_bytes().decode("utf-8")
    return rows_from_records(csv.reader(io.StringIO(text, newline=""), delimiter=";"))


class BigToM(OptionTask):
    name = "bigtom"
    LABELS = ("A", "B")
    META_KEY = "condition"
    instruction = "You are a theory-of-mind reasoning classifier."
    input_name = "Story, question and options"
    question = ("Read the story and choose the option that correctly answers the question about what the character "
                "believes or will do.")

    @classmethod
    def _raw_rows(cls):
        return _load()

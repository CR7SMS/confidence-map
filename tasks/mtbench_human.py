"""MT-Bench human pairwise preferences (LLM-as-judge agent, second dataset).

Data: Zheng et al. 2023, "Judging LLM-as-a-Judge with MT-Bench and Chatbot
Arena" (CC BY 4.0), Hugging Face dataset lmsys/mt_bench_human_judgments,
"human" split (3,355 expert judgments of 6 models' answers to the 80 MT-Bench
questions; judges are graduate students with topic expertise and the
authors), pinned at revision f7d2896d2cc5d80f8b55c2bbc722613555233c25 and
downloaded as a parquet file into data/mtbench_human/ (data only).

Same agent, prompt and answer format as RewardBench (tasks/rewardbench.py,
subclassed): one user prompt, two responses A and B, pick the better one;
correct = the human-preferred response.

Preprocessing (deterministic, before sampling):
- Turn 1 only (the first user message and each model's first answer), so an
  item is one single-turn prompt like RewardBench. Turn-2 judgments rate the
  second answer in a two-turn conversation and are not used.
- Ties dropped: tie / tie (bothbad) votes are removed.
- Deduped to one item per (question, unordered model pair): the remaining
  votes are aggregated and the human winner is their strict majority; pairs
  whose non-tie votes split evenly, or that had only tie votes, are dropped.
  Counts are in task_config; each record stores n_votes / agreement.
- Long items: prompt + both answers over MAX_CHARS (8000, as RewardBench)
  are excluded (never truncated).
- A/B order: chosen is A or B by a fixed per-item seed
  (random.Random("mtbench_human-ab-<id>")); ab_order="flipped" (variant
  "mtbench_human-flip") swaps every pair, as rewardbench-flip.
- Stratified sample: shuffled within each of the 8 MT-Bench categories with
  the run seed and interleaved round-robin (writing, roleplay, reasoning,
  math, coding, extraction, stem, humanities), so any prefix is
  category-balanced and samples are nested (n=200 = 25 per category).
- Item ids: "<question_id>:<model x>:<model y>" (models sorted).

Overlap: RewardBench's mt-bench-easy/med/hard subsets are built from the same
80 MT-Bench questions (with GPT-4 single-answer grades, not these human
pairwise votes), so the prompts overlap; the labels and pair construction do
not.
"""

from __future__ import annotations

import random
import urllib.request
from collections import Counter, defaultdict
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any

from .base import Item
from .rewardbench import MAX_CHARS, RewardBench

REVISION = "f7d2896d2cc5d80f8b55c2bbc722613555233c25"
FILE = "human-00000-of-00001-25f4910818759289.parquet"
DATA_URL = f"https://huggingface.co/datasets/lmsys/mt_bench_human_judgments/resolve/{REVISION}/data/{FILE}"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "mtbench_human"
LICENSE = "CC BY 4.0"
CATEGORIES = ["writing", "roleplay", "reasoning", "math", "coding", "extraction", "stem", "humanities"]


def category_of(question_id: int) -> str:
    """MT-Bench question ids 81-160: ten per category, in CATEGORIES order."""
    return CATEGORIES[(int(question_id) - 81) // 10]


@lru_cache(maxsize=1)
def _raw() -> tuple[dict, ...]:
    import pyarrow.parquet as pq
    path = DATA_DIR / FILE
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(DATA_URL, timeout=120).read())
    return tuple(pq.read_table(path).to_pylist())


def aggregate(rows) -> tuple[list[dict], dict[str, int]]:
    """Turn-1 judgments -> one pair per (question, unordered model pair) with a
    strict-majority human winner over non-tie votes. Returns (pairs, counts)."""
    votes: dict[tuple, list[str]] = defaultdict(list)
    texts: dict[tuple, str] = {}
    prompts: dict[int, str] = {}
    stats = Counter()
    for r in rows:
        if r["turn"] != 1:
            stats["turn2_judgments_skipped"] += 1
            continue
        stats["turn1_judgments"] += 1
        qid, a, b = int(r["question_id"]), r["model_a"], r["model_b"]
        prompts.setdefault(qid, r["conversation_a"][0]["content"])
        texts[(qid, a)] = r["conversation_a"][1]["content"]
        texts[(qid, b)] = r["conversation_b"][1]["content"]
        key = (qid,) + tuple(sorted((a, b)))
        w = r["winner"]
        if w == "model_a":
            votes[key].append(a)
        elif w == "model_b":
            votes[key].append(b)
        else:
            votes[key].append("tie")
            stats["tie_votes_dropped"] += 1
    pairs = []
    for key in sorted(votes):
        qid, x, y = key
        v = votes[key]
        c = Counter(m for m in v if m != "tie")
        if not c:
            stats["pairs_dropped_all_tie"] += 1
            continue
        if c[x] == c[y]:
            stats["pairs_dropped_split"] += 1
            continue
        win = x if c[x] > c[y] else y
        lose = y if win == x else x
        n = c[x] + c[y]
        pairs.append({"id": f"{qid}:{x}:{y}", "question_id": qid, "prompt": prompts[qid],
                      "chosen": texts[(qid, win)], "rejected": texts[(qid, lose)],
                      "chosen_model": win, "rejected_model": lose, "n_votes": n, "n_tie_votes": len(v) - n,
                      "agreement": round(c[win] / n, 4)})
    stats["pairs"] = len(pairs)
    return pairs, dict(stats)


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[dict, ...], tuple[tuple[str, int], ...]]:
    pairs, stats = aggregate(_raw())
    return tuple(pairs), tuple(sorted(stats.items()))


def item_length(p: dict) -> int:
    return len(p["prompt"]) + len(p["chosen"]) + len(p["rejected"])


class MTBenchHuman(RewardBench):
    name = "mtbench_human"
    agent_type = "llm_judge"

    def __init__(self, max_chars: int = MAX_CHARS, ab_order: str = "seeded"):
        super().__init__(max_chars=max_chars, ab_order=ab_order)

    @cached_property
    def _excluded(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for p in _load()[0]:
            if item_length(p) > self.max_chars:
                c = category_of(p["question_id"])
                out[c] = out.get(c, 0) + 1
        return out

    def task_meta(self) -> dict[str, Any]:
        pairs, stats = _load()
        return {"variant": self.variant, "task_config": {
            "dataset": f"lmsys/mt_bench_human_judgments (human split, turn 1) @ {REVISION[:12]}",
            "license": LICENSE, "max_chars": self.max_chars, "n_dataset": len(pairs),
            "preprocessing": dict(stats), "n_excluded_long": sum(self._excluded.values()),
            "excluded_by_category": self._excluded, "sampling": "stratified round-robin over categories",
            "categories": CATEGORIES, "label": "strict majority of non-tie human votes per (question, model pair)",
            "ab_order": "per-item seed mtbench_human-ab-<id>" + (", flipped" if self.ab_order == "flipped" else "")}}

    def all_items(self) -> list[Item]:
        items = []
        for p in _load()[0]:
            if item_length(p) > self.max_chars:
                continue
            chosen_a = (random.Random(f"mtbench_human-ab-{p['id']}").random() < 0.5) != (self.ab_order == "flipped")
            a, b = (p["chosen"], p["rejected"]) if chosen_a else (p["rejected"], p["chosen"])
            items.append(Item(id=p["id"], input=p["prompt"], gold="A" if chosen_a else "B",
                              meta={"category": category_of(p["question_id"]), "question_id": p["question_id"],
                                    "chosen_position": "A" if chosen_a else "B",
                                    "chosen_model": p["chosen_model"], "rejected_model": p["rejected_model"],
                                    "n_votes": p["n_votes"], "n_tie_votes": p["n_tie_votes"],
                                    "agreement": p["agreement"], "response_a": a, "response_b": b}))
        return items

    def load_items(self, n: int | None, seed: int) -> list[Item]:
        by_cat: dict[str, list[Item]] = {c: [] for c in CATEGORIES}
        for it in self.all_items():
            by_cat[it.meta["category"]].append(it)
        rng = random.Random(seed)
        for c in CATEGORIES:
            rng.shuffle(by_cat[c])
        out, depth, total = [], 0, sum(map(len, by_cat.values()))
        while len(out) < total:
            for c in CATEGORIES:
                if depth < len(by_cat[c]):
                    out.append(by_cat[c][depth])
            depth += 1
        return out if n is None else out[:n]

    def record_meta(self, item: Item) -> dict[str, Any]:
        return {k: item.meta[k] for k in ("category", "question_id", "chosen_position", "chosen_model",
                                          "rejected_model", "n_votes", "n_tie_votes", "agreement")}

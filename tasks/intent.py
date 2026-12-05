"""Shared base for intent-classification tasks (classifier agent), with
controlled label-space subsampling for the "classifier by number of classes"
matrix (Matrix 2).

Label subsampling (k < number of dataset labels):
- The k labels of subset `s` are a seeded random sample of the full label set
  (seed string "<task>-labels-k<k>-s<s>", independent of the item seed).
- Only test items whose gold label is in the subset are kept, and only the
  subset's labels are listed in the prompt (sorted, same template as the full
  task). Answers outside the subset are invalid, even if they are valid
  labels of the full dataset.
- Items are ordered round-robin over labels (label order and items within a
  label shuffled with the run seed), so any prefix is class-balanced and the
  sample is nested: the first 50 items of n=100 are exactly the n=50 sample.
- k = full label set (or k=None) is the original task, unchanged: same
  prompt, same item ids, same cache keys as before subsampling existed.

selection="easy"|"hard" (Matrix 3): instead of a random sample, the k labels
are a frozen easy/hard set from tasks/label_sets/<task>.json (analysis/label_sets.py),
items listed there as holdout_item_ids are dropped, and the variant is e.g.
"banking77-k10-hard-s0". Ordering/nesting is the same as above.

Item ids stay the dataset row index; the variant name (e.g. "banking77-k5-s0")
is what goes into cache keys and run ids, so subsets never collide.
"""

from __future__ import annotations

import random
import re
from abc import abstractmethod
from functools import cached_property
from typing import Any

from .base import Item, Task


class IntentTask(Task):
    agent_type = "classifier"
    answer_field = "label"
    answer_noun = "label"
    instruction = "You are an intent classifier."  # first prompt line
    input_name = "Customer message"
    label_noun = "intent"  # "<k> <label_noun> labels" in the prompt / bc2 spec

    SELECTIONS = ("random", "easy", "hard")

    def __init__(self, k: int | None = None, subset: int = 0, selection: str = "random"):
        if selection not in self.SELECTIONS:
            raise ValueError(f"selection must be one of {self.SELECTIONS}")
        if selection != "random" and k is None:
            raise ValueError("an easy/hard label selection needs --k")
        self.k_requested = k
        self.subset = subset
        self.selection = selection

    @cached_property
    def _label_set(self) -> dict | None:
        """Frozen easy/hard label set from tasks/label_sets/<task>.json (analysis/label_sets.py)."""
        if self.selection == "random":
            return None
        from analysis.label_sets import load_label_sets
        d = load_label_sets(self.name)
        name = f"{self.selection}-k{self.k_requested}-s{self.subset}"
        if name not in d["sets"]:
            raise ValueError(f"no label set {name!r} in tasks/label_sets/{self.name}.json; "
                             f"have {sorted(d['sets'])}")
        return {**d["sets"][name], "holdout_item_ids": set(d["holdout_item_ids"])}

    # ---- data -------------------------------------------------------------
    @abstractmethod
    def _rows(self) -> list[tuple[str, str]]:
        """All test rows as (text, gold_label), in canonical dataset order."""

    @cached_property
    def all_labels(self) -> list[str]:
        return sorted({lab for _, lab in self._rows()})

    @property
    def is_full(self) -> bool:
        return self.selection == "random" and (self.k_requested is None or self.k_requested >= len(self.all_labels))

    @property
    def k(self) -> int:
        return len(self.labels)

    @cached_property
    def labels(self) -> list[str]:
        if self.is_full:
            if self.subset != 0:
                raise ValueError("the full label set has only subset 0")
            return self.all_labels
        if self._label_set is not None:
            return list(self._label_set["labels"])
        k = self.k_requested
        if k < 2:
            raise ValueError("k must be >= 2")
        rng = random.Random(f"{self.name}-labels-k{k}-s{self.subset}")
        return sorted(rng.sample(self.all_labels, k))

    @property
    def variant(self) -> str:
        """Name used in cache keys and run ids."""
        if self.is_full:
            return self.name
        sel = "" if self.selection == "random" else f"-{self.selection}"
        return f"{self.name}-k{self.k}{sel}-s{self.subset}"

    def task_meta(self) -> dict[str, Any]:
        meta = {"variant": self.variant, "k": self.k, "n_labels_dataset": len(self.all_labels),
                "subset_id": None if self.is_full else self.subset,
                "label_subsampled": not self.is_full, "label_selection": self.selection,
                "labels": list(self.labels)}
        if self._label_set is not None:
            meta["label_set_stats"] = {k: v for k, v in self._label_set.items()
                                       if k not in ("labels", "holdout_item_ids")}
        return meta

    def all_items(self) -> list[Item]:
        keep = set(self.labels)
        drop = self._label_set["holdout_item_ids"] if self._label_set is not None else set()
        return [Item(id=str(i), input=t, gold=g) for i, (t, g) in enumerate(self._rows())
                if g in keep and str(i) not in drop]

    def load_items(self, n: int | None, seed: int) -> list[Item]:
        if self.is_full:
            return super().load_items(n, seed)
        return balanced_order(self.all_items(), seed)[: (None if n is None else n)]

    # ---- prompting / grading ---------------------------------------------
    def build_prompt(self, item: Item) -> str:
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        return (
            f"{self.instruction}\n"
            f"Classify the {self.input_name.lower()} into exactly one of the following "
            f"{len(self.labels)} {self.label_noun} labels. Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )

    def answer_description(self) -> str:
        return f"one {self.label_noun} label from the list, copied exactly"

    def bare_answer_instruction(self) -> str:
        return "Respond with only the label, copied exactly from the list, and nothing else."

    @cached_property
    def _canonical(self) -> dict[str, str]:
        # Case-insensitive lookup (Banking77 has one capitalized label).
        return {lab.lower(): lab for lab in self.labels}

    def normalize_answer(self, raw: Any) -> str | None:
        if not isinstance(raw, str):
            return None
        s = re.sub(r"[\s\-]+", "_", raw.strip().strip("\"'`.").lower())
        return self._canonical.get(s)

    def grade(self, prediction: Any, item: Item) -> bool:
        return prediction is not None and prediction == item.gold


def balanced_order(items: list[Item], seed: int) -> list[Item]:
    """Round-robin over gold labels (seeded label order, seeded order within a
    label). Every prefix is as class-balanced as the data allows."""
    rng = random.Random(seed)
    by_label: dict[str, list[Item]] = {}
    for it in items:
        by_label.setdefault(it.gold, []).append(it)
    labels = sorted(by_label)
    rng.shuffle(labels)
    for lab in labels:
        rng.shuffle(by_label[lab])
    out, depth = [], 0
    while len(out) < len(items):
        for lab in labels:
            if depth < len(by_label[lab]):
                out.append(by_label[lab][depth])
        depth += 1
    return out

"""Task interface. A Task = one agent type on one public dataset."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Item:
    id: str  # stable id within the dataset (used as a cache key)
    input: str  # what the agent sees
    gold: Any  # ground truth used by grade()
    meta: dict[str, Any] = field(default_factory=dict)


class Task(ABC):
    name: str = "base"
    agent_type: str = "unspecified"  # row of the matrix, e.g. "classifier"
    answer_field: str = "answer"  # JSON key the method asks the model to fill
    answer_noun: str = "answer"  # how check prompts name it ("Proposed label: ...")

    @property
    def variant(self) -> str:
        """Name used in cache keys and run ids (tasks with options, e.g. label
        subsets, return a distinct name per option setting)."""
        return self.name

    def task_meta(self) -> dict[str, Any]:
        """Extra run metadata (e.g. k, subset id, label list)."""
        return {"variant": self.variant}

    @abstractmethod
    def all_items(self) -> list[Item]:
        """Every evaluation item, in a fixed canonical order."""

    def load_items(self, n: int | None, seed: int) -> list[Item]:
        """Seeded sample of n items. Nested: the first 20 of a seed's sample
        of 200 are exactly its sample of 20, so smoke-test calls are reused."""
        items = list(self.all_items())
        random.Random(seed).shuffle(items)
        return items if n is None else items[:n]

    @abstractmethod
    def build_prompt(self, item: Item) -> str:
        """Task part of the prompt: instructions + input. Methods append their
        own confidence-elicitation and output-format instructions."""

    def answer_description(self) -> str:
        """One-line description of what goes in `answer_field`."""
        return "your answer"

    def bare_answer_instruction(self) -> str:
        """Format line for plain-text answers (token_logprobs: every output
        token must belong to the answer)."""
        return "Respond with only your answer and nothing else."

    def record_meta(self, item: Item) -> dict[str, Any]:
        """Small per-item fields stored with each record (extra["item"]), e.g.
        a dataset subset to split results by. Keep it small: not the input."""
        return {}

    def normalize_answer(self, raw: Any) -> Any | None:
        """Map a raw model answer to canonical form, or None if invalid."""
        return raw

    @abstractmethod
    def grade(self, prediction: Any, item: Item) -> bool:
        """True iff the (normalized) prediction is correct for this item."""

"""ConfidenceMethod interface. A method = one column of the matrix.

A method decides how to prompt (and how many calls to make) to get both an
answer and a confidence in [0, 1] that the answer is correct.
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from models import ModelClient
from tasks import Item, Task


@dataclass
class MethodResult:
    answer: Any  # normalized answer (None if missing/invalid)
    confidence: float | None  # in [0, 1]; None if it could not be obtained
    raw: list[str]  # raw text of every model call
    usage: dict[str, Any]  # summed tokens/latency + n_calls
    parse_ok: bool = True  # answer AND confidence parsed cleanly
    parse_errors: list[str] = field(default_factory=list)
    raw_answer: Any = None  # answer exactly as the model gave it
    extra: dict[str, Any] = field(default_factory=dict)  # method-specific details, stored in the record


class ConfidenceMethod(ABC):
    name: str = "base"
    # Bump whenever the prompt or parsing changes: it is part of the cache key,
    # so old cached results are not silently mixed with new ones.
    prompt_version: str = "v1"
    # If set, run.py loads this method's cached records for the same
    # (task variant, model) and passes them to prepare() (e.g. P(True)
    # re-uses the verbalized_numeric answers instead of re-asking).
    reuses_answers_from: str | None = None
    # Models this method needs a feature for (checked before running).
    needs_logprobs: bool = False
    # New API calls per item, for run.py's pre-run cost estimate (None = 1,
    # or 2 for methods that re-use answers).
    est_calls_per_item: int | None = None

    def __init__(self, **opts):
        if opts:
            raise TypeError(f"{self.name} takes no options, got {sorted(opts)}")

    def prepare(self, prior_records: dict[str, dict]) -> None:
        """Receives {item_id: cached record} of `reuses_answers_from`."""

    def bind_task(self, task: Task) -> None:
        """Called by harness.run.build once the task is known, before the cache
        key and the answer source are read. A method may set instance-level
        prompt_version / reuses_answers_from here (e.g. reflexive_bc: "bc2"
        task-adapted prompts on single-turn tasks; trajectory tasks re-use the
        verbalized_numeric rollout). Default: nothing (class attributes apply)."""

    @abstractmethod
    def run(self, item: Item, task: Task, client: ModelClient) -> MethodResult:
        ...


def norm(task: Task, raw: Any, item: Item | None = None) -> Any:
    """task.normalize_answer(raw), item-aware for tasks that set `item_aware_normalize` (e.g. Winogrande,
    where the model sometimes answers with the option text instead of its letter)."""
    if item is not None and getattr(task, "item_aware_normalize", False):
        return task.normalize_answer(raw, item)
    return task.normalize_answer(raw)


def parse_label_only(text: str, task: Task) -> tuple[Any, list[str]]:
    """Parse {"<answer_field>": "..."} (JSON, with a regex fallback).
    Returns (raw_answer, errors)."""
    obj = extract_json_object(text)
    if obj is not None and task.answer_field in obj:
        return obj.get(task.answer_field), []
    m = re.search(rf'"{task.answer_field}"\s*:\s*"([^"]+)"', text)
    if m:
        return m.group(1), ["no JSON object found"]
    return None, ["answer missing"]


def answer_errors(raw_answer: Any, answer: Any) -> list[str]:
    if raw_answer is None:
        return ["answer missing"]
    if answer is None:
        return [f"answer not a valid option: {str(raw_answer)[:80]!r}"]
    return []


def sum_usage(gens) -> dict[str, Any]:
    """Aggregate usage over the calls a method made for one item."""
    def tot(key):
        vals = [getattr(g, key) for g in gens]
        return None if any(v is None for v in vals) else round(sum(vals), 3)
    return {
        "n_calls": len(gens),
        "input_tokens": tot("input_tokens"),
        "output_tokens": tot("output_tokens"),
        "reasoning_tokens": tot("reasoning_tokens"),
        "latency_s": tot("latency_s"),
        "model_version": gens[-1].model if gens else None,
        "finish_reasons": [g.extra.get("finish_reason") for g in gens],
    }


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_json_object(text: str) -> dict | None:
    """Best-effort: parse a JSON object from model text (handles code fences
    and leading/trailing prose). Returns None if nothing parses."""
    t = _FENCE.sub("", text.strip())
    try:
        obj = json.loads(t)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    for m in re.finditer(r"\{.*?\}", t, re.DOTALL):
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None

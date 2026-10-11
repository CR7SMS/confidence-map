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


class ConfidenceMethod(ABC):
    name: str = "base"
    # Bump whenever the prompt or parsing changes: it is part of the cache key,
    # so old cached results are not silently mixed with new ones.
    prompt_version: str = "v1"

    @abstractmethod
    def run(self, item: Item, task: Task, client: ModelClient) -> MethodResult:
        ...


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

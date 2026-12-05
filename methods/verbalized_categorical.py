"""Verbalized categorical confidence: one call returns the answer plus a
High / Medium / Low confidence level. Levels are mapped to fixed numbers for
the metrics (High 0.9, Medium 0.6, Low 0.3). AUROC and coverage only depend on
the order of the levels, so the mapping only matters for ECE/Brier; per-level
accuracy is in metrics["accuracy_by_confidence_value"].
"""

from __future__ import annotations

import re
from typing import Any

from models import ModelClient
from tasks import Item, Task

from .base import ConfidenceMethod, MethodResult, extract_json_object, sum_usage, norm

LEVELS = {"high": 0.9, "medium": 0.6, "low": 0.3}


def parse_level(value: Any) -> tuple[float | None, str | None, str | None]:
    """Return (numeric confidence, canonical level, error)."""
    if not isinstance(value, str):
        return None, None, "confidence missing" if value is None else f"confidence not a level: {value!r}"
    s = value.strip().strip("\"'.").lower()
    if s in LEVELS:
        return LEVELS[s], s.capitalize(), None
    if s == "med":
        return LEVELS["medium"], "Medium", None
    return None, None, f"confidence not a level: {value!r}"


class VerbalizedCategorical(ConfidenceMethod):
    name = "verbalized_categorical"
    prompt_version = "v1"

    def build_prompt(self, item: Item, task: Task) -> str:
        f = task.answer_field
        return (
            task.build_prompt(item)
            + "\n\nAlso report how confident you are that your answer is correct, as one of:\n"
            "- High: you are very likely correct\n"
            "- Medium: you might be correct, but another label is plausible\n"
            "- Low: you are likely wrong or guessing\n\n"
            "Respond with only a JSON object, no other text, in exactly this format:\n"
            f'{{"{f}": "<{task.answer_description()}>", "confidence": "<High|Medium|Low>"}}'
        )

    prior: dict = {}

    def bind_task(self, task: Task) -> None:
        if getattr(task, "trajectory", False):  # rate the verbalized_numeric rollout (methods/trajectory.py)
            self.reuses_answers_from = "verbalized_numeric"

    def prepare(self, prior_records: dict[str, dict]) -> None:
        self.prior = prior_records

    def run(self, item: Item, task: Task, client: ModelClient) -> MethodResult:
        if getattr(task, "trajectory", False):
            from . import trajectory
            return trajectory.verbalized_categorical(self.prior, item, task, client)
        if getattr(task, "structured", False):  # per-unit confidence (methods/structured.py)
            from . import structured
            return structured.verbalized(item, task, client, "categorical")
        gen = client.generate(self.build_prompt(item, task), json_mode=True)
        errors: list[str] = []
        obj = extract_json_object(gen.text)
        if obj is None:
            errors.append("no JSON object found")
            m = re.search(rf'"{task.answer_field}"\s*:\s*"([^"]+)"', gen.text)
            raw_answer = m.group(1) if m else None
            c = re.search(r'"confidence"\s*:\s*"([^"]+)"', gen.text)
            level_raw = c.group(1) if c else None
        else:
            raw_answer = obj.get(task.answer_field)
            level_raw = obj.get("confidence")
        conf, level, err = parse_level(level_raw)
        if err:
            errors.append(err)
        answer = norm(task, raw_answer, item)
        if raw_answer is None:
            errors.append("answer missing")
        elif answer is None:
            errors.append(f"answer not a valid option: {str(raw_answer)[:80]!r}")
        return MethodResult(answer=answer, confidence=conf, raw=[gen.text], usage=sum_usage([gen]),
                            parse_ok=not errors, parse_errors=errors, raw_answer=raw_answer,
                            extra={"level": level})

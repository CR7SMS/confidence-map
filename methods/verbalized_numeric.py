"""Verbalized numeric confidence: one call returns the answer plus a 0-100
confidence that the answer is correct (Tian et al. 2023; Xiong et al. 2024)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from models import ModelClient
from tasks import Item, Task

from .base import ConfidenceMethod, MethodResult, extract_json_object, sum_usage, norm


def parse_confidence(value: Any) -> tuple[float | None, str | None]:
    """Parse a 0-100 confidence into [0, 1]. Returns (confidence, error).

    Accepts 87, "87", "87%", 87.5. A value in (0, 1) with a decimal point
    (e.g. 0.87) is read as a fraction and flagged. Out-of-range is clamped and
    flagged.
    """
    if isinstance(value, bool) or value is None:
        return None, "confidence missing"
    if isinstance(value, str):
        m = re.search(r"-?\d+(?:\.\d+)?", value)
        if not m:
            return None, f"confidence not numeric: {value!r}"
        num = float(m.group(0))
        is_fraction = "%" not in value and "." in m.group(0) and 0 < num < 1
    elif isinstance(value, (int, float)):
        num = float(value)
        is_fraction = isinstance(value, float) and 0 < num < 1
    else:
        return None, f"confidence has type {type(value).__name__}"
    if is_fraction:
        return num, "confidence given as fraction (0-1), used as-is"
    if num < 0 or num > 100:
        return min(max(num, 0.0), 100.0) / 100, f"confidence out of range ({num}), clamped"
    return num / 100, None


def parse_answer_confidence(text: str, task: Task) -> tuple[Any, float | None, list[str]]:
    """Parse {"<answer_field>": ..., "confidence": 0-100}. Returns
    (raw_answer, confidence in [0, 1] or None, errors)."""
    errors: list[str] = []
    obj = extract_json_object(text)
    conf = None
    if obj is None:
        errors.append("no JSON object found")
        # Regex fallback so a malformed JSON still yields usable fields.
        m = re.search(rf'"{task.answer_field}"\s*:\s*"([^"]+)"', text)
        raw_answer = m.group(1) if m else None
        c = re.search(r'"confidence"\s*:\s*"?([\d.]+)', text)
        if c:
            conf, err = parse_confidence(c.group(1))
            if err:
                errors.append(err)
        else:
            errors.append("confidence missing")
    else:
        raw_answer = obj.get(task.answer_field)
        conf, err = parse_confidence(obj.get("confidence"))
        if err:
            errors.append(err)
    return raw_answer, conf, errors


@dataclass
class FirstAnswer:
    """Step 1 of the post-hoc methods (llm_judge, adversarial): the agent's
    answer and its own verbalized confidence."""
    raw_answer: Any
    confidence: float | None
    raw_text: str
    source: str  # "reused:verbalized_numeric" or "fresh"
    gens: list = field(default_factory=list)  # new calls made (empty if reused)
    errors: list[str] = field(default_factory=list)  # parse errors of the answer call (prefixed)


def first_answer(prior: dict[str, dict], item: Item, task: Task, client: ModelClient) -> FirstAnswer:
    """Re-use the cached verbalized_numeric record for this item (answer + its
    0-100 confidence, no new call), or make that same verbalized_numeric call
    fresh if it is not cached. Either way the answer is identical to
    verbalized_numeric's, so accuracy is comparable across these methods."""
    rec = prior.get(item.id)
    if rec is not None and rec.get("raw_answer") is not None:
        return FirstAnswer(rec["raw_answer"], rec.get("confidence"), (rec.get("raw") or [""])[0],
                           "reused:verbalized_numeric")
    g = client.generate(VerbalizedNumeric().build_prompt(item, task), json_mode=True)
    raw_answer, conf, errs = parse_answer_confidence(g.text, task)
    errs = [f"answer call: {e}" for e in errs if e != "answer missing"]
    return FirstAnswer(raw_answer, conf, g.text, "fresh", [g], errs)


class VerbalizedNumeric(ConfidenceMethod):
    name = "verbalized_numeric"
    prompt_version = "v1"

    def build_prompt(self, item: Item, task: Task) -> str:
        f = task.answer_field
        return (
            task.build_prompt(item)
            + "\n\nAlso report your confidence, from 0 to 100, that your answer is correct "
            "(0 = certainly wrong, 100 = certainly right).\n\n"
            "Respond with only a JSON object, no other text, in exactly this format:\n"
            f'{{"{f}": "<{task.answer_description()}>", "confidence": <integer 0-100>}}'
        )

    def run(self, item: Item, task: Task, client: ModelClient) -> MethodResult:
        if getattr(task, "trajectory", False):  # greedy rollout + follow-up question (methods/trajectory.py)
            from . import trajectory
            return trajectory.verbalized_numeric(item, task, client)
        if getattr(task, "structured", False):  # per-unit confidence (methods/structured.py)
            from . import structured
            return structured.verbalized(item, task, client, "numeric")
        gen = client.generate(self.build_prompt(item, task), json_mode=True)
        raw_answer, conf, errors = parse_answer_confidence(gen.text, task)
        answer = norm(task, raw_answer, item)
        if raw_answer is None:
            errors.append("answer missing")
        elif answer is None:
            errors.append(f"answer not a valid option: {str(raw_answer)[:80]!r}")
        return MethodResult(
            answer=answer,
            confidence=conf,
            raw=[gen.text],
            usage=sum_usage([gen]),
            parse_ok=not errors,
            parse_errors=errors,
            raw_answer=raw_answer,
        )

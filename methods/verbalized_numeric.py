"""Verbalized numeric confidence: one call returns the answer plus a 0-100
confidence that the answer is correct (Tian et al. 2023; Xiong et al. 2024)."""

from __future__ import annotations

import re
from typing import Any

from models import ModelClient
from tasks import Item, Task

from .base import ConfidenceMethod, MethodResult, extract_json_object, sum_usage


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
        gen = client.generate(self.build_prompt(item, task), json_mode=True)
        errors: list[str] = []
        obj = extract_json_object(gen.text)
        raw_answer, answer, conf = None, None, None
        if obj is None:
            errors.append("no JSON object found")
            # Regex fallback so a malformed JSON still yields usable fields.
            m = re.search(rf'"{task.answer_field}"\s*:\s*"([^"]+)"', gen.text)
            raw_answer = m.group(1) if m else None
            c = re.search(r'"confidence"\s*:\s*"?([\d.]+)', gen.text)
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
        answer = task.normalize_answer(raw_answer)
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

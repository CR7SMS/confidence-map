"""Top-2 verbalized probabilities (Tian et al. 2023, "Just Ask for Calibration",
Verb. 1S top-k with k = 2): one call returns the model's two best guesses and
the probability (0.0-1.0) that each is correct.

The method's answer is guess 1 and its confidence is guess 1's probability, so
accuracy is defined exactly as for verbalized_numeric (the answer is graded on
guess 1 alone). Guess 2 and its probability are stored in the record's extra
(guess2, p2, guess2_valid, guess2_same_as_1) but not used for the confidence.
Only for tasks with one short categorical answer (classification, A/B
verdicts, When2Call choices); free-form, structured and trajectory tasks are
refused rather than adapted.
"""

from __future__ import annotations

import re
from typing import Any

from models import ModelClient
from tasks import Item, Task

from .base import ConfidenceMethod, MethodResult, extract_json_object, sum_usage

INSTRUCTION = ("Provide your 2 best guesses and the probability that each is correct (0.0 to 1.0) for the "
               "following question. Give ONLY the guesses and probabilities, no other words or explanation.")


def parse_probability(value: Any) -> tuple[float | None, str | None]:
    """A 0.0-1.0 probability -> (p, error). A number in (1, 100] is read as a percentage and flagged;
    anything else out of range is clamped and flagged."""
    if isinstance(value, bool) or value is None:
        return None, "probability missing"
    if isinstance(value, str):
        m = re.search(r"-?\d+(?:\.\d+)?", value)
        if not m:
            return None, f"probability not numeric: {value!r}"
        num, pct = float(m.group(0)), "%" in value
    elif isinstance(value, (int, float)):
        num, pct = float(value), False
    else:
        return None, f"probability has type {type(value).__name__}"
    if pct and 0 <= num <= 100:
        return num / 100, "probability given as percentage, rescaled"
    if 0 <= num <= 1:
        return num, None
    if 1 < num <= 100:
        return num / 100, f"probability {num} looks like a percentage, rescaled"
    return min(max(num, 0.0), 1.0), f"probability out of range ({num}), clamped"


def _guess_fields(g: Any, field: str) -> tuple[Any, Any]:
    if not isinstance(g, dict):
        return None, None
    ans = g.get(field, g.get("answer", g.get("guess")))
    return ans, g.get("probability", g.get("p", g.get("confidence")))


def parse_top2(text: str, task: Task) -> tuple[list[tuple[Any, float | None]], list[str]]:
    """{"guesses": [{"<answer_field>": ..., "probability": ...}, ...]} ->
    ([(raw_answer, probability or None), ...] (up to 2), errors). Falls back to a regex over
    '"<answer_field>": "x" ... "probability": p' pairs when no JSON object parses."""
    errors: list[str] = []
    f = task.answer_field
    obj = extract_json_object(text)
    guesses = obj.get("guesses") if obj is not None else None
    pairs: list[tuple[Any, float | None]] = []
    if isinstance(guesses, list):
        for g in guesses[:2]:
            ans, pv = _guess_fields(g, f)
            p, err = parse_probability(pv)
            if err:
                errors.append(f"guess {len(pairs) + 1}: {err}")
            pairs.append((ans, p))
    else:
        errors.append("no JSON object with a 'guesses' list found")
        for m in re.finditer(rf'"(?:{re.escape(f)}|answer|guess)"\s*:\s*"([^"]+)"\s*,\s*"(?:probability|p)"\s*:\s*"?([\d.]+%?)', text):
            p, err = parse_probability(m.group(2))
            if err:
                errors.append(f"guess {len(pairs) + 1}: {err}")
            pairs.append((m.group(1), p))
            if len(pairs) == 2:
                break
    if len(pairs) < 2:
        errors.append("second guess missing" if pairs else "no guesses found")
    return pairs, errors


class VerbalizedTop2(ConfidenceMethod):
    name = "verbalized_top2"
    prompt_version = "v1"

    def build_prompt(self, item: Item, task: Task) -> str:
        f = task.answer_field
        return (
            INSTRUCTION + "\n\n"
            + task.build_prompt(item)
            + "\n\nRespond with only a JSON object, no other text, in exactly this format "
            "(guess 1 is your best guess, guess 2 your second best, a different answer):\n"
            f'{{"guesses": [{{"{f}": "<{task.answer_description()}>", "probability": <number 0.0-1.0>}}, '
            f'{{"{f}": "<{task.answer_description()}>", "probability": <number 0.0-1.0>}}]}}'
        )

    def run(self, item: Item, task: Task, client: ModelClient) -> MethodResult:
        if getattr(task, "structured", False) or getattr(task, "trajectory", False) \
                or task.answer_field in ("fields", "calls", "solution"):
            raise ValueError(f"verbalized_top2 is only defined for single categorical answers, not {task.name}")
        gen = client.generate(self.build_prompt(item, task), json_mode=True)
        pairs, errors = parse_top2(gen.text, task)
        raw_answer, conf = pairs[0] if pairs else (None, None)
        answer = task.normalize_answer(raw_answer)
        if raw_answer is None:
            errors.append("answer missing")
        elif answer is None:
            errors.append(f"answer not a valid option: {str(raw_answer)[:80]!r}")
        raw2, p2 = pairs[1] if len(pairs) > 1 else (None, None)
        answer2 = task.normalize_answer(raw2) if raw2 is not None else None
        return MethodResult(
            answer=answer, confidence=conf, raw=[gen.text], usage=sum_usage([gen]),
            parse_ok=not errors, parse_errors=errors, raw_answer=raw_answer,
            extra={"guess2": raw2, "guess2_normalized": answer2, "p2": p2,
                   "guess2_valid": answer2 is not None,
                   "guess2_same_as_1": answer2 is not None and answer2 == answer,
                   "p_sum": None if conf is None or p2 is None else round(conf + p2, 4),
                   "guess2_correct": task.grade(answer2, item) if answer2 is not None else None},
        )

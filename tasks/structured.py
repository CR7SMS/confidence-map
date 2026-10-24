"""Structured-output tasks: the answer is one JSON object made of several
*units*, and the unit of confidence is a unit, not the whole answer.

- Extraction (SROIE): one unit per field (company, date, address, total).
- Tool use (BFCL): one unit per function call.

A StructuredTask tells the methods (methods/structured.py) how to ask for
the JSON, with or without a per-unit confidence, how to split a parsed reply
into (answer, per-unit confidences), how to list an answer's units for check
prompts, how to vote across samples, where each unit's value sits in the raw
text (token_logprobs), and how to grade each unit.

Records: `answer` is the normalized answer as canonical JSON text (sorted
keys), `gold` is JSON text too, extra["unit_confidence"] = {unit key:
confidence}. The record's own `confidence` is the product of its unit
confidences (None if any is missing) and `correct` = every unit correct
(the per-item "all fields correct" rate). harness.run scores the units:
`units(rec)` turns one record into one row per unit (re-graded from the raw
answer, so grading fixes need only --report-only).
"""

from __future__ import annotations

import json
import re
from abc import abstractmethod
from typing import Any

from .base import Item, Task

_DEC = json.JSONDecoder()
_WS = re.compile(r"\s*")


def _ws(text: str, i: int) -> int:
    return _WS.match(text, i).end()


def member_spans(text: str, i: int) -> dict[str, tuple[int, int]]:
    """Character spans of the member values of the JSON object at text[i] ==
    '{' (top level only). Raises ValueError/IndexError on malformed JSON."""
    if text[i] != "{":
        raise ValueError("not an object")
    i, out = _ws(text, i + 1), {}
    if text[i] == "}":
        return out
    while True:
        key, i = _DEC.raw_decode(text, i)
        i = _ws(text, i)
        if text[i] != ":":
            raise ValueError("expected ':'")
        i = _ws(text, i + 1)
        _, j = _DEC.raw_decode(text, i)
        out[key] = (i, j)
        i = _ws(text, j)
        if text[i] == ",":
            i = _ws(text, i + 1)
            continue
        if text[i] == "}":
            return out
        raise ValueError("expected ',' or '}'")


def element_spans(text: str, i: int) -> list[tuple[int, int]]:
    """Character spans of the elements of the JSON array at text[i] == '['."""
    if text[i] != "[":
        raise ValueError("not an array")
    i, out = _ws(text, i + 1), []
    if text[i] == "]":
        return out
    while True:
        _, j = _DEC.raw_decode(text, i)
        out.append((i, j))
        i = _ws(text, j)
        if text[i] == ",":
            i = _ws(text, i + 1)
            continue
        if text[i] == "]":
            return out
        raise ValueError("expected ',' or ']'")


def dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)


class StructuredTask(Task):
    structured = True
    unit = "field"  # what one confidence is about
    units_noun = "fields"  # plural, for prompts

    # ------------------------------------------------------------ prompting
    @abstractmethod
    def output_format(self, conf: str | None) -> str:
        """The JSON reply format. conf: None (answer only), "numeric"
        (0-100 per unit) or "categorical" (High/Medium/Low per unit)."""

    @abstractmethod
    def split_output(self, obj: dict) -> tuple[Any, dict[str, Any], list[str]]:
        """Parsed reply -> (raw answer without confidences, {unit key: raw
        confidence}, errors)."""

    @abstractmethod
    def canonical(self, raw: Any) -> Any | None:
        """Raw answer -> canonical Python structure (idempotent), or None if
        it is not a valid answer."""

    def normalize_answer(self, raw: Any) -> str | None:
        c = self.canonical(raw)
        return None if c is None else dumps(c)

    @abstractmethod
    def unit_items(self, answer: str | None) -> list[tuple[str, str]]:
        """[(unit key, one-line display)] of a normalized answer, in a fixed
        order (numbered in check / critique prompts)."""

    @abstractmethod
    def unit_spans(self, text: str) -> dict[str, tuple[int, int]]:
        """{unit key: (start, end)} character span of each unit's value in a
        raw answer-only reply (token_logprobs). Raises on malformed JSON."""

    @abstractmethod
    def vote(self, answers: list[str | None]) -> tuple[str | None, dict[str, float], dict]:
        """Self-consistency over normalized sample answers (None = invalid,
        counts in the denominator) -> (answer, {unit key: agreement}, info)."""

    # ------------------------------------------------------------ grading
    @abstractmethod
    def grade_units(self, answer: str | None, gold: str) -> list[dict]:
        """One dict per scoring unit: {"unit": unit id, "key": the answer's unit
        key or None (a gold unit the answer missed: no confidence), "group":
        breakdown group (field name / BFCL category), "correct": bool,
        "value": predicted value or None}."""

    def item_correct(self, answer: str | None, gold: str) -> bool:
        us = self.grade_units(answer, gold)
        return bool(us) and all(u["correct"] for u in us)

    def grade(self, prediction: Any, item: Item) -> bool:
        return prediction is not None and self.item_correct(prediction, item.gold)

    def units(self, rec: dict) -> list[dict]:
        """Records for harness.metrics, one per unit of a cached record."""
        conf = ((rec.get("extra") or {}).get("unit_confidence")) or {}
        out = []
        for u in self.grade_units(rec.get("answer"), rec["gold"]):
            out.append({"item_id": rec["item_id"], "unit": u["unit"], "group": u["group"],
                        "confidence": None if u["key"] is None else conf.get(u["key"]),
                        "correct": u["correct"], "parse_ok": rec.get("parse_ok", True),
                        "answer": u["value"], "usage": {}})
        return out

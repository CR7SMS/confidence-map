"""Adversarial loop: argue the strongest alternative, then re-rate confidence.

Step 1 (answer + first confidence): the agent's verbalized_numeric answer and
its 0-100 confidence for the same item/task variant, re-used from the cache
(a fresh verbalized_numeric call if missing). The answer is kept fixed from
here on, so accuracy equals verbalized_numeric's and only the score differs.
Step 2 (attack): the same model plays devil's advocate: name the most
plausible *different* answer and give the strongest argument for it.
Step 3 (re-rate): the same model sees the task, its original answer and first
confidence, and the critic's argument, then re-rates its confidence (0-100)
that the ORIGINAL answer is correct and says whether it would switch.
Confidence = the re-rated (final) confidence. If the model would switch, the
answer still stays the original one; would_switch is recorded (it is a
second, binary signal for later analysis).

Stored per item (extra): initial_confidence, alternative (raw + normalized),
argument, final_confidence, would_switch, delta (final - initial).
Cost: 2 new calls per item (+1 re-used answer call).
"""

from __future__ import annotations

import re
from typing import Any

from models import ModelClient
from tasks import Item, Task

from .base import ConfidenceMethod, MethodResult, answer_errors, extract_json_object, sum_usage, norm
from .verbalized_numeric import first_answer, parse_confidence


def parse_bool(v: Any) -> bool | None:
    if isinstance(v, bool):
        return v
    if isinstance(v, str) and v.strip().lower() in ("true", "yes", "false", "no"):
        return v.strip().lower() in ("true", "yes")
    return None


def parse_rerate(text: str) -> tuple[float | None, bool | None, list[str]]:
    """{"confidence": 0-100, "would_switch": bool} -> (confidence, would_switch, errors)."""
    errors: list[str] = []
    obj = extract_json_object(text)
    if obj is not None:
        val, sw = obj.get("confidence"), parse_bool(obj.get("would_switch"))
    else:
        errors.append("no JSON object found (re-rate)")
        m = re.search(r'"confidence"\s*:\s*"?([\d.]+)', text)
        s = re.search(r'"would_switch"\s*:\s*"?(true|false)', text, re.IGNORECASE)
        val, sw = (m.group(1) if m else None), (parse_bool(s.group(1)) if s else None)
    conf, err = parse_confidence(val)
    if err:
        errors.append(f"re-rate: {err}")
    if sw is None:
        errors.append("re-rate: would_switch missing")
    return conf, sw, errors


class Adversarial(ConfidenceMethod):
    name = "adversarial"
    prompt_version = "v1"
    reuses_answers_from = "verbalized_numeric"
    est_calls_per_item = 2  # new calls when the answer is re-used

    def __init__(self):
        self.prior: dict[str, dict] = {}

    def prepare(self, prior_records: dict[str, dict]) -> None:
        self.prior = prior_records

    attack_max_tokens: int | None = None  # per-call output cap for the attack step (adv_short); None = client default

    def attack_call(self, client: ModelClient, prompt: str):
        if self.attack_max_tokens is None:
            return client.generate(prompt, json_mode=True)
        old, client.max_output_tokens = client.max_output_tokens, self.attack_max_tokens
        try:
            return client.generate(prompt, json_mode=True)
        finally:
            client.max_output_tokens = old

    def attack_prompt(self, item: Item, task: Task, answer: str) -> str:
        noun = task.answer_noun
        if getattr(task, "critique_mode", "alternative") == "flaw":
            # free-form answers (code): there is no single "different answer" to argue for, so the
            # critic argues the answer is wrong and names a concrete failing input
            return (
                task.build_prompt(item)
                + f"\n\nProposed {noun}:\n{answer}\n\n"
                f"Play devil's advocate. Make the strongest possible case that this {noun} is WRONG: find the "
                "most plausible valid input on which it returns a wrong result, crashes or never finishes, and "
                "argue as convincingly as you honestly can.\n\n"
                "Respond with only a JSON object, no other text, in exactly this format:\n"
                '{"alternative": "<the failing input and the result it should give>", '
                '"argument": "<the strongest argument that the solution is wrong there, at most 4 sentences>"}'
            )
        return (
            task.build_prompt(item)
            + f"\n\nProposed {noun}: {answer}\n\n"
            f"Play devil's advocate. Make the strongest possible case that a DIFFERENT {noun} is the "
            "correct one for this input: pick the most plausible alternative and argue for it as "
            "convincingly as you honestly can.\n\n"
            "Respond with only a JSON object, no other text, in exactly this format:\n"
            f'{{"alternative": "<{task.answer_description()}, other than {answer}>", '
            '"argument": "<the strongest argument for the alternative, at most 4 sentences>"}'
        )

    def rerate_prompt(self, item: Item, task: Task, answer: str, first_conf: float | None,
                      alternative: str, argument: str) -> str:
        noun = task.answer_noun
        stated = "" if first_conf is None else f" (your stated confidence: {round(100 * first_conf)}/100)"
        if getattr(task, "critique_mode", "alternative") == "flaw":
            return (
                task.build_prompt(item)
                + f"\n\nYour {noun}{stated}:\n{answer}\n\n"
                f"A critic argues that your {noun} is wrong.\n"
                f"Critic's failing input: {alternative}\n"
                f"Critic's argument: {argument}\n\n"
                "The critic may or may not be right. Check the claim carefully against your code. Then re-rate "
                f"your confidence, from 0 to 100, that your ORIGINAL {noun} is correct for every valid input "
                "(0 = certainly wrong, 100 = certainly right), and say whether you would rewrite it.\n\n"
                "Respond with only a JSON object, no other text, in exactly this format:\n"
                '{"confidence": <integer 0-100>, "would_switch": <true or false>}'
            )
        return (
            task.build_prompt(item)
            + f"\n\nYou answered: {answer}{stated}.\n\n"
            f"A critic argues that a different {noun} is correct.\n"
            f"Critic's alternative: {alternative}\n"
            f"Critic's argument: {argument}\n\n"
            "The critic may or may not be right. Weigh the argument carefully against your original "
            f"answer. Then re-rate your confidence, from 0 to 100, that your ORIGINAL {noun} ({answer}) "
            "is correct (0 = certainly wrong, 100 = certainly right), and say whether you would switch "
            "to the critic's alternative.\n\n"
            "Respond with only a JSON object, no other text, in exactly this format:\n"
            '{"confidence": <integer 0-100>, "would_switch": <true or false>}'
        )

    def run(self, item: Item, task: Task, client: ModelClient) -> MethodResult:
        if getattr(task, "trajectory", False):  # critique + re-rate the cached rollout (methods/trajectory.py)
            from . import trajectory
            return trajectory.adversarial(self.prior, item, task, client)
        if getattr(task, "structured", False):  # per-unit critique + re-rate (methods/structured.py)
            from . import structured
            return structured.adversarial(self.prior, item, task, client)
        fa = first_answer(self.prior, item, task, client)
        answer = norm(task, fa.raw_answer, item)
        errors = list(fa.errors) + answer_errors(fa.raw_answer, answer)
        gens, raw = list(fa.gens), [fa.raw_text]
        extra: dict[str, Any] = {"answer_source": fa.source, "initial_confidence": fa.confidence}
        conf = None
        if fa.raw_answer is not None:
            ans = str(fa.raw_answer)
            g = self.attack_call(client, self.attack_prompt(item, task, ans))
            gens.append(g)
            raw.append(g.text)
            obj = extract_json_object(g.text) or {}
            alt, arg = obj.get("alternative"), obj.get("argument")
            if not isinstance(arg, str) or not arg.strip():
                errors.append("attack: argument missing (raw text used)")
                arg = g.text.strip()
            alt = "" if alt is None else str(alt)
            g2 = client.generate(self.rerate_prompt(item, task, ans, fa.confidence, alt, arg), json_mode=True)
            gens.append(g2)
            raw.append(g2.text)
            conf, sw, e = parse_rerate(g2.text)
            errors += e
            extra.update({
                "alternative": alt, "alternative_normalized": task.normalize_answer(alt),
                "alternative_same_as_answer": task.normalize_answer(alt) is not None
                and task.normalize_answer(alt) == answer,
                "argument": arg, "final_confidence": conf, "would_switch": sw,
                "delta": None if conf is None or fa.confidence is None else round(conf - fa.confidence, 4),
            })
        usage = sum_usage(gens)
        usage["n_calls_reused"] = 0 if fa.gens else 1
        return MethodResult(answer=answer, confidence=conf, raw=raw, usage=usage, parse_ok=not errors,
                            parse_errors=errors, raw_answer=fa.raw_answer, extra=extra)

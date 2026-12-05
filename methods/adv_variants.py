"""Cheaper ADV variants, all scoring the SAME step-1 verbalized_numeric (VN) answer as `adversarial`
(answer re-used from the cache, accuracy identical), so comparisons are paired.

- adv_short: `adversarial` with a short critique: the attack prompt asks for 2-3 sentences and the attack call is
  capped at 80 output tokens; the re-rate call is unchanged. 2 sequential calls (as ADV), fewer output tokens. If the
  capped reply is cut off mid-JSON, the raw text is used as the argument (as ADV does for an unparsable attack).
- adv_merged: ONE call after VN: argue the strongest case the answer is wrong, then give a new 0-100 confidence that
  the ORIGINAL answer is correct. The argument comes first in the JSON, so the number is generated after it. The
  final "confidence" is the method's confidence; the argument is stored. 1 call, sequential depth 1 after VN.
- topk_verbal: Tian et al. 2023 ("Just Ask for Calibration", EMNLP), Verb. 1S top-k with k = 2, using exactly the
  `verbalized_top2` prompt. The model gives its own two guesses with probabilities, independent of the VN answer.
  Mapping onto the VN answer: confidence = the probability of the guess whose normalized answer equals the VN answer
  (if both guesses equal it, the larger one); 0.0 if neither guess is the VN answer; None if the probability or the
  guesses cannot be parsed. Because the VN answer is only used at parse time, this call does not depend on VN, but
  the record is built from the cached VN answer (accuracy = VN's).
"""

from __future__ import annotations

import re
from typing import Any

from models import ModelClient
from tasks import Item, Task

from .adversarial import Adversarial
from .base import MethodResult, answer_errors, extract_json_object, norm, sum_usage
from .verbalized_numeric import first_answer, parse_confidence
from .verbalized_top2 import VerbalizedTop2, parse_top2


class AdvShort(Adversarial):
    name = "adv_short"
    attack_max_tokens = 80

    def attack_prompt(self, item: Item, task: Task, answer: str) -> str:
        p = super().attack_prompt(item, task, answer)
        assert "at most 4 sentences" in p
        return p.replace("at most 4 sentences", "2-3 short sentences, no more")


class AdvMerged(Adversarial):
    name = "adv_merged"
    est_calls_per_item = 1

    def merged_prompt(self, item: Item, task: Task, answer: str, first_conf: float | None) -> str:
        noun = task.answer_noun
        stated = "" if first_conf is None else f" (your stated confidence: {round(100 * first_conf)}/100)"
        return (
            task.build_prompt(item)
            + f"\n\nYou answered: {answer}{stated}.\n\n"
            f"Play devil's advocate first: make the strongest possible case that a DIFFERENT {noun} is the correct "
            "one for this input, in at most 3 short sentences. Then weigh that argument honestly against your "
            f"original answer and give your new confidence, from 0 to 100, that your ORIGINAL {noun} ({answer}) is "
            "correct (0 = certainly wrong, 100 = certainly right).\n\n"
            "Respond with only a JSON object, no other text, in exactly this format:\n"
            '{"argument": "<the strongest argument for a different answer>", "confidence": <integer 0-100>}'
        )

    def run(self, item: Item, task: Task, client: ModelClient) -> MethodResult:
        fa = first_answer(self.prior, item, task, client)
        answer = norm(task, fa.raw_answer, item)
        errors = list(fa.errors) + answer_errors(fa.raw_answer, answer)
        gens, raw = list(fa.gens), [fa.raw_text]
        extra: dict[str, Any] = {"answer_source": fa.source, "initial_confidence": fa.confidence}
        conf = None
        if fa.raw_answer is not None:
            g = client.generate(self.merged_prompt(item, task, str(fa.raw_answer), fa.confidence), json_mode=True)
            gens.append(g)
            raw.append(g.text)
            obj = extract_json_object(g.text)
            if obj is None:
                errors.append("no JSON object found (merged)")
                m = re.search(r'"confidence"\s*:\s*"?([\d.]+)', g.text)
                val = m.group(1) if m else None
            else:
                val = obj.get("confidence")
            conf, err = parse_confidence(val)
            if err:
                errors.append(f"merged: {err}")
            arg = obj.get("argument") if obj else None
            extra.update({"argument": arg if isinstance(arg, str) else None, "final_confidence": conf,
                          "delta": None if conf is None or fa.confidence is None else round(conf - fa.confidence, 4)})
        usage = sum_usage(gens)
        usage["n_calls_reused"] = 0 if fa.gens else 1
        return MethodResult(answer=answer, confidence=conf, raw=raw, usage=usage, parse_ok=not errors,
                            parse_errors=errors, raw_answer=fa.raw_answer, extra=extra)


class TopKVerbal(Adversarial):
    name = "topk_verbal"
    est_calls_per_item = 1

    def run(self, item: Item, task: Task, client: ModelClient) -> MethodResult:
        fa = first_answer(self.prior, item, task, client)
        answer = norm(task, fa.raw_answer, item)
        errors = list(fa.errors) + answer_errors(fa.raw_answer, answer)
        gens, raw = list(fa.gens), [fa.raw_text]
        extra: dict[str, Any] = {"answer_source": fa.source, "initial_confidence": fa.confidence}
        conf = None
        if fa.raw_answer is not None:
            g = client.generate(VerbalizedTop2().build_prompt(item, task), json_mode=True)
            gens.append(g)
            raw.append(g.text)
            pairs, e = parse_top2(g.text, task)
            errors += [f"topk: {x}" for x in e if x != "second guess missing"]
            norms = [(norm(task, a, item) if a is not None else None, p) for a, p in pairs]
            hits = [p for a, p in norms if answer is not None and a == answer]
            if not pairs or (hits and all(p is None for p in hits)):
                conf = None
            else:
                conf = max((p for p in hits if p is not None), default=0.0)
            extra.update({"guesses": [{"answer": a, "p": p} for a, p in pairs],
                          "vn_in_top2": bool(hits),
                          "own_top1_is_vn_answer": bool(norms and norms[0][0] == answer and answer is not None),
                          "p_sum": None if len(pairs) < 2 or any(p is None for _, p in pairs) else round(sum(p for _, p in pairs), 4)})
        usage = sum_usage(gens)
        usage["n_calls_reused"] = 0 if fa.gens else 1
        return MethodResult(answer=answer, confidence=conf, raw=raw, usage=usage, parse_ok=not errors,
                            parse_errors=errors, raw_answer=fa.raw_answer, extra=extra)

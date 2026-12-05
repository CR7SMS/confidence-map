"""P(True)-style self-check (after Kadavath et al. 2022), verbalized variant.

Step 1 (answer): re-use the answer the same model gave under
verbalized_numeric for the same item/task variant (from the cache; that call
is not repeated), or, if there is none, make a fresh label-only call at the
client's temperature (default 0).
Step 2 (check): a second call shows the same task prompt plus the proposed
label and asks "Is the proposed label correct?" for a probability 0-100.
Confidence = that probability.

Kadavath et al. read P("True") from token probabilities; here it is
*verbalized*, because the default model (gemini-flash-lite-latest) exposes no
logprobs. usage["n_calls"] counts only new calls; usage["n_calls_reused"] = 1
when the answer came from the verbalized_numeric cache, so the per-item cost
of the full method is n_calls + n_calls_reused = 2.
"""

from __future__ import annotations

import re

from models import ModelClient
from tasks import Item, Task

from .base import (ConfidenceMethod, MethodResult, answer_errors, extract_json_object,
                   norm, parse_label_only, sum_usage)
from .verbalized_numeric import parse_confidence


class PTrue(ConfidenceMethod):
    name = "p_true"
    prompt_version = "v1"
    reuses_answers_from = "verbalized_numeric"

    def __init__(self):
        self.prior: dict[str, dict] = {}

    def prepare(self, prior_records: dict[str, dict]) -> None:
        self.prior = prior_records

    def answer_prompt(self, item: Item, task: Task) -> str:
        f = task.answer_field
        return (task.build_prompt(item)
                + "\n\nRespond with only a JSON object, no other text, in exactly this format:\n"
                f'{{"{f}": "<{task.answer_description()}>"}}')

    def check_prompt(self, item: Item, task: Task, proposed: str) -> str:
        noun = task.answer_noun  # "label" for intent tasks (prompt text unchanged since v1)
        question = (task.check_question() if hasattr(task, "check_question") else  # e.g. code
                    f"Is the proposed {noun} correct? Give the probability, from 0 to 100, that the "
                    f"proposed {noun} is the correct one for this input "
                    "(0 = certainly wrong, 100 = certainly right).")
        return (
            task.build_prompt(item)
            + f"\n\nProposed {noun}: {proposed}\n\n"
            + question + "\n\n"
            "Respond with only a JSON object, no other text, in exactly this format:\n"
            '{"p_correct": <integer 0-100>}'
        )

    def run(self, item: Item, task: Task, client: ModelClient) -> MethodResult:
        if getattr(task, "trajectory", False):  # check the cached rollout's transcript (methods/trajectory.py)
            from . import trajectory
            return trajectory.p_true(self.prior, item, task, client)
        if getattr(task, "structured", False):  # one check call rating every unit (methods/structured.py)
            from . import structured
            return structured.p_true(self.prior, item, task, client)
        gens, raw_texts, errors = [], [], []
        prior = self.prior.get(item.id)
        if prior is not None and prior.get("raw_answer") is not None:
            raw_answer, source = prior["raw_answer"], "reused:verbalized_numeric"
            raw_texts.append((prior.get("raw") or [""])[0])
        else:
            g = client.generate(self.answer_prompt(item, task), json_mode=True)
            gens.append(g)
            raw_texts.append(g.text)
            raw_answer, e = parse_label_only(g.text, task)
            errors += e
            source = "fresh"
        answer = norm(task, raw_answer, item)
        errors += answer_errors(raw_answer, answer)
        conf = None
        if raw_answer is not None:
            g = client.generate(self.check_prompt(item, task, str(raw_answer)), json_mode=True)
            gens.append(g)
            raw_texts.append(g.text)
            obj = extract_json_object(g.text)
            if obj is not None:
                val = obj.get("p_correct")
            else:
                m = re.search(r'"p_correct"\s*:\s*"?([\d.]+)', g.text)
                val = m.group(1) if m else None
                errors.append("no JSON object found (check)")
            conf, err = parse_confidence(val)
            if err:
                errors.append(err)
        usage = sum_usage(gens)
        usage["n_calls_reused"] = 1 if source.startswith("reused") else 0
        return MethodResult(answer=answer, confidence=conf, raw=raw_texts, usage=usage,
                            parse_ok=not errors, parse_errors=errors, raw_answer=raw_answer,
                            extra={"answer_source": source})

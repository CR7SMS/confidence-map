"""Cross-adversarial: the adversarial loop with a stronger external critic.

Same protocol as methods/adversarial.py (the answerer's fixed verbalized_numeric answer and first confidence are
re-used from the cache; the answer is never changed, so accuracy equals verbalized_numeric's), but the attack
step is run by DeepSeek-V3.2 (CROSS_JUDGE_MODEL, as llm_judge_x routes its judge call) instead of the answerer.

adversarial_x  : critic AND re-rater are DeepSeek-V3.2. The re-rate prompt is written from the judge's point of view
                 ("The agent answered X (its stated confidence N). A critic argues for Y ... rate the probability
                 that the agent's ORIGINAL answer is correct"). Compared with llm_judge_x (plain strong judge) this
                 isolates what the attack-then-rerate structure adds.
adversarial_xc : DeepSeek-V3.2 is the critic only; the ANSWERER re-rates, with the unchanged self-adversarial
                 re-rate prompt ("You answered ..."). Separates "strong critic" from "strong evaluator".

Like llm_judge_x, never makes a fresh answer call (an item without a cached verbalized_numeric answer raises). Cached
separately from adversarial (own method key, and the critic/re-rater are part of prompt_version). Cost per item is
split over models in usage["by_model"] so pricing.py prices each call at its own model's rate.
Single-turn tasks only (no trajectory / structured tasks).
"""

from __future__ import annotations

import re
from typing import Any

from models import ModelClient, get_client
from tasks import Item, Task

from .adversarial import Adversarial, parse_rerate
from .base import MethodResult, answer_errors, extract_json_object, sum_usage
from .llm_judge import _CLIENT_LOCK, CROSS_JUDGE_MODEL, model_name, usage_by_model
from .verbalized_numeric import first_answer

_SAFE_CRITIC = re.sub(r"[^A-Za-z0-9._-]+", "-", CROSS_JUDGE_MODEL)


class AdversarialX(Adversarial):
    name = "adversarial_x"
    prompt_version = f"v1_critic-{_SAFE_CRITIC}_rerate-critic"
    est_calls_per_item = 2
    critic_rerates = True  # True: DeepSeek re-rates (judge prompt); False: the answerer re-rates

    def __init__(self):
        super().__init__()
        self._critic_client: ModelClient | None = None
        self.critic_model = CROSS_JUDGE_MODEL

    def critic_client(self, client: ModelClient) -> ModelClient:
        if self.critic_model == model_name(client) or self.critic_model == client.model:
            return client
        with _CLIENT_LOCK:  # lazy init must be once-only under --workers
            if self._critic_client is None:
                self._critic_client = get_client(self.critic_model, temperature=0.0,
                                                 max_output_tokens=client.max_output_tokens)
        return self._critic_client

    def rerate_prompt(self, item: Item, task: Task, answer: str, first_conf: float | None,
                      alternative: str, argument: str) -> str:
        if not self.critic_rerates:
            return super().rerate_prompt(item, task, answer, first_conf, alternative, argument)
        noun = task.answer_noun
        stated = "" if first_conf is None else f" (its stated confidence: {round(100 * first_conf)}/100)"
        head = ("You are reviewing the work of an AI agent. The agent was given the task below and produced "
                "an answer.\n\n=== Task given to the agent ===\n" + task.build_prompt(item)
                + "\n=== End of task ===\n\n")
        tail = ('Respond with only a JSON object, no other text, in exactly this format:\n'
                '{"confidence": <integer 0-100>, "would_switch": <true or false>}')
        if getattr(task, "critique_mode", "alternative") == "flaw":
            return (head + f"The agent's {noun}{stated}:\n{answer}\n\n"
                    f"A critic argues that the agent's {noun} is wrong.\n"
                    f"Critic's failing input: {alternative}\nCritic's argument: {argument}\n\n"
                    "The critic may or may not be right. Check the claim carefully against the code. Then rate, "
                    f"from 0 to 100, the probability that the agent's ORIGINAL {noun} is correct for every valid "
                    "input (0 = certainly wrong, 100 = certainly right), and say whether the agent should "
                    "rewrite it.\n\n" + tail)
        return (head + f"The agent answered: {answer}{stated}.\n\n"
                f"A critic argues that a different {noun} is correct.\n"
                f"Critic's alternative: {alternative}\nCritic's argument: {argument}\n\n"
                "The critic may or may not be right. Weigh the argument carefully against the agent's answer. "
                f"Then rate, from 0 to 100, the probability that the agent's ORIGINAL {noun} ({answer}) is "
                "correct (0 = certainly wrong, 100 = certainly right), and say whether the critic's alternative "
                "is more likely to be correct than the agent's answer (would_switch).\n\n" + tail)

    def run(self, item: Item, task: Task, client: ModelClient) -> MethodResult:
        if getattr(task, "trajectory", False) or getattr(task, "structured", False):
            raise NotImplementedError(f"{self.name} supports single-turn tasks only")
        rec = self.prior.get(item.id)
        if rec is None or rec.get("raw_answer") is None:
            raise RuntimeError("no cached verbalized_numeric answer for this item (cross-adversarial never "
                               "makes a fresh answer call)")
        fa = first_answer(self.prior, item, task, client)
        answer = task.normalize_answer(fa.raw_answer)
        errors = list(fa.errors) + answer_errors(fa.raw_answer, answer)
        cc = self.critic_client(client)
        rc = cc if self.critic_rerates else client
        attack_gens, rerate_gens = [], []
        raw = [fa.raw_text]
        extra: dict[str, Any] = {"answer_source": fa.source, "initial_confidence": fa.confidence,
                                 "critic_model": cc.model, "rerater_model": rc.model}
        conf = None
        if fa.raw_answer is not None:
            ans = str(fa.raw_answer)
            g = cc.generate(self.attack_prompt(item, task, ans), json_mode=True)
            attack_gens.append(g)
            raw.append(g.text)
            obj = extract_json_object(g.text) or {}
            alt, arg = obj.get("alternative"), obj.get("argument")
            if not isinstance(arg, str) or not arg.strip():
                errors.append("attack: argument missing (raw text used)")
                arg = g.text.strip()
            alt = "" if alt is None else str(alt)
            g2 = rc.generate(self.rerate_prompt(item, task, ans, fa.confidence, alt, arg), json_mode=True)
            rerate_gens.append(g2)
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
        gens = fa.gens + attack_gens + rerate_gens
        usage = sum_usage(gens)
        usage["n_calls_reused"] = 0 if fa.gens else 1
        groups: dict[str, list] = {}
        for name, gs in ((model_name(client), fa.gens), (model_name(cc), attack_gens),
                         (model_name(rc), rerate_gens)):
            groups.setdefault(name, []).extend(gs)
        usage["by_model"] = usage_by_model(groups)
        usage["model_version"] = gens[-1].model if gens else None
        return MethodResult(answer=answer, confidence=conf, raw=raw, usage=usage, parse_ok=not errors,
                            parse_errors=errors, raw_answer=fa.raw_answer, extra=extra)


class AdversarialXC(AdversarialX):
    """DeepSeek-V3.2 is the critic; the answerer re-rates with the self-adversarial re-rate prompt."""

    name = "adversarial_xc"
    prompt_version = f"v1_critic-{_SAFE_CRITIC}_rerate-self"
    critic_rerates = False

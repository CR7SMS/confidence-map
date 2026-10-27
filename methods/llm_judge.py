"""LLM-as-judge confidence: a separate judge call rates the agent's answer.

Step 1 (answer): the agent's answer is the one it gave under
verbalized_numeric for the same item/task variant (re-used from the cache; a
fresh verbalized_numeric call if missing), so accuracy is identical to that
column and only the confidence differs.
Step 2 (judge): a separate call, framed as a third-party reviewer, gets the
task exactly as the agent saw it plus the agent's answer, writes a one-to-two
sentence rationale and returns the probability 0-100 that the answer is
correct. Confidence = that probability.

How it differs from p_true: P(True) asks the *same* model, in the agent's own
framing, "is the proposed label correct?" with a bare number. The judge is a
reviewer of someone else's work, gives a short rationale first, and can be a
different model (--judge-model; default = the agent's model). With the
default judge the two are close relatives; the judge's model is part of
prompt_version (so the cache never mixes judges) and of the run config
(method_config = {"judge_model": ...}).

On the LLM-as-judge task (RewardBench) the agent itself is a judge, so this
is meta-judging: the judge rates whether the agent judge's A/B verdict
matches the human preference.

Cost: 1 new call per item (+1 re-used answer call). When the judge model
differs from the agent model, usage["by_model"] splits tokens per model so
pricing.py prices each call at its own model's rate.
"""

from __future__ import annotations

import re

from models import ModelClient, get_client
from tasks import Item, Task

from .base import ConfidenceMethod, MethodResult, answer_errors, extract_json_object, sum_usage
from .verbalized_numeric import first_answer, parse_confidence


def usage_by_model(groups: dict[str, list]) -> dict[str, dict]:
    """{configured model name: [Generation]} -> per-model token counts (for pricing)."""
    out = {}
    for m, gens in groups.items():
        if gens:
            u = sum_usage(gens)
            out[m] = {"n_calls": u["n_calls"], "input_tokens": u["input_tokens"], "output_tokens": u["output_tokens"]}
    return out


def parse_p_correct(text: str) -> tuple[float | None, str | None, list[str]]:
    """{"reasoning": ..., "p_correct": 0-100} -> (confidence, reasoning, errors)."""
    errors: list[str] = []
    obj = extract_json_object(text)
    if obj is not None:
        val, reasoning = obj.get("p_correct"), obj.get("reasoning")
    else:
        m = re.search(r'"p_correct"\s*:\s*"?([\d.]+)', text)
        val, reasoning = (m.group(1) if m else None), None
        errors.append("no JSON object found (judge)")
    conf, err = parse_confidence(val)
    if err:
        errors.append(f"judge: {err}")
    return conf, reasoning if isinstance(reasoning, str) else None, errors


class LLMJudge(ConfidenceMethod):
    name = "llm_judge"
    reuses_answers_from = "verbalized_numeric"
    est_calls_per_item = 1  # new calls when the answer is re-used

    def __init__(self, judge_model: str | None = None):
        self.judge_model = judge_model  # None = same model as the agent
        self.prompt_version = "v1" + (f"_judge-{re.sub(r'[^A-Za-z0-9._-]+', '-', judge_model)}"
                                      if judge_model else "")
        self.prior: dict[str, dict] = {}
        self._judge_client: ModelClient | None = None

    def prepare(self, prior_records: dict[str, dict]) -> None:
        self.prior = prior_records

    def judge_prompt(self, item: Item, task: Task, answer: str) -> str:
        noun = task.answer_noun
        return (
            "You are reviewing the work of an AI agent. The agent was given the task below and "
            "produced the answer shown after it. Judge whether the agent's answer is correct.\n\n"
            "=== Task given to the agent ===\n"
            f"{task.build_prompt(item)}\n"
            "=== End of task ===\n\n"
            f"Agent's {noun}: {answer}\n\n"
            "Check the answer carefully, then estimate the probability, from 0 to 100, that the "
            f"agent's {noun} is correct (0 = certainly wrong, 100 = certainly right).\n\n"
            "Respond with only a JSON object, no other text, in exactly this format:\n"
            '{"reasoning": "<one or two sentences>", "p_correct": <integer 0-100>}'
        )

    def judge_client(self, client: ModelClient) -> ModelClient:
        if self.judge_model is None or self.judge_model == client.model:
            return client
        if self._judge_client is None:
            self._judge_client = get_client(self.judge_model, temperature=0.0,
                                            max_output_tokens=client.max_output_tokens)
        return self._judge_client

    def run(self, item: Item, task: Task, client: ModelClient) -> MethodResult:
        if getattr(task, "trajectory", False):  # judge the cached rollout's transcript (methods/trajectory.py)
            from . import trajectory
            return trajectory.llm_judge(self, item, task, client)
        if getattr(task, "structured", False):  # one judge call rating every unit (methods/structured.py)
            from . import structured
            return structured.llm_judge(self, item, task, client)
        fa = first_answer(self.prior, item, task, client)
        answer = task.normalize_answer(fa.raw_answer)
        errors = list(fa.errors) + answer_errors(fa.raw_answer, answer)
        jc = self.judge_client(client)
        judge_gens, conf, reasoning = [], None, None
        if fa.raw_answer is not None:
            g = jc.generate(self.judge_prompt(item, task, str(fa.raw_answer)), json_mode=True)
            judge_gens.append(g)
            conf, reasoning, e = parse_p_correct(g.text)
            errors += e
        gens = fa.gens + judge_gens
        usage = sum_usage(gens)
        usage["n_calls_reused"] = 0 if fa.gens else 1
        if jc is not client:
            usage["by_model"] = usage_by_model({client.model: fa.gens, jc.model: judge_gens})
            usage["model_version"] = fa.gens[-1].model if fa.gens else None
        return MethodResult(
            answer=answer, confidence=conf, raw=[fa.raw_text] + [g.text for g in judge_gens], usage=usage,
            parse_ok=not errors, parse_errors=errors, raw_answer=fa.raw_answer,
            extra={"answer_source": fa.source, "judge_model": jc.model,
                   "judge_model_version": judge_gens[-1].model if judge_gens else None,
                   "agent_confidence": fa.confidence, "judge_reasoning": reasoning},
        )

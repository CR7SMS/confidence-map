"""Self-consistency confidence (Wang et al. 2023; Xiong et al. 2024 "consistency"):
sample the answer N times at temperature T > 0; the answer is the majority
label and the confidence is its agreement rate (votes / N).

- Invalid / missing answers count in the denominator N but can never win, so
  if every sample is invalid the answer is None and confidence is 0.
- Ties between labels are broken by first appearance in sample order (i.e.
  the earliest sample's label among the tied ones); `tie` is recorded.
- Each sample is a separate API call (gemini-flash-lite-latest rejects
  candidate_count > 1), so cost is N calls per item. Samples are not cached
  individually: a quota stop mid-item discards that item's samples.
- The prompt asks for the label only (no verbalized confidence), so the
  confidence comes purely from agreement. The pilot's verbalized_numeric
  answer is not reused as a sample: it was decoded at temperature 0 with a
  different prompt, so it is not an exchangeable sample.

- Tasks may define vote_answers(answers, item) to replace the text-equality
  vote (HumanEval+: samples are clustered by their outputs on the test
  inputs). Structured tasks (per-field / per-call) use methods/structured.py.

Options (run.py --samples / --sample-temperature): n_samples, temperature.
They are part of prompt_version, so different settings never share a cache.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from models import ModelClient
from tasks import Item, Task

from .base import ConfidenceMethod, MethodResult, parse_label_only, sum_usage


def majority_vote(answers: list[Any]) -> tuple[Any, float, bool, dict[str, int]]:
    """answers: normalized answers (None = invalid). Returns
    (majority answer or None, agreement = votes/len(answers), tie, vote counts)."""
    if not answers:
        return None, 0.0, False, {}
    counts = Counter(a for a in answers if a is not None)
    if not counts:
        return None, 0.0, False, {}
    top = max(counts.values())
    tied = [a for a in counts if counts[a] == top]
    first = next(a for a in answers if a in tied)  # first appearance wins ties
    return first, top / len(answers), len(tied) > 1, dict(counts)


class SelfConsistency(ConfidenceMethod):
    name = "self_consistency"

    def __init__(self, n_samples: int = 5, temperature: float = 1.0):
        if n_samples < 2:
            raise ValueError("n_samples must be >= 2")
        self.n_samples = n_samples
        self.temperature = temperature
        self.prompt_version = f"v1_n{n_samples}_t{temperature:g}"

    def build_prompt(self, item: Item, task: Task) -> str:
        f = task.answer_field
        return (
            task.build_prompt(item)
            + "\n\nRespond with only a JSON object, no other text, in exactly this format:\n"
            f'{{"{f}": "<{task.answer_description()}>"}}'
        )

    def run(self, item: Item, task: Task, client: ModelClient) -> MethodResult:
        if getattr(task, "trajectory", False):  # N sampled rollouts, clustered by env state (methods/trajectory.py)
            from . import trajectory
            return trajectory.self_consistency(item, task, client, self.n_samples, self.temperature)
        if getattr(task, "structured", False):  # per-unit agreement (methods/structured.py)
            from . import structured
            return structured.self_consistency(item, task, client, self.n_samples, self.temperature)
        prompt = self.build_prompt(item, task)
        gens, raws, answers, errs = [], [], [], []
        misses = []
        for i in range(self.n_samples):
            # request_tag makes the k byte-identical requests distinct (Batch-API hashes; Claude has no
            # temperature); the prompt text is unchanged. See models/openai_client.py / anthropic_client.py.
            try:
                g = client.generate(prompt, json_mode=True, temperature=self.temperature, request_tag=f"sc{i}")
            except Exception as e:  # noqa: BLE001
                if getattr(e, "batch_miss", False):  # harness.batch.NeedResponse: plan ALL samples in one round
                    misses.append(e)
                    continue
                raise
            gens.append(g)
            raw, e = parse_label_only(g.text, task)
            raws.append(raw)
            answers.append(task.normalize_answer(raw))
            errs += e
        if misses:
            misses[0].more = [(m.hash, m.kw) for m in misses[1:]]
            raise misses[0]
        if hasattr(task, "vote_answers"):  # e.g. code: agreement by behaviour on test inputs, not text
            answer, conf, tie, votes = task.vote_answers(answers, item)
        else:
            answer, conf, tie, votes = majority_vote(answers)
        # raw_answer = the raw text of the first sample that voted for the
        # winner, so run.py's re-normalization reproduces `answer`.
        raw_answer = next((r for r, a in zip(raws, answers) if a == answer and a is not None), None)
        n_invalid = sum(a is None for a in answers)
        errors = [f"{n_invalid}/{self.n_samples} samples invalid"] if n_invalid else []
        if answer is None:
            errors.append("answer missing" if raw_answer is None else "answer not a valid option")
        return MethodResult(
            answer=answer, confidence=conf, raw=[g.text for g in gens], usage=sum_usage(gens),
            parse_ok=answer is not None and not n_invalid, parse_errors=errors, raw_answer=raw_answer,
            extra={"samples": answers, "raw_samples": raws, "votes": votes, "tie": tie,
                   "n_samples": self.n_samples, "temperature": self.temperature},
        )

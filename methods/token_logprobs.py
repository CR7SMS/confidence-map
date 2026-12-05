"""Token-logprob confidence: the model's own probability of the label it
generated.

Prompt: the task prompt + "respond with only the label" (plain text, no JSON,
so every output token belongs to the label). Greedy decoding (temperature 0),
logprobs on.

Confidence = exp(sum of log-probs of all output tokens) = the probability the
model assigns to generating exactly this label string (sequence probability,
product over the label's tokens). Why not first-token probability: many
labels share a first token (Banking77: "card_arrival", "card_linking",
"card_payment_...", "top_up_..."), so the first token often reflects only the
label family. The first-token probability and its top-5 alternatives are
stored in the record (extra) for later comparison.

Leading/trailing whitespace or quote tokens are included in the product
(their probabilities are ~1 under greedy decoding).

Needs a model that exposes logprobs. Checked 2026-10-11:
- gemini-flash-lite-latest (gemini-3.5-flash-lite): 400 "Logprobs is not
  enabled for this model".
- gpt-5-mini (reasoning): 403 "not allowed to request logprobs".
- gpt-4.1-mini, gpt-4o-mini (chat completions): logprobs available. We use
  gpt-4.1-mini.
- Claude: the API exposes no logprobs.
"""

from __future__ import annotations

import math

from models import ModelClient
from tasks import Item, Task

from .base import ConfidenceMethod, MethodResult, answer_errors, sum_usage, norm


def sequence_prob(logprobs: list[dict]) -> float:
    return float(math.exp(sum(t["logprob"] for t in logprobs)))


def mean_token_prob(logprobs: list[dict]) -> float:
    """exp(mean token log-prob) = geometric-mean token probability. Used for
    long free-form answers (code, task.logprob_reduce = "mean"), where the
    sequence probability mostly measures length. A weak proxy for
    correctness: it says how predictable the tokens were, not whether the
    program is right."""
    return float(math.exp(sum(t["logprob"] for t in logprobs) / len(logprobs)))


class TokenLogprobs(ConfidenceMethod):
    name = "token_logprobs"
    prompt_version = "v1"
    needs_logprobs = True

    def build_prompt(self, item: Item, task: Task) -> str:
        # intent tasks: "Respond with only the label, copied exactly from the list, and nothing else."
        return task.build_prompt(item) + "\n\n" + task.bare_answer_instruction()

    prior: dict = {}

    def bind_task(self, task: Task) -> None:
        if getattr(task, "trajectory", False):  # logprobs of the verbalized_numeric rollout (methods/trajectory.py)
            self.reuses_answers_from = "verbalized_numeric"
            self.est_calls_per_item = 0

    def prepare(self, prior_records: dict[str, dict]) -> None:
        self.prior = prior_records

    def run(self, item: Item, task: Task, client: ModelClient) -> MethodResult:
        if getattr(task, "trajectory", False):
            from . import trajectory
            return trajectory.token_logprobs(self.prior, item, task)
        if getattr(task, "structured", False):  # per-unit value-span probability (methods/structured.py)
            from . import structured
            return structured.token_logprobs(item, task, client)
        gen = client.generate(self.build_prompt(item, task), logprobs=True, temperature=0.0)
        raw_answer = gen.text.strip() or None
        answer = norm(task, raw_answer, item)
        errors = answer_errors(raw_answer, answer)
        conf, extra = None, {}
        if gen.logprobs:
            reduce = getattr(task, "logprob_reduce", "sum")
            conf = sequence_prob(gen.logprobs) if reduce == "sum" else mean_token_prob(gen.logprobs)
            first = gen.logprobs[0]
            extra = {
                "reduce": reduce, "sequence_prob": sequence_prob(gen.logprobs),
                "n_label_tokens": len(gen.logprobs),
                "first_token_prob": math.exp(first["logprob"]),
                "first_token_top": [(t["token"], round(math.exp(t["logprob"]), 6)) for t in first["top"]],
            }
            if reduce == "sum":  # short labels: keep every token; long code answers: summary only
                extra["token_probs"] = [(t["token"], round(math.exp(t["logprob"]), 6)) for t in gen.logprobs]
        else:
            errors.append("no logprobs returned")
        return MethodResult(answer=answer, confidence=conf, raw=[gen.text], usage=sum_usage([gen]),
                            parse_ok=not errors, parse_errors=errors, raw_answer=raw_answer, extra=extra)

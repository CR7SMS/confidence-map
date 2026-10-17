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

from .base import ConfidenceMethod, MethodResult, answer_errors, sum_usage


def sequence_prob(logprobs: list[dict]) -> float:
    return float(math.exp(sum(t["logprob"] for t in logprobs)))


class TokenLogprobs(ConfidenceMethod):
    name = "token_logprobs"
    prompt_version = "v1"
    needs_logprobs = True

    def build_prompt(self, item: Item, task: Task) -> str:
        return (task.build_prompt(item)
                + "\n\nRespond with only the label, copied exactly from the list, and nothing else.")

    def run(self, item: Item, task: Task, client: ModelClient) -> MethodResult:
        gen = client.generate(self.build_prompt(item, task), logprobs=True, temperature=0.0)
        raw_answer = gen.text.strip() or None
        answer = task.normalize_answer(raw_answer)
        errors = answer_errors(raw_answer, answer)
        conf, extra = None, {}
        if gen.logprobs:
            conf = sequence_prob(gen.logprobs)
            first = gen.logprobs[0]
            extra = {
                "n_label_tokens": len(gen.logprobs),
                "first_token_prob": math.exp(first["logprob"]),
                "first_token_top": [(t["token"], round(math.exp(t["logprob"]), 6)) for t in first["top"]],
                "token_probs": [(t["token"], round(math.exp(t["logprob"]), 6)) for t in gen.logprobs],
            }
        else:
            errors.append("no logprobs returned")
        return MethodResult(answer=answer, confidence=conf, raw=[gen.text], usage=sum_usage([gen]),
                            parse_ok=not errors, parse_errors=errors, raw_answer=raw_answer, extra=extra)

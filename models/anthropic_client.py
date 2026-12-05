"""Anthropic client (messages API). Reads ANTHROPIC_API_KEY from the env.

Note: the Anthropic API does not expose token logprobs, so token-probability
confidence methods are not available for Claude models. That limitation is a
finding of the study, not a bug.

Sampling: anthropic SDK 1.x / Claude 5-family models take no sampling params
(Messages.create rejects `temperature`), so `temperature` is ignored and Claude
runs use the model's default sampling. Say so when reporting.

build_request / to_generation are shared with the Batch API path
(harness/batch.py AnthropicBatchClient), so a batched call is the same request
and the same Generation as the sync call.
"""

from __future__ import annotations

import anthropic

from .base import Generation, ModelClient, classify_error


class AnthropicClient(ModelClient):
    provider = "anthropic"
    supports_logprobs = False
    supports_json_mode = False  # JSON is requested via the prompt only

    def __init__(self, model: str, **kw):
        super().__init__(model, **kw)
        self.client = anthropic.Anthropic()

    def build_request(self, prompt: str, json_mode: bool, logprobs: bool,
                      temperature: float | None, request_tag: str | None = None) -> dict:
        kw = {
            "model": self.model,
            "max_tokens": self.max_output_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if request_tag is not None:  # distinguishes a repeat call (no sampling params exist); no effect on the model
            kw["metadata"] = {"user_id": request_tag}
        return kw

    @staticmethod
    def to_generation(resp) -> Generation:
        text = "".join(b.text for b in resp.content if b.type == "text")
        return Generation(
            text=text,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            model=resp.model,
            extra={"finish_reason": resp.stop_reason},
        )

    def _generate_once(self, prompt: str, json_mode: bool, logprobs: bool,
                       temperature: float | None, request_tag: str | None = None) -> Generation:
        kw = self.build_request(prompt, json_mode, logprobs, temperature, request_tag)
        try:
            resp = self.client.messages.create(**kw)
        except Exception as e:  # noqa: BLE001
            raise classify_error(e) from e
        return self.to_generation(resp)

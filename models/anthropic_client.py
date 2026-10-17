"""Anthropic client (messages API). Reads ANTHROPIC_API_KEY from the env.

Note: the Anthropic API does not expose token logprobs, so token-probability
confidence methods are not available for Claude models. That limitation is a
finding of the study, not a bug.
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

    def _generate_once(self, prompt: str, json_mode: bool, logprobs: bool,
                       temperature: float | None) -> Generation:
        kw: dict = {
            "model": self.model,
            "max_tokens": self.max_output_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if temperature is not None:
            kw["temperature"] = temperature
        try:
            resp = self.client.messages.create(**kw)
        except Exception as e:  # noqa: BLE001
            raise classify_error(e) from e
        text = "".join(b.text for b in resp.content if b.type == "text")
        return Generation(
            text=text,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            model=resp.model,
            extra={"finish_reason": resp.stop_reason},
        )

"""Google Gemini client (google-genai SDK). Reads GOOGLE_API_KEY from the env."""

from __future__ import annotations

from google import genai
from google.genai import types

from .base import Generation, ModelClient, classify_error


class GeminiClient(ModelClient):
    provider = "gemini"
    # The Gemini API exposes logprobs (response_logprobs / logprobs config) for
    # some models only; not wired up yet. TODO when adding the logprobs method.
    supports_logprobs = False
    supports_json_mode = True

    def __init__(self, model: str, **kw):
        super().__init__(model, **kw)
        self.client = genai.Client()

    def _generate_once(self, prompt: str, json_mode: bool, logprobs: bool) -> Generation:
        cfg: dict = {"max_output_tokens": self.max_output_tokens}
        if self.temperature is not None:
            cfg["temperature"] = self.temperature
        if json_mode:
            cfg["response_mime_type"] = "application/json"
        try:
            resp = self.client.models.generate_content(
                model=self.model, contents=prompt, config=types.GenerateContentConfig(**cfg)
            )
        except Exception as e:  # noqa: BLE001 - mapped to our error types
            raise classify_error(e) from e
        um = resp.usage_metadata
        out = (um.candidates_token_count or 0) if um else None
        thoughts = (getattr(um, "thoughts_token_count", None) or 0) if um else None
        finish = None
        if resp.candidates:
            finish = str(resp.candidates[0].finish_reason)
        return Generation(
            text=resp.text or "",
            input_tokens=um.prompt_token_count if um else None,
            output_tokens=(out + thoughts) if um else None,
            reasoning_tokens=thoughts,
            model=getattr(resp, "model_version", None) or self.model,
            extra={"finish_reason": finish},
        )

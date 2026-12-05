"""Google Gemini client (google-genai SDK). Reads GOOGLE_API_KEY from the env."""

from __future__ import annotations

from google import genai
from google.genai import types

from .base import Generation, ModelClient, classify_error


class GeminiClient(ModelClient):
    provider = "gemini"
    # The Gemini API has response_logprobs/logprobs config, but checked
    # 2026-10-11: gemini-flash-lite-latest (gemini-3.5-flash-lite) answers
    # 400 "Logprobs is not enabled for this model", and also rejects
    # candidate_count > 1 ("Multiple candidates is not enabled"). So no
    # logprobs and no multi-sample requests for this model.
    supports_logprobs = False
    supports_json_mode = True

    def __init__(self, model: str, **kw):
        super().__init__(model, **kw)
        self.client = genai.Client()

    def _generate_once(self, prompt: str, json_mode: bool, logprobs: bool,
                       temperature: float | None, request_tag: str | None = None) -> Generation:
        cfg: dict = {"max_output_tokens": self.max_output_tokens}
        if temperature is not None:
            cfg["temperature"] = temperature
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

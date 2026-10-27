"""OpenAI client (chat completions). Reads OPENAI_API_KEY from the env."""

from __future__ import annotations

from openai import OpenAI

from .base import Generation, ModelClient, classify_error


def _is_reasoning_model(model: str) -> bool:
    # gpt-5.x and o-series reject non-default temperature.
    return model.startswith(("gpt-5", "o1", "o3", "o4"))


class OpenAIClient(ModelClient):
    provider = "openai"
    # Chat completions exposes logprobs/top_logprobs for non-reasoning models
    # (e.g. gpt-4.1); reasoning models (gpt-5.x) generally do not.
    supports_json_mode = True

    def __init__(self, model: str, **kw):
        super().__init__(model, **kw)
        self.supports_logprobs = not _is_reasoning_model(model)
        self.client = OpenAI()

    def _generate_once(self, prompt: str, json_mode: bool, logprobs: bool,
                       temperature: float | None) -> Generation:
        # A list prompt is a full chat (multi-turn agents, system prompts); a str is one user message.
        messages = prompt if isinstance(prompt, list) else [{"role": "user", "content": prompt}]
        kw: dict = {"model": self.model, "messages": messages}
        if getattr(self, "extra_body", None):  # e.g. disable thinking (models/openai_compat.py EXTRA_BODY)
            kw["extra_body"] = self.extra_body
        if _is_reasoning_model(self.model):
            kw["max_completion_tokens"] = self.max_output_tokens
        else:
            kw["max_tokens"] = self.max_output_tokens
            if temperature is not None:
                kw["temperature"] = temperature
        if json_mode:
            kw["response_format"] = {"type": "json_object"}
        if logprobs:
            kw["logprobs"] = True
            kw["top_logprobs"] = 5
        try:
            resp = self.client.chat.completions.create(**kw)
        except Exception as e:  # noqa: BLE001
            raise classify_error(e) from e
        choice = resp.choices[0]
        u = resp.usage
        reasoning = None
        if u and getattr(u, "completion_tokens_details", None):
            reasoning = getattr(u.completion_tokens_details, "reasoning_tokens", None)
        lp = None
        if logprobs and choice.logprobs and choice.logprobs.content:
            lp = [
                {"token": t.token, "logprob": t.logprob,
                 "top": [{"token": x.token, "logprob": x.logprob} for x in (t.top_logprobs or [])]}
                for t in choice.logprobs.content
            ]
        return Generation(
            text=choice.message.content or "",
            input_tokens=u.prompt_tokens if u else None,
            output_tokens=u.completion_tokens if u else None,
            reasoning_tokens=reasoning,
            model=resp.model,
            logprobs=lp,
            extra={"finish_reason": choice.finish_reason},
        )

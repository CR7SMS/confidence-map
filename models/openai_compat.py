"""Open-weight models through OpenAI-compatible endpoints.

Model names are "<provider>/<model id>", e.g.
    deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo
    ollama/llama3.1:8b
The provider picks the base URL and the API-key env var; the rest is sent
to the endpoint as the model id. Requests go through OpenAIClient, so
logprobs, JSON mode and error handling are the same as for OpenAI.
"""

from __future__ import annotations

import os

from openai import OpenAI

from .base import ModelClient
from .openai_client import OpenAIClient

# provider -> (base URL, API-key env var or None for local servers, logprobs)
PROVIDERS: dict[str, tuple[str, str | None, bool]] = {
    # top_logprobs 1-20 (docs.deepinfra.com/chat/log-probs)
    "deepinfra": ("https://api.deepinfra.com/v1/openai", "DEEPINFRA_API_KEY", True),
    "together": ("https://api.together.xyz/v1", "TOGETHER_API_KEY", True),
    "fireworks": ("https://api.fireworks.ai/inference/v1", "FIREWORKS_API_KEY", True),
    # logprobs depend on the routed provider; pin one that supports them
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY", True),
    # Local: `ollama serve` (OLLAMA_HOST overrides) or a vLLM server (VLLM_BASE_URL).
    "ollama": (os.environ.get("OLLAMA_HOST", "http://localhost:11434").rstrip("/") + "/v1", None, True),
    "vllm": (os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"), None, True),
}


# Extra request fields per full model name. Qwen3.5 models think by default
# (hidden reasoning, then the answer); the harness compares non-thinking
# instruct behaviour, so thinking is switched off.
EXTRA_BODY: dict[str, dict] = {
    "deepinfra/Qwen/Qwen3.5-9B": {"chat_template_kwargs": {"enable_thinking": False}},
    # Qwen3-30B-A3B is a hybrid thinking model (logprobs only work with thinking off)
    "deepinfra/Qwen/Qwen3-30B-A3B": {"chat_template_kwargs": {"enable_thinking": False}},
}


def is_open_model(model: str) -> bool:
    return model.split("/", 1)[0] in PROVIDERS and "/" in model


# DeepInfra sometimes appends the end-of-turn token to the reply text and/or to
# the token-logprob list; it is not part of the answer.
TRAILING_SPECIAL = ("<|eot_id|>", "<|im_end|>", "<|endoftext|>")


def trim_special_tail(gen):
    """Strip one trailing special token from gen.text and drop the matching
    final logprob entry (in place; returns gen). Idempotent."""
    tail = next((t for t in TRAILING_SPECIAL if gen.text.endswith(t)), None)
    if tail:
        gen.text = gen.text[: -len(tail)]
    lp = gen.logprobs
    if lp and lp[-1].get("token") in TRAILING_SPECIAL:
        gen.logprobs = lp[:-1] or None
    return gen


class OpenAICompatClient(OpenAIClient):
    sends_seed = False  # DeepInfra seed support unconfirmed; sync calls need no per-request distinction
    def __init__(self, model: str, **kw):
        provider, model_id = model.split("/", 1)
        base_url, key_env, logprobs = PROVIDERS[provider]
        api_key = os.environ.get(key_env) if key_env else "local"
        if not api_key:
            raise RuntimeError(f"Set {key_env} to use {provider} models")
        # Skip OpenAIClient.__init__: it builds an OpenAI() client that needs OPENAI_API_KEY.
        ModelClient.__init__(self, model_id, **kw)
        self.provider = provider
        self.name = model  # full "<provider>/<id>" name used for pricing and results
        self.supports_logprobs = logprobs
        self.extra_body = EXTRA_BODY.get(model)
        self.client = OpenAI(base_url=base_url, api_key=api_key)

    def _generate_once(self, prompt, json_mode, logprobs, temperature, request_tag=None):
        gen = super()._generate_once(prompt, json_mode, logprobs, temperature, request_tag)
        gen.model = self.name
        return trim_special_tail(gen)

    def describe(self):
        return {**super().describe(), "model": self.name}

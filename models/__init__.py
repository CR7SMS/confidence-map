"""Model registry: pick a client from the model name prefix."""

from __future__ import annotations

from .base import Generation, ModelClient, QuotaExhausted, TransientError


def get_client(model: str, **kw) -> ModelClient:
    """Return a client for `model`.

    gemini-*        -> GeminiClient     (GOOGLE_API_KEY)
    gpt-* / o1/o3/o4 -> OpenAIClient    (OPENAI_API_KEY)
    claude-*        -> AnthropicClient  (ANTHROPIC_API_KEY)
    deepinfra/<id>, together/<id>, fireworks/<id>, openrouter/<id>,
    ollama/<id>, vllm/<id> -> OpenAICompatClient (open-weight models)
    """
    # Imports are lazy so you only need the SDK of the provider you use.
    from .openai_compat import is_open_model
    if is_open_model(model):
        from .openai_compat import OpenAICompatClient
        return OpenAICompatClient(model, **kw)
    if model.startswith("gemini"):
        from .gemini import GeminiClient
        return GeminiClient(model, **kw)
    if model.startswith(("gpt", "o1", "o3", "o4")):
        from .openai_client import OpenAIClient
        return OpenAIClient(model, **kw)
    if model.startswith("claude"):
        from .anthropic_client import AnthropicClient
        return AnthropicClient(model, **kw)
    raise ValueError(f"Unknown model family for {model!r}; add a client in models/")


__all__ = ["get_client", "Generation", "ModelClient", "QuotaExhausted", "TransientError"]

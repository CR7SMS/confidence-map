"""Open-model connector: routing, keys, pricing. No network."""

import pytest

from harness import pricing
from models import get_client
from models.openai_compat import OpenAICompatClient, is_open_model


def test_routing(monkeypatch):
    monkeypatch.setenv("DEEPINFRA_API_KEY", "x")
    c = get_client("deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo")
    assert isinstance(c, OpenAICompatClient)
    assert c.model == "meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"  # id sent to the API
    assert c.describe()["model"] == "deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"
    assert c.supports_logprobs
    assert str(c.client.base_url).startswith("https://api.deepinfra.com/v1/openai")


def test_local_needs_no_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    c = get_client("ollama/llama3.1:8b")
    assert c.model == "llama3.1:8b"
    assert "11434" in str(c.client.base_url)


def test_missing_key(monkeypatch):
    monkeypatch.delenv("DEEPINFRA_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DEEPINFRA_API_KEY"):
        get_client("deepinfra/Qwen/Qwen3-32B")


def test_not_open_models():
    assert not is_open_model("gpt-4.1-mini")
    assert not is_open_model("gemini-flash-lite-latest")
    assert not is_open_model("ollama")


def test_pricing():
    assert pricing.price_for("deepinfra/meta-llama/Llama-3.3-70B-Instruct-Turbo") == (0.10, 0.32)
    assert pricing.price_for("ollama/llama3.1:8b") == (0.0, 0.0)
    assert pricing.price_for("deepinfra/some/unlisted-model") is None

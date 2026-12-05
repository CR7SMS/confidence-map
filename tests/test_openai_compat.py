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


# ---- trailing special token trimming (no network)

from models.base import Generation
from models.openai_compat import trim_special_tail


def _lp(*toks):
    return [{"token": t, "logprob": -0.1, "top": []} for t in toks]


def _client_returning(monkeypatch, gen):
    from models.openai_client import OpenAIClient
    monkeypatch.setenv("DEEPINFRA_API_KEY", "x")
    c = get_client("deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo")
    monkeypatch.setattr(OpenAIClient, "_generate_once", lambda self, *a, **k: gen)
    return c


@pytest.mark.parametrize("tok", ["<|eot_id|>", "<|im_end|>", "<|endoftext|>"])
def test_trim_text_and_logprob(monkeypatch, tok):
    g = Generation(text="Hello" + tok, logprobs=_lp("Hel", "lo", tok))
    out = _client_returning(monkeypatch, g)._generate_once("p", False, True, 0.0)
    assert out.text == "Hello"
    assert "".join(t["token"] for t in out.logprobs) == "Hello"
    assert out.model == "deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"


def test_trim_logprob_only():
    g = trim_special_tail(Generation(text="Hello", logprobs=_lp("Hello", "<|eot_id|>")))
    assert g.text == "Hello" and [t["token"] for t in g.logprobs] == ["Hello"]


def test_trim_leaves_normal_replies_alone():
    g = trim_special_tail(Generation(text="a <b> c", logprobs=_lp("a", " <b>", " c")))
    assert g.text == "a <b> c" and len(g.logprobs) == 3
    g = trim_special_tail(Generation(text="x", logprobs=None))
    assert g.text == "x" and g.logprobs is None
    once = trim_special_tail(Generation(text="x<|im_end|>", logprobs=_lp("x", "<|im_end|>")))
    twice = trim_special_tail(once)
    assert twice.text == "x" and len(twice.logprobs) == 1


def test_scaling_pair_prices_and_thinking_off():
    from models.openai_compat import EXTRA_BODY

    assert pricing.price_for("deepinfra/Qwen/Qwen3-30B-A3B") == (0.12, 0.50)
    assert pricing.price_for("deepinfra/mistralai/Mistral-Small-3.2-24B-Instruct-2506") == (0.075, 0.20)
    assert EXTRA_BODY["deepinfra/Qwen/Qwen3-30B-A3B"] == {"chat_template_kwargs": {"enable_thinking": False}}

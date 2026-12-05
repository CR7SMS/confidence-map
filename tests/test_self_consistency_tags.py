"""Self-consistency request tags: k samples -> k distinct requests (batch hashes), untagged requests unchanged.
No network."""

import json
from types import SimpleNamespace

import pytest

from harness import batch, run
from methods import get_method
from models import get_client
from tasks import get_task
from tasks.base import Task

from test_batch import ITEMS, FakeOpenAI
from test_batch_anthropic import SONNET, FakeAnthropic

PROMPT = "Classify: sentence number 0"
K = 5


def gpt_client(store=None, model="gpt-4.1"):
    return (batch.make_batch_client(model, store, temperature=0.0, max_output_tokens=1024) if store is not None
            else get_client(model, temperature=0.0, max_output_tokens=1024, min_interval_s=0.0))


def test_untagged_requests_unchanged(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    c = get_client("gpt-4.1", temperature=0.0, max_output_tokens=1024, min_interval_s=0.0)
    # VN (json mode, temp 0) and token_logprobs (logprobs, temp 0): exactly the pre-change kwargs, no seed.
    vn = c.build_request(PROMPT, True, False, 0.0)
    tl = c.build_request(PROMPT, False, True, 0.0)
    assert vn == {"model": "gpt-4.1", "messages": [{"role": "user", "content": PROMPT}], "max_tokens": 1024,
                  "temperature": 0.0, "response_format": {"type": "json_object"}}
    assert tl == {"model": "gpt-4.1", "messages": [{"role": "user", "content": PROMPT}], "max_tokens": 1024,
                  "temperature": 0.0, "logprobs": True, "top_logprobs": 5}
    assert batch.request_hash(vn) == batch.request_hash(c.build_request(PROMPT, True, False, 0.0, None))
    # the vn_resample tag stays ignored by OpenAI (its stored batch responses keep their hash)
    rs = c.build_request(PROMPT, True, False, 1.0, "vn_resample_1")
    assert "seed" not in rs and rs == c.build_request(PROMPT, True, False, 1.0)


def test_openai_sc_tags_distinct_seeds(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    c = get_client("gpt-4.1", temperature=0.0, max_output_tokens=1024, min_interval_s=0.0)
    reqs = [c.build_request(PROMPT, True, False, 1.0, f"sc{i}") for i in range(K)]
    assert [r["seed"] for r in reqs] == [1, 2, 3, 4, 5]
    assert len({batch.request_hash(r) for r in reqs}) == K
    assert all(r["temperature"] == 1.0 and r["messages"] == reqs[0]["messages"] for r in reqs)


def test_openai_compat_ignores_tag(monkeypatch):
    monkeypatch.setenv("DEEPINFRA_API_KEY", "x")
    c = get_client("deepinfra/Qwen/Qwen3-30B-A3B", temperature=0.0, max_output_tokens=1024, min_interval_s=0.0)
    assert c.build_request(PROMPT, True, False, 1.0, "sc3") == c.build_request(PROMPT, True, False, 1.0)
    assert "seed" not in c.build_request(PROMPT, True, False, 1.0, "sc3")


def test_claude_sc_tags_distinct():
    from models.anthropic_client import AnthropicClient
    c = batch.make_batch_client(SONNET, batch.ResponseStore.__new__(batch.ResponseStore), temperature=0.0,
                                max_output_tokens=1024)
    reqs = [c.build_request(PROMPT, True, False, 1.0, f"sc{i}") for i in range(3)]
    assert [r["metadata"] for r in reqs] == [{"user_id": f"sc{i}"} for i in range(3)]
    assert len({batch.request_hash(r) for r in reqs}) == 3
    assert "metadata" not in c.build_request(PROMPT, True, False, 1.0)
    assert isinstance(c, AnthropicClient) and "temperature" not in reqs[0]


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(batch, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(Task, "load_items", lambda self, n, seed: ITEMS[:n])
    fa, fo = FakeAnthropic(), FakeOpenAI()
    monkeypatch.setattr("models.anthropic_client.anthropic.Anthropic", lambda *a, **k: fa)
    monkeypatch.setattr("models.openai_client.OpenAI", lambda *a, **k: fo)
    return SimpleNamespace(fa=fa, fo=fo, tmp=tmp_path)


def test_sc_run_raises_all_k_missing_requests(env):
    store = batch.ResponseStore(env.tmp / "s.jsonl")
    bc = gpt_client(store)
    m = get_method("self_consistency", n_samples=K, temperature=1.0)
    with pytest.raises(batch.NeedResponse) as ei:
        m.run(ITEMS[0], get_task("sst2"), bc)
    hashes = {ei.value.hash, *(h for h, _ in ei.value.more)}
    assert len(hashes) == K


def test_gpt41_batch_plans_k_distinct_requests_per_item(env):
    store = batch.ResponseStore(env.tmp / "state" / "gpt-4.1__responses.jsonl")
    pending, _ = batch.plan_round("gpt-4.1", [("sst2", "self_consistency")], 3, 0, store,
                                  method_args=["--samples", "5", "--sample-temperature", "1.0"])
    assert len(pending) == 3 * K  # distinct hashes: 3 items x 5 samples
    assert sorted({kw["seed"] for kw in pending.values()}) == [1, 2, 3, 4, 5]


def test_gpt41_batch_end_to_end_k_distinct_responses(env):
    store = batch.ResponseStore(env.tmp / "state" / "gpt-4.1__responses.jsonl")
    rc = batch.drive(env.fo, "gpt-4.1", [("sst2", "self_consistency")], 3, 0, store=store, sleep=lambda s: None,
                     log=lambda *a: None, method_args=["--samples", "5"])
    assert rc == 0
    reqs = [json.loads(l) for b in env.fo.batches_.values() for l in env.fo.files_[b["input"]].splitlines()]
    assert len(reqs) == 3 * K and len({r["custom_id"] for r in reqs}) == 3 * K
    assert env.fo.sync_requests == []


def test_claude_batch_plans_k_distinct_requests(env):
    store = batch.ResponseStore(env.tmp / "state" / f"{SONNET}__responses.jsonl")
    pending, _ = batch.plan_round(SONNET, [("sst2", "self_consistency")], 3, 0, store, provider="anthropic",
                                  method_args=["--samples", "3"])
    assert len(pending) == 3 * 3
    assert sorted({kw["metadata"]["user_id"] for kw in pending.values()}) == ["sc0", "sc1", "sc2"]


def test_batch_cli_passes_samples(env, monkeypatch, capsys):
    seen = {}
    monkeypatch.setattr(batch, "drive", lambda *a, **k: seen.update(k) or 0)
    batch.main(["run", "--model", "gpt-4.1", "--methods", "self_consistency", "--samples", "4",
                "--sample-temperature", "0.7", "--dry-run"])
    assert seen["method_args"] == ["--samples", "4", "--sample-temperature", "0.7"]
    batch.main(["run", "--model", "gpt-4.1", "--methods", "self_consistency", "--dry-run"])
    assert seen["method_args"] == []

"""vn_resample: compute-matched self-consistency control for the peer second opinion. No network."""

import json
from types import SimpleNamespace

import pytest

from harness import batch, run
from methods import METHODS, get_method
from methods.verbalized_numeric import VerbalizedNumeric
from models.base import Generation, ModelClient
from tasks import get_task
from tasks.base import Item, Task

from test_batch import ITEMS
from test_batch_anthropic import SONNET, FakeAnthropic
from test_batch import FakeOpenAI

TASK = get_task("sst2")
FIELD = TASK.answer_field
ITEM = Item(id="0", input="sentence number 0", gold="positive")


class Rec(ModelClient):
    """Returns canned replies, records every call's kwargs."""
    provider = "fake"

    def __init__(self, replies):
        super().__init__("fake-model", temperature=0.0)
        self.replies, self.calls = list(replies), []

    def _generate_once(self, prompt, json_mode, logprobs, temperature, request_tag=None):
        self.calls.append({"prompt": prompt, "json_mode": json_mode, "temperature": temperature, "tag": request_tag})
        return Generation(text=self.replies.pop(0), input_tokens=100, output_tokens=10)


def reply(label, conf):
    return json.dumps({FIELD: label, "confidence": conf})


def method_with(vn_label="positive", vn_conf=0.8):
    m = get_method("vn_resample")
    m.prepare({"0": {"raw_answer": vn_label, "confidence": vn_conf, "raw": ["x"]}})
    return m


def test_registered_and_config():
    m = METHODS["vn_resample"]()
    assert m.reuses_answers_from == "verbalized_numeric" and m.prompt_version == "v1_t1"


def test_one_call_identical_prompt_temp1_cached_answer():
    c = Rec([reply("positive", 90)])
    r = method_with().run(ITEM, TASK, c)
    assert len(c.calls) == 1
    assert c.calls[0]["prompt"] == VerbalizedNumeric().build_prompt(ITEM, TASK)
    assert c.calls[0]["temperature"] == 1.0 and c.calls[0]["json_mode"] is True and c.calls[0]["tag"] == "vn_resample_1"
    assert r.answer == "positive" and r.usage["n_calls"] == 1
    assert r.extra["answer_source"] == "reused:verbalized_numeric"


@pytest.mark.parametrize("label,conf,agree,p", [("positive", 90, True, 0.9), ("negative", 90, False, 0.1),
                                                ("negative", 60, False, 0.4)])
def test_score_formula(label, conf, agree, p):
    r = method_with("positive", 0.8).run(ITEM, TASK, Rec([reply(label, conf)]))
    assert r.answer == "positive"  # accuracy == VN regardless of the resample
    assert r.extra["agree"] is agree and r.extra["p_self"] == pytest.approx(p)
    assert r.extra["resample_answer"] == label and r.extra["resample_confidence"] == pytest.approx(conf / 100)
    assert r.confidence == pytest.approx((0.8 + p) / 2)


def test_unparsable_resample_gives_no_score():
    r = method_with().run(ITEM, TASK, Rec(["not json"]))
    assert r.confidence is None and r.answer == "positive" and not r.parse_ok


def test_missing_cached_answer_raises_before_any_call():
    m = get_method("vn_resample")
    m.prepare({})
    c = Rec([reply("positive", 90)])
    with pytest.raises(RuntimeError):
        m.run(ITEM, TASK, c)
    assert c.calls == []


def test_default_request_hashes_unchanged():
    """No request_tag -> the VN request (and its hash) is exactly what it was before the tag existed."""
    store = batch.ResponseStore(None or __import__("pathlib").Path("unused.jsonl"))
    prompt = VerbalizedNumeric().build_prompt(ITEM, TASK)
    gpt = batch.make_batch_client("gpt-4.1", store, temperature=0.0, max_output_tokens=1024)
    old_gpt = {"model": "gpt-4.1", "messages": [{"role": "user", "content": prompt}], "max_tokens": 1024,
               "temperature": 0.0, "response_format": {"type": "json_object"}}
    assert gpt.build_request(prompt, True, False, 0.0) == old_gpt
    assert batch.request_hash(gpt.build_request(prompt, True, False, 0.0)) == batch.request_hash(old_gpt)
    cl = batch.make_batch_client(SONNET, store, temperature=0.0, max_output_tokens=1024)
    old_cl = {"model": SONNET, "max_tokens": 1024, "messages": [{"role": "user", "content": prompt}]}
    assert cl.build_request(prompt, True, False, 0.0) == old_cl
    assert batch.request_hash(cl.build_request(prompt, True, False, 0.0)) == batch.request_hash(old_cl)


def test_claude_resample_differs_only_by_metadata_openai_by_temperature():
    store = batch.ResponseStore(__import__("pathlib").Path("unused.jsonl"))
    prompt = VerbalizedNumeric().build_prompt(ITEM, TASK)
    cl = batch.make_batch_client(SONNET, store, temperature=0.0, max_output_tokens=1024)
    vn, rs = cl.build_request(prompt, True, False, 1.0), cl.build_request(prompt, True, False, 1.0, "vn_resample_1")
    assert rs == {**vn, "metadata": {"user_id": "vn_resample_1"}}
    assert batch.request_hash(vn) != batch.request_hash(rs)
    g = batch.make_batch_client("gpt-4.1", store, temperature=0.0, max_output_tokens=1024)
    assert batch.request_hash(g.build_request(prompt, True, False, 0.0)) != \
        batch.request_hash(g.build_request(prompt, True, False, 1.0, "vn_resample_1"))
    assert g.build_request(prompt, True, False, 1.0, "t") == g.build_request(prompt, True, False, 1.0)


def test_anthropic_sdk_accepts_metadata():
    import inspect
    from anthropic.resources.messages import Messages
    assert "metadata" in inspect.signature(Messages.create).parameters


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(batch, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(Task, "load_items", lambda self, n, seed: ITEMS[:n])
    fa, fo = FakeAnthropic(), FakeOpenAI()
    monkeypatch.setattr("models.anthropic_client.anthropic.Anthropic", lambda *a, **k: fa)
    monkeypatch.setattr("models.openai_client.OpenAI", lambda *a, **k: fo)
    store = batch.ResponseStore(tmp_path / "state" / f"{SONNET}__responses.jsonl")
    return SimpleNamespace(fa=fa, fo=fo, store=store)


def test_batch_planning_claude(env):
    def drv(methods, **kw):
        return batch.drive(env.fa, SONNET, [("sst2", m) for m in methods], 3, 0, store=env.store,
                           sleep=lambda s: None, log=lambda *a: None, answer_model=SONNET, provider="anthropic", **kw)
    # alone: held back, nothing submitted
    assert drv(["vn_resample"]) == 1 and env.fa.batches_ == {}
    assert drv(["verbalized_numeric"]) == 0
    n_vn = len(env.store.bodies)
    # dry run: the resample requests are store misses (distinct hashes), nothing submitted
    pending, stats = batch.plan_round(SONNET, [("sst2", "vn_resample")], 3, 0, env.store, log=lambda *a: None,
                                      provider="anthropic")
    assert len(pending) == len(ITEMS) and stats["blocked"] == 0
    assert all(kw["metadata"] == {"user_id": "vn_resample_1"} for kw in pending.values())
    assert not set(pending) & set(env.store.bodies)
    assert drv(["vn_resample"]) == 0 and len(env.store.bodies) == n_vn + len(ITEMS)
    rec = next(iter(run.load_cache_for("sst2", "vn_resample", SONNET).values()))
    assert rec["usage"]["n_calls"] == 1 and rec["extra"]["agree"] is True
    assert rec["confidence"] == pytest.approx(0.9)


def test_batch_planning_openai(env, monkeypatch):
    store = batch.ResponseStore(env.store.path.parent / "gpt-4.1__responses.jsonl")
    monkeypatch.setattr(batch, "STATE_DIR", env.store.path.parent)
    assert batch.drive(env.fo, "gpt-4.1", [("sst2", "verbalized_numeric")], 3, 0, store=store,
                       sleep=lambda s: None, log=lambda *a: None) == 0
    pending, stats = batch.plan_round("gpt-4.1", [("sst2", "vn_resample")], 3, 0, store, log=lambda *a: None)
    assert len(pending) == len(ITEMS) and all(kw["temperature"] == 1.0 for kw in pending.values())

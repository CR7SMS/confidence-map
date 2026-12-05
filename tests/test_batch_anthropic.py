"""Anthropic Message Batches path of harness/batch.py, with a mocked Anthropic client. No network.

Covers: Claude answering model (VN -> self-judge / adversarial stages), sync/batch request equality,
llm_judge_by_sonnet55 judging GPT-4.1's cached answers (calls go to Anthropic only), and that a normal
harness.run afterwards makes zero calls."""

import json
from types import SimpleNamespace

import pytest
from anthropic.types import Message

from harness import batch, run
from tasks import get_task
from tasks.base import Task

from test_batch import ITEMS, FakeOpenAI, fake_body

SONNET = "claude-sonnet-5-5"


def fake_message(kw: dict) -> dict:
    out = fake_body({**kw, "response_format": {"type": "json_object"}})["choices"][0]["message"]["content"]
    return {"id": "msg_x", "type": "message", "role": "assistant", "model": kw["model"],
            "content": [{"type": "text", "text": out}], "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 200, "output_tokens": 30}}


class FakeAnthropic:
    """messages.create (sync) and messages.batches.create/retrieve/results. Batches end on the 2nd retrieve."""

    def __init__(self):
        self.batches_, self.sync_requests = {}, []
        self.messages = SimpleNamespace(
            create=self._create,
            batches=SimpleNamespace(create=self._b_create, retrieve=self._b_retrieve, results=self._b_results))

    def _create(self, **kw):
        assert "temperature" not in kw
        self.sync_requests.append(kw)
        return Message.model_validate(fake_message(kw))

    def _b_create(self, requests):
        bid = f"msgbatch_{len(self.batches_)}"
        self.batches_[bid] = {"requests": list(requests), "polls": 0}
        return SimpleNamespace(id=bid, processing_status="in_progress")

    def _b_retrieve(self, bid):
        b = self.batches_[bid]
        b["polls"] += 1
        n = len(b["requests"])
        ended = b["polls"] >= 2
        rc = SimpleNamespace(processing=0 if ended else n, succeeded=n if ended else 0, errored=0, canceled=0, expired=0)
        return SimpleNamespace(id=bid, processing_status="ended" if ended else "in_progress", request_counts=rc)

    def _b_results(self, bid):
        for r in self.batches_[bid]["requests"]:
            yield SimpleNamespace(custom_id=r["custom_id"],
                                  result=SimpleNamespace(type="succeeded",
                                                         message=Message.model_validate(fake_message(r["params"]))))


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(batch, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(Task, "load_items", lambda self, n, seed: ITEMS[:n])
    fa, fo = FakeAnthropic(), FakeOpenAI()
    monkeypatch.setattr("models.anthropic_client.anthropic.Anthropic", lambda *a, **k: fa)
    monkeypatch.setattr("models.openai_client.OpenAI", lambda *a, **k: fo)
    store = batch.ResponseStore(tmp_path / "state" / f"{SONNET}__responses.jsonl")
    return SimpleNamespace(fa=fa, fo=fo, store=store, tmp=tmp_path)


def drive(env, model, methods, **kw):
    return batch.drive(env.fa, SONNET, [("sst2", m) for m in methods], 3, 0, store=env.store,
                       sleep=lambda s: None, log=lambda *a: None, answer_model=model, provider="anthropic", **kw)


def test_request_equals_sync_request(env):
    from models import get_client
    sync = get_client(SONNET, temperature=0.0, max_output_tokens=1024, min_interval_s=0.0)
    bc = batch.make_batch_client(SONNET, env.store, temperature=0.0, max_output_tokens=1024)
    assert isinstance(bc, batch.AnthropicBatchClient)
    a = run.parse_args(["--task", "sst2", "--method", "verbalized_numeric", "--model", SONNET])
    _, method, _ = run.build(a)
    method.run(ITEMS[0], get_task("sst2"), sync)
    with pytest.raises(batch.NeedResponse) as ei:
        method.run(ITEMS[0], get_task("sst2"), bc)
    assert env.fa.sync_requests[0] == ei.value.kw and ei.value.provider == "anthropic"
    assert ei.value.kw["max_tokens"] == 1024 and "temperature" not in ei.value.kw


def test_sonnet_stages_and_zero_sync_calls(env, monkeypatch):
    methods = ["verbalized_numeric", "llm_judge", "adversarial"]
    assert drive(env, SONNET, methods) == 0
    sizes = [len(b["requests"]) for b in env.fa.batches_.values()]
    assert sizes == [3, 6, 3]  # VN; SJ + ADV attack; ADV re-rate
    for m in methods:
        recs = run.load_cache_for("sst2", m, SONNET)
        assert len(recs) == 3 and all(r["client"]["via"] == "anthropic-batch" for r in recs.values())
    monkeypatch.setattr(run.store, "save_run", lambda *a, **k: None)
    monkeypatch.setattr(run, "get_client", lambda *a, **k: pytest.fail("harness.run made a client / API call"))
    monkeypatch.setattr(run, "load_dotenv", lambda *a, **k: None)
    for m in methods:
        assert run.main(["--task", "sst2", "--method", m, "--model", SONNET, "--n", "3"]) == 0
    assert env.fa.sync_requests == []


def test_judge_by_sonnet_on_gpt41_answers(env):
    # GPT-4.1's VN answers come from the OpenAI batch path first
    ostore = batch.ResponseStore(env.tmp / "state" / "gpt-4.1__responses.jsonl")
    assert batch.drive(env.fo, "gpt-4.1", [("sst2", "verbalized_numeric")], 3, 0, store=ostore,
                       sleep=lambda s: None, log=lambda *a: None) == 0
    assert batch.call_model_for("llm_judge_by_sonnet55", "gpt-4.1") == SONNET
    assert drive(env, "gpt-4.1", ["llm_judge_by_sonnet55"]) == 0
    (b,) = env.fa.batches_.values()
    assert len(b["requests"]) == 3 and all(r["params"]["model"] == SONNET for r in b["requests"])
    assert all("p_correct" in json.dumps(r["params"]["messages"]) for r in b["requests"])
    recs = run.load_cache_for("sst2", "llm_judge_by_sonnet55", "gpt-4.1")
    r = next(iter(recs.values()))
    assert len(recs) == 3 and r["confidence"] == 0.85 and r["extra"]["judge_model"] == SONNET
    assert set(r["usage"]["by_model"]) >= {SONNET}


def test_judge_by_without_answers_submits_nothing(env):
    assert drive(env, "gpt-4.1", ["llm_judge_by_sonnet55"]) == 1
    assert env.fa.batches_ == {}


def test_call_model_rules():
    assert batch.call_model_for("verbalized_numeric", SONNET) == SONNET
    with pytest.raises(SystemExit):
        batch.call_model_for("llm_judge_by_llama8b", "gpt-4.1")  # DeepInfra judge: no batch API
    with pytest.raises(SystemExit):
        batch.order_methods(["llm_judge_x"])

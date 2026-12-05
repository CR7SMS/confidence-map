"""OpenAI Batch API tool (harness/batch.py) with a mocked OpenAI client. No network.

Covers request building / cache-key equality with the sync path, stage ordering, resumability, and that a
normal harness.run afterwards makes zero calls."""

import json
import re
from types import SimpleNamespace

import pytest
from openai.types.chat import ChatCompletion

from harness import batch, run
from models.base import ModelClient
from models.openai_client import OpenAIClient
from tasks import get_task
from tasks.base import Item, Task

METHODS = ["token_logprobs", "single_call", "verbalized_numeric", "p_true_bc", "llm_judge", "adversarial"]
ITEMS = [Item(id=str(i), input=f"sentence number {i}", gold="positive" if i % 2 else "negative") for i in range(3)]
FIELD = get_task("sst2").answer_field


def fake_body(kw: dict) -> dict:
    """A chat-completion body for a request, by what the prompt asks for."""
    text = "\n".join(m["content"] for m in kw["messages"])
    lp = None
    if "p_correct" in text:
        out = '{"reasoning": "ok", "p_correct": 85}'
    elif "would_switch" in text and "Critic" in text:
        out = '{"confidence": 70, "would_switch": false}'
    elif '"guesses"' in text:
        out = '{"guesses": [{"%s": "positive", "probability": 0.8}, {"%s": "negative", "probability": 0.2}]}' % (FIELD, FIELD)
    elif "<the strongest argument for a different answer>" in text:
        out = '{"argument": "maybe negative", "confidence": 65}'
    elif "devil" in text:
        out = '{"alternative": "negative", "argument": "it could be negative"}'
    elif "confidence_level" in text:
        out = '{"%s": "positive", "confidence": 80, "confidence_level": "High"}' % FIELD
    elif "confidence" in text and kw.get("response_format"):
        out = '{"%s": "positive", "confidence": 90}' % FIELD
    else:
        out = "positive"
    if kw.get("logprobs"):
        toks = re.findall(r"\s+|\w+|[^\w\s]", out)
        lp = {"content": [{"token": t, "logprob": -0.1, "bytes": None,
                           "top_logprobs": [{"token": t, "logprob": -0.1, "bytes": None}]} for t in toks]}
    return {"id": "x", "object": "chat.completion", "created": 0, "model": "gpt-4.1-2025-04-14",
            "choices": [{"index": 0, "finish_reason": "stop", "logprobs": lp,
                         "message": {"role": "assistant", "content": out}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}}


class FakeOpenAI:
    """files / batches / chat.completions. Batches finish on the second retrieve."""

    def __init__(self):
        self.files_, self.batches_, self.sync_requests, self.polls = {}, {}, [], 0
        self.files = SimpleNamespace(create=self._file_create, content=self._file_content)
        self.batches = SimpleNamespace(create=self._batch_create, retrieve=self._batch_retrieve)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._chat))

    def _chat(self, **kw):
        self.sync_requests.append(kw)
        return ChatCompletion.model_validate(fake_body(kw))

    def _file_create(self, file, purpose):
        assert purpose == "batch"
        fid = f"file-in-{len(self.files_)}"
        self.files_[fid] = file[1].read().decode("utf-8")
        return SimpleNamespace(id=fid)

    def _batch_create(self, input_file_id, endpoint, completion_window):
        assert endpoint == "/v1/chat/completions" and completion_window == "24h"
        bid = f"batch_{len(self.batches_)}"
        self.batches_[bid] = {"input": input_file_id, "polls": 0}
        return SimpleNamespace(id=bid, status="validating")

    def _batch_retrieve(self, bid):
        b = self.batches_[bid]
        b["polls"] += 1
        self.polls += 1
        if b["polls"] < 3:  # 1st retrieve = submit's validation wait, 2nd = first poll
            return SimpleNamespace(id=bid, status="in_progress", output_file_id=None, errors=None,
                                   request_counts=SimpleNamespace(completed=0, total=1, failed=0))
        out = []
        for line in self.files_[b["input"]].splitlines():
            req = json.loads(line)
            out.append(json.dumps({"custom_id": req["custom_id"],
                                   "response": {"status_code": 200, "body": fake_body(req["body"])}, "error": None}))
        fid = f"file-out-{bid}"
        self.files_[fid] = "\n".join(out)
        return SimpleNamespace(id=bid, status="completed", output_file_id=fid, errors=None, request_counts=None)

    def _file_content(self, fid):
        return SimpleNamespace(text=self.files_[fid])


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(batch, "STATE_DIR", tmp_path / "state")
    monkeypatch.setattr(Task, "load_items", lambda self, n, seed: ITEMS[:n])
    fake = FakeOpenAI()
    monkeypatch.setattr("models.openai_client.OpenAI", lambda *a, **k: fake)
    store = batch.ResponseStore(tmp_path / "state" / "gpt-4.1__responses.jsonl")
    return SimpleNamespace(fake=fake, store=store, tmp=tmp_path)


def cells(methods=METHODS):
    return [("sst2", m) for m in methods]


def drive(env, methods=METHODS, **kw):
    return batch.drive(env.fake, "gpt-4.1", cells(methods), 3, 0, store=env.store, sleep=lambda s: None,
                       log=lambda *a: None, **kw)


def batch_requests(env):
    """[[request bodies of batch 0], [batch 1], ...] in submission order."""
    return [[json.loads(l) for l in env.fake.files_[b["input"]].splitlines()] for b in env.fake.batches_.values()]


def test_request_equals_sync_request(env):
    """BatchClient builds the identical request (hence hash) as the sync OpenAIClient."""
    from models import get_client
    sync = get_client("gpt-4.1", temperature=0.0, max_output_tokens=1024, min_interval_s=0.0)
    bc = batch.BatchClient("gpt-4.1", env.store, temperature=0.0, max_output_tokens=1024)
    task = get_task("sst2")
    for method_name in ("token_logprobs", "single_call", "verbalized_numeric"):
        a = run.parse_args(["--task", "sst2", "--method", method_name, "--model", "gpt-4.1"])
        _, method, _ = run.build(a)
        env.fake.sync_requests.clear()
        method.run(ITEMS[0], task, sync)
        with pytest.raises(batch.NeedResponse) as ei:
            method.run(ITEMS[0], task, bc)
        assert env.fake.sync_requests[0] == ei.value.kw
        assert batch.request_hash(env.fake.sync_requests[0]) == ei.value.hash
    kw = env.fake.sync_requests[0]
    assert kw["model"] == "gpt-4.1" and kw["max_tokens"] == 1024 and kw["temperature"] == 0.0
    assert kw["response_format"] == {"type": "json_object"} and "logprobs" not in kw  # verbalized_numeric (last)


def test_stage_ordering(env):
    assert drive(env) == 0
    reqs = batch_requests(env)
    assert len(reqs) == 3
    n = len(ITEMS)
    # stage 1: only answer calls (TL, S1, VN) -> 3 methods x items
    assert len(reqs[0]) == 3 * n
    s1 = " ".join(json.dumps(r["body"]["messages"]) for r in reqs[0])
    assert "Critic" not in s1 and "p_correct" not in s1 and "devil" not in s1
    # stage 2: PT-BC, SJ, ADV attack (the VN answer is shared, not re-asked)
    assert len(reqs[1]) == 3 * n
    s2 = [json.dumps(r["body"]["messages"]) for r in reqs[1]]
    assert sum("p_correct" in s for s in s2) == n and sum("devil" in s for s in s2) == n
    # stage 3: the re-rate only, after the attack replies exist
    assert len(reqs[2]) == n and all("Critic's argument" in json.dumps(r["body"]["messages"]) for r in reqs[2])
    # every cell finished and its records are in the normal cache layout
    for m in METHODS:
        recs = run.load_cache_for("sst2", m, "gpt-4.1")
        assert len(recs) == len(ITEMS)
        assert all(r["client"]["via"] == "openai-batch" for r in recs.values())
    adv = next(iter(run.load_cache_for("sst2", "adversarial", "gpt-4.1").values()))
    assert adv["extra"]["answer_source"] == "reused:verbalized_numeric" and adv["confidence"] == 0.7
    assert adv["usage"]["n_calls"] == 2


def test_dependent_method_alone_holds_back_without_answers(env):
    """llm_judge with no cached verbalized_numeric answer submits nothing (never a fresh answer call)."""
    assert drive(env, ["llm_judge"]) == 1
    assert env.fake.batches_ == {}


def test_harness_run_hits_cache_for_every_call(env, monkeypatch):
    assert drive(env) == 0
    monkeypatch.setattr(run.store, "save_run", lambda *a, **k: None)
    monkeypatch.setattr(run, "get_client", lambda *a, **k: pytest.fail("harness.run made a client / API call"))
    monkeypatch.setattr(run, "load_dotenv", lambda *a, **k: None)
    for m in METHODS:
        assert run.main(["--task", "sst2", "--method", m, "--model", "gpt-4.1", "--n", "3"]) == 0
    assert env.fake.sync_requests == []


def test_resume_after_interruption(env):
    """Stop while batch 1 is active (wait budget 0), then rerun: the saved batch id is re-polled, not resubmitted."""
    assert drive(env, max_wait_s=-1) == 2  # submitted, first poll in_progress, gave up
    st = batch.load_state("gpt-4.1")
    assert len(st["batches"]) == 1 and not st["batches"][0]["ingested"]
    first = st["batches"][0]["id"]
    assert drive(env) == 0
    st = batch.load_state("gpt-4.1")
    assert st["batches"][0]["id"] == first and len(st["batches"]) == 3 and all(b["ingested"] for b in st["batches"])
    # a fresh process sees the responses on disk
    assert len(batch.ResponseStore(env.store.path).bodies) == sum(len(r) for r in batch_requests(env))


def test_dry_run_submits_nothing(env):
    assert batch.drive(None, "gpt-4.1", cells(), 3, 0, store=env.store, dry_run=True, log=lambda *a: None) == 2
    assert env.fake.batches_ == {} and not env.store.bodies


def test_cost_cap_blocks_submission(env):
    assert drive(env, max_usd=0.0) == 2
    assert env.fake.batches_ == {}


def test_missing_responses_are_replanned_then_give_up(env, monkeypatch):
    """A request the batch fails to answer is re-requested next round; after MAX_ATTEMPTS the tool stops."""
    orig = env.fake._batch_retrieve

    def drop_all(bid):
        o = orig(bid)
        if o.status == "completed":
            env.fake.files_[o.output_file_id] = ""
        return o
    env.fake.batches = SimpleNamespace(create=env.fake._batch_create, retrieve=drop_all)
    assert drive(env, ["verbalized_numeric"]) == 1
    assert len(env.fake.batches_) == batch.MAX_ATTEMPTS


def test_token_limit_holds_chunks_and_shrinks(env):
    """A batch failing with token_limit_exceeded is not counted as an attempt; submission pauses and the
    chunk size is halved when even the first chunk is refused. Everything finishes eventually."""
    orig = env.fake._batch_retrieve
    state = {"fail": 2}

    def limited(bid):
        b = env.fake.batches_[bid]
        if b.get("limit") is None:
            b["limit"] = state["fail"] > 0 and (state.update(fail=state["fail"] - 1) or True)
        if b["limit"]:
            err = SimpleNamespace(data=[SimpleNamespace(code="token_limit_exceeded")])
            return SimpleNamespace(id=bid, status="failed", output_file_id=None, errors=err, request_counts=None)
        return orig(bid)
    env.fake.batches = SimpleNamespace(create=env.fake._batch_create, retrieve=limited)
    assert drive(env, ["verbalized_numeric"], chunk=3) == 0
    st = batch.load_state("gpt-4.1")
    assert sum(b["status"] == "failed" for b in st["batches"]) == 2 and not st["attempts"]
    assert len(run.load_cache_for("sst2", "verbalized_numeric", "gpt-4.1")) == len(ITEMS)


def test_adv_variants_stage_ordering_and_sync_equality(env):
    from models import get_client
    new = ["adv_short", "adv_merged", "topk_verbal"]
    assert drive(env, ["verbalized_numeric"] + new) == 0
    reqs = [[r["body"] for r in b] for b in batch_requests(env)]
    n = len(ITEMS)
    assert len(reqs) == 3 and len(reqs[0]) == n                      # stage 1: VN only
    assert len(reqs[1]) == 3 * n                                       # stage 2: short attack, merged, top-2
    assert sorted({b["max_tokens"] for b in reqs[1]}) == [80, 1024] and sum(b["max_tokens"] == 80 for b in reqs[1]) == n
    assert len(reqs[2]) == n and all(b["max_tokens"] == 1024 and "Critic's argument" in json.dumps(b["messages"]) for b in reqs[2])
    for m, conf in (("adv_short", 0.7), ("adv_merged", 0.65), ("topk_verbal", 0.8)):
        recs = run.load_cache_for("sst2", m, "gpt-4.1")
        assert len(recs) == n and {r["confidence"] for r in recs.values()} == {conf}
    # the capped attack request is identical to what the sync client sends
    sync = get_client("gpt-4.1", temperature=0.0, max_output_tokens=1024, min_interval_s=0.0)
    task = get_task("sst2")
    from methods import get_method
    m = get_method("adv_short")
    m.bind_task(task)
    m.prepare({"0": {"raw_answer": "positive", "confidence": 0.9, "raw": ["x"]}})
    env.fake.sync_requests.clear()
    m.run(ITEMS[0], task, sync)
    assert env.fake.sync_requests[0]["max_tokens"] == 80 and env.fake.sync_requests[1]["max_tokens"] == 1024
    assert all(batch.request_hash(kw) in env.store.bodies for kw in env.fake.sync_requests)  # same cache keys


def test_not_batchable_methods_rejected():
    with pytest.raises(SystemExit):
        batch.order_methods(["llm_judge_x"])


def test_batch_discount_and_price():
    from harness import pricing
    assert pricing.price_for("gpt-4.1") == (2.0, 8.0) and pricing.BATCH_DISCOUNT == 0.5

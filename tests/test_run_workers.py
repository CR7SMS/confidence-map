"""harness.run --workers N with a fake thread-safe client. No network, temp cache/results dirs only."""

import json
import random
import threading
import time
from types import SimpleNamespace

import pytest

from harness import run
from methods import llm_judge as lj
from models.base import Generation, ModelClient
from tasks import get_task
from tasks.base import Item, Task

N = 24
ITEMS = [Item(id=str(i), input=f"sentence number {i}", gold="positive" if i % 2 else "negative") for i in range(N)]
FIELD = get_task("sst2").answer_field


class FakeClient(ModelClient):
    provider = "fake"

    def __init__(self, model="fake-model", fail_ids=(), sleep=0.0, **kw):
        super().__init__(model, **kw)
        self.fail_ids, self.sleep = set(fail_ids), sleep
        self.calls, self._lock = [], threading.Lock()

    def _generate_once(self, prompt, json_mode, logprobs, temperature, request_tag=None):
        if self.sleep:
            time.sleep(random.random() * self.sleep)
        idx = int(prompt.split("sentence number ")[1].split()[0].strip('"\\.,}')) if "sentence number" in prompt else -1
        with self._lock:
            self.calls.append(idx)
        if str(idx) in self.fail_ids:
            raise ValueError(f"boom {idx}")
        label = "positive" if idx % 2 else "negative"
        return Generation(text='{"%s": "%s", "confidence": 90}' % (FIELD, label), input_tokens=10, output_tokens=5)


@pytest.fixture
def env(tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(run, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(run, "load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(Task, "load_items", lambda self, n, seed: ITEMS[:n])
    monkeypatch.setattr(run.store, "RESULTS_DIR", tmp_path / "results")
    monkeypatch.setattr(run.store, "save_run", lambda meta, m, recs: saved.append(recs))
    return SimpleNamespace(tmp=tmp_path, saved=saved, mp=monkeypatch)


def go(env, client, workers, extra=(), method="verbalized_numeric"):
    env.mp.setattr(run, "get_client", lambda *a, **k: client)
    return run.main(["--task", "sst2", "--method", method, "--model", "fake-model", "--n", str(N),
                     "--workers", str(workers), *extra])


def cache_lines(env):
    files = list((env.tmp / "cache").rglob("*.jsonl"))
    assert len(files) == 1
    return files[0].read_text(encoding="utf-8").splitlines()


def strip(rec):
    return {k: v for k, v in rec.items() if k not in ("timestamp", "usage")}


def test_workers_match_sequential(env):
    assert go(env, FakeClient(), 1) == 0
    seq_lines, seq_rows = cache_lines(env), env.saved[-1]
    for p in (env.tmp / "cache").rglob("*.jsonl"):
        p.unlink()
    assert go(env, FakeClient(sleep=0.01), 8) == 0
    par_lines, par_rows = cache_lines(env), env.saved[-1]
    key = lambda r: r["key"]  # noqa: E731
    assert sorted(map(strip, map(json.loads, par_lines)), key=key) == sorted(map(strip, map(json.loads, seq_lines)), key=key)
    assert [strip(r) for r in par_rows] == [strip(r) for r in seq_rows]  # same rows, same item order


def test_cache_lines_valid_under_contention_and_cached_skipped(env):
    c = FakeClient(sleep=0.02)
    assert go(env, c, 16) == 0
    lines = cache_lines(env)
    assert len(lines) == N and len({json.loads(l)["key"] for l in lines}) == N  # every line whole JSON, no dupes
    c2 = FakeClient()
    assert go(env, c2, 8) == 0
    assert c2.calls == []  # all cached


def test_budget_stops_submitting(env):
    env.mp.setattr(run.pricing, "usage_cost", lambda model, usage: 1.0)
    assert go(env, FakeClient(sleep=0.01), 2, ["--budget-usd", "5"]) == 2
    n = len(cache_lines(env))
    assert 5 <= n < N  # stops near the budget; in-flight items may overshoot by < workers


def test_consecutive_errors_stop(env):
    c = FakeClient(fail_ids={str(i) for i in range(N)}, sleep=0.005)
    assert go(env, c, 4) == 2
    assert len(c.calls) < N and len(c.calls) >= run.MAX_CONSECUTIVE_ERRORS
    assert not (env.tmp / "cache").exists() or not list((env.tmp / "cache").rglob("*.jsonl")) \
        or cache_lines(env) == []


def test_errors_not_cached_and_rerun_retries(env):
    assert go(env, FakeClient(fail_ids={"3", "7"}), 4) == 2
    assert len(cache_lines(env)) == N - 2
    c = FakeClient()
    assert go(env, c, 4) == 0
    assert sorted(c.calls) == [3, 7] and len(cache_lines(env)) == N


def test_lazy_judge_client_created_once(env):
    created = []
    lock = threading.Lock()

    def fake_get_client(model, **kw):
        time.sleep(0.05)  # widen the race window
        with lock:
            created.append(model)
        return FakeClient(model)

    env.mp.setattr(lj, "get_client", fake_get_client)
    m = lj.LLMJudge(judge_model="other-judge")
    main_client = FakeClient()
    with run.ThreadPoolExecutor(8) as pool:
        got = list(pool.map(lambda _: m.judge_client(main_client), range(16)))
    assert created == ["other-judge"] and all(g is got[0] for g in got)


def test_rate_limit_is_global(env):
    c = FakeClient(min_interval_s=0.05)
    t0 = time.monotonic()
    with run.ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda i: c.generate(f"sentence number {i}"), range(8)))
    assert time.monotonic() - t0 >= 7 * 0.05 - 0.01

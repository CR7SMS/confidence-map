"""Run OpenAI methods through the Batch API (50% off), by prefilling the record cache.

    python -m harness.batch run --model gpt-4.1 --tasks sst2 mnli --n 1000 \
        --methods token_logprobs single_call verbalized_numeric p_true_bc llm_judge adversarial
    python -m harness.batch run ... --dry-run     # build the next stage's requests, print count + cost, submit nothing
    python -m harness.batch status --model gpt-4.1   # re-poll saved batches, no new submissions

How it works. A method's run() is called with a BatchClient instead of the real client. The BatchClient
builds the request exactly as the sync OpenAIClient would (OpenAIClient.build_request, shared code),
hashes it, and looks the hash up in a response store (batch_state/<model>__responses.jsonl). A miss raises
NeedResponse, which parks that item and records the request. When every call of an item is in the store,
run() completes and the item's record is written to cache/<task>/<task>__<method>__<model>.jsonl through
harness.run.build_record, i.e. the same record, key and file the sync path produces. A normal
`python -m harness.run` afterwards finds every item cached and makes zero calls.

Stages fall out of the dependencies, one OpenAI batch round each:
  1. answer calls: token_logprobs, single_call, verbalized_numeric
  2. calls that need the verbalized_numeric answer (reuses_answers_from): p_true_bc, llm_judge,
     adversarial's attack step. An item whose answer is not cached yet is held back (never a fresh answer call).
  3. adversarial's re-rate (needs the attack reply).
Each round: poll saved batches -> ingest finished ones -> plan the next round (re-run every unfinished
item against the store) -> submit. Resumable: batch ids and attempts live in batch_state/<model>.json;
rerun the same command (or `status`) after an interruption. Methods whose calls go to another provider
(llm_judge_x etc., DeepSeek on DeepInfra) are not batchable: run them with harness.run afterwards.

Batch API limits to keep in mind (OpenAI docs): 24h completion window (the only one offered; most batches
finish in minutes to a few hours, a batch not done by then expires with partial output, which is ingested
and the rest re-requested); max 50,000 requests and 200 MB per input file (we chunk at --chunk, default
10,000); a per-model cap on enqueued tokens across active batches (batch fails with token_limit_exceeded
if exceeded: lower --chunk or rerun later, failed requests are re-planned); batch usage has its own rate
limits, separate from sync. Batch usage is priced at 50% of list (harness/pricing.py BATCH_DISCOUNT).
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from harness import cachepaths, pricing, run
from methods import METHODS
from models.anthropic_client import AnthropicClient
from models.openai_client import OpenAIClient, _is_reasoning_model

ROOT = Path(__file__).resolve().parent.parent
STATE_DIR = ROOT / "batch_state"  # outside cache/: cache_spend() must not read raw response bodies
TERMINAL = {"completed", "failed", "expired", "cancelled"}
MAX_ATTEMPTS = 3
OUT_TOKENS_GUESS = 60  # per call, for the dry-run cost estimate only
NOT_BATCHABLE = {"llm_judge_x", "adversarial_x", "adversarial_xc"} | {m for m in METHODS if m.startswith("llm_judge_by_")}


class NeedResponse(Exception):
    """Raised by BatchClient when a call has no stored response yet."""

    batch_miss = True  # duck-typed marker (methods/self_consistency.py collects every missing sample)

    def __init__(self, h: str, kw: dict, provider: str = "openai"):
        super().__init__(h)
        self.hash, self.kw, self.provider = h, kw, provider
        self.more: list[tuple[str, dict]] = []  # further missing requests of the same item


def provider_of(model: str) -> str | None:
    if model.startswith("claude"):
        return "anthropic"
    if model.startswith(("gpt", "o1", "o3", "o4")):
        return "openai"
    return None


def call_model_for(method_name: str, model: str) -> str:
    """The model whose API receives this method's NEW calls. llm_judge_by_<x> re-uses the answering
    model's cached VN answer and only calls the judge, so its calls go to the judge's provider."""
    from methods.llm_judge import JUDGE_BY_CLASSES
    if method_name in JUDGE_BY_CLASSES:
        judge = JUDGE_BY_CLASSES[method_name].default_judge
        if provider_of(judge) is None:
            raise SystemExit(f"{method_name} judges with {judge} (no Batch API); run it with harness.run.")
        return judge
    if method_name in NOT_BATCHABLE:
        raise SystemExit(f"{method_name} calls another provider; run it with harness.run after the batches finish.")
    return model


def request_hash(kw: dict) -> str:
    return hashlib.sha256(json.dumps(kw, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:40]


class ResponseStore:
    """hash -> chat-completion body, append-only jsonl."""

    def __init__(self, path: Path):
        self.path, self.bodies = Path(path), {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self.bodies[rec["hash"]] = rec["body"]

    def __contains__(self, h):
        return h in self.bodies

    def add(self, h: str, body: dict) -> None:
        if h in self.bodies:
            return
        self.bodies[h] = body
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"hash": h, "body": body}, ensure_ascii=False) + "\n")


class BatchClient(OpenAIClient):
    """Same requests as OpenAIClient, answered from the response store; a miss raises NeedResponse."""

    def __init__(self, model: str, store: ResponseStore, **kw):
        from models.base import ModelClient
        ModelClient.__init__(self, model, **kw)  # no network client
        self.supports_logprobs = not _is_reasoning_model(model)
        self.client = None
        self.store = store

    def _generate_once(self, prompt, json_mode, logprobs, temperature, request_tag=None):
        kw = self.build_request(prompt, json_mode, logprobs, temperature, request_tag)
        h = request_hash(kw)
        if h not in self.store:
            raise NeedResponse(h, kw)
        from openai.types.chat import ChatCompletion
        return self.to_generation(ChatCompletion.model_validate(self.store.bodies[h]), logprobs)


class AnthropicBatchClient(AnthropicClient):
    """Same requests as AnthropicClient, answered from the response store; a miss raises NeedResponse."""

    def __init__(self, model: str, store: ResponseStore, **kw):
        from models.base import ModelClient
        ModelClient.__init__(self, model, **kw)  # no network client
        self.client = None
        self.store = store

    def _generate_once(self, prompt, json_mode, logprobs, temperature, request_tag=None):
        kw = self.build_request(prompt, json_mode, logprobs, temperature, request_tag)
        h = request_hash(kw)
        if h not in self.store:
            raise NeedResponse(h, kw, "anthropic")
        from anthropic.types import Message
        return self.to_generation(Message.model_validate(self.store.bodies[h]))


def make_batch_client(model: str, store: ResponseStore, **kw):
    if provider_of(model) == "anthropic":
        return AnthropicBatchClient(model, store, **kw)
    return BatchClient(model, store, **kw)


def state_path(model: str) -> Path:
    return STATE_DIR / f"{cachepaths.safe(model)}.json"


def load_state(model: str) -> dict:
    p = state_path(model)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"batches": [], "attempts": {}}


def save_state(model: str, st: dict) -> None:
    p = state_path(model)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1), encoding="utf-8")
    tmp.replace(p)


def order_methods(names: list[str]) -> list[str]:
    for m in names:
        if m in NOT_BATCHABLE and not m.startswith("llm_judge_by_"):  # judge_by: checked in call_model_for
            raise SystemExit(f"{m} calls another provider; run it with harness.run after the batches finish.")
    return list(names)


def plan_round(model, cells, n, seed, store, max_tokens=1024, log=print, provider="openai", method_args=()):
    """Run every unfinished item of every (task, method) cell against the store.
    Finished items are written to the cache. Returns (pending {hash: request kw}, stats).
    `model` is the answering model; `store`/`provider` belong to the model that receives the calls
    (the judge, for llm_judge_by_<x>)."""
    pending: dict[str, dict] = {}
    stats = {"written": 0, "waiting": 0, "blocked": 0, "errors": 0,
             "cells_total": 0, "cells_done": 0, "items_total": 0, "items_done": 0}
    for task_name, method_name in cells:
        a = run.parse_args(["--task", task_name, "--method", method_name, "--model", model,
                            "--n", str(n), "--seed", str(seed), "--max-output-tokens", str(max_tokens),
                            *method_args])
        task, method, _ = run.build(a)
        items = task.load_items(a.n, a.seed)
        tv = task.variant
        cache = run.load_cache_for(a.task, a.method, a.model)
        key = lambda it: run.cache_key(tv, a.method, a.model, it.id, method.prompt_version)  # noqa: E731
        todo = [it for it in items if key(it) not in cache]
        prior = {}
        if method.reuses_answers_from:
            prior, _ = run.load_prior(method, task, a.task, tv, a.model, items)
        client = make_batch_client(model, store, temperature=a.temperature, max_output_tokens=a.max_output_tokens)
        if method.needs_logprobs and not client.supports_logprobs:
            raise SystemExit(f"{method_name} needs logprobs, which {model} does not expose")
        judge = getattr(method, "judge_model", None)
        if judge and judge != model:  # same kwargs as LLMJudge.judge_client builds for the sync path
            method._judge_client = make_batch_client(judge, store, temperature=0.0,
                                                     max_output_tokens=client.max_output_tokens)
        cache_file = cachepaths.cache_path(a.task, a.method, a.model, run.CACHE_DIR)
        n_new = 0
        for it in todo:
            if method.reuses_answers_from and it.id not in prior:
                stats["blocked"] += 1  # stage ordering: its verbalized_numeric answer is not cached yet
                continue
            try:
                r = method.run(it, task, client)
            except NeedResponse as e:
                if e.provider != provider:  # e.g. a judge_by item missing its cached answer
                    stats["errors"] += 1
                    log(f"  ! {task_name}/{method_name} item {it.id}: needs a {e.provider} call, "
                        f"this run batches {provider}")
                    continue
                pending[e.hash] = e.kw
                pending.update(dict(e.more))
                stats["waiting"] += 1
                continue
            except Exception as e:  # noqa: BLE001
                stats["errors"] += 1
                log(f"  ! {task_name}/{method_name} item {it.id}: {type(e).__name__}: {str(e)[:200]}")
                continue
            desc = {**client.describe(), "via": f"{provider}-batch"}
            rec = run.build_record(a.task, tv, a.method, a.model, method, task, it, r, desc)
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            with cache_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_new += 1
        stats["written"] += n_new
        stats["cells_total"] += 1
        stats["cells_done"] += int(len(todo) == n_new)
        stats["items_total"] += len(items)
        stats["items_done"] += len(items) - len(todo) + n_new
        log(f"  {task_name}/{method_name}: {len(items) - len(todo)} cached, {n_new} completed from store, "
            f"{len(todo) - n_new} not finished")
    log(f"  PROGRESS: cells complete {stats['cells_done']}/{stats['cells_total']}, "
        f"items complete {stats['items_done']:,}/{stats['items_total']:,}")
    return pending, stats


def estimate_usd(model: str, pending: dict[str, dict], batch: bool = True) -> float | None:
    p = pricing.price_for(model)
    if p is None:
        return None
    chars = sum(len(json.dumps(kw["messages"], ensure_ascii=False)) for kw in pending.values())
    usd = (chars / 3.5 * p[0] + len(pending) * OUT_TOKENS_GUESS * p[1]) / 1e6
    return usd * (pricing.BATCH_DISCOUNT if batch else 1.0)


def jsonl_chunks(pending: dict[str, dict], chunk: int):
    items = list(pending.items())
    for i in range(0, len(items), chunk):
        lines = [json.dumps({"custom_id": h, "method": "POST", "url": "/v1/chat/completions", "body": kw},
                            ensure_ascii=False) for h, kw in items[i:i + chunk]]
        yield [h for h, _ in items[i:i + chunk]], "\n".join(lines) + "\n"


def token_limit_hit(obj) -> bool:
    errs = getattr(obj, "errors", None)
    data = getattr(errs, "data", None) or []
    return any(getattr(e, "code", "") == "token_limit_exceeded" for e in data)


def submit(client, model: str, st: dict, pending: dict[str, dict], rnd: int, chunk: int, log=print,
           sleep=time.sleep) -> int:
    n_ok = 0  # batches accepted this pass (returned)
    """One batch per chunk. After each create, wait for validation: if the batch fails with
    token_limit_exceeded (enqueued-token cap across active batches), stop submitting; the remaining
    requests are re-planned once the active batches finish (poll_and_ingest ignores that failure)."""
    for hashes, payload in jsonl_chunks(pending, chunk):
        f = client.files.create(file=("batch_input.jsonl", io.BytesIO(payload.encode("utf-8"))), purpose="batch")
        b = client.batches.create(input_file_id=f.id, endpoint="/v1/chat/completions", completion_window="24h")
        st["batches"].append({"id": b.id, "input_file_id": f.id, "round": rnd, "status": getattr(b, "status", "validating"),
                              "n_requests": len(hashes), "hashes": hashes, "ingested": False})
        save_state(model, st)  # right after create: an interruption must not lose the id
        log(f"  submitted batch {b.id}: {len(hashes)} requests (round {rnd})")
        for _ in range(24):  # up to ~2 min of validation
            obj = client.batches.retrieve(b.id)
            if obj.status != "validating":
                break
            sleep(5)
        if obj.status == "failed" and token_limit_hit(obj):
            log("  token limit hit: holding the remaining chunks until active batches finish")
            return n_ok
        n_ok += 1
    return n_ok


def poll_and_ingest(client, model: str, st: dict, store: ResponseStore, log=print) -> int:
    """Refresh every unfinished batch; ingest finished ones. Returns the number still active."""
    active = 0
    for b in st["batches"]:
        if b["ingested"]:
            continue
        obj = client.batches.retrieve(b["id"])
        b["status"] = obj.status
        if obj.status not in TERMINAL:
            active += 1
            rc = getattr(obj, "request_counts", None)
            b["done"] = getattr(rc, "completed", 0) or 0 if rc else 0  # for the progress line
            log(f"  batch {b['id']}: {obj.status}" + (f" ({rc.completed}/{rc.total} done, {rc.failed} failed)" if rc else ""))
            continue
        got = 0
        for fid in (getattr(obj, "output_file_id", None),):
            if not fid:
                continue
            for line in client.files.content(fid).text.splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                resp = rec.get("response") or {}
                if resp.get("status_code") == 200 and resp.get("body"):
                    store.add(rec["custom_id"], resp["body"])
                    got += 1
        if not token_limit_hit(obj):  # a queue-cap failure is not the requests' fault: no attempt counted
            for h in b["hashes"]:
                if h not in store:
                    st["attempts"][h] = st["attempts"].get(h, 0) + 1
        b["ingested"] = True
        if obj.status != "completed" or got < len(b["hashes"]):
            err = getattr(obj, "errors", None)
            log(f"  batch {b['id']}: {obj.status}, {got}/{len(b['hashes'])} responses ingested"
                + (f", errors: {str(err)[:300]}" if err else "") + " (missing ones are re-planned)")
        else:
            log(f"  batch {b['id']}: completed, {got} responses ingested")
        save_state(model, st)
    return active


def submit_anthropic(client, model: str, st: dict, pending: dict[str, dict], rnd: int, chunk: int, log=print,
                     sleep=time.sleep) -> int:
    """Anthropic Message Batches: one batch per chunk (API max 100,000 requests / 256 MB per batch).
    No enqueued-token validation step like OpenAI's; a rejected create raises."""
    items = list(pending.items())
    n_ok = 0
    for i in range(0, len(items), chunk):
        part = items[i:i + chunk]
        b = client.messages.batches.create(requests=[{"custom_id": h, "params": kw} for h, kw in part])
        st["batches"].append({"id": b.id, "round": rnd, "status": b.processing_status, "provider": "anthropic",
                              "n_requests": len(part), "hashes": [h for h, _ in part], "ingested": False})
        save_state(model, st)  # right after create: an interruption must not lose the id
        log(f"  submitted batch {b.id}: {len(part)} requests (round {rnd})")
        n_ok += 1
    return n_ok


def poll_and_ingest_anthropic(client, model: str, st: dict, store: ResponseStore, log=print) -> int:
    """Refresh every unfinished Anthropic batch; ingest ended ones. Returns the number still active."""
    active = 0
    for b in st["batches"]:
        if b["ingested"]:
            continue
        obj = client.messages.batches.retrieve(b["id"])
        b["status"] = obj.processing_status
        rc = obj.request_counts
        if obj.processing_status != "ended":
            active += 1
            done = rc.succeeded + rc.errored + rc.canceled + rc.expired
            b["done"] = done  # for the progress line
            log(f"  batch {b['id']}: {obj.processing_status} ({done}/{b['n_requests']} done, {rc.errored} errored)")
            continue
        got, first_err = 0, None
        for r in client.messages.batches.results(b["id"]):
            if r.result.type == "succeeded":
                store.add(r.custom_id, r.result.message.model_dump(mode="json"))
                got += 1
            elif first_err is None:
                first_err = f"{r.result.type}: {str(getattr(r.result, 'error', ''))[:300]}"
        for h in b["hashes"]:
            if h not in store:
                st["attempts"][h] = st["attempts"].get(h, 0) + 1
        b["ingested"] = True
        if got < len(b["hashes"]):
            log(f"  batch {b['id']}: ended, {got}/{len(b['hashes'])} responses ingested"
                + (f", first error: {first_err}" if first_err else "") + " (missing ones are re-planned)")
        else:
            log(f"  batch {b['id']}: ended, {got} responses ingested")
        save_state(model, st)
    return active


def drive(client, model, cells, n, seed, *, store, dry_run=False, chunk=10_000, poll_s=60, max_wait_s=7200,
          max_usd=5.0, max_tokens=1024, sleep=time.sleep, log=print, answer_model=None,
          provider="openai", method_args=()) -> int:
    """0 = all cells complete, 2 = stopped (waiting / dry run / cap), 1 = error.
    `model` = the model receiving the calls (state file, prices); `answer_model` = the answering model
    of the cells if different (llm_judge_by_<x>: model = the judge)."""
    poll = poll_and_ingest_anthropic if provider == "anthropic" else poll_and_ingest
    send = submit_anthropic if provider == "anthropic" else submit
    answer_model = answer_model or model
    st = load_state(model)
    t0 = time.monotonic()
    rnd = 1 + max((b["round"] for b in st["batches"]), default=0)
    while True:
        if client is not None:
            active = poll(client, model, st, store, log)
            if active:
                log(progress_line(st))
                if time.monotonic() - t0 > max_wait_s:
                    log(f"STILL RUNNING after {max_wait_s}s: {active} batch(es) active. Rerun the same command (or `status`) later.")
                    return 2
                sleep(poll_s)
                continue
        log(f"planning round {rnd}")
        pending, stats = plan_round(answer_model, cells, n, seed, store, max_tokens, log, provider, method_args)
        if not pending:
            if stats["blocked"] or stats["errors"]:
                log(f"STOPPED: nothing to submit but {stats['blocked']} held back, {stats['errors']} errored")
                return 1
            log("all cells complete; run harness.run for each cell (zero calls) to write the results rows")
            return 0
        stuck = [h for h in pending if st["attempts"].get(h, 0) >= MAX_ATTEMPTS]
        if stuck:
            log(f"STOPPED: {len(stuck)} request(s) failed {MAX_ATTEMPTS} times; see batch_state/ and OpenAI batch errors")
            return 1
        est = estimate_usd(model, pending)
        log(f"round {rnd}: {len(pending)} requests, estimated ${est if est is None else round(est, 4)} at Batch price "
            f"(~${None if est is None else round(est * 2, 4)} sync); held back for later stages: {stats['blocked']}")
        if dry_run:
            return 2
        if est is not None and est > max_usd:
            log(f"STOPPED: estimate ${est:.2f} > --max-usd {max_usd}. Raise --max-usd to proceed.")
            return 2
        if send(client, model, st, pending, rnd, chunk, log, sleep) == 0 and chunk > 100:
            chunk = max(100, chunk // 2)  # even the first chunk exceeded the queue cap: smaller files
            log(f"  chunk size lowered to {chunk}")
        accepted = sum(b["n_requests"] for b in st["batches"] if b["round"] == rnd and b.get("status") != "failed")
        st["waiting"] = max(0, len(pending) - accepted)
        log(f"  submitted {accepted:,} of {len(pending):,} requests this round; "
            f"{st['waiting']:,} waiting for queue space (sent in a later round)")
        rnd += 1


def progress_line(st: dict) -> str:
    """Overall status of the latest round: batches finished, requests done, requests not yet submitted."""
    if not st["batches"]:
        return "  PROGRESS: no batches yet"
    last = max(b["round"] for b in st["batches"])
    bs = [b for b in st["batches"] if b["round"] == last and b.get("status") != "failed"]
    total = sum(b["n_requests"] for b in bs)
    done = sum(b["n_requests"] if b["ingested"] else b.get("done", 0) for b in bs)
    fin = sum(b["ingested"] for b in bs)
    return (f"  PROGRESS: round {last}: {fin}/{len(bs)} batches finished, {done:,}/{total:,} requests done"
            f" ({100 * done / max(total, 1):.0f}%); {st.get('waiting', 0):,} more waiting to be submitted")


def main(argv=None) -> int:
    load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["run", "status"])
    p.add_argument("--model", default="gpt-4.1")
    p.add_argument("--tasks", nargs="+", default=["sst2"])
    p.add_argument("--methods", nargs="+", default=["token_logprobs", "single_call", "verbalized_numeric",
                                                    "p_true_bc", "llm_judge", "adversarial"])
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--chunk", type=int, default=10_000, help="requests per batch file (OpenAI max 50,000)")
    p.add_argument("--poll-s", type=int, default=60)
    p.add_argument("--max-wait-s", type=int, default=7200, help="stop waiting after this long (batches keep running)")
    p.add_argument("--max-usd", type=float, default=5.0, help="refuse to submit a round estimated above this")
    p.add_argument("--samples", type=int, default=None, help="self_consistency: samples per item (run.py default 5)")
    p.add_argument("--sample-temperature", type=float, default=None,
                   help="self_consistency: sampling temperature (run.py default 1.0)")
    a = p.parse_args(argv)
    method_args = ([] if a.samples is None else ["--samples", str(a.samples)]) + \
                  ([] if a.sample_temperature is None else ["--sample-temperature", str(a.sample_temperature)])

    def log(*parts):  # timestamped console lines (local time)
        print(time.strftime("%H:%M:%S"), *parts, flush=True)

    methods = order_methods(a.methods)
    call_models = {call_model_for(m, a.model) for m in methods}
    if len(call_models) != 1:
        raise SystemExit(f"methods send calls to several models {sorted(call_models)}; run them separately")
    call_model = call_models.pop()
    provider = provider_of(call_model)
    if provider is None:
        raise SystemExit("the Batch API tool supports OpenAI and Anthropic models only")
    cells = [(t, m) for t in a.tasks for m in methods]
    store = ResponseStore(STATE_DIR / f"{cachepaths.safe(call_model)}__responses.jsonl")
    client = None
    if not (a.cmd == "run" and a.dry_run):
        if provider == "anthropic":
            import anthropic
            client = anthropic.Anthropic()
        else:
            from openai import OpenAI
            client = OpenAI()
    if a.cmd == "status":
        st = load_state(call_model)
        (poll_and_ingest_anthropic if provider == "anthropic" else poll_and_ingest)(client, call_model, st, store, log)
        log(f"{sum(b['ingested'] for b in st['batches'])}/{len(st['batches'])} batches ingested, "
            f"{len(store.bodies)} responses stored")
        return 0
    return drive(client, call_model, cells, a.n, a.seed, store=store, dry_run=a.dry_run, chunk=a.chunk,
                 poll_s=a.poll_s, max_wait_s=a.max_wait_s, max_usd=a.max_usd, answer_model=a.model,
                 provider=provider, log=log, method_args=method_args)


if __name__ == "__main__":
    sys.exit(main())

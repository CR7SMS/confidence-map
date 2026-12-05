"""Run one cell of the matrix: (task, confidence method, model) on n items.

    python -m harness.run --task banking77 --method verbalized_numeric \
        --model gemini-flash-lite-latest --n 200 --seed 0

Every finished item is appended to cache/<task>/<task>__<method>__<model>.jsonl (harness/cachepaths.py),
keyed by (task, method, model, item_id, prompt_version). Rerunning the same
command skips finished items, so a run interrupted by a quota limit resumes
where it stopped. Results are upserted (by run_id) into
results/predictions.parquet and results/runs.csv (harness/store.py);
--report also renders report.md + plots to results/_scratch/<run_id>/.
--workers N runs N items concurrently (thread pool, any model; default 1 = sequential); --rpm stays global.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from harness import cachepaths, metrics, pricing, store
from harness.report import render_run
from methods import METHODS, get_method
from methods.base import norm
from models import QuotaExhausted, get_client
from tasks import TASKS, get_task

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "cache"
MAX_CONSECUTIVE_ERRORS = 5


safe = cachepaths.safe


def cache_key(task: str, method: str, model: str, item_id: str, prompt_version: str) -> str:
    return "|".join([task, method, model, item_id, prompt_version])


def load_cache(path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    out[rec["key"]] = rec  # last write wins
    return out


def load_cache_for(task: str, method: str, model: str) -> dict[str, dict]:
    """Records for one (task, method, model): the old flat file (if a stray one is still
    there) then the per-task file, so the new location wins on duplicate keys."""
    out: dict[str, dict] = {}
    for p in cachepaths.read_paths(task, method, model, CACHE_DIR):
        out.update(load_cache(p))
    return out


INVALID_ANSWER_PREFIX = "answer not a valid option"


def metrics_fmt(v) -> str:
    return "n/a" if v is None else f"{v:.3f}"


def method_prompt_probe(method, task, item) -> str:
    """The method's (first) prompt for one item, for cost estimates only."""
    for attr in ("build_prompt", "answer_prompt"):
        if hasattr(method, attr):
            return getattr(method, attr)(item, task)
    return task.build_prompt(item)


def regrade(rec: dict, task, item) -> dict:
    """Re-normalize and re-grade a cached record from its raw answer, so fixes
    to normalize_answer()/grade() apply without new API calls."""
    rec = dict(rec)
    rec["answer"] = norm(task, rec.get("raw_answer"), item)
    rec["correct"] = task.grade(rec["answer"], item)
    errs = [e for e in rec.get("parse_errors", []) if not e.startswith(INVALID_ANSWER_PREFIX)]
    if rec.get("raw_answer") is not None and rec["answer"] is None:
        errs.append(f"{INVALID_ANSWER_PREFIX}: {str(rec['raw_answer'])[:80]!r}")
    rec["parse_errors"], rec["parse_ok"] = errs, not errs
    return rec


def run_metrics(records: list[dict], task) -> dict:
    """compute_all() over the run's scoring units. For most tasks a unit is an
    item. Structured tasks (task.structured: extraction fields, tool calls)
    score each unit separately: the headline metrics are over units, `cost`
    stays per item, and `item_level` holds the per-item ("all units correct",
    confidence = product of the unit confidences) metrics."""
    if not getattr(task, "structured", False):
        return metrics.compute_all(records)
    units = [u for r in records for u in task.units(r)]
    m = metrics.compute_all(units)
    m["cost"] = metrics.cost_summary([r["usage"] for r in records])
    m["unit"] = task.unit
    m["n_items"] = len(records)
    d = metrics.compute_all(records)
    m["item_level"] = {k: d[k] for k in ("accuracy", "auroc", "ece", "brier", "mean_confidence",
                                         "coverage_at_precision", "n_with_confidence")}
    return m


def load_prior(method, task, task_name: str, tv: str, model: str, items) -> tuple[dict, object]:
    """Load the cached answers a re-using method builds on (reuses_answers_from) and hand them to
    method.prepare(). Returns ({item_id: record}, source method)."""
    src = get_method(method.reuses_answers_from)
    src.bind_task(task)  # the source's prompt_version for this task
    src_cache = load_cache_for(task_name, src.name, model)
    prior = {it.id: src_cache[k] for it in items
             if (k := cache_key(tv, src.name, model, it.id, src.prompt_version)) in src_cache}
    method.prepare(prior)
    return prior, src


def build_record(task_name: str, tv: str, method_name: str, model: str, method, task, it, r,
                 client_desc: dict) -> dict:
    """The cache record for one finished item (also used by harness/batch.py)."""
    return {
        "key": cache_key(tv, method_name, model, it.id, method.prompt_version),
        "task": task_name, "task_variant": tv, "method": method_name, "model": model,
        "item_id": it.id, "prompt_version": method.prompt_version,
        "input": it.input, "gold": it.gold,
        "answer": r.answer, "raw_answer": r.raw_answer, "confidence": r.confidence,
        "correct": task.grade(r.answer, it),
        "parse_ok": r.parse_ok, "parse_errors": r.parse_errors,
        "raw": r.raw, "usage": r.usage,
        "extra": {**r.extra, **({"item": im} if (im := task.record_meta(it)) else {})},
        "client": client_desc,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="banking77", choices=sorted(TASKS))
    p.add_argument("--method", default="verbalized_numeric", choices=sorted(METHODS))
    p.add_argument("--model", default="gemini-flash-lite-latest")
    p.add_argument("--n", type=int, default=200, help="number of items (seeded sample)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--temperature", type=float, default=0.0,
                   help="ignored for OpenAI reasoning models (gpt-5.x)")
    p.add_argument("--max-output-tokens", type=int, default=1024)
    p.add_argument("--rpm", type=float, default=None,
                   help="client-side requests/minute cap (default: 14 for gemini, none otherwise)")
    p.add_argument("--report-only", action="store_true", help="no API calls; rebuild the run's rows from cache")
    p.add_argument("--report", action="store_true",
                   help="also render report.md + plots to results/_scratch/<run_id>/ (see harness.report)")
    p.add_argument("--k", type=int, default=None,
                   help="intent tasks: number of labels (label-subsampled variant); default = all labels")
    p.add_argument("--subset", type=int, default=0, help="intent tasks: which random label subset of size k")
    p.add_argument("--selection", default="random", choices=["random", "easy", "hard"],
                   help="intent tasks with --k: random label subset (Matrix 2) or a frozen easy/hard "
                        "subset from tasks/label_sets/<task>.json (Matrix 3, see analysis/label_sets.py)")
    p.add_argument("--ab-order", default="seeded", choices=["seeded", "flipped"],
                   help="rewardbench: A/B order (flipped = every pair swapped, variant rewardbench-flip)")
    p.add_argument("--samples", type=int, default=5, help="self_consistency: samples per item")
    p.add_argument("--sample-temperature", type=float, default=1.0, help="self_consistency: sampling temperature")
    p.add_argument("--judge-model", default=None,
                   help="llm_judge: model that rates the agent's answer (default: same as --model)")
    p.add_argument("--workers", type=int, default=1,
                   help="concurrent items (thread pool); 1 = sequential (default)")
    p.add_argument("--budget-usd", type=float, default=5.0,
                   help="stop before paid spend over ALL cached runs (pricing.py) exceeds this")
    return p.parse_args(argv)


def build(a):
    task_opts = {} if a.k is None and a.subset == 0 else {"k": a.k, "subset": a.subset}
    if a.selection != "random":
        task_opts["selection"] = a.selection
    if a.ab_order != "seeded":
        task_opts["ab_order"] = a.ab_order
    task = get_task(a.task, **task_opts)
    if a.method == "llm_judge":
        # judge = agent model -> judge_model None (prompt_version "v1"); the run
        # config always records the judge actually used
        judge = a.judge_model or a.model
        method = get_method(a.method, judge_model=None if judge == a.model else judge)
        method.bind_task(task)
        return task, method, {"judge_model": judge}
    if a.method == "llm_judge_x" or a.method.startswith("llm_judge_by_"):
        # fixed cross-model judge (methods/llm_judge.py CROSS_JUDGE_MODEL / JUDGE_BY_MODELS)
        method = get_method(a.method)
        method.bind_task(task)
        return task, method, {"judge_model": method.judge_model}
    if a.method in ("adversarial_x", "adversarial_xc"):
        # fixed cross-model critic (methods/adversarial_x.py); adversarial_x also re-rates with it
        method = get_method(a.method)
        method.bind_task(task)
        return task, method, {"critic_model": method.critic_model,
                              "rerater_model": method.critic_model if method.critic_rerates else a.model}
    method_opts = ({"n_samples": a.samples, "temperature": a.sample_temperature}
                   if a.method == "self_consistency" else {})
    method = get_method(a.method, **method_opts)
    method.bind_task(task)  # may set a task-specific prompt_version / answer source (methods/base.py)
    return task, method, method_opts


def run_concurrent(a, tv, method, task, client, todo, cache, f, spent) -> tuple[str | None, int]:
    """Run `todo` on a thread pool of a.workers. The main thread is the only writer: it takes each finished
    item, appends one whole line to the cache file `f`, and updates spend / error counters, so cache lines
    never interleave. New items are submitted only while the budget, error and quota guards allow, and at
    most `workers` are in flight. Returns (stopped_reason, n_errors)."""
    stopped_reason, n_errors, consecutive, done = None, 0, 0, 0
    pending: dict = {}  # future -> item
    it_iter = iter(todo)
    pool = ThreadPoolExecutor(max_workers=a.workers)

    def handle(fut, it):
        nonlocal stopped_reason, n_errors, consecutive, done, spent
        try:
            r = fut.result()
        except QuotaExhausted as e:
            stopped_reason = stopped_reason or f"quota/rate limit: {str(e)[:2000]}"
            return
        except Exception as e:  # noqa: BLE001 - log, skip, keep going
            n_errors += 1
            consecutive += 1
            print(f"  ! item {it.id}: {type(e).__name__}: {str(e)[:200]}")
            if consecutive >= MAX_CONSECUTIVE_ERRORS:
                stopped_reason = stopped_reason or f"{consecutive} consecutive errors, last: {str(e)[:300]}"
            return
        consecutive = 0
        rec = build_record(a.task, tv, a.method, a.model, method, task, it, r, client.describe())
        spent += pricing.usage_cost(a.model, r.usage) or 0.0
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        f.flush()
        cache[rec["key"]] = rec
        done += 1
        conf = "None" if r.confidence is None else f"{r.confidence:.2f}"
        print(f"  {done}/{len(todo)} item {it.id}: {'OK ' if rec['correct'] else 'BAD'} "
              f"conf={conf} pred={r.answer} gold={it.gold}"
              + ("" if r.parse_ok else f"  parse: {r.parse_errors}"))

    try:
        exhausted = False
        while True:
            while not exhausted and stopped_reason is None and len(pending) < a.workers:
                if spent >= a.budget_usd:
                    stopped_reason = f"paid-spend budget reached (${spent:.3f} >= ${a.budget_usd:.2f})"
                    break
                it = next(it_iter, None)
                if it is None:
                    exhausted = True
                    break
                pending[pool.submit(method.run, it, task, client)] = it
            if not pending:
                break
            finished, _ = wait(list(pending), return_when=FIRST_COMPLETED)
            for fut in finished:
                handle(fut, pending.pop(fut))
    except KeyboardInterrupt:
        stopped_reason = "interrupted (Ctrl+C); in-flight items abandoned, not cached"
        for fut in pending:
            fut.cancel()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return stopped_reason, n_errors


def main(argv=None) -> int:
    load_dotenv(ROOT / ".env")
    a = parse_args(argv)
    task, method, method_opts = build(a)
    items = task.load_items(a.n, a.seed)
    tv = task.variant  # e.g. "banking77" or "banking77-k5-s0"
    run_id = safe(f"{tv}__{a.method}__{a.model}__{method.prompt_version}__n{a.n}_seed{a.seed}")
    # one cache file per (base task, method, model); keys carry the variant
    cache_file = cachepaths.cache_path(a.task, a.method, a.model, CACHE_DIR)  # writes go here
    cache = load_cache_for(a.task, a.method, a.model)
    key = lambda it: cache_key(tv, a.method, a.model, it.id, method.prompt_version)  # noqa: E731
    todo = [it for it in items if key(it) not in cache]
    print(f"[{run_id}] {len(items)} items, {len(items) - len(todo)} cached, {len(todo)} to run")

    if method.reuses_answers_from:
        prior, src = load_prior(method, task, a.task, tv, a.model, items)
        print(f"  re-using {len(prior)}/{len(items)} cached answers from {src.name}")

    price = pricing.price_for(a.model)
    if todo and not a.report_only and price is None and "/" in a.model:
        # An unpriced hosted model would count as $0 and slip past --budget-usd.
        print(f"ERROR: no price for {a.model}. Add it to PRICES in harness/pricing.py first.")
        return 1
    spent = pricing.total_paid_spend(CACHE_DIR)
    if todo and not a.report_only and price and any(price):
        n_calls = len(todo) * (method_opts.get("n_samples") or method.est_calls_per_item
                               or (2 if method.reuses_answers_from else 1))
        est_in = n_calls * len(method_prompt_probe(method, task, items[0])) / 3.5  # ~chars per token
        est = (est_in * price[0] + n_calls * 30 * price[1]) / 1e6
        print(f"  paid model: estimated cost of this run ~${est:.3f} ({n_calls} calls); "
              f"spent so far over all cached runs ${spent:.3f}; budget ${a.budget_usd:.2f}")

    stopped_reason = None
    n_errors = 0
    if todo and not a.report_only:
        rpm = a.rpm if a.rpm is not None else (14 if a.model.startswith("gemini") else 0)
        client = get_client(a.model, temperature=a.temperature, max_output_tokens=a.max_output_tokens,
                            min_interval_s=(60 / rpm if rpm else 0.0))
        if method.needs_logprobs and not client.supports_logprobs:
            print(f"ERROR: {a.method} needs token logprobs, which {a.model} does not expose. "
                  "Use e.g. --model gpt-4.1-mini (see methods/token_logprobs.py).")
            return 1
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        consecutive = 0
        if a.workers > 1:
            with cache_file.open("a", encoding="utf-8") as f:
                stopped_reason, n_errors = run_concurrent(
                    a, tv, method, task, client, todo, cache, f, spent)
        else:
          with cache_file.open("a", encoding="utf-8") as f:
            for i, it in enumerate(todo, 1):
                if spent >= a.budget_usd:
                    stopped_reason = f"paid-spend budget reached (${spent:.3f} >= ${a.budget_usd:.2f})"
                    break
                try:
                    r = method.run(it, task, client)
                except QuotaExhausted as e:
                    stopped_reason = f"quota/rate limit: {str(e)[:2000]}"
                    break
                except Exception as e:  # noqa: BLE001 - log, skip, keep going
                    n_errors += 1
                    consecutive += 1
                    print(f"  ! item {it.id}: {type(e).__name__}: {str(e)[:200]}")
                    if consecutive >= MAX_CONSECUTIVE_ERRORS:
                        stopped_reason = f"{consecutive} consecutive errors, last: {str(e)[:300]}"
                        break
                    continue
                consecutive = 0
                rec = build_record(a.task, tv, a.method, a.model, method, task, it, r, client.describe())
                spent += pricing.usage_cost(a.model, r.usage) or 0.0
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                cache[rec["key"]] = rec
                conf = "None" if r.confidence is None else f"{r.confidence:.2f}"
                print(f"  {i}/{len(todo)} item {it.id}: {'OK ' if rec['correct'] else 'BAD'} "
                      f"conf={conf} pred={r.answer} gold={it.gold}"
                      + ("" if r.parse_ok else f"  parse: {r.parse_errors}"))

    records = [regrade(cache[key(it)], task, it) for it in items if key(it) in cache]
    complete = len(records) == len(items)
    if not records:
        print("No finished items yet; nothing to report.")
    else:
        m = run_metrics(records, task)
        run_usd = [pricing.usage_cost(a.model, r["usage"]) for r in records]
        meta = {
            "run_id": run_id, "task": a.task, "agent_type": task.agent_type, "method": a.method,
            "model": a.model, "prompt_version": method.prompt_version, "seed": a.seed,
            "n_requested": len(items), "complete": complete, "temperature": a.temperature,
            "method_options": method_opts, **task.task_meta(),
            "model_versions": sorted({str(r["usage"].get("model_version")) for r in records}),
            "usd": None if any(u is None for u in run_usd) else round(sum(run_usd), 4),
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        store.save_run(meta, m, records)
        cov95 = m["coverage_at_precision"][0]
        if "item_level" in m:
            print(f"  per {m['unit']}: {m['n']} units; per item: all-correct={m['item_level']['accuracy']:.3f} "
                  f"auroc={m['item_level']['auroc']}")
        print(f"\n[{run_id}] {len(records)}/{len(items)} items | acc={m['accuracy']:.3f} "
              f"auroc={m['auroc'] if m['auroc'] is None else round(m['auroc'], 3)} "
              f"ece={metrics_fmt(m['ece'])} brier={metrics_fmt(m['brier'])} cov@95={cov95['coverage']:.3f} "
              f"parse_fail={m['n_parse_failures']} invalid={m['n_invalid_answer']}")
        print(f"Saved to {store.RESULTS_DIR / store.PREDICTIONS} and {store.RESULTS_DIR / store.RUNS}")
        if a.report:
            print(f"Report: {render_run(run_id) / 'report.md'}")
        else:
            print(f"Report: python -m harness.report {run_id}")

    if n_errors:
        print(f"{n_errors} item(s) errored and were not cached; rerun to retry them.")
    if not complete:
        cmd = " ".join(["python", "-m", "harness.run"] + (argv if argv is not None else sys.argv[1:]))
        print(f"\nINCOMPLETE: {len(records)}/{len(items)} items done."
              + (f" Stopped: {stopped_reason}" if stopped_reason else ""))
        print(f"Resume with:\n  {cmd}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

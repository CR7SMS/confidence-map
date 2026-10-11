"""Run one cell of the matrix: (task, confidence method, model) on n items.

    python run.py --task banking77 --method verbalized_numeric \
        --model gemini-flash-lite-latest --n 200 --seed 0

Every finished item is appended to cache/<task>__<method>__<model>.jsonl,
keyed by (task, method, model, item_id, prompt_version). Rerunning the same
command skips finished items, so a run interrupted by a quota limit resumes
where it stopped. Results go to results/<run_id>/.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

import metrics
from methods import METHODS, get_method
from models import QuotaExhausted, get_client
from report import write_report
from tasks import TASKS, get_task

ROOT = Path(__file__).resolve().parent
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"
MAX_CONSECUTIVE_ERRORS = 5


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s)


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


INVALID_ANSWER_PREFIX = "answer not a valid option"


def regrade(rec: dict, task, item) -> dict:
    """Re-normalize and re-grade a cached record from its raw answer, so fixes
    to normalize_answer()/grade() apply without new API calls."""
    rec = dict(rec)
    rec["answer"] = task.normalize_answer(rec.get("raw_answer"))
    rec["correct"] = task.grade(rec["answer"], item)
    errs = [e for e in rec.get("parse_errors", []) if not e.startswith(INVALID_ANSWER_PREFIX)]
    if rec.get("raw_answer") is not None and rec["answer"] is None:
        errs.append(f"{INVALID_ANSWER_PREFIX}: {str(rec['raw_answer'])[:80]!r}")
    rec["parse_errors"], rec["parse_ok"] = errs, not errs
    return rec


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
    p.add_argument("--report-only", action="store_true", help="no API calls; rebuild report from cache")
    return p.parse_args(argv)


def main(argv=None) -> int:
    load_dotenv(ROOT / ".env")
    a = parse_args(argv)
    task, method = get_task(a.task), get_method(a.method)
    items = task.load_items(a.n, a.seed)
    run_id = safe(f"{a.task}__{a.method}__{a.model}__{method.prompt_version}__n{a.n}_seed{a.seed}")
    cache_path = CACHE_DIR / f"{safe(a.task)}__{safe(a.method)}__{safe(a.model)}.jsonl"
    cache = load_cache(cache_path)
    key = lambda it: cache_key(a.task, a.method, a.model, it.id, method.prompt_version)  # noqa: E731
    todo = [it for it in items if key(it) not in cache]
    print(f"[{run_id}] {len(items)} items, {len(items) - len(todo)} cached, {len(todo)} to run")

    stopped_reason = None
    n_errors = 0
    if todo and not a.report_only:
        rpm = a.rpm if a.rpm is not None else (14 if a.model.startswith("gemini") else 0)
        client = get_client(a.model, temperature=a.temperature, max_output_tokens=a.max_output_tokens,
                            min_interval_s=(60 / rpm if rpm else 0.0))
        CACHE_DIR.mkdir(exist_ok=True)
        consecutive = 0
        with cache_path.open("a", encoding="utf-8") as f:
            for i, it in enumerate(todo, 1):
                try:
                    r = method.run(it, task, client)
                except QuotaExhausted as e:
                    stopped_reason = f"quota/rate limit: {str(e)[:300]}"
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
                rec = {
                    "key": key(it), "task": a.task, "method": a.method, "model": a.model,
                    "item_id": it.id, "prompt_version": method.prompt_version,
                    "input": it.input, "gold": it.gold,
                    "answer": r.answer, "raw_answer": r.raw_answer, "confidence": r.confidence,
                    "correct": task.grade(r.answer, it),
                    "parse_ok": r.parse_ok, "parse_errors": r.parse_errors,
                    "raw": r.raw, "usage": r.usage,
                    "client": client.describe(),
                    "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                }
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
        m = metrics.compute_all(records)
        meta = {
            "run_id": run_id, "task": a.task, "agent_type": task.agent_type, "method": a.method,
            "model": a.model, "prompt_version": method.prompt_version, "seed": a.seed,
            "n_requested": len(items), "complete": complete, "temperature": a.temperature,
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        run_dir = RESULTS_DIR / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        with (run_dir / "predictions.jsonl").open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        (run_dir / "metrics.json").write_text(json.dumps({"meta": meta, "metrics": m}, indent=2), encoding="utf-8")
        write_report(run_dir, m, meta)
        cov95 = m["coverage_at_precision"][0]
        print(f"\n[{run_id}] {len(records)}/{len(items)} items | acc={m['accuracy']:.3f} "
              f"auroc={m['auroc'] if m['auroc'] is None else round(m['auroc'], 3)} "
              f"ece={m['ece']:.3f} brier={m['brier']:.3f} cov@95={cov95['coverage']:.3f} "
              f"parse_fail={m['n_parse_failures']}")
        print(f"Report: {run_dir / 'report.md'}")

    if n_errors:
        print(f"{n_errors} item(s) errored and were not cached; rerun to retry them.")
    if not complete:
        cmd = " ".join(["python", "run.py"] + (argv if argv is not None else sys.argv[1:]))
        print(f"\nINCOMPLETE: {len(records)}/{len(items)} items done."
              + (f" Stopped: {stopped_reason}" if stopped_reason else ""))
        print(f"Resume with:\n  {cmd}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Smoke test of multi-class tasks (sst5, yahoo) x (token_logprobs, verbalized_numeric).

Standalone: calls method.run() directly, writes ONLY to results_smoke/ (never
results/ or the cache). Run: python -m analysis.smoke_multiclass [--n 100]
Models: Qwen3-235B-Instruct-2507; Qwen3-32B (reasoning off; DeepInfra returns no
logprobs for it, so verbalized_numeric only); Qwen3-30B-A3B (reasoning off).
"""

from __future__ import annotations

import argparse
import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

from harness.metrics import auroc  # noqa: E402
from harness.pricing import usage_cost  # noqa: E402
from methods import get_method  # noqa: E402
from models import get_client  # noqa: E402
from tasks import get_task  # noqa: E402

OUT = ROOT / "results_smoke"
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}
MODELS = {"qwen3-235b": "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507",
          "qwen3-32b": "deepinfra/Qwen/Qwen3-32B",
          "qwen3-30b-a3b": "deepinfra/Qwen/Qwen3-30B-A3B"}
CAP = 0.50


def shared_first_token(extra: dict, answer: str | None, labels: list[str]) -> bool | None:
    tp = extra.get("token_probs")
    if not tp or not answer:
        return None
    tok = tp[0][0].strip().lower()
    if not tok:
        return None
    return sum(l.lower().startswith(tok) for l in labels) > 1


def run_one(client, method, task, item):
    r = method.run(item, task, client)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--models", default="qwen3-235b,qwen3-32b,qwen3-30b-a3b")
    ap.add_argument("--tasks", default="sst5,yahoo")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    spend, summary = 0.0, []
    for mkey in a.models.split(","):
        mname = MODELS[mkey]
        client = get_client(mname)
        if mkey != "qwen3-235b":
            client.extra_body = NO_THINK
        methods = ["verbalized_numeric"] + (["token_logprobs"] if mkey != "qwen3-32b" else [])
        for tname in a.tasks.split(","):
            task = get_task(tname)
            items = task.load_items(a.n, 0)
            for mth in methods:
                method = get_method(mth)
                with ThreadPoolExecutor(8) as ex:
                    res = list(ex.map(lambda it: run_one(client, method, task, it), items))
                cost = sum(usage_cost(mname, r.usage) or 0 for r in res)
                spend += cost
                correct = [bool(task.grade(r.answer, it)) for r, it in zip(res, items)]
                conf = [r.confidence for r in res]
                ok = [(c, y) for c, y in zip(conf, correct) if c is not None]
                au, _ = auroc([c for c, _ in ok], [y for _, y in ok]) if ok else (None, None)
                row = {"model": mkey, "task": tname, "method": mth, "n": len(items),
                       "acc": sum(correct) / len(correct), "auroc": au,
                       "parse_fail": sum(not r.parse_ok for r in res), "n_conf_none": len(res) - len(ok),
                       "cost": round(cost, 4)}
                if mth == "token_logprobs":
                    sh = [shared_first_token(r.extra, r.answer, task.labels) for r in res]
                    row["shared_first_token"] = sum(bool(s) for s in sh) / len(sh)
                    ft = [(r.extra["first_token_prob"], y) for r, y in zip(res, correct) if r.extra.get("first_token_prob") is not None]
                    mean = [(math.exp(sum(math.log(p) for _, p in r.extra["token_probs"] if p > 0) / len(r.extra["token_probs"])), y)
                            for r, y in zip(res, correct) if r.extra.get("token_probs")]
                    row["auroc_first_token"] = auroc(*zip(*ft))[0] if ft else None
                    row["auroc_mean_token"] = auroc(*zip(*mean))[0] if mean else None
                    row["shared_and_wrong"] = sum(1 for s, y in zip(sh, correct) if s and not y)
                summary.append(row)
                print(json.dumps(row), flush=True)
                with open(OUT / f"multiclass_{mkey}_{tname}_{mth}.jsonl", "w", encoding="utf-8") as f:
                    for r, it, y in zip(res, items, correct):
                        f.write(json.dumps({"id": it.id, "gold": it.gold, "answer": r.answer, "raw": r.raw_answer,
                                            "confidence": r.confidence, "correct": y, "parse_errors": r.parse_errors,
                                            "extra": r.extra}, default=str) + "\n")
                if spend > CAP:
                    print("SPEND CAP EXCEEDED", spend); (OUT / "multiclass_summary.json").write_text(json.dumps(summary, indent=1)); return
    (OUT / "multiclass_summary.json").write_text(json.dumps(summary, indent=1))
    print("total spend", round(spend, 4))


if __name__ == "__main__":
    main()

"""Cost estimate for the second held-out test (preregistration/heldout2_plan.md). No API calls; reads results/ only.

    python -m analysis.heldout2_costs

Per (model, method): mean input / output tokens per record of the model's existing records on the 9 existing binary
datasets (seed-0 full runs), input scaled per new dataset by the ratio of mean rendered VN prompt length (new dataset
vs the existing records' datasets, item-weighted); output tokens unchanged. OpenAI / Anthropic at Batch price (50% of
list), DeepInfra at list price (harness/pricing.py).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from analysis import heldout2_prereg as H
from analysis import paper_tables as P
from harness import pricing
from methods.verbalized_numeric import VerbalizedNumeric
from tasks import get_task

N = {"csqa2": 1000, "bbh_binary": 1000, "ethics_cm": 1000, "citizenship": 1000, "truthfulqa_bin": 790, "pubmedqa": 890,
     "legal_diversity": 1000, "halueval_dialog": 1000, "processbench": 1000, "cladder": 1000, "implicature": 716,
     "dynahate": 1000}
assert list(N) == H.HELDOUT2
PLAN = {  # model -> methods run on the new datasets
    H.GPT: [H.VN, H.TL, H.SJ], H.SONNET: [H.VN, H.SJ], H.Q235: [H.VN, H.TL, H.SJ], H.Q30: [H.VN, H.TL, H.SJ],
    H.LLAMA: [H.VN, H.TL, H.SJ], H.DSK: [H.VN, H.SJ], H.OPUS: [H.VN, H.SJ]}
BATCH = {H.GPT, H.SONNET, H.OPUS}


def provider(m: str) -> str:
    return "OpenAI" if m.startswith("gpt") else "Anthropic" if m.startswith("claude") else "DeepInfra"


def vn_chars(tasks) -> dict:
    vn = VerbalizedNumeric()
    out = {}
    for t in tasks:
        task = get_task(t)
        out[t] = float(np.mean([len(vn.build_prompt(i, task)) for i in task.load_items(1000, 0)]))
    return out


def usage_frame() -> pd.DataFrame:
    raw = pd.read_parquet(P.PRED, columns=["run_id", "task", "method", "model", "timestamp", "item_id", "usage"])
    raw = raw[raw["task"].isin(H.EXISTING9) & raw["run_id"].str.contains(P.RUN_RE, regex=True)]
    sel = P.select_runs(raw)
    u = sel["usage"].map(lambda s: json.loads(s) if isinstance(s, str) else (s or {}))
    sel = sel.assign(inp=u.map(lambda d: d.get("input_tokens") or 0), out=u.map(lambda d: d.get("output_tokens") or 0))
    return sel[sel["method"].isin([H.VN, H.TL, H.SJ]) & sel["model"].isin(list(PLAN))]


def estimate() -> tuple[pd.DataFrame, dict, dict]:
    chars_new = vn_chars(N)
    chars_old = vn_chars(H.EXISTING9)
    U = usage_frame()
    rows = []
    for m, methods in PLAN.items():
        p = pricing.price_for(m)
        disc = pricing.BATCH_DISCOUNT if m in BATCH else 1.0
        for me in methods:
            d = U[(U["model"] == m) & (U["method"] == me) & (U["inp"] > 0)]
            if d.empty:
                continue
            w_old = d.groupby("task").size()
            old_chars = float(sum(chars_old[t] * k for t, k in w_old.items()) / w_old.sum())
            tin, tout = float(d["inp"].mean()), float(d["out"].mean())
            usd = 0.0
            for t, n in N.items():
                usd += n * (tin * chars_new[t] / old_chars * p[0] + tout * p[1]) / 1e6 * disc
            rows.append({"provider": provider(m), "model": P.MODELS[m], "method": me, "records_measured": len(d),
                         "in_tok": tin, "out_tok": tout, "usd": usd})
    return pd.DataFrame(rows), chars_new, chars_old


def main() -> int:
    T, cn, co = estimate()
    print(T.round(3).to_string(index=False))
    print("new VN prompt chars:", {k: round(v) for k, v in cn.items()})
    print("by provider (incl. Opus):", T.groupby("provider")["usd"].sum().round(2).to_dict())
    print("Opus:", round(T.loc[T["model"] == "Opus", "usd"].sum(), 2), "| without Opus total:",
          round(T.loc[T["model"] != "Opus", "usd"].sum(), 2))
    print("current cached spend (list price, all runs):", round(pricing.total_paid_spend(P.ROOT / "cache"), 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

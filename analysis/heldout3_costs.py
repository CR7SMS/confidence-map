"""Cost estimate for the third held-out test (preregistration/heldout3_plan.md). No API calls; reads results/ only.

    python -m analysis.heldout3_costs

As analysis/heldout2_costs.py, with the usage basis widened to all 21 datasets already run (the 9 existing + test 2's
12, whose prompts are closer in length to the new ones): per (model, method), mean input / output tokens per record of
the model's seed-0 full-run records on those datasets; input scaled per new dataset by the ratio of its mean rendered
VN prompt length to the item-weighted mean of the basis datasets; output tokens unchanged. OpenAI / Anthropic at Batch
price (50% of list), DeepInfra at list price (harness/pricing.py). Also prints test 2's estimate-vs-measured spend as
a calibration of the method.
"""

from __future__ import annotations

import json

import pandas as pd

from analysis import heldout2_costs as C2
from analysis import heldout2_prereg as H2
from analysis import heldout3_power as W3
from analysis import heldout3_prereg as H3
from analysis import paper_tables as P
from harness import pricing

N = dict(W3.N_PLAN)
assert list(N) == H3.HELDOUT3
PLAN = {m: v for m, v in C2.PLAN.items() if m != H2.OPUS}    # 6 models, no Opus
BASIS = H2.EXISTING9 + H2.HELDOUT2
TEST2_ESTIMATE = 41.47       # preregistration/heldout2_plan.md section 3 (no Opus)


def usage_frame(tasks=BASIS) -> pd.DataFrame:
    raw = pd.read_parquet(P.PRED, columns=["run_id", "task", "method", "model", "timestamp", "item_id", "usage"])
    raw = raw[raw["task"].isin(tasks) & raw["run_id"].str.contains(P.RUN_RE, regex=True)]
    sel = P.select_runs(raw)
    u = sel["usage"].map(lambda s: json.loads(s) if isinstance(s, str) else (s or {}))
    sel = sel.assign(inp=u.map(lambda d: d.get("input_tokens") or 0), out=u.map(lambda d: d.get("output_tokens") or 0))
    return sel[sel["method"].isin([H2.VN, H2.TL, H2.SJ]) & sel["model"].isin(list(PLAN))]


def estimate() -> tuple[pd.DataFrame, dict, dict]:
    chars_new = C2.vn_chars(N)
    chars_old = C2.vn_chars(BASIS)
    U = usage_frame()
    rows = []
    for m, methods in PLAN.items():
        p = pricing.price_for(m)
        disc = pricing.BATCH_DISCOUNT if m in C2.BATCH else 1.0
        for me in methods:
            d = U[(U["model"] == m) & (U["method"] == me) & (U["inp"] > 0)]
            if d.empty:
                continue
            w_old = d.groupby("task").size()
            old_chars = float(sum(chars_old[t] * k for t, k in w_old.items()) / w_old.sum())
            tin, tout = float(d["inp"].mean()), float(d["out"].mean())
            usd = sum(n * (tin * chars_new[t] / old_chars * p[0] + tout * p[1]) / 1e6 * disc for t, n in N.items())
            rows.append({"provider": C2.provider(m), "model": P.MODELS[m], "method": me, "records_measured": len(d),
                         "in_tok": tin, "out_tok": tout, "usd": usd})
    return pd.DataFrame(rows), chars_new, chars_old


def test2_measured() -> pd.DataFrame:
    """Measured spend of test 2's runs (its 12 datasets, the 6 models, VN/TL/SJ), billed price (batch for
    OpenAI / Anthropic), from the result rows' usage."""
    U = usage_frame(H2.HELDOUT2)
    out = []
    for (m, me), d in U.groupby(["model", "method"]):
        p = pricing.price_for(m)
        disc = pricing.BATCH_DISCOUNT if m in C2.BATCH else 1.0
        out.append({"provider": C2.provider(m), "model": P.MODELS[m], "method": me,
                    "usd": float((d["inp"] * p[0] + d["out"] * p[1]).sum() / 1e6 * disc)})
    return pd.DataFrame(out)


def main() -> int:
    T, cn, co = estimate()
    print(T.round(3).to_string(index=False))
    print("new VN prompt chars:", {k: round(v) for k, v in cn.items()})
    print("by provider:", T.groupby("provider")["usd"].sum().round(2).to_dict(), "| total:", round(T["usd"].sum(), 2))
    M = test2_measured()
    print("test 2 measured (billed):", M.groupby("provider")["usd"].sum().round(2).to_dict(), "| total:",
          round(M["usd"].sum(), 2), f"| test 2 estimate was ${TEST2_ESTIMATE}")
    print("current cached spend (list price, all runs):", round(pricing.total_paid_spend(P.ROOT / "cache"), 2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

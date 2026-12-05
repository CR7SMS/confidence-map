"""Reproducible paper tables (read-only: results/predictions.parquet only, no API calls).

    python -m analysis.paper_tables            # regenerates reports/tables/*.md (all tables, tasks 1-4)

Shared helpers (run selection, AUROC, agreement score, paired bootstrap, cost) live here and are
imported by analysis.second_opinion, analysis.map_lomo and analysis.tl_sat_ci.

Run selection: keep rows whose run_id matches `__n(?:1000|480)_seed0$` (never the n=10/20 smoke runs),
then per (task, method, model) the run with the latest timestamp, then drop duplicate item_ids.
AUROC: confidence vs correctness, rank formula with average ranks for ties; items without a confidence
are dropped. Paired bootstrap: 2000 item resamples, seed 0, delta of AUROCs on the same resample,
95% percentile CI.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PRED = ROOT / "results" / "predictions.parquet"
OUT = ROOT / "reports" / "tables"

BINARY = ["sst2", "dynasent_r2", "mnli", "anli", "boolq", "winogrande"]
RUN_RE = r"__n(?:1000|480)_seed0$"
B_BOOT = 2000
SEED = 0

MODELS = {
    "gpt-4.1": "GPT-4.1",
    "claude-sonnet-5-5": "Sonnet",
    "claude-opus-5-5": "Opus",
    "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507": "Q235",
    "deepinfra/Qwen/Qwen3-30B-A3B": "Q30",
    "deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo": "Llama8",
    "deepinfra/deepseek-ai/DeepSeek-V3.2": "DeepSeek",
}
SHORT_TO_MODEL = {v: k for k, v in MODELS.items()}
METHODS = {
    "token_logprobs": "TL", "single_call": "S1", "verbalized_numeric": "VN", "p_true_bc": "PT-BC",
    "llm_judge": "SJ", "adversarial": "ADV", "llm_judge_x": "XJ", "adv_merged": "MRG",
    "topk_verbal": "TOPK", "llm_judge_by_sonnet55": "JBY-Son", "llm_judge_by_gpt41": "JBY-G41",
    "llm_judge_by_opus55": "JBY-Opus",
    "self_consistency": "SC", "vn_resample": "RS",
}
METHOD_ORDER = list(METHODS)
COLS = ["run_id", "task", "method", "model", "timestamp", "item_id", "answer", "confidence", "correct", "usage"]


# ----------------------------------------------------------------------------- selection

def select_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Full-size seed-0 runs only; latest timestamp per (task, method, model); dedupe item_id."""
    d = df[df["run_id"].str.contains(RUN_RE, regex=True)]
    if d.empty:
        return d.copy()
    last = (d.groupby(["task", "method", "model", "run_id"])["timestamp"].max().reset_index()
            .sort_values("timestamp").groupby(["task", "method", "model"]).tail(1))
    keep = d.merge(last[["task", "method", "model", "run_id"]], on=["task", "method", "model", "run_id"])
    return keep.drop_duplicates(["run_id", "item_id"]).reset_index(drop=True)


@lru_cache(maxsize=1)
def load() -> pd.DataFrame:
    raw = pd.read_parquet(PRED, columns=COLS)
    raw = raw[raw["run_id"].str.contains(RUN_RE, regex=True)]
    sel = select_runs(raw)
    sel["model"] = sel["model"].astype(str)
    return sel


def cells(sel: pd.DataFrame, tasks=BINARY) -> dict[tuple[str, str, str], pd.DataFrame]:
    """(model, method, task) -> frame indexed by item_id with answer, confidence, correct."""
    out = {}
    for (m, me, t), g in sel[sel["task"].isin(tasks)].groupby(["model", "method", "task"]):
        out[(m, me, t)] = g.set_index("item_id")[["answer", "confidence", "correct"]]
    return out


# ----------------------------------------------------------------------------- AUROC

def auroc(conf, correct) -> float:
    """Rank formula (average ranks for ties); NaN confidences dropped; NaN if one class is empty."""
    s = pd.Series(np.asarray(conf, float))
    y = np.asarray(correct, bool)
    ok = ~s.isna().to_numpy()
    s, y = s[ok].reset_index(drop=True), y[ok]
    p = int(y.sum()); n = len(y) - p
    if p == 0 or n == 0:
        return float("nan")
    r = s.rank().to_numpy()
    return float((r[y].sum() - p * (p + 1) / 2) / (p * n))


@lru_cache(maxsize=64)
def _counts(n: int, b: int = B_BOOT, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.multinomial(n, np.full(n, 1.0 / n), size=b).astype(np.float64)


def auroc_weighted(s: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """AUROC for each row of the (B x n) item-weight matrix w (bootstrap counts); ties get half credit.
    With w = ones((1, n)) this equals auroc()."""
    order = np.argsort(s, kind="stable")
    ss, ys, ws = s[order], y[order], w[:, order]
    starts = np.flatnonzero(np.r_[True, np.diff(ss) != 0])
    pos = ws * ys
    neg = ws * (~ys)
    pg = np.add.reduceat(pos, starts, axis=1)
    ng = np.add.reduceat(neg, starts, axis=1)
    below = np.cumsum(ng, axis=1) - ng
    num = (pg * (below + 0.5 * ng)).sum(1)
    den = pos.sum(1) * neg.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def ci(x: np.ndarray) -> tuple[float, float]:
    x = x[~np.isnan(x)]
    return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))


def paired_delta(sa, ya, sb, yb, b: int = B_BOOT, seed: int = SEED):
    """AUROC(a) vs AUROC(b) on the SAME item resamples (arrays aligned by item).
    Items with a missing score in either method are dropped. Returns (auroc_a, auroc_b, delta_b_minus_a, lo, hi)
    where the delta is b - a, point values on the full sample and the CI from the paired bootstrap."""
    sa, sb = np.asarray(sa, float), np.asarray(sb, float)
    ya, yb = np.asarray(ya, bool), np.asarray(yb, bool)
    ok = ~(np.isnan(sa) | np.isnan(sb))
    sa, sb, ya, yb = sa[ok], sb[ok], ya[ok], yb[ok]
    n = len(sa)
    ones = np.ones((1, n))
    pa_, pb_ = auroc_weighted(sa, ya, ones)[0], auroc_weighted(sb, yb, ones)[0]
    w = _counts(n, b, seed)
    d = auroc_weighted(sb, yb, w) - auroc_weighted(sa, ya, w)
    lo, hi = ci(d)
    return float(pa_), float(pb_), float(pb_ - pa_), lo, hi


# ----------------------------------------------------------------------------- agreement score

def agree_score(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Second-opinion score of model B on model A's answers (no judge call). a, b: VN frames indexed by item_id.
    agreeB = B's VN confidence if B's VN answer == A's VN answer (string compare) else 1 - that confidence.
    Returns frame over common items with A's `correct` and `conf_a` (A's own VN confidence), `agree`, `score`."""
    j = a[["answer", "confidence", "correct"]].join(b[["answer", "confidence", "correct"]], how="inner",
                                                    lsuffix="_a", rsuffix="_b")
    same = (j["answer_a"].astype(object) == j["answer_b"].astype(object)) & j["answer_a"].notna()
    score = np.where(same, j["confidence_b"], 1.0 - j["confidence_b"])
    return pd.DataFrame({"correct": j["correct_a"].astype(bool), "conf_a": j["confidence_a"], "agree": same,
                         "score": score, "correct_b": j["correct_b"].astype(bool)}, index=j.index)


# ----------------------------------------------------------------------------- table (a)

def table_auroc(c) -> pd.DataFrame:
    rows = []
    for (m, me, t), g in c.items():
        if me not in METHODS or m not in MODELS:
            continue
        rows.append({"model": MODELS[m], "method": METHODS[me], "dataset": t, "n": len(g),
                     "n_scored": int(g["confidence"].notna().sum()), "acc": float(g["correct"].mean()),
                     "auroc": auroc(g["confidence"], g["correct"])})
    return pd.DataFrame(rows)


def md(df: pd.DataFrame, floatfmt=3) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        cells_ = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells_.append("" if np.isnan(v) else f"{v:.{floatfmt}f}")
            else:
                cells_.append(str(v))
        out.append("| " + " | ".join(cells_) + " |")
    return "\n".join(out)


def write_auroc_tables(t: pd.DataFrame) -> str:
    mshort = {v: k for k, v in METHODS.items()}
    parts = ["# Table A: AUROC by model x method x binary dataset\n",
             "AUROC of confidence vs correctness (positive = correct). Run selection: full-size seed-0 runs, latest "
             "timestamp per (task, method, model). `acc` is that method's own answer accuracy (re-use methods score the "
             "VN answers, so their accuracy equals VN's; SC = self-consistency, majority answer and vote share, k=5 at T=1, k=3 for Sonnet, so its accuracy is the majority-vote accuracy; RS = vn_resample, (VN conf + p_self)/2 on the VN answer). Mean = unweighted mean over the datasets present.\n"]
    order = {s: i for i, s in enumerate(METHODS.values())}
    for model in MODELS.values():
        g = t[t["model"] == model]
        if g.empty:
            continue
        piv = g.pivot(index="method", columns="dataset", values="auroc")
        accp = g.pivot(index="method", columns="dataset", values="acc")
        npv = g.pivot(index="method", columns="dataset", values="n")
        dsets = [d for d in BINARY if d in piv.columns]
        piv = piv[dsets]; accp = accp[dsets]; npv = npv[dsets]
        piv["mean"] = piv.mean(axis=1)
        accp["mean"] = accp.mean(axis=1)
        piv = piv.loc[sorted(piv.index, key=order.get)]
        accp = accp.loc[piv.index]
        ncol = " / ".join(f"{d} {int(npv[d].max())}" for d in dsets)
        parts.append(f"## {model}\n\nn per dataset (max over methods): {ncol}\n")
        a = piv.reset_index().rename(columns={"method": "AUROC"})
        parts.append(md(a) + "\n")
        b = accp.reset_index().rename(columns={"method": "accuracy"})
        parts.append(md(b) + "\n")
    # per-model mean row across methods VN (common ground) and best
    parts.append("## Per-model mean AUROC (mean over datasets), by method\n")
    mm = t.groupby(["model", "method"])["auroc"].mean().unstack("method")
    mm = mm[[s for s in METHODS.values() if s in mm.columns]]
    mm = mm.loc[[m for m in MODELS.values() if m in mm.index]]
    parts.append(md(mm.reset_index()) + "\n")
    parts.append("## Long table (model, method, dataset, n, n scored, accuracy, AUROC)\n")
    lt = t.copy()
    lt["_o"] = lt["method"].map(order)
    lt["_m"] = lt["model"].map({v: i for i, v in enumerate(MODELS.values())})
    lt["_d"] = lt["dataset"].map({d: i for i, d in enumerate(BINARY)})
    lt = lt.sort_values(["_m", "_d", "_o"]).drop(columns=["_o", "_m", "_d"])
    parts.append(md(lt) + "\n")
    return "\n".join(parts)


# ----------------------------------------------------------------------------- table (b) cost

def _price(model: str):
    from harness import pricing
    return pricing.price_for(model)


def _is_batch(model: str) -> bool:
    return model.startswith(("gpt-", "claude-"))


def run_usage(sel: pd.DataFrame, tasks=BINARY) -> pd.DataFrame:
    """Per run: n rows, share of rows that re-used an answer call, tokens by model."""
    rows = []
    d = sel[sel["task"].isin(tasks)]
    for (me, m, t), g in d.groupby(["method", "model", "task"]):
        n = len(g)
        reused = 0
        tok: dict[str, list[int]] = {}
        for u in g["usage"]:
            u = json.loads(u) if u else {}
            if (u.get("n_calls_reused") or 0) > 0:
                reused += 1
            for mm, uu in (u.get("by_model") or {m: u}).items():
                a = tok.setdefault(mm, [0, 0])
                a[0] += uu.get("input_tokens") or 0
                a[1] += uu.get("output_tokens") or 0
        rows.append({"model": m, "method": me, "task": t, "n": n, "reused": reused / n, "tok": tok})
    return pd.DataFrame(rows)


def _usd(tok: dict, batch: bool) -> float:
    tot = 0.0
    for mm, (i, o) in tok.items():
        p = _price(mm)
        if p is None:
            return float("nan")
        c = (i * p[0] + o * p[1]) / 1e6
        tot += c * (0.5 if (batch and _is_batch(mm)) else 1.0)
    return tot


def cost_table(sel: pd.DataFrame) -> pd.DataFrame:
    """USD per 1k items per (model, method, task): own calls + share-of-items-that-re-used-the-answer x VN own cost.
    `model` = answering model. batch applies 50% to OpenAI/Anthropic components only."""
    ru = run_usage(sel)
    vn = {(r.model, r.task): r for r in ru.itertuples() if r.method == "verbalized_numeric"}
    rows = []
    for r in ru.itertuples():
        if r.method not in METHODS or r.model not in MODELS:
            continue
        v = vn.get((r.model, r.task))
        costs = {}
        for batch in (False, True):
            own = _usd(r.tok, batch) / r.n
            add = 0.0 if r.method == "verbalized_numeric" or v is None else r.reused * _usd(v.tok, batch) / v.n
            costs[batch] = (1000 * own, 1000 * (own + add))
        own_list, list_cost = costs[False]
        batch_cost = costs[True][1]
        tin = sum(i for i, _ in r.tok.values()) / r.n
        tout = sum(o for _, o in r.tok.values()) / r.n
        rows.append({"model": MODELS[r.model], "method": METHODS[r.method], "dataset": r.task, "n": r.n,
                     "reused": r.reused, "in_tok": tin, "out_tok": tout, "own_list": own_list,
                     "list": list_cost, "batch": batch_cost})
    return pd.DataFrame(rows)


def write_cost_tables(ct: pd.DataFrame) -> str:
    order = {s: i for i, s in enumerate(METHODS.values())}
    parts = ["# Table B: cost per 1,000 items (USD)\n",
             "From the `usage` column at list price (`harness/pricing.py`). `usage` of re-use methods holds only the NEW "
             "calls, so the answering model's VN call cost (per item, same dataset) is added for the share of items that "
             "re-used the answer (`n_calls_reused`); VN itself and TL/S1 are complete as stored. `batch` = 50% on OpenAI/"
             "Anthropic components only (DeepInfra has no batch discount, so XJ's DeepSeek judge part stays at list). "
             "Model = answering model. Mean over the datasets present. For `JBY-*` methods the usage as stored counts "
             "every judge call, including the ones whose reply was re-used from the judge model's self-judge run.\n"]
    g = ct.groupby(["model", "method"]).agg(n_ds=("dataset", "nunique"), reused=("reused", "mean"),
                                            in_tok=("in_tok", "mean"), out_tok=("out_tok", "mean"),
                                            own_list=("own_list", "mean"), list=("list", "mean"),
                                            batch=("batch", "mean")).reset_index()
    g["_m"] = g["model"].map({v: i for i, v in enumerate(MODELS.values())})
    g["_o"] = g["method"].map(order)
    g = g.sort_values(["_m", "_o"]).drop(columns=["_m", "_o"])
    g = g.rename(columns={"own_list": "new-call $/1k", "list": "total list $/1k", "batch": "total batch $/1k",
                          "in_tok": "new in tok/item", "out_tok": "new out tok/item", "reused": "share re-using VN"})
    g["new in tok/item"] = g["new in tok/item"].round(0)
    g["new out tok/item"] = g["new out tok/item"].round(0)
    parts.append("## Per model x method (mean over datasets)\n")
    parts.append(md(g, 2) + "\n")
    parts.append("## Per dataset (total list $/1k)\n")
    p = ct.pivot_table(index=["model", "method"], columns="dataset", values="list")
    p = p[[d for d in BINARY if d in p.columns]].reset_index()
    p["_m"] = p["model"].map({v: i for i, v in enumerate(MODELS.values())})
    p["_o"] = p["method"].map(order)
    p = p.sort_values(["_m", "_o"]).drop(columns=["_m", "_o"])
    parts.append(md(p, 2) + "\n")
    return "\n".join(parts)


# ----------------------------------------------------------------------------- table (c) saturation

def sat_table(c, thr: float = 0.9999) -> pd.DataFrame:
    rows = []
    for (m, me, t), g in c.items():
        if me != "token_logprobs" or m not in MODELS:
            continue
        s = g["confidence"]
        wrong = g[~g["correct"].astype(bool)]
        rows.append({"model": MODELS[m], "dataset": t, "n": len(g), "acc": float(g["correct"].mean()),
                     "TL AUROC": auroc(g["confidence"], g["correct"]),
                     f"sat>={thr}": float((s >= thr).mean()), "n wrong": len(wrong),
                     f"wrong sat>={thr}": float((wrong["confidence"] >= thr).mean()) if len(wrong) else float("nan"),
                     "max conf": float(s.max())})
    return pd.DataFrame(rows)


def write_sat_table(st: pd.DataFrame) -> str:
    parts = ["# Table C: TL saturation (share of confidences >= 0.9999)\n",
             "Label-free share over all items, and the share among wrong answers. Llama-3.1-8B-Instruct-Turbo (quantized "
             "endpoint) caps at about 0.99992, so its 0.9999 saturation is a ceiling artifact (AUROC is fine). "
             "GPT-4.1 TL = token logprobs of the answer; no TL for Sonnet/Opus/DeepSeek.\n"]
    st = st.copy()
    st["_m"] = st["model"].map({v: i for i, v in enumerate(MODELS.values())})
    st["_d"] = st["dataset"].map({d: i for i, d in enumerate(BINARY)})
    st = st.sort_values(["_m", "_d"]).drop(columns=["_m", "_d"])
    parts.append(md(st) + "\n")
    p = st.pivot(index="model", columns="dataset", values="sat>=0.9999")
    p = p[[d for d in BINARY if d in p.columns]]
    p["mean"] = p.mean(axis=1)
    parts.append("## Saturation share, model x dataset\n")
    parts.append(md(p.reset_index()) + "\n")
    w = st.pivot(index="model", columns="dataset", values="wrong sat>=0.9999")
    w = w[[d for d in BINARY if d in w.columns]]
    w["mean"] = w.mean(axis=1)
    parts.append("## Among wrong answers\n")
    parts.append(md(w.reset_index()) + "\n")
    return "\n".join(parts)


# ----------------------------------------------------------------------------- cross-check vs existing write-ups

def _md_rows(path: Path):
    """Yield list-of-cells for every markdown table row (header separators skipped)."""
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("|") and not re.match(r"^\|[-| ]+\|$", line):
            yield [c.strip() for c in line.strip().strip("|").split("|")]


def _f(x: str):
    m = re.match(r"^[+-]?\.?\d+(?:\.\d+)?", x.replace("−", "-"))
    if not m:
        return None
    s = m.group(0)
    if s.startswith("."):
        s = "0" + s
    if s.startswith("-."):
        s = "-0" + s[1:]
    if s.startswith("+."):
        s = "+0" + s[1:]
    return float(s)


def cross_check(t: pd.DataFrame, st: pd.DataFrame, ct: pd.DataFrame, c) -> list[dict]:
    paper = ROOT / "reports"
    res: list[dict] = []
    tol = 0.0011

    def cmp(src, what, mine, theirs, tol=tol):
        if theirs is None or mine is None or (isinstance(mine, float) and np.isnan(mine)):
            return
        res.append({"source": src, "what": what, "paper": theirs, "mine": round(float(mine), 4),
                    "ok": abs(float(mine) - theirs) <= tol})

    look = {(r.model, r.method, r.dataset): r for r in t.itertuples()}
    # gpt41_binary.md
    short = {"TL", "S1", "VN", "PT-BC", "SJ", "ADV", "XJ"}
    for r in _md_rows(paper / "gpt41_binary.md"):
        if len(r) >= 5 and r[0] in BINARY and r[1] in short:
            o = look.get(("GPT-4.1", r[1], r[0]))
            if o:
                cmp("gpt41_binary.md", f"GPT-4.1 {r[0]} {r[1]} acc", o.acc, _f(r[3]))
                cmp("gpt41_binary.md", f"GPT-4.1 {r[0]} {r[1]} AUROC", o.auroc, _f(r[4]))
    # tl_saturation.md per-cell
    names = {"GPT-4.1": "GPT-4.1", "Q235": "Q235", "Q30": "Q30", "Llama8": "Llama8"}
    sl = st.set_index(["model", "dataset"])
    for r in _md_rows(paper / "tl_saturation.md"):
        if len(r) >= 12 and r[0] in BINARY and r[1] in names and (r[1], r[0]) in sl.index:
            o = sl.loc[(r[1], r[0])]
            cmp("tl_saturation.md", f"{r[1]} {r[0]} acc", o["acc"], _f(r[3]))
            cmp("tl_saturation.md", f"{r[1]} {r[0]} TL AUROC", o["TL AUROC"], _f(r[4]))
            cmp("tl_saturation.md", f"{r[1]} {r[0]} sat>=.9999", o["sat>=0.9999"], _f(r[8]))
            cmp("tl_saturation.md", f"{r[1]} {r[0]} wrong>=.9999", o["wrong sat>=0.9999"], _f(r[11]))
    # adv_cost_ablation.md AUROC table + cost table (GPT-4.1)
    for r in _md_rows(paper / "adv_cost_ablation.md"):
        if len(r) >= 7 and r[0] in BINARY:
            for k, name in enumerate(["VN", "SJ", "ADV", "MRG", "TOPK"], start=1):
                o = look.get(("GPT-4.1", name, r[0]))
                if o:
                    cmp("adv_cost_ablation.md", f"GPT-4.1 {r[0]} {name} AUROC", o.auroc, _f(r[k]))
    g = ct[ct.model == "GPT-4.1"].copy()
    g["items"] = g["n"]
    for r in _md_rows(paper / "adv_cost_ablation.md"):
        if len(r) == 5 and r[0] in ("VN", "SJ", "ADV", "MRG", "TOPK"):
            gg = g[g.method == r[0]]
            w = gg["n"] / gg["n"].sum()
            cmp("adv_cost_ablation.md", f"GPT-4.1 {r[0]} new in tok", (gg["in_tok"] * w).sum() / 1000, _f(r[1]) / 1000)
            cmp("adv_cost_ablation.md", f"GPT-4.1 {r[0]} new out tok", (gg["out_tok"] * w).sum() / 1000, _f(r[2]) / 1000)
            cmp("adv_cost_ablation.md", f"GPT-4.1 {r[0]} total $/1k (batch=list/2 -> list)", (gg["list"] * w).sum(), _f(r[4]), tol=0.006)
    # sonnet55_results.md: own VN / SJ AUROC; Sonnet acc; Opus VN
    in_sec = None
    for line in (paper / "sonnet55_results.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            in_sec = line
            continue
        if not line.startswith("|") or re.match(r"^\|[-| ]+\|$", line):
            continue
        r = [c.strip() for c in line.strip().strip("|").split("|")]
        if in_sec and "Sonnet's own confidence" in in_sec and r[0] in BINARY:
            cmp("sonnet55_results.md", f"Sonnet {r[0]} acc", look[("Sonnet", "VN", r[0])].acc, _f(r[1]))
            cmp("sonnet55_results.md", f"Sonnet {r[0]} VN", look[("Sonnet", "VN", r[0])].auroc, _f(r[2]))
            cmp("sonnet55_results.md", f"Sonnet {r[0]} SJ", look[("Sonnet", "SJ", r[0])].auroc, _f(r[3]))
        if in_sec and "Sonnet judging GPT-4.1" in in_sec and r[0] in BINARY and len(r) >= 10:
            cmp("sonnet55_results.md", f"JBY(Son->G41) {r[0]} AUROC", look[("GPT-4.1", "JBY-Son", r[0])].auroc, _f(r[4]))
            cmp("sonnet55_results.md", f"JBY(Son->G41) {r[0]} Sonnet acc", look[("Sonnet", "VN", r[0])].acc, _f(r[3]))
            a, b = c[("gpt-4.1", "verbalized_numeric", r[0])], c[("claude-sonnet-5-5", "verbalized_numeric", r[0])]
            ag = agree_score(a, b)
            cmp("sonnet55_results.md", f"ctlB (Sonnet agr on G41) {r[0]}", auroc(ag["score"], ag["correct"]), _f(r[8]))
            cmp("sonnet55_results.md", f"agree rate {r[0]}", float(ag["agree"].mean()), _f(r[1]))
        if in_sec and "Opus 5.5 as the second opinion" in in_sec and r[0] in BINARY and len(r) >= 10:
            cmp("sonnet55_results.md", f"Opus VN {r[0]}", look[("Opus", "VN", r[0])].auroc, _f(r[4]))
            a, b = c[("claude-sonnet-5-5", "verbalized_numeric", r[0])], c[("claude-opus-5-5", "verbalized_numeric", r[0])]
            ag = agree_score(a, b)
            cmp("sonnet55_results.md", f"ctlB (Opus agr on Sonnet) {r[0]}", auroc(ag["score"], ag["correct"]), _f(r[8]))
            cmp("sonnet55_results.md", f"agree rate Sonnet/Opus {r[0]}", float(ag["agree"].mean()), _f(r[3]))
        if in_sec and "Judge vs agreement" in in_sec and r[0] in BINARY and len(r) >= 6:
            cmp("sonnet55_results.md", f"GPT-4.1 judge on Sonnet {r[0]}", look[("Sonnet", "JBY-G41", r[0])].auroc, _f(r[3]))
            if r[4] not in ("â€“", "–") and ("Sonnet", "JBY-Opus", r[0]) in look:
                cmp("sonnet55_results.md", f"Opus judge on Sonnet {r[0]}", look[("Sonnet", "JBY-Opus", r[0])].auroc, _f(r[5]))
    return res


def write_readme(res: list[dict]) -> str:
    df = pd.DataFrame(res)
    bad = df[~df["ok"]]
    parts = ["# reports/tables: regeneration and cross-check\n",
             "`python -m analysis.paper_tables` rebuilds every file here from `results/predictions.parquet` (read only, no API "
             "calls). Files: `auroc.md` (A), `cost.md` (B), `tl_saturation.md` (C), `second_opinion_pairs_long.md` and "
             "`second_opinion_pairs_summary.md` (task 2), `map_lomo.md` (task 3), `tl_sat_ci.md` (task 4).\n",
             f"Run selection: run_id must match `{RUN_RE}`, latest timestamp per (task, method, model), duplicate item_ids "
             "dropped. AUROC drops items with missing confidence (PT-BC has some). Tolerance for 'match': 0.0011 "
             "(rounding of 3-decimal tables).\n",
             f"## Cross-check against reports/*.md\n\n{len(df)} numbers compared, {int((df['ok']).sum())} match, {len(bad)} do not.\n"]
    if len(bad):
        parts.append("### Mismatches\n")
        parts.append(md(bad[["source", "what", "paper", "mine"]], 3) + "\n")
    parts.append("### Which is right (interpretation)\n")
    parts.append("@@INTERPRETATION@@\n")
    return "\n".join(parts)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sel = load()
    c = cells(sel)
    t = table_auroc(c)
    (OUT / "auroc.md").write_text(write_auroc_tables(t), encoding="utf-8")
    ct = cost_table(sel)
    (OUT / "cost.md").write_text(write_cost_tables(ct), encoding="utf-8")
    st = sat_table(c)
    (OUT / "tl_saturation.md").write_text(write_sat_table(st), encoding="utf-8")
    res = cross_check(t, st, ct, c)
    readme = OUT / "README.md"
    interp = ""
    if readme.exists():  # keep the hand-written interpretation between regenerations
        m = re.search(r"### Which is right \(interpretation\)\n\n(.*)", readme.read_text(encoding="utf-8"), re.S)
        interp = m.group(1) if m else ""
    txt = write_readme(res)
    txt = txt.replace("@@INTERPRETATION@@\n", interp if interp.strip() else "(not yet written)\n")
    readme.write_text(txt, encoding="utf-8")
    print("tables A,B,C and README written;", sum(1 for r in res if not r["ok"]), "mismatches of", len(res))
    # tasks 2-4
    from analysis import map_lomo, second_opinion, tl_sat_ci
    second_opinion.main(sel, c)
    map_lomo.main(sel, c)
    tl_sat_ci.main(sel)


if __name__ == "__main__":
    main()


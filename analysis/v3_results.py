"""Final consolidated analysis for draft v3 (no API calls; read-only on results/ and cache/).

    python -m analysis.v3_results          # writes reports/v3_results.md (+ reports/tables/v3_*.csv)

Builds on analysis.review_checks (cells, cross-fitting, learned weight, regression, selective prediction, judge) and
analysis.paper_tables (run selection, AUROC, paired bootstrap). Adds: the 5-bin main table (0-1, 1-2, 2-5, 5-10, >10)
with dataset-cluster CIs, Benjamini-Hochberg over cells, self-consistency (SC) / self-agreement / vn_resample versus
Peer Check, test-retest stability, per-model self-assessment with item-bootstrap CIs, the cost ledger.

Run selection (as everywhere): run_id matches `__n(?:1000|480)_seed0$`, latest timestamp per (task, method, model),
item_id deduped and cast to str. self_consistency additionally restricted to prompt versions v1_n5_t1 (k=5) and
v1_n3_t1 (k=3, Sonnet only).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import paper_tables as P
from analysis import review_checks as R

VN = "verbalized_numeric"
SC = "self_consistency"
RS = "vn_resample"
MRG = "adv_merged"
BINS5 = [(0, 1, "0-1"), (1, 2, "1-2"), (2, 5, "2-5"), (5, 10, "5-10"), (10, np.inf, ">10")]
NAMES5 = [b[2] for b in BINS5]
SC_K = {"gpt-4.1": 5, "claude-sonnet-5-5": 3, "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507": 5,
        "deepinfra/Qwen/Qwen3-30B-A3B": 5, "deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo": 5,
        "deepinfra/deepseek-ai/DeepSeek-V3.2": 5}
SC_RUN_RE = r"__v1_n5_t1__|__v1_n3_t1__"
PEER_WITHIN = 2.0          # points: eligible peers are at most this much less accurate than A
OUT_MD = P.ROOT / "reports" / "v3_results.md"
CSV = P.OUT
NB = R.NB


# ============================================================================ small helpers (tested)

def share_on(samples, ref, k=None) -> float:
    """Share of the first k (all if None) VALID samples equal to ref; NaN if ref missing or no valid sample."""
    if ref is None or (isinstance(ref, float) and np.isnan(ref)) or samples is None:
        return float("nan")
    s = list(samples)[:k] if k else list(samples)
    v = [x for x in s if x is not None]
    if not v:
        return float("nan")
    return float(sum(x == ref for x in v) / len(v))


def spearman(x, y) -> float:
    x, y = pd.Series(np.asarray(x, float)).rank(), pd.Series(np.asarray(y, float)).rank()
    if x.nunique() < 2 or y.nunique() < 2:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman_resample_ci(x, y, nb=NB, seed=0) -> tuple[float, float, float]:
    """Spearman rho and a percentile 95% CI resampling the units (rows) with replacement."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(nb):
        i = rng.integers(0, len(x), len(x))
        r = spearman(x[i], y[i])
        if not np.isnan(r):
            d.append(r)
    return spearman(x, y), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def tost(lo90: float, hi90: float, margin: float = 0.02) -> bool:
    """TOST equivalence at +-margin: the 90% CI lies strictly inside (-margin, margin)."""
    return bool(lo90 > -margin and hi90 < margin)


def record_cost(model: str, usage: dict, via: str | None) -> tuple[float, float]:
    """(list-price USD, actual USD) of one record's usage; actual applies the 50% batch discount to OpenAI/Anthropic
    components when the record went through a batch client (client.via ends with 'batch')."""
    from harness import pricing
    lst = act = 0.0
    for m, u in (usage.get("by_model") or {model: usage}).items():
        p = pricing.price_for(m)
        if p is None:
            return float("nan"), float("nan")
        c = ((u.get("input_tokens") or 0) * p[0] + (u.get("output_tokens") or 0) * p[1]) / 1e6
        lst += c
        disc = bool(via) and str(via).endswith("batch") and m.startswith(("gpt-", "claude-"))
        act += c * (pricing.BATCH_DISCOUNT if disc else 1.0)
    return lst, act


def provider_of(model: str) -> str:
    if model.startswith("deepinfra/") or model.startswith(("deepseek-ai/", "Qwen/", "meta-llama/")):
        return "DeepInfra"
    if model.startswith("claude-"):
        return "Anthropic"
    if model.startswith("gpt-"):
        return "OpenAI"
    if model.startswith("gemini"):
        return "Google"
    return "other"


def bin5(g: float) -> str:
    return R.bin_of(g, BINS5)


def ci_s(lo, hi, nd=3) -> str:
    return "" if (lo is None or np.isnan(lo)) else f"[{lo:+.{nd}f}, {hi:+.{nd}f}]"


def pm(x, lo, hi, nd=3) -> str:
    return "" if np.isnan(x) else f"{x:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


# ============================================================================ data

def load_sel() -> pd.DataFrame:
    cols = ["run_id", "task", "method", "model", "timestamp", "item_id", "answer", "gold", "confidence", "correct",
            "usage", "extra", "client"]
    raw = pd.read_parquet(P.PRED, columns=cols)
    raw = raw[raw["run_id"].str.contains(P.RUN_RE, regex=True) & raw["task"].isin(P.BINARY)]
    raw = raw[(raw["method"] != SC) | raw["run_id"].str.contains(SC_RUN_RE, regex=True)]
    sel = P.select_runs(raw)
    sel["item_id"] = sel["item_id"].astype(str)
    sel["model"] = sel["model"].astype(str)
    sel = sel.drop_duplicates(["task", "method", "model", "item_id"]).reset_index(drop=True)
    return sel


def frames(sel: pd.DataFrame, method: str) -> dict:
    out = {}
    for (m, t), g in sel[sel["method"] == method].groupby(["model", "task"]):
        g = g.set_index("item_id")
        ex = g["extra"].map(lambda s: json.loads(s) if isinstance(s, str) and s else {})
        out[(m, t)] = (g, ex)
    return out


def sc_table(sel) -> dict:
    """(model, task) -> frame: sc_ans, sc_conf, sc_correct, samples, k."""
    out = {}
    for (m, t), (g, ex) in frames(sel, SC).items():
        k = ex.map(lambda e: e.get("n_samples")).dropna()
        out[(m, t)] = pd.DataFrame({"sc_ans": g["answer"].astype(object), "sc_conf": g["confidence"].astype(float),
                                    "sc_correct": g["correct"].astype(bool), "samples": ex.map(lambda e: e.get("samples")),
                                    "k": ex.map(lambda e: e.get("n_samples"))}, index=g.index)
        assert set(k.astype(int)) == {SC_K[m]}, (m, t, set(k))
    return out


def rs_table(sel) -> dict:
    out = {}
    for (m, t), (g, ex) in frames(sel, RS).items():
        out[(m, t)] = pd.DataFrame({"rs_conf": g["confidence"].astype(float), "vn_ans": g["answer"].astype(object),
                                    "rs_ans": ex.map(lambda e: e.get("resample_answer")),
                                    "rs_c": ex.map(lambda e: e.get("resample_confidence")),
                                    "gold": g["gold"].astype(object)}, index=g.index)
    return out


def extend_cells(cells_, c, sct, rst):
    """Add extra self-only scores on each model's VN answer: MRG, SC share, self-agreement SA=(VN+share)/2, RS."""
    for cl in cells_:
        idx = None
        for sm in (cl.a, cl.b):
            m = P.SHORT_TO_MODEL[sm]
            base = c[(m, VN, cl.t)]
            j = base.join(c[(P.SHORT_TO_MODEL[cl.b if sm == cl.a else cl.a], VN, cl.t)], how="inner", lsuffix="_a", rsuffix="_b")
            j = j[j["confidence_a"].notna() & j["confidence_b"].notna()]
            ids = j.index
            ans = cl.ans[sm]
            if (m, MRG, cl.t) in c:
                g = c[(m, MRG, cl.t)].reindex(ids)
                cl.selfs[sm]["MRG"] = R.on_answer(g["confidence"].to_numpy(float), g["answer"].astype(object).to_numpy(), ans)
            if (m, cl.t) in sct:
                g = sct[(m, cl.t)].reindex(ids)
                sh = np.array([share_on(s, a) for s, a in zip(g["samples"], ans)])
                cl.selfs[sm]["SCshare"] = sh
                cl.selfs[sm]["SA"] = (cl.conf[sm] + sh) / 2
            if (m, cl.t) in rst:
                cl.selfs[sm]["RS"] = rst[(m, cl.t)].reindex(ids)["rs_conf"].to_numpy(float)
    return cells_


# ============================================================================ A: coverage

COV_METHODS = [("VN", VN), ("TL", "token_logprobs"), ("SJ", "llm_judge"), ("ADV", "adversarial"), ("MRG", MRG),
               ("SC", SC), ("RS", RS), ("JBY-Son", "llm_judge_by_sonnet55"), ("JBY-Opus", "llm_judge_by_opus55")]


def coverage(c, sct) -> pd.DataFrame:
    rows = []
    for m, sm in P.MODELS.items():
        for short, me in COV_METHODS:
            r = {"model": sm, "method": short}
            for t in P.BINARY:
                g = c.get((m, me, t))
                r[t] = "" if g is None else str(int(g["confidence"].notna().sum()))
            r["datasets"] = sum(1 for t in P.BINARY if (m, me, t) in c)
            if short == "SC" and r["datasets"]:
                r["method"] = f"SC (k={SC_K[m]})"
            if r["datasets"]:
                rows.append(r)
    return pd.DataFrame(rows)


# ============================================================================ B / C / H: main comparison

def main_bins(H: pd.DataFrame, CF: pd.DataFrame, CFx: pd.DataFrame) -> dict:
    H = H.copy()
    H["bin5"] = H["gap"].map(bin5)
    CF = CF.copy()
    CF["bin5"] = CF["gap_f"].map(bin5)
    CFx = CFx.copy()
    CFx["bin5"] = CFx["gap_f"].map(bin5)
    rows = []
    cis = {}
    for col, df in (("gain_vn", CF), ("gain_best", CF), ("gain_sw_vn", CF), ("gain_sw_best", CF)):
        cis[(col, "dataset")] = R.cluster_boot_bin_means(df, col, "bin5", "dataset", names=NAMES5)
        cis[(col, "pair")] = R.cluster_boot_bin_means(df, col, "bin5", "pair", names=NAMES5)
    for col in ("gain_best", "gain_sw_best"):
        cis[(col + "_x", "dataset")] = R.cluster_boot_bin_means(CFx, col, "bin5", "dataset", names=NAMES5)
        cis[(col + "_x", "pair")] = R.cluster_boot_bin_means(CFx, col, "bin5", "pair", names=NAMES5)
    hci = R.cluster_boot_bin_means(H, "gain", "bin5", "dataset", names=NAMES5)
    for b in NAMES5:
        h = H[H["bin5"] == b]
        f = CF[CF["bin5"] == b]
        fx = CFx[CFx["bin5"] == b]
        r = {"bin": b, "cells": len(h), "pairs": h["pair"].nunique(), "datasets": h["dataset"].nunique(),
             "headline gain vs VN": h["gain"].mean(), "headline CI (ds)": ci_s(*hci[b]),
             "CF records": len(f), "cell-eq": len(f) / (2 * R.N_SPLITS)}
        for col, lab in (("gain_vn", "CF 50/50 vs VN"), ("gain_best", "CF 50/50 vs best self"),
                         ("gain_sw_vn", "CF s_w vs VN"), ("gain_sw_best", "CF s_w vs best self")):
            r[lab] = f[col].mean()
            r[lab + " CI ds"] = ci_s(*cis[(col, "dataset")][b])
            r[lab + " CI pairs"] = ci_s(*cis[(col, "pair")][b])
        for col, lab in (("gain_best", "CF 50/50 vs best self+"), ("gain_sw_best", "CF s_w vs best self+")):
            r[lab] = fx[col].mean()
            r[lab + " CI ds"] = ci_s(*cis[(col + "_x", "dataset")][b])
            r[lab + " CI pairs"] = ci_s(*cis[(col + "_x", "pair")][b])
        r["mean w"] = f["w_f"].mean()
        rows.append(r)
    return {"table": pd.DataFrame(rows), "H": H, "CF": CF, "CFx": CFx}


def old_bins(CF: pd.DataFrame, H: pd.DataFrame) -> pd.DataFrame:
    rows = []
    ci = {k: R.cluster_boot_bin_means(CF, k, "bin_f", "dataset") for k in ("gain_vn", "gain_best", "gain_sw_vn", "gain_sw_best")}
    for b in R.BIN_NAMES:
        h = H[H["bin"] == b]
        f = CF[CF["bin_f"] == b]
        r = {"bin": b, "cells": len(h), "pairs": h["pair"].nunique(), "headline gain vs VN": h["gain"].mean()}
        for k, lab in (("gain_vn", "CF 50/50 vs VN"), ("gain_best", "CF 50/50 vs best self"), ("gain_sw_vn", "CF s_w vs VN"),
                       ("gain_sw_best", "CF s_w vs best self")):
            r[lab] = f[k].mean()
            r[lab + " CI ds"] = ci_s(*ci[k][b])
        rows.append(r)
    return pd.DataFrame(rows)


def per_cell_tests(cells_, H5: pd.DataFrame, L5: pd.DataFrame) -> pd.DataFrame:
    """Per headline cell: paired item bootstrap (2000) of s - A VN and s_w (LODO, 5 bins) - A VN; two-sided p; BH."""
    hk = H5.set_index(["pair", "dataset"])
    lk = L5.set_index(["pair", "dataset"])
    rows = []
    for cl in cells_:
        r0 = hk.loc[(cl.pair, cl.t)]
        v = R.orient(cl, r0["A"])
        w = lk.loc[(cl.pair, cl.t), "w_lodo"]
        s = (v.cA + v.pB) / 2
        sw = w * v.cA + (1 - w) * v.pB
        d, dr = R.boot_dist(v.cA, v.y, s)
        dw, drw = R.boot_dist(v.cA, v.y, sw)
        rows.append({"pair": cl.pair, "A": r0["A"], "B": r0["B"], "dataset": cl.t, "gap": r0["gap"], "bin": r0["bin5"],
                     "w_lodo": w, "d_s": d, "lo_s": np.percentile(dr, 2.5), "hi_s": np.percentile(dr, 97.5),
                     "p_s": R.boot_p_two_sided(dr), "d_sw": dw, "lo_sw": np.percentile(drw, 2.5),
                     "hi_sw": np.percentile(drw, 97.5), "p_sw": R.boot_p_two_sided(drw)})
    T = pd.DataFrame(rows)
    T["q_s"] = R.bh_adjust(T["p_s"])
    T["q_sw"] = R.bh_adjust(T["p_sw"])
    return T


def bh_summary(T: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for b in NAMES5 + ["all"]:
        g = T if b == "all" else T[T["bin"] == b]
        r = {"bin": b, "cells": len(g)}
        for k, lab in (("s", "50/50"), ("sw", "s_w")):
            r[f"{lab} better (unadj CI)"] = int((g[f"lo_{k}"] > 0).sum())
            r[f"{lab} worse (unadj CI)"] = int((g[f"hi_{k}"] < 0).sum())
            r[f"{lab} better (BH 5%)"] = int(((g[f"q_{k}"] <= 0.05) & (g[f"d_{k}"] > 0)).sum())
            r[f"{lab} worse (BH 5%)"] = int(((g[f"q_{k}"] <= 0.05) & (g[f"d_{k}"] < 0)).sum())
            r[f"{lab} share better BH"] = r[f"{lab} better (BH 5%)"] / max(1, len(g))
            r[f"{lab} share worse BH"] = r[f"{lab} worse (BH 5%)"] / max(1, len(g))
        rows.append(r)
    return pd.DataFrame(rows)


def selective5(cells_, H5, L5) -> tuple[pd.DataFrame, pd.DataFrame]:
    Hb = H5.copy()
    Hb["bin"] = Hb["bin5"]
    Lb = L5.copy()
    with R.using_bins(BINS5):
        SP = R.selective_section(cells_, Hb, Lb)
    m = SP.groupby(["bin", "score"])[["acc", "AUROC", "AURC", "selacc@80", "selacc@90", "ECE15", "Brier"]].mean().reset_index()
    m["bin"] = pd.Categorical(m["bin"], NAMES5, ordered=True)
    order = ["A VN", "A best self", "Peer s", "Peer s_w (LODO w)", "B alone (B VN, B answers)"]
    m["score"] = pd.Categorical(m["score"], order, ordered=True)
    m = m.sort_values(["bin", "score"])
    # dataset-cluster CIs of (Peer - A VN) differences
    piv = SP.pivot_table(index=["pair", "dataset", "bin"], columns="score", values=["AURC", "ECE15", "Brier", "selacc@90", "selacc@80"]).reset_index()
    diff = pd.DataFrame({"pair": piv["pair"], "dataset": piv["dataset"], "bin": piv["bin"]})
    for met in ("AURC", "ECE15", "Brier", "selacc@80", "selacc@90"):
        diff[f"{met} s-VN"] = piv[(met, "Peer s")] - piv[(met, "A VN")]
        diff[f"{met} sw-VN"] = piv[(met, "Peer s_w (LODO w)")] - piv[(met, "A VN")]
    rows = []
    for col in [c_ for c_ in diff.columns if c_.endswith("-VN")]:
        ci = R.cluster_boot_bin_means(diff, col, "bin", "dataset", names=NAMES5)
        for b in NAMES5:
            g = diff[diff["bin"] == b][col]
            rows.append({"metric diff": col, "bin": b, "mean": g.mean(), "95% CI (datasets)": ci_s(*ci[b], nd=4)})
    D = pd.DataFrame(rows).pivot(index="metric diff", columns="bin", values=["mean", "95% CI (datasets)"])
    return m, D


# ============================================================================ D: self-consistency vs Peer Check

def best_peer_oof(cA, yA, peers: dict, seed=0, two_sided=False, allowed=None) -> tuple[np.ndarray, list]:
    """Out-of-fold Peer Check score with the peer chosen on the other fold (2-fold, split `seed`):
    eligible peers have fold accuracy >= A's fold accuracy - PEER_WITHIN points (two_sided: also <= + PEER_WITHIN) and
    are in `allowed` (None = all); choose max fold AUROC of (cA + pB)/2.
    peers: B -> (pB, yB) aligned with cA. Returns (score, [chosen peer for fold-2 items, for fold-1 items])."""
    n = len(cA)
    out = np.full(n, np.nan)
    chosen = []
    f1, f2 = R.crossfit_splits(n, [seed])[0]
    for f, e in ((f1, f2), (f2, f1)):
        accA = yA[f].mean()
        best = None
        for B, (pB, yB) in peers.items():
            if allowed is not None and B not in allowed:
                continue
            ok = ~np.isnan(pB[f])
            if ok.sum() < 10:
                continue
            gap = 100 * (np.nanmean(yB[f][ok]) - accA)
            if gap < -PEER_WITHIN or (two_sided and gap > PEER_WITHIN):
                continue
            a = R.auroc(((cA + pB) / 2)[f], yA[f])
            if not np.isnan(a) and (best is None or a > best[1]):
                best = (B, a)
        if best is None:
            chosen.append(None)
            continue
        chosen.append(best[0])
        pB = peers[best[0]][0]
        out[e] = ((cA + pB) / 2)[e]
    return out, chosen


def sc_section(c, sct, rst, cost_pi) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, cmp_rows = [], []
    vn_models = [m for m in P.MODELS if any((m, VN, t) in c for t in P.BINARY)]
    for A in SC_K:
        for t in P.BINARY:
            if (A, t) not in sct or (A, VN, t) not in c:
                continue
            a = c[(A, VN, t)]
            a = a[a["confidence"].notna()]
            ids = a.index
            cA = a["confidence"].to_numpy(float)
            yA = a["correct"].astype(bool).to_numpy()
            ansA = a["answer"].astype(object).to_numpy()
            s = sct[(A, t)].reindex(ids)
            k = SC_K[A]
            sh = np.array([share_on(x, r) for x, r in zip(s["samples"], ansA)])
            sh1 = np.array([share_on(x, r, 1) for x, r in zip(s["samples"], ansA)])
            sh3 = np.array([share_on(x, r, 3) for x, r in zip(s["samples"], ansA)]) if k == 5 else None
            scores = {"VN": cA, "SC share on VN ans": sh, f"self-agree k={k}": (cA + sh) / 2, "self-agree k=1": (cA + sh1) / 2}
            if sh3 is not None:
                scores["self-agree k=3"] = (cA + sh3) / 2
            if (A, t) in rst:
                scores["vn_resample"] = rst[(A, t)].reindex(ids)["rs_conf"].to_numpy(float)
            peers = {}
            for B in vn_models:
                if B == A or (B, VN, t) not in c:
                    continue
                b = c[(B, VN, t)].reindex(ids)
                pB = R.peer_p(ansA, b["answer"].astype(object).to_numpy(), b["confidence"].to_numpy(float))
                pB = np.where(b["confidence"].isna().to_numpy(), np.nan, pB)
                peers[P.MODELS[B]] = (pB, b["correct"].astype(float).to_numpy())
            ck = cost_pi.set_index(["model", "method", "task"])["list_per_1k"]
            sc_cost = ck.get((A, SC, t), np.nan)
            cheap = {P.MODELS[B] for B in vn_models if B != A and ck.get((B, VN, t), np.inf) <= sc_cost}
            variants = {"Peer >=A-2 (CF)": best_peer_oof(cA, yA, peers),
                        "Peer +-2 only (CF)": best_peer_oof(cA, yA, peers, two_sided=True),
                        "Peer >=A-2, cost<=SC (CF)": best_peer_oof(cA, yA, peers, allowed=cheap)}
            oof, chosen = variants["Peer >=A-2 (CF)"]
            sc_c = s["sc_conf"].to_numpy(float)
            sc_y = s["sc_correct"].to_numpy(bool)
            unanim = float(np.mean([(x is not None) and len(x) == k and all(v == x[0] for v in x) and x[0] is not None
                                    for x in s["samples"]]))
            r = {"A": P.MODELS[A], "dataset": t, "k": k, "n": len(ids), "acc VN": yA.mean(), "acc SC": sc_y.mean(),
                 "SC unanimity": unanim, "AUROC SC (own answer)": R.auroc(sc_c, sc_y)}
            for nm, sc_ in scores.items():
                r[f"AUROC {nm}"] = R.auroc(sc_, yA)
            for vn_, (o_, ch_) in variants.items():
                r[f"AUROC {vn_}"] = R.auroc(o_, yA) if np.isfinite(o_).sum() > 10 else np.nan
                r[f"chosen {vn_}"] = " / ".join(str(x) for x in ch_)
                r[f"cover {vn_}"] = float(np.isfinite(o_).mean())
            r["SC $/1k list"] = sc_cost
            for B, (pB, yB) in peers.items():
                r[f"Peer {B}"] = R.auroc((cA + pB) / 2, yA)
                r[f"gap {B}"] = 100 * (np.nanmean(yB) - yA.mean())
            rows.append(r)
            # paired comparisons: Peer(best, CF) minus each self-only variant
            comps = {"SC (own answer)": (sc_c, sc_y)}
            comps.update({nm: (v, yA) for nm, v in scores.items()})
            for vn_, (o_, _) in variants.items():
                if np.isfinite(o_).sum() <= 10:
                    continue
                for nm, (sv, sy) in comps.items():
                    d, dr = R.boot_dist(sv, sy, o_, yA)
                    cmp_rows.append({"A": P.MODELS[A], "dataset": t, "peer": vn_, "vs": nm, "n": int((np.isfinite(o_) & np.isfinite(sv)).sum()),
                                     "delta (Peer CF - self)": d,
                                     "lo": np.percentile(dr, 2.5) if len(dr) else np.nan,
                                     "hi": np.percentile(dr, 97.5) if len(dr) else np.nan, "p": R.boot_p_two_sided(dr)})
    S = pd.DataFrame(rows)
    C = pd.DataFrame(cmp_rows)
    C["q (BH over all D tests)"] = R.bh_adjust(C["p"])
    return S, C


# ============================================================================ costs

def cost_per_item(sel: pd.DataFrame) -> pd.DataFrame:
    """Mean list / actual USD per item for every selected (model, method, task) run (own new calls only)."""
    rows = []
    for (m, me, t), g in sel.groupby(["model", "method", "task"]):
        ls, ac = [], []
        for u, cl in zip(g["usage"], g["client"]):
            u = json.loads(u) if isinstance(u, str) and u else {}
            cl = json.loads(cl) if isinstance(cl, str) and cl else {}
            a, b = record_cost(m, u, cl.get("via"))
            ls.append(a)
            ac.append(b)
        via = sorted({(json.loads(x) if isinstance(x, str) and x else {}).get("via") or "sync" for x in g["client"]})
        rows.append({"model": m, "method": me, "task": t, "n": len(g), "list_per_1k": 1000 * np.nanmean(ls),
                     "actual_per_1k": 1000 * np.nanmean(ac), "via": "+".join(via)})
    return pd.DataFrame(rows)


def sc_cost_table(cpi: pd.DataFrame) -> pd.DataFrame:
    k = cpi.set_index(["model", "method", "task"])
    rows = []
    for A in SC_K:
        for t in P.BINARY:
            if (A, SC, t) not in k.index:
                continue
            r = {"A": P.MODELS[A], "dataset": t, "k": SC_K[A],
                 "SC k label-only calls $/1k list": k.loc[(A, SC, t), "list_per_1k"],
                 "SC $/1k actual": k.loc[(A, SC, t), "actual_per_1k"], "SC via": k.loc[(A, SC, t), "via"],
                 "A VN call $/1k list": k.loc[(A, VN, t), "list_per_1k"] if (A, VN, t) in k.index else np.nan,
                 "vn_resample $/1k list": k.loc[(A, RS, t), "list_per_1k"] if (A, RS, t) in k.index else np.nan}
            peer = {P.MODELS[B]: k.loc[(B, VN, t), "list_per_1k"] for B in P.MODELS if B != A and (B, VN, t) in k.index}
            peer_a = {P.MODELS[B]: k.loc[(B, VN, t), "actual_per_1k"] for B in P.MODELS if B != A and (B, VN, t) in k.index}
            for B, v in peer.items():
                r[f"peer {B} VN $/1k list"] = v
                r[f"peer {B} VN $/1k actual"] = peer_a[B]
            rows.append(r)
    return pd.DataFrame(rows)


def cost_ledger(cache_dir: Path) -> pd.DataFrame:
    from harness.cachepaths import iter_cache_files
    rows = {}
    for path in iter_cache_files(Path(cache_dir)):
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if "usage" not in rec or "model" not in rec or not isinstance(rec.get("usage"), dict):
                    continue
                cl = rec.get("client") if isinstance(rec.get("client"), dict) else {}
                via = cl.get("via")
                scope = "paper (6 binary tasks)" if rec.get("task") in P.BINARY else "other tasks / pilots"
                for m, u in (rec["usage"].get("by_model") or {rec["model"]: rec["usage"]}).items():
                    lst, act = record_cost(m, u, via)
                    key = (provider_of(m), m, scope)
                    d = rows.setdefault(key, {"calls": 0, "in_tok": 0, "out_tok": 0, "list": 0.0, "actual": 0.0, "batch_calls": 0})
                    d["calls"] += u.get("n_calls") or 0
                    d["in_tok"] += u.get("input_tokens") or 0
                    d["out_tok"] += u.get("output_tokens") or 0
                    d["list"] += 0.0 if np.isnan(lst) else lst
                    d["actual"] += 0.0 if np.isnan(act) else act
                    if via and str(via).endswith("batch"):
                        d["batch_calls"] += u.get("n_calls") or 0
    return pd.DataFrame([{"provider": p, "model": m, "scope": s, **v} for (p, m, s), v in rows.items()])


# ============================================================================ E: stability

def stability(c, sct, rst) -> pd.DataFrame:
    rows = []
    for (m, t), r in rst.items():
        a = c[(m, VN, t)]
        r = r.join(a[["answer", "correct"]], how="inner")
        ok = r["rs_ans"].notna()
        agree = (r.loc[ok, "rs_ans"].astype(object) == r.loc[ok, "answer"].astype(object)).mean()
        rs_acc = (r.loc[ok, "rs_ans"].astype(object) == r.loc[ok, "gold"].astype(object)).mean()
        vn_acc_chk = (r["answer"].astype(object) == r["gold"].astype(object)).mean()
        row = {"model": P.MODELS[m], "dataset": t, "n resample parsed": int(ok.sum()), "VN-resample answer agreement": agree,
               "VN acc": float(r["correct"].mean()), "resample acc": rs_acc, "acc (answer==gold) check": vn_acc_chk,
               "VN-resample mean abs conf diff": float(np.nanmean(np.abs(r.loc[ok, "rs_c"].astype(float) - a.reindex(r.index[ok])["confidence"].astype(float))))}
        if (m, t) in sct:
            s = sct[(m, t)]
            k = SC_K[m]
            row["SC unanimity"] = float(np.mean([(x is not None) and len(x) == k and x[0] is not None and all(v == x[0] for v in x) for x in s["samples"]]))
            s1 = s.join(a[["answer"]], how="inner")
            row["SC sample-1 == VN answer"] = float(np.nanmean([share_on(x, r_, 1) for x, r_ in zip(s1["samples"], s1["answer"])]))
        rows.append(row)
    return pd.DataFrame(rows)


# ============================================================================ G: self-assessment by model

G_METHODS = [("VN", VN), ("TL", "token_logprobs"), ("SJ", "llm_judge"), ("ADV", "adversarial"), ("MRG", MRG),
             ("SC", SC), ("RS", RS)]


def _score_sets(c, m, short, me):
    """Per dataset: (score, correct) on the method's own answers; TL+VN combo on VN answers."""
    out = {}
    for t in P.BINARY:
        if short == "TL+VN":
            if (m, "token_logprobs", t) not in c or (m, VN, t) not in c:
                continue
            a = c[(m, VN, t)]
            g = c[(m, "token_logprobs", t)].reindex(a.index)
            tl = R.on_answer(g["confidence"].to_numpy(float), g["answer"].astype(object).to_numpy(), a["answer"].astype(object).to_numpy())
            out[t] = ((tl + a["confidence"].to_numpy(float)) / 2, a["correct"].astype(bool).to_numpy())
            continue
        g = c.get((m, me, t))
        if g is None:
            continue
        out[t] = (g["confidence"].to_numpy(float), g["correct"].astype(bool).to_numpy())
    return out


def _boot_mean_auroc(sets: dict, nb=NB):
    pts, draws = [], []
    for t, (s, y) in sets.items():
        ok = ~np.isnan(s)
        s, y = s[ok], y[ok]
        pts.append(R.auroc(s, y))
        draws.append(P.auroc_weighted(s, y, P._counts(len(s), nb, P.SEED)))
    return float(np.mean(pts)), np.nanmean(np.vstack(draws), axis=0)


def self_assessment(c) -> tuple[pd.DataFrame, dict]:
    rows = []
    for m, sm in P.MODELS.items():
        r = {"model": sm}
        for short, me in G_METHODS + [("TL+VN", None)]:
            sets = _score_sets(c, m, short, me)
            if not sets:
                continue
            pt, dr = _boot_mean_auroc(sets)
            r[short] = pt
            r[short + " CI"] = ci_s(np.percentile(dr, 2.5), np.percentile(dr, 97.5))
            r[short + " #ds"] = len(sets)
        accs = [float(c[(m, VN, t)]["correct"].mean()) for t in P.BINARY if (m, VN, t) in c]
        r["mean VN acc"] = float(np.mean(accs))
        rows.append(r)
    G = pd.DataFrame(rows)
    out = {}
    out["cap"] = spearman_resample_ci(G["mean VN acc"], G["VN"])
    # within-model difficulty: Spearman across datasets of the method's accuracy and AUROC, mean over models
    diff = {}
    for short, me in [("VN", VN), ("TL", "token_logprobs"), ("SJ", "llm_judge"), ("ADV", "adversarial")]:
        per, per_draw = {}, {}
        for m, sm in P.MODELS.items():
            sets = {t: (g["confidence"].to_numpy(float), g["correct"].astype(bool).to_numpy())
                    for t in P.BINARY if (g := c.get((m, me, t))) is not None}
            if len(sets) < 4:
                continue
            acc, au, dacc, dau = [], [], [], []
            for t, (s, y) in sets.items():
                ok = ~np.isnan(s)
                s2, y2 = s[ok], y[ok]
                W = P._counts(len(s2), 1000, P.SEED)
                acc.append(y.mean())
                au.append(R.auroc(s2, y2))
                dacc.append((W @ y2) / len(y2))
                dau.append(P.auroc_weighted(s2, y2, W))
            per[sm] = spearman(acc, au)
            dacc, dau = np.vstack(dacc), np.vstack(dau)
            per_draw[sm] = np.array([spearman(dacc[:, i], dau[:, i]) for i in range(dacc.shape[1])])
        mean_draw = np.nanmean(np.vstack(list(per_draw.values())), axis=0)
        rng = np.random.default_rng(0)
        vals = np.array(list(per.values()))
        mres = [np.nanmean(vals[rng.integers(0, len(vals), len(vals))]) for _ in range(NB)]
        diff[short] = {"per_model": per, "mean": float(np.nanmean(vals)), "item_ci": (np.nanpercentile(mean_draw, 2.5), np.nanpercentile(mean_draw, 97.5)),
                       "model_ci": (np.percentile(mres, 2.5), np.percentile(mres, 97.5))}
    out["diff"] = diff
    return G, out


# ============================================================================ compute all

def compute():
    sel = load_sel()
    c = P.cells(sel)
    sct, rst = sc_table(sel), rs_table(sel)
    res = {"coverage": coverage(c, sct)}
    cells_ = R.build_cells(c)
    H = R.headline_frame(cells_)
    CF = R.crossfit(cells_)
    cells_x = extend_cells(R.build_cells(c), c, sct, rst)
    CFx = R.crossfit(cells_x)
    mb = main_bins(H, CF, CFx)
    res.update(mb)
    res["old_bins"] = old_bins(CF, H)
    _, key2 = R.regression_section(H)
    res["key2"] = key2
    H5 = mb["H"]
    Hb = H5.copy()
    Hb["bin"] = Hb["bin5"]
    L5 = R.lodo_weights(cells_, Hb)
    res["L5"] = L5
    T = per_cell_tests(cells_, H5, L5)
    res["T"], res["BH"] = T, bh_summary(T)
    res["sel5"], res["sel5_diff"] = selective5(cells_, H5, L5)
    cpi = cost_per_item(sel)
    res["cpi"] = cpi
    res["sc"], res["sc_cmp"] = sc_section(c, sct, rst, cpi)
    res["sc_cost"] = sc_cost_table(cpi)
    res["stab"] = stability(c, sct, rst)
    res["J"] = R.judge_section(c)
    res["G"], res["G_extra"] = self_assessment(c)
    res["ledger"] = cost_ledger(P.ROOT / "cache")
    res["best_self_x"] = CFx["best_f"].value_counts(normalize=True)
    res["best_self"] = CF["best_f"].value_counts(normalize=True)
    res["selfcombo"] = R.self_combo_section(cells_, H)
    return res


if __name__ == "__main__":
    import pickle
    import sys
    res = compute()
    if "--pickle" in sys.argv:
        Path(sys.argv[sys.argv.index("--pickle") + 1]).write_bytes(pickle.dumps(res))
    else:
        from analysis.v3_render import render
        render(res)

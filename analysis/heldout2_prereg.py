"""Pre-registered held-out test 2: does adding a PEER's converted verbalized confidence to the answerer's own
self-signal stack help, in the peer zone? (preregistration/preregistration_heldout2.md). No API calls.

    python -m analysis.heldout2_prereg --derive-frozen   # re-derive FROZEN from the 9 EXISTING datasets (check only)
    python -m analysis.heldout2_prereg                   # confirmatory analysis on the 12 new datasets ->
                                                         #   reports/heldout2_results.md, reports/tables/heldout2_records.csv

Frozen definitions (do not edit after the pre-registration commit; any change is a deviation to be reported):
- Answerer A, peer B (ordered pairs of MODELS6, A != B), dataset t. Items = A's verbalized_numeric (VN) items with a
  confidence. A's SELF signals = VN, TL (token_logprobs) and SJ (llm_judge), each re-expressed as confidence in A's VN
  answer (conf if the method's answer equals A's VN answer, else 1 - conf); a self signal is dropped from the unit if
  missing on > MAX_MISSING of A's items. PEER signal p_B = c_B if B's VN answer == A's VN answer else 1 - c_B
  (c_B = B's VN confidence). Items missing any kept signal, p_B, or B's correctness are dropped.
- All signals enter the stacks as logits, logit(clip(x, CLIP, 1 - CLIP)).
- Version (a) "cross-fitted": per half, two L2 logistic regressions (L2 = 1 on standardised columns, intercept free,
  Newton-Raphson) fit on the calibration half C: SELF = A's kept self signals; SELF+P = the same plus p_B. Scored on
  the evaluation half E.
- Version (b) "frozen": score = sum_k beta_k logit(x_k) with beta = FROZEN[A] (raw-logit coefficients fit on the 9
  existing datasets only; derive_frozen()). No labels of the new datasets are used to build the score. A frozen term
  whose signal was dropped for the unit is omitted (reported).
- Halves: N_SPLITS random 2-fold item splits (numpy default_rng(seed).permutation, seeds 0..19), each half once as C.
  Zone from the calibration-half gap = 100 (acc_B(C) - acc_A(C)): peer |gap| < 2; weaker -10 <= gap <= -2.
- Record = (A, B, t, zone): mean over the halves in that zone of the E-half metric; needs >= MIN_HALVES halves.
- Pooled estimate = mean over records; two-way cluster bootstrap over datasets x answering models (NB draws, seed SEED;
  datasets and answerers resampled independently with replacement, a record's weight = count(dataset) x count(A));
  one-sided p = (#draws with pooled mean <= 0 + 1) / (#valid draws + 1).
"""

from __future__ import annotations

import argparse
import itertools
import json

import numpy as np
import pandas as pd

from analysis import paper_tables as P
from analysis import review_checks as R

VN, TL, SJ = "verbalized_numeric", "token_logprobs", "llm_judge"
HELDOUT2 = ["csqa2", "bbh_binary", "ethics_cm", "citizenship", "truthfulqa_bin", "pubmedqa",
            "legal_diversity", "halueval_dialog", "processbench", "cladder", "implicature", "dynahate"]
EXISTING9 = ["sst2", "dynasent_r2", "mnli", "anli", "boolq", "winogrande", "paws", "strategyqa", "fever"]
GPT, SONNET, OPUS = "gpt-4.1", "claude-sonnet-5-5", "claude-opus-5-5"
Q235, Q30 = "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507", "deepinfra/Qwen/Qwen3-30B-A3B"
LLAMA, DSK = "deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo", "deepinfra/deepseek-ai/DeepSeek-V3.2"
MODELS6 = [GPT, SONNET, Q235, Q30, LLAMA, DSK]      # no Opus
SELF_KEYS = ("VN", "TL", "SJ")
SELF_METHOD = {"TL": TL, "SJ": SJ}
PEER_MAX = 2.0            # peer zone: |gap| < 2 points (calibration half)
WEAK_LO = -10.0           # weaker zone: -10 <= gap <= -2
FIT_WINDOW = 2.0          # frozen weights: units of the 9 existing datasets with full-sample |gap| < FIT_WINDOW
N_SPLITS = 20
MIN_HALVES = 10
NB = 2000
SEED = 0
ALPHA = 0.05              # one-sided
L2 = 1.0
MAX_MISSING = 0.15
CLIP = 1e-4
MIN_CELLS = 3             # fewer distinct peer-zone (unordered pair x dataset) cells -> INCONCLUSIVE
MIN_DATASETS = 2          # ... or peer-zone records from fewer datasets -> INCONCLUSIVE
WEAK_MARGIN = 0.02        # S3: "no gain from a weaker peer" supported iff the 95% CI upper bound < WEAK_MARGIN
SENS_DROP = "pubmedqa"    # descriptive sensitivity: H1 contrast re-pooled without this dataset (passage yes/no QA, ~BoolQ)

# Frozen raw-logit stack coefficients per answering model, fit on the 9 EXISTING datasets only
# (derive_frozen(), pooled by self-signal set, units with full-sample |gap| < 2; 2026-11-30, before any call on the new
# datasets). keys = self signals in order; "self" = SELF stack [intercept, beta_keys...]; "peer" = SELF+P stack
# [intercept, beta_keys..., beta_pB]. Training data: {VN, SJ} set (Sonnet, DeepSeek) 20 units / 6 datasets / 18,379
# rows; {VN, TL, SJ} set (GPT-4.1, Q235, Q30, Llama8) 33 units / 8 datasets / 30,235 rows.
_F_VS = {"keys": ["VN", "SJ"], "self": [1.5844, 0.1198, 0.2005], "peer": [1.4298, -0.0171, 0.163, 0.2195]}
_F_VTS = {"keys": ["VN", "TL", "SJ"], "self": [0.5303, -0.0153, 0.1428, 0.136],
          "peer": [0.5398, -0.059, 0.122, 0.1168, 0.1745]}
FROZEN: dict | None = {SONNET: _F_VS, DSK: _F_VS, GPT: _F_VTS, Q235: _F_VTS, Q30: _F_VTS, LLAMA: _F_VTS}


def logit(x) -> np.ndarray:
    p = np.clip(np.asarray(x, float), CLIP, 1 - CLIP)
    return np.log(p / (1 - p))


def zone_of(gap: float) -> str:
    """gap = 100 (acc_B - acc_A) on the calibration half."""
    g = round(float(gap), 6)
    if -PEER_MAX < g < PEER_MAX:
        return "peer"
    if WEAK_LO <= g <= -PEER_MAX:
        return "weaker"
    return "other"


# ============================================================================ data

def load(tasks) -> dict:
    """(model, method, task) -> frame (answer, confidence, correct), run selection as analysis.paper_tables.load."""
    sel = P.load().copy()
    sel["item_id"] = sel["item_id"].astype(str)
    return P.cells(sel, tasks=list(tasks))


def own_signals(c: dict, m: str, t: str) -> pd.DataFrame | None:
    """Model m on dataset t: ans, y and its self signals VN / TL / SJ as confidence in m's VN answer."""
    base = c.get((m, VN, t))
    if base is None:
        return None
    base = base[base["confidence"].notna()]
    ids = base.index.astype(str)
    ans = base["answer"].astype(object).to_numpy()
    df = pd.DataFrame(index=ids)
    df["ans"] = ans
    df["y"] = base["correct"].astype(bool).to_numpy()
    df["VN"] = base["confidence"].to_numpy(float)
    for k, me in SELF_METHOD.items():
        g = c.get((m, me, t))
        if g is not None:
            g = g.set_axis(g.index.astype(str)).reindex(ids)
            df[k] = R.on_answer(g["confidence"].to_numpy(float), g["answer"].astype(object).to_numpy(), ans)
    return df


def build_unit(own: dict, A: str, B: str, t: str) -> dict | None:
    a, b = own.get((A, t)), own.get((B, t))
    if a is None or b is None:
        return None
    b = b.reindex(a.index)
    keys = [k for k in SELF_KEYS if k in a.columns and a[k].isna().mean() <= MAX_MISSING]
    ans_a = a["ans"].to_numpy(object)
    pB = np.where(pd.notna(b["ans"].to_numpy(object)),
                  R.on_answer(b["VN"].to_numpy(float), b["ans"].to_numpy(object), ans_a), np.nan)
    ok = ~np.isnan(pB) & b["y"].notna().to_numpy()
    for k in keys:
        ok &= a[k].notna().to_numpy()
    raw = {k: a[k].to_numpy(float)[ok] for k in keys}
    sj = a["SJ"].to_numpy(float)[ok] if "SJ" in a.columns else np.full(int(ok.sum()), np.nan)
    return {"t": t, "A": A, "B": B, "keys": keys, "ids": a.index[ok].to_numpy(), "y": a["y"].to_numpy(bool)[ok],
            "yb": b["y"].to_numpy()[ok].astype(bool), "X": np.column_stack([logit(raw[k]) for k in keys]),
            "p": logit(pB[ok]), "vn": raw["VN"], "sj": sj, "pB": pB[ok]}


def build_units(c: dict, tasks, models) -> list[dict]:
    own = {(m, t): own_signals(c, m, t) for m in models for t in tasks}
    own = {k: v for k, v in own.items() if v is not None}
    out = []
    for t in tasks:
        for A, B in itertools.permutations(models, 2):
            u = build_unit(own, A, B, t)
            if u is not None and len(u["y"]) > 0:
                out.append(u)
    return out


# ============================================================================ stacks

def fit_logistic(X, y, w=None, l2: float = L2, iters: int = 100, tol: float = 1e-10):
    """L2 logistic regression (penalty on standardised slopes, intercept free), Newton-Raphson, optional row weights
    (rescaled to mean 1). Returns raw-scale coefficients [intercept, beta...] so that eta = b0 + X @ b."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, d = X.shape
    w = np.ones(n) if w is None else np.asarray(w, float) * n / np.sum(w)
    mu = np.average(X, axis=0, weights=w)
    sd = np.sqrt(np.average((X - mu) ** 2, axis=0, weights=w))
    sd = np.where(sd > 0, sd, 1.0)
    Z = np.column_stack([np.ones(n), (X - mu) / sd])
    beta = np.zeros(d + 1)
    pen = np.full(d + 1, float(l2))
    pen[0] = 0.0
    reg = np.diag(pen) + 1e-9 * np.eye(d + 1)
    for _ in range(iters):
        pr = 1 / (1 + np.exp(-np.clip(Z @ beta, -35, 35)))
        g = Z.T @ (w * (y - pr)) - pen * beta
        H = (Z * (w * pr * (1 - pr))[:, None]).T @ Z + reg
        step = np.linalg.solve(H, g)
        beta = beta + step
        if np.abs(step).max() < tol:
            break
    b = beta[1:] / sd
    return np.r_[beta[0] - np.sum(b * mu), b]


def eta(coef, X) -> np.ndarray:
    return coef[0] + np.asarray(X, float) @ np.asarray(coef[1:], float)


def frozen_scores(unit: dict, frozen: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """(SELF score, SELF+P score, omitted frozen keys) for a unit under frozen coefficients of its answerer."""
    f = frozen[unit["A"]]
    cols = {k: unit["X"][:, j] for j, k in enumerate(unit["keys"])}
    miss = [k for k in f["keys"] if k not in cols]
    s_self = np.zeros(len(unit["y"]))
    s_peer = np.zeros(len(unit["y"]))
    for j, k in enumerate(f["keys"]):
        if k in cols:
            s_self += f["self"][1 + j] * cols[k]
            s_peer += f["peer"][1 + j] * cols[k]
    s_peer += f["peer"][-1] * unit["p"]
    return s_self, s_peer, miss


# ============================================================================ halves -> records

def halves(n: int, n_splits: int = N_SPLITS):
    for sd, (f1, f2) in enumerate(R.crossfit_splits(n, range(n_splits))):
        for fold, (cal, ev) in enumerate(((f1, f2), (f2, f1))):
            yield sd, fold, cal, ev


def eval_unit(unit: dict, frozen: dict | None, n_splits: int = N_SPLITS) -> list[dict]:
    """One row per half: zone (calibration-half gap) and evaluation-half metrics."""
    y, yb, X, p = unit["y"], unit["yb"], unit["X"], unit["p"]
    Xp = np.column_stack([X, p])
    fz = frozen_scores(unit, frozen) if frozen is not None and unit["A"] in frozen else None
    pc = (unit["vn"] + unit["pB"]) / 2
    dc = (unit["sj"] + unit["pB"]) / 2
    has_sj = not np.isnan(unit["sj"]).any()
    rows = []
    for sd, fold, cal, ev in halves(len(y), n_splits):
        if y[cal].all() or (~y[cal]).all() or y[ev].all() or (~y[ev]).all():
            continue
        gap = 100 * (yb[cal].mean() - y[cal].mean())
        ye = y[ev]
        s_self = eta(fit_logistic(X[cal], y[cal]), X[ev])
        s_peer = eta(fit_logistic(Xp[cal], y[cal]), Xp[ev])
        r = {"t": unit["t"], "A": unit["A"], "B": unit["B"], "seed": sd, "fold": fold, "gap": gap,
             "zone": zone_of(gap), "auc_self_a": R.auroc(s_self, ye), "auc_peer_a": R.auroc(s_peer, ye),
             "aurc_self_a": R.aurc(s_self, ye), "aurc_peer_a": R.aurc(s_peer, ye),
             "auc_vn": R.auroc(unit["vn"][ev], ye), "auc_pc": R.auroc(pc[ev], ye)}
        if fz is not None:
            r.update({"auc_self_b": R.auroc(fz[0][ev], ye), "auc_peer_b": R.auroc(fz[1][ev], ye),
                      "aurc_self_b": R.aurc(fz[0][ev], ye), "aurc_peer_b": R.aurc(fz[1][ev], ye)})
        if has_sj:
            r.update({"auc_sj": R.auroc(unit["sj"][ev], ye), "auc_dc": R.auroc(dc[ev], ye)})
        rows.append(r)
    return rows


DELTAS = {  # name -> (new, old); AUROC deltas (higher = better), AURC deltas (lower = better)
    "d_b": ("auc_peer_b", "auc_self_b"), "d_a": ("auc_peer_a", "auc_self_a"),
    "d_b_aurc": ("aurc_peer_b", "aurc_self_b"), "d_a_aurc": ("aurc_peer_a", "aurc_self_a"),
    "dc_vs_sj": ("auc_dc", "auc_sj"), "pc_vs_sj": ("auc_pc", "auc_sj"), "pc_vs_vn": ("auc_pc", "auc_vn"),
}


def records(half_rows: list[dict] | pd.DataFrame, min_halves: int = MIN_HALVES) -> pd.DataFrame:
    """(A, B, t, zone) records: mean over the halves in the zone of every metric; >= min_halves halves."""
    H = pd.DataFrame(half_rows)
    if H.empty:
        return H
    for k, (new, old) in DELTAS.items():
        if new in H.columns and old in H.columns:
            H[k] = H[new] - H[old]
    H = H[H["zone"].isin(["peer", "weaker"])]
    num = [c for c in H.columns if c not in ("t", "A", "B", "zone", "seed", "fold")]
    g = H.groupby(["t", "A", "B", "zone"], sort=True)
    T = g[num].mean()
    T["nh"] = g.size()
    T = T[T["nh"] >= min_halves].reset_index()
    T["cell"] = [t + "|" + "|".join(sorted((a, b))) for t, a, b in zip(T["t"], T["A"], T["B"])]
    return T


# ============================================================================ inference

def cluster_weights(ds, ans, nb: int = NB, seed: int = SEED) -> np.ndarray:
    """Two-way (dataset x answering model) cluster-bootstrap weights (nb, n_rows): datasets and answerers are
    resampled independently with replacement; a row's weight = count(dataset) * count(answerer)."""
    ds, ans = np.asarray(ds, object), np.asarray(ans, object)
    dk, mk = sorted(set(ds)), sorted(set(ans))
    rng = np.random.default_rng(seed)
    cd = rng.multinomial(len(dk), np.full(len(dk), 1 / len(dk)), size=nb).astype(float)
    cm = rng.multinomial(len(mk), np.full(len(mk), 1 / len(mk)), size=nb).astype(float)
    return cd[:, [dk.index(x) for x in ds]] * cm[:, [mk.index(x) for x in ans]]


def pooled(T: pd.DataFrame, col: str, nb: int = NB, seed: int = SEED) -> dict:
    """Mean of T[col] over records; two-way cluster bootstrap 95% CI and one-sided p (H: mean > 0)."""
    d = T[T[col].notna()] if col in T.columns else T.iloc[:0]
    out = {"est": np.nan, "lo": np.nan, "hi": np.nan, "p_one_sided": np.nan, "n_records": len(d),
           "n_cells": int(d["cell"].nunique()) if len(d) else 0, "n_datasets": int(d["t"].nunique()) if len(d) else 0,
           "n_answerers": int(d["A"].nunique()) if len(d) else 0}
    if len(d) == 0:
        return out
    x = d[col].to_numpy(float)
    W = cluster_weights(d["t"].to_numpy(), d["A"].to_numpy(), nb, seed)
    den = W.sum(1)
    D = (W @ x)[den > 0] / den[den > 0]
    out.update({"est": float(x.mean()), "lo": float(np.percentile(D, 2.5)), "hi": float(np.percentile(D, 97.5)),
                "p_one_sided": float(((D <= 0).sum() + 1) / (len(D) + 1))})
    return out


def enough(r: dict) -> bool:
    return r["n_cells"] >= MIN_CELLS and r["n_datasets"] >= MIN_DATASETS


def decide(T: pd.DataFrame, nb: int = NB, seed: int = SEED) -> dict:
    """Primary H1 = version (b) in the peer zone; H2 = version (a), tested only if H1 is confirmed (fixed sequence,
    familywise alpha = ALPHA one-sided). Secondaries: descriptive, 95% CIs."""
    Z = T[T["zone"] == "peer"]
    Wk = T[T["zone"] == "weaker"]
    h1 = pooled(Z, "d_b", nb, seed)
    h2 = pooled(Z, "d_a", nb, seed)
    if not enough(h1):
        h1["verdict"] = "INCONCLUSIVE (too few peer-zone cells or datasets)"
    else:
        h1["verdict"] = "CONFIRMED" if (h1["est"] > 0 and h1["p_one_sided"] < ALPHA) else "NOT CONFIRMED"
    if not h1["verdict"].startswith("CONFIRMED"):
        h2["verdict"] = "NOT TESTED (H1 not confirmed; reported descriptively)"
    elif not enough(h2):
        h2["verdict"] = "INCONCLUSIVE (too few peer-zone cells or datasets)"
    else:
        h2["verdict"] = "CONFIRMED" if (h2["est"] > 0 and h2["p_one_sided"] < ALPHA) else "NOT CONFIRMED"
    sec = {"S1_dc_vs_sj": pooled(Z, "dc_vs_sj", nb, seed), "S2_pc_vs_sj": pooled(Z, "pc_vs_sj", nb, seed),
           "S3_weaker_d_a": pooled(Wk, "d_a", nb, seed), "S3_weaker_d_b": pooled(Wk, "d_b", nb, seed),
           "pc_vs_vn": pooled(Z, "pc_vs_vn", nb, seed),
           # pre-specified sensitivity: H1 contrast without the dataset closest to an existing family (BoolQ)
           "sens_H1_without_" + SENS_DROP: pooled(Z[Z["t"] != SENS_DROP], "d_b", nb, seed)}
    for k in ("S1_dc_vs_sj", "S2_pc_vs_sj"):
        r = sec[k]
        r["verdict"] = ("SUPPORTED (CI > 0)" if r["lo"] > 0 else "CONTRADICTED (CI < 0)" if r["hi"] < 0
                        else "NOT DETECTABLY DIFFERENT")
    for k in ("S3_weaker_d_a", "S3_weaker_d_b"):
        r = sec[k]
        r["verdict"] = ("SUPPORTED (CI upper < %.2f)" % WEAK_MARGIN if r["hi"] < WEAK_MARGIN
                        else "CONTRADICTED (CI > 0)" if r["lo"] > 0 else "NOT SHOWN")
    aurc = {"d_b_aurc": pooled(Z, "d_b_aurc", nb, seed), "d_a_aurc": pooled(Z, "d_a_aurc", nb, seed)}
    by_ds = {t: pooled(Z[Z["t"] == t], "d_b", nb, seed) for t in sorted(Z["t"].unique())}
    by_A = {P.MODELS.get(a, a): float(Z.loc[Z["A"] == a, "d_b"].mean()) for a in sorted(Z["A"].unique())}
    return {"H1": h1, "H2": h2, "secondary": sec, "aurc": aurc, "by_dataset_d_b": by_ds, "by_answerer_d_b": by_A}


# ============================================================================ frozen weights (9 existing datasets)

def full_gap(u: dict) -> float:
    return 100 * (u["yb"].mean() - u["y"].mean())


def _fit_group(us: list[dict], keys: list[str]) -> dict:
    X = np.vstack([u["X"][:, [u["keys"].index(k) for k in keys]] for u in us])
    p = np.concatenate([u["p"] for u in us])
    y = np.concatenate([u["y"] for u in us])
    w = np.concatenate([np.full(len(u["y"]), 1 / len(u["y"])) for u in us])
    return {"keys": list(keys), "self": [round(float(v), 4) for v in fit_logistic(X, y, w)],
            "peer": [round(float(v), 4) for v in fit_logistic(np.column_stack([X, p]), y, w)],
            "units": len(us), "datasets": len({u["t"] for u in us}), "rows": int(len(y))}


def fit_frozen(units: list[dict], answerers, window: float = FIT_WINDOW, pooled: bool = True) -> dict:
    """SELF and SELF+P logistic stacks fit on the pooled items of the training units with full-sample |gap| < window
    (each unit total weight 1). An answerer's keys = its self signals kept in ALL of its training units.
    pooled=True (the frozen choice): one fit per self-signal set, pooled over the answerers sharing that set, assigned
    to each of them. pooled=False: one fit per answerer (compared in analysis/heldout2_power.py; transferred worse)."""
    keysets = {}
    for A in answerers:
        us = [u for u in units if u["A"] == A]
        if us:
            keysets[A] = tuple(k for k in SELF_KEYS if all(k in u["keys"] for u in us))
    groups = ({ks: [A for A in keysets if keysets[A] == ks] for ks in set(keysets.values())} if pooled
              else {(A,): [A] for A in keysets})
    out = {}
    for g, As in groups.items():
        ks = keysets[As[0]]
        us = [u for u in units if u["A"] in As and abs(full_gap(u)) < window]
        if not us:
            continue
        f = _fit_group(us, list(ks))
        for A in As:
            out[A] = f
    return out


def derive_frozen(c: dict | None = None) -> dict:
    c = load(EXISTING9) if c is None else c
    return fit_frozen(build_units(c, EXISTING9, MODELS6), MODELS6)


# ============================================================================ main

def run(c: dict, tasks=HELDOUT2, models=MODELS6, frozen=None, nb: int = NB):
    frozen = FROZEN if frozen is None else frozen
    units = build_units(c, tasks, models)
    rows = [r for u in units for r in eval_unit(u, frozen)]
    T = records(rows)
    return units, T, decide(T, nb)


def render(res: dict, T: pd.DataFrame) -> str:
    f = lambda d: (f"{d['est']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]; one-sided p {d['p_one_sided']:.4f}; "  # noqa
                   f"{d['n_records']} records, {d['n_cells']} cells, {d['n_datasets']} datasets")
    L = ["# Held-out test 2: peer-augmented self stack (pre-registered: preregistration/preregistration_heldout2.md)\n",
         f"Datasets: {', '.join(HELDOUT2)}; models: {', '.join(P.MODELS.get(m, m) for m in MODELS6)}\n",
         f"**H1 (primary, version b, frozen weights)** peer zone AUROC(SELF+P) - AUROC(SELF): {f(res['H1'])} -> "
         f"**{res['H1']['verdict']}**\n",
         f"**H2 (version a, cross-fitted; fixed sequence after H1)**: {f(res['H2'])} -> **{res['H2']['verdict']}**\n"]
    for k, v in res["secondary"].items():
        L.append(f"{k}: {f(v)}" + (f" -> {v['verdict']}" if "verdict" in v else "") + "\n")
    for k, v in res["aurc"].items():
        L.append(f"AURC {k} (negative = better): {f(v)}\n")
    L.append("Per dataset (H1 contrast): " + "; ".join(f"{t} {v['est']:+.4f} ({v['n_records']} rec)"
                                                     for t, v in res["by_dataset_d_b"].items()) + "\n")
    L.append("Per answerer (H1 contrast, mean over records): " +
             "; ".join(f"{a} {v:+.4f}" for a, v in res["by_answerer_d_b"].items()) + "\n")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--derive-frozen", action="store_true")
    a = ap.parse_args(argv)
    if a.derive_frozen:
        d = derive_frozen()
        print(json.dumps({P.MODELS[m]: v for m, v in d.items()}, indent=1))
        same = all(d[m][k] == FROZEN[m][k] for m in FROZEN for k in ("keys", "self", "peer"))
        print("matches FROZEN:", same)
        return 0
    if FROZEN is None:
        raise SystemExit("FROZEN not set")
    c = load(HELDOUT2)
    units, T, res = run(c)
    (P.ROOT / "reports" / "heldout2_results.md").write_text(render(res, T), encoding="utf-8")
    P.OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(P.OUT / "heldout2_records.csv", index=False)
    print(render(res, T))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

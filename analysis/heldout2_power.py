"""Power check for the second pre-registered held-out test (preregistration/preregistration_heldout2.md). No API calls.

    python -m analysis.heldout2_power [--sims 1000] [--cache DIR]   # -> reports/heldout2_power.md (+ csv)

1. Existing evidence. On the 9 existing binary datasets, the exact pre-registered record machinery of
   analysis/heldout2_prereg.py (A's VN/TL/SJ self stack vs the same + p_B; 20 splits x 2 folds; zones on the
   calibration half; records = (A, B, t, zone) with >= 10 halves): version (a) cross-fitted, and version (b) with
   frozen weights estimated LEAVE-ONE-DATASET-OUT (weights fit on the other 8 datasets), which is what version (b)
   does on new data. Three ways to fit the frozen weights are compared there (per answerer |gap|<2, per answerer
   |gap|<5, pooled over answerers with the same self-signal set |gap|<2); the pre-registration freezes the best one.
2. Variance components of the record contrast (peer zone, 6 models): REML for d = mu + dataset + answerer +
   cell (unordered pair x dataset) + residual.
3. Simulation of the planned design: the 12 new datasets with n as planned, 6 models (no Opus); per dataset
   a model-accuracy vector drawn from a template (hard: anli / winogrande / strategyqa; wide: the same with deviations
   from the template mean x1.5; all9: any of the 9) + N(0, 2^2) jitter; calibration-half gaps simulated from the
   pair's disagreement rate; records where >= 10 of 40 halves fall in the zone; record contrasts = delta + the REML
   random effects (residual scaled by 1000 / n); the pre-registered pooled test (two-way cluster bootstrap, one-sided
   alpha .05, >= 3 cells and >= 2 datasets) applied to each simulated data set.
"""

from __future__ import annotations

import argparse
import itertools
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import heldout2_prereg as H
from analysis import paper_tables as P
from analysis import review_checks as R

MODELS7 = H.MODELS6 + [H.OPUS]
SHORT = P.MODELS
HARD = ["anli", "winogrande", "strategyqa"]
N_PLAN = {"csqa2": 1000, "citizenship": 1000, "bbh_binary": 1000, "ethics_cm": 1000, "pubmedqa": 890,
          "truthfulqa_bin": 790, "legal_diversity": 1000, "halueval_dialog": 1000, "processbench": 1000,
          "cladder": 1000, "implicature": 716, "dynahate": 1000}
PLAN_ORDER = ["csqa2", "citizenship", "bbh_binary", "ethics_cm", "pubmedqa", "truthfulqa_bin",
              "legal_diversity", "halueval_dialog", "processbench", "cladder", "implicature", "dynahate"]
FINAL_D = 12              # the frozen design: all 12 datasets of PLAN_ORDER, 6 models (no Opus)
JITTER = 2.0
GAP_PRUNE = (-15.0, 6.0)
OUT_MD = P.ROOT / "reports" / "heldout2_power.md"


# ============================================================================ 1. existing evidence

VARIANTS = {   # ways to fit the frozen weights, compared leave-one-dataset-out; pooled_w2 is the frozen choice
    "perA_w2": lambda us, As: H.fit_frozen(us, As, 2.0, pooled=False),
    "perA_w5": lambda us, As: H.fit_frozen(us, As, 5.0, pooled=False),
    "pooled_w2": lambda us, As: H.fit_frozen(us, As, 2.0, pooled=True),
    "pooled_w5": lambda us, As: H.fit_frozen(us, As, 5.0, pooled=True),
}


def frozen_halves(unit: dict, frozen: dict, tag: str) -> list[dict]:
    if unit["A"] not in frozen:
        return []
    s0, s1, _ = H.frozen_scores(unit, frozen)
    y, yb = unit["y"], unit["yb"]
    out = []
    for sd, fold, cal, ev in H.halves(len(y)):
        if y[cal].all() or (~y[cal]).all() or y[ev].all() or (~y[ev]).all():
            continue
        out.append({"t": unit["t"], "A": unit["A"], "B": unit["B"], "seed": sd, "fold": fold,
                    f"d_b_{tag}": R.auroc(s1[ev], y[ev]) - R.auroc(s0[ev], y[ev])})
    return out


def existing(cache: Path | None = None) -> dict:
    pk = None if cache is None else Path(cache) / "heldout2_power_existing.pkl"
    if pk is not None and pk.exists():
        return pickle.loads(pk.read_bytes())
    t0 = time.time()
    c = H.load(H.EXISTING9)
    units_all = H.build_units(c, H.EXISTING9, MODELS7)
    units = [u for u in units_all if GAP_PRUNE[0] <= H.full_gap(u) <= GAP_PRUNE[1]]
    halves = []
    for u in units:
        halves += H.eval_unit(u, None)
    Hd = pd.DataFrame(halves)
    key = ["t", "A", "B", "seed", "fold"]
    for tag, fn in VARIANTS.items():
        for six in (True, False):
            As = H.MODELS6 if six else MODELS7
            tg = tag + ("" if six else "_7")
            rows = []
            for t in H.EXISTING9:   # leave-one-dataset-out
                train = [u for u in units_all if u["t"] != t and u["A"] in As and u["B"] in As]
                fz = fn(train, As)
                for u in units:
                    if u["t"] == t and u["A"] in As and u["B"] in As:
                        rows += frozen_halves(u, fz, tg)
            Hd = Hd.merge(pd.DataFrame(rows), on=key, how="left")
    # disagreement structure for the gap simulation
    dis = pd.DataFrame([{"t": u["t"], "A": u["A"], "B": u["B"], "n": len(u["y"]), "eA": 1 - u["y"].mean(),
                         "eB": 1 - u["yb"].mean(), "dis": float((u["y"] != u["yb"]).mean())} for u in units_all])
    acc = pd.DataFrame({t: {m: c[(m, H.VN, t)]["correct"].mean() * 100 for m in MODELS7 if (m, H.VN, t) in c}
                        for t in H.EXISTING9})
    out = {"halves": Hd, "dis": dis, "acc": acc, "secs": time.time() - t0}
    if pk is not None:
        pk.parent.mkdir(parents=True, exist_ok=True)
        pk.write_bytes(pickle.dumps(out))
    return out


def records_for(Hd: pd.DataFrame, models) -> pd.DataFrame:
    d = Hd[Hd["A"].isin(models) & Hd["B"].isin(models)]
    return H.records(d)


# ============================================================================ 2. variance components (REML)

def nelder_mead(f, x0, step=0.7, iters=600, tol=1e-9):
    x0 = np.asarray(x0, float)
    n = len(x0)
    S = [x0] + [x0 + step * np.eye(n)[i] for i in range(n)]
    F = [f(s) for s in S]
    for _ in range(iters):
        o = np.argsort(F)
        S, F = [S[i] for i in o], [F[i] for i in o]
        if abs(F[-1] - F[0]) < tol:
            break
        c = np.mean(S[:-1], axis=0)
        xr = c + (c - S[-1])
        fr = f(xr)
        if fr < F[0]:
            xe = c + 2 * (c - S[-1])
            fe = f(xe)
            S[-1], F[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < F[-2]:
            S[-1], F[-1] = xr, fr
        else:
            xc = c + 0.5 * (S[-1] - c)
            fc = f(xc)
            if fc < F[-1]:
                S[-1], F[-1] = xc, fc
            else:
                S = [S[0]] + [S[0] + 0.5 * (s - S[0]) for s in S[1:]]
                F = [F[0]] + [f(s) for s in S[1:]]
    return S[int(np.argmin(F))]


def reml(y, groups: dict) -> dict:
    """REML variance components for y = mu + sum_k Z_k u_k + e (crossed random intercepts)."""
    y = np.asarray(y, float)
    n = len(y)
    Zs, Zm, levs = {}, {}, {}
    for k, g in groups.items():
        lev = sorted(set(g))
        Z = np.zeros((n, len(lev)))
        Z[np.arange(n), [lev.index(x) for x in g]] = 1
        Zs[k], Zm[k], levs[k] = Z @ Z.T, Z, lev
    names = list(Zs)
    X = np.ones((n, 1))

    def nll(lv):
        v = np.exp(lv)
        V = v[-1] * np.eye(n)
        for s, k in zip(v[:-1], names):
            V += s * Zs[k]
        try:
            L = np.linalg.cholesky(V)
        except np.linalg.LinAlgError:
            return 1e10
        Vi = np.linalg.inv(V)
        XtViX = X.T @ Vi @ X
        b = np.linalg.solve(XtViX, X.T @ Vi @ y)
        r = y - X @ b
        return 0.5 * (2 * np.log(np.diag(L)).sum() + np.log(np.linalg.det(XtViX)) + r @ Vi @ r)

    v0 = np.var(y) / (len(names) + 1)
    lv = nelder_mead(nll, np.full(len(names) + 1, np.log(max(v0, 1e-8))))
    lv = nelder_mead(nll, lv, step=0.3)
    v = np.exp(lv)
    out = {k: float(s) for k, s in zip(names, v[:-1])}
    out["resid"] = float(v[-1])
    V = v[-1] * np.eye(n) + sum(s * Zs[k] for s, k in zip(v[:-1], names))
    Vi = np.linalg.inv(V)
    out["mu"] = float((X.T @ Vi @ y)[0] / (X.T @ Vi @ X)[0, 0])
    out["mean"] = float(y.mean())
    out["n"] = n
    r = Vi @ (y - out["mu"])
    out["blup"] = {k: dict(zip(levs[k], s * (Zm[k].T @ r))) for s, k in zip(v[:-1], names)}
    return out


# ============================================================================ 3. simulation

def gap_sd_model(dis: pd.DataFrame) -> float:
    """k in dis ~= k (eA + eB) (least squares through 0) for the half-gap noise."""
    x = (dis["eA"] + dis["eB"]).to_numpy()
    y = dis["dis"].to_numpy()
    return float((x @ y) / (x @ x))


def sim_accuracies(acc: pd.DataFrame, models, scenario: str, rng) -> np.ndarray:
    pool = HARD if scenario in ("hard", "wide") else H.EXISTING9
    t = pool[rng.integers(len(pool))]
    a = acc.loc[models, t].to_numpy(float)
    if scenario == "wide":
        a = a.mean() + 1.5 * (a - a.mean())
    return np.clip(a + rng.normal(0, JITTER, len(a)), 50.5, 99.5)


def sim_records(acc_vec, models, n, kdis, rng, n_splits=H.N_SPLITS) -> list[tuple]:
    """(A, B, zone) record list for one simulated dataset (ordered pairs; >= MIN_HALVES halves in the zone)."""
    out = []
    for i, j in itertools.permutations(range(len(models)), 2):
        g = acc_vec[j] - acc_vec[i]
        e = (200 - acc_vec[i] - acc_vec[j]) / 100
        dis = max(kdis * e, abs(g) / 100 + 1e-3)
        s = 100 * np.sqrt(max(dis - (g / 100) ** 2, 1e-6) / n)
        eps = rng.normal(0, s, n_splits)
        gaps = np.r_[g + eps, g - eps]
        for zone, m in (("peer", np.abs(gaps) < H.PEER_MAX), ("weaker", (gaps >= H.WEAK_LO) & (gaps <= -H.PEER_MAX))):
            if m.sum() >= H.MIN_HALVES:
                out.append((models[i], models[j], zone))
    return out


POOL = {"csqa2": 2541, "citizenship": 9306, "bbh_binary": 1187, "ethics_cm": 1704, "pubmedqa": 890,
        "truthfulqa_bin": 790, "legal_diversity": 1800, "halueval_dialog": 10000, "processbench": 1400,
        "cladder": 10112, "implicature": 716, "dynahate": 4120}


def plan(D: int, n_mult: float = 1.0) -> list[tuple[str, int]]:
    """(dataset, n) for the first D planned datasets; beyond 12, hypothetical extra datasets with n = 1000."""
    out = [(t, int(min(POOL[t], round(N_PLAN[t] * n_mult)))) for t in PLAN_ORDER[:D]]
    out += [(f"extra{i}", int(1000 * n_mult)) for i in range(max(0, D - len(PLAN_ORDER)))]
    return out


def pooled_ds(T: pd.DataFrame, col: str, nb: int = H.NB, seed: int = H.SEED) -> dict:
    """Alternative (NOT the pre-registered test): one-way cluster bootstrap over datasets only (answering models
    treated as fixed, which they are: the same 6 models)."""
    x = T[col].to_numpy(float)
    ds = T["t"].to_numpy()
    dk = sorted(set(ds))
    cd = np.random.default_rng(seed).multinomial(len(dk), np.full(len(dk), 1 / len(dk)), size=nb).astype(float)
    W = cd[:, [dk.index(t) for t in ds]]
    den = W.sum(1)
    D = (W @ x)[den > 0] / den[den > 0]
    return {"est": float(x.mean()), "p_one_sided": float(((D <= 0).sum() + 1) / (len(D) + 1))}


def simulate(acc, models, datasets, scenario, comps: dict, deltas, kdis, sims, seed=1, nb=H.NB,
             fixed_A: dict | None = None) -> dict:
    """Power of the pre-registered pooled test (and of the dataset-only alternative) for each delta; record / cell
    counts. fixed_A: answerer effects held fixed (same models as the existing data); models missing from it (Opus)
    get a random effect per simulated study. None: every answerer effect is redrawn per study."""
    rng = np.random.default_rng(seed)
    hits = {d: 0 for d in deltas}
    hits_ds = {d: 0 for d in deltas}
    nrec, ncell, nds = [], [], []
    for _ in range(sims):
        recs = []
        for t, n in datasets:
            a = sim_accuracies(acc, models, scenario, rng)
            for A, B, z in sim_records(a, models, n, kdis, rng):
                if z == "peer":
                    recs.append((t, A, B))
        nrec.append(len(recs))
        cells = {(t, *sorted((A, B))) for t, A, B in recs}
        ncell.append(len(cells))
        nds.append(len({r[0] for r in recs}))
        if not recs:
            continue
        nmap = dict(datasets)
        T = pd.DataFrame(recs, columns=["t", "A", "B"])
        T["cell"] = [f"{t}|{'|'.join(sorted((a, b)))}" for t, a, b in recs]
        ut = {t: rng.normal(0, np.sqrt(comps["t"])) for t, _ in datasets}
        uA = {m: (fixed_A[m] if fixed_A is not None and m in fixed_A else rng.normal(0, np.sqrt(comps["A"])))
              for m in models}
        uc = {c: rng.normal(0, np.sqrt(comps["cell"])) for c in T["cell"].unique()}
        noise = np.array([rng.normal(0, np.sqrt(comps["resid"] * 1000 / nmap[t])) for t in T["t"]])
        base = np.array([ut[t] + uA[a] + uc[c] for t, a, c in zip(T["t"], T["A"], T["cell"])]) + noise
        for d in deltas:
            T["x"] = d + base
            r = H.pooled(T, "x", nb)
            ok = H.enough(r)
            if ok and r["est"] > 0 and r["p_one_sided"] < H.ALPHA:
                hits[d] += 1
            r2 = pooled_ds(T, "x", nb)
            if ok and r2["est"] > 0 and r2["p_one_sided"] < H.ALPHA:
                hits_ds[d] += 1
    return {"power": {d: hits[d] / sims for d in deltas}, "power_ds": {d: hits_ds[d] / sims for d in deltas},
            "records": float(np.mean(nrec)), "cells": float(np.mean(ncell)), "datasets": float(np.mean(nds)),
            "p_enough": float(np.mean([(c >= H.MIN_CELLS) and (k >= H.MIN_DATASETS) for c, k in zip(ncell, nds)]))}


def replay_check(acc, models, kdis, sims, seed=7) -> float:
    """Validation of the record-count model: expected peer-zone cells when each of the 9 existing datasets is replayed
    with its own observed accuracies (no jitter) and n = 1000."""
    rng = np.random.default_rng(seed)
    tot = []
    for _ in range(sims):
        cells = set()
        for t in H.EXISTING9:
            a = acc.loc[models, t].to_numpy(float)
            for A, B, z in sim_records(a, models, 1000 if t != "dynasent_r2" else 480, kdis, rng):
                if z == "peer":
                    cells.add((t, *sorted((A, B))))
        tot.append(len(cells))
    return float(np.mean(tot))


PRIMARY_VARIANT = "pooled_w2"
HDR = ("| models | scenario | D | n | answerer effects | E[peer records] | E[cells] | P(>=3 cells, >=2 ds) | version "
       "| size (delta=0) | power +0.02 | power +0.03 | power obs | alt size | alt +0.02 | alt +0.03 |")


def fmt(r: dict) -> str:
    return (f"{r['est']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}], p1={r['p_one_sided']:.4f} "
            f"({r['n_records']} rec / {r['n_cells']} cells / {r['n_datasets']} ds)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=1000)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--stage", choices=["existing", "all"], default="all")
    a = ap.parse_args(argv)
    ex = existing(Path(a.cache) if a.cache else None)
    print(f"existing: {len(ex['halves'])} halves ({ex['secs']:.0f}s)", flush=True)
    Hd, acc, dis = ex["halves"], ex["acc"], ex["dis"]
    L = ["# Power check for held-out test 2 (peer-augmented self stack)\n",
         "Code: `analysis/heldout2_power.py` (no API calls; reads results/ only). Record machinery = the frozen "
         "`analysis/heldout2_prereg.py`. Existing data = the 9 binary datasets already run (sst2, dynasent_r2, mnli, "
         "anli, boolq, winogrande, paws, strategyqa, fever). Contrast = AUROC(A's VN/TL/SJ logistic stack + p_B) - "
         "AUROC(the same stack without p_B); peer zone = calibration-half |gap| < 2.\n",
         "## 1. Existing evidence (records as pre-registered)\n",
         "Version (b) on existing data uses LEAVE-ONE-DATASET-OUT frozen weights (fit on the other 8 datasets), i.e. "
         "exactly what version (b) does on a new dataset.\n",
         "| models | contrast | peer zone (pooled, two-way cluster 95% CI) |", "|---|---|---|"]
    T6 = records_for(Hd, H.MODELS6)
    T7 = records_for(Hd, MODELS7)
    for ms, lab, T in ((H.MODELS6, "6 (no Opus)", T6), (MODELS7, "7 (with Opus)", T7)):
        Z = T[T["zone"] == "peer"]
        sfx = "" if ms is H.MODELS6 else "_7"
        for col in ["d_a"] + [f"d_b_{v}{sfx}" for v in VARIANTS]:
            if col in Z.columns:
                r = H.pooled(Z, col)
                L.append(f"| {lab} | {col} | {fmt(r)} |")
                print(lab, col, fmt(r), flush=True)
    vb = f"d_b_{PRIMARY_VARIANT}"
    Z6 = T6[T6["zone"] == "peer"].copy()
    W6 = T6[T6["zone"] == "weaker"]
    L += ["", f"Frozen-weight fitting rule chosen for the pre-registration: **{PRIMARY_VARIANT}** (one stack per "
          "self-signal set, pooled over the answerers that share it, fit on existing units with full-sample |gap| < 2):"
          " best leave-one-dataset-out transfer above.\n",
          "Secondary contrasts on the existing data (6 models; descriptive):\n",
          f"- weaker zone (B weaker by 2-10): d_a {fmt(H.pooled(W6, 'd_a'))}; d_b {fmt(H.pooled(W6, vb))}",
          f"- peer zone Double Check (SJ_A + p_B)/2 - SJ_A: {fmt(H.pooled(Z6, 'dc_vs_sj'))}",
          f"- peer zone Peer Check (VN_A + p_B)/2 - SJ_A: {fmt(H.pooled(Z6, 'pc_vs_sj'))}",
          f"- peer zone AURC, version (a) (negative = better): {fmt(H.pooled(Z6, 'd_a_aurc'))}", ""]
    per = Z6.groupby("t").agg(records=("d_a", "size"), cells=("cell", "nunique"), d_a=("d_a", "mean"), d_b=(vb, "mean"))
    L += ["Per dataset (6 models, peer zone):\n", "| dataset | records | cells | mean d_a | mean d_b |", "|---|---|---|---|---|"]
    L += [f"| {t} | {r.records} | {r.cells} | {r.d_a:+.3f} | {r.d_b:+.3f} |" for t, r in per.iterrows()]
    acc6 = acc.loc[H.MODELS6].rename(index=SHORT)
    L += ["", "VN accuracy (%) of the 6 models on the existing datasets:\n",
          "| model | " + " | ".join(acc6.columns) + " |", "|---" * (len(acc6.columns) + 1) + "|"]
    L += [f"| {m} | " + " | ".join(f"{v:.1f}" for v in r) + " |" for m, r in acc6.iterrows()]

    # ---------------- variance components
    comps = {}
    for col in ("d_a", vb):
        comps[col] = reml(Z6[col].to_numpy(), {"t": Z6["t"].tolist(), "A": Z6["A"].tolist(), "cell": Z6["cell"].tolist()})
        print(col, comps[col], flush=True)
    L += ["", "## 2. Variance components of the record contrast (peer zone, 6 models, REML)\n",
          "| contrast | REML mean | raw mean | sd dataset | sd answerer | sd cell | sd residual | records |",
          "|---|---|---|---|---|---|---|---|"]
    for col, cp in comps.items():
        L.append(f"| {col} | {cp['mu']:+.4f} | {cp['mean']:+.4f} | {np.sqrt(cp['t']):.4f} | {np.sqrt(cp['A']):.4f} | "
                 f"{np.sqrt(cp['cell']):.4f} | {np.sqrt(cp['resid']):.4f} | {cp['n']} |")
    if a.stage == "existing":
        print("\n".join(L))
        return 0

    # ---------------- simulation
    kdis = gap_sd_model(dis)
    rep6 = replay_check(acc, H.MODELS6, kdis, 200)
    obs6 = Z6["cell"].nunique()
    L += ["", "## 3. Simulated power of the planned design\n",
          f"Gap noise: disagreement rate ~= {kdis:.3f} x (err_A + err_B) (least squares over all existing pairs). "
          f"Validation: replaying the 9 existing datasets' own accuracies through the record model gives "
          f"{rep6:.1f} expected peer-zone cells (6 models) vs **{obs6} observed** (records need >= 10 of 40 halves "
          "in the zone).\n",
          f"Each configuration: {a.sims} simulated studies; per simulated dataset a template's accuracies + N(0, "
          f"{JITTER:g}^2) jitter; n per dataset as planned ({', '.join(f'{t} {N_PLAN[t]}' for t in PLAN_ORDER)}; "
          "the first D in that order); record contrasts = delta + "
          "dataset + answerer + cell effects + residual (REML components of section 2; residual variance x 1000/n). "
          "**Answerer effects fixed** (`fixed`, default): the 6 models are the same as in the existing data, so "
          "their effects are held at their REML BLUPs (centred on the existing peer-zone records, so the expected "
          "pooled mean is about delta); Opus, when added, gets a random answerer effect per study. `random`: every "
          "answerer effect redrawn per study (generalising to other models; pessimistic). Power = share of "
          "studies in which the pre-registered rule confirms (estimate > 0, one-sided two-way cluster-bootstrap "
          "p < .05, >= 3 cells and >= 2 datasets). `alt` = the same with a dataset-only cluster bootstrap (NOT "
          "pre-registered; shown as a design option). delta = 0 gives the false-positive rate; `obs` = the existing "
          f"leave-one-dataset-out effect (version a {comps['d_a']['mean']:+.3f}, version b {comps[vb]['mean']:+.3f}).\n",
          HDR, "|---" * 16 + "|"]
    fixed = {}
    for col in ("d_a", vb):
        bl = comps[col]["blup"]["A"]
        centre = float(np.mean([bl[m] for m in Z6["A"]]))
        fixed[col] = {m: v - centre for m, v in bl.items()}
    L_fx = [f"{SHORT[m]} {fixed[vb][m]:+.3f}" for m in H.MODELS6 if m in fixed[vb]]
    rows = []

    def run_cfg(ms, lab, sc, D, ver, col, mode="fixed", n_mult=1.0):
        t0 = time.time()
        obs = comps[col]["mean"]
        r = simulate(acc, ms, plan(D, n_mult), sc, comps[col], (0.0, 0.02, 0.03, obs), kdis, a.sims,
                     seed=1000 + 10 * D + (ms is MODELS7), fixed_A=fixed[col] if mode == "fixed" else None)
        pw, pa = r["power"], r["power_ds"]
        rows.append({"models": lab, "scenario": sc, "D": D, "n_mult": n_mult, "mode": mode, "version": ver,
                     "size": pw[0.0], "p02": pw[0.02], "p03": pw[0.03], "p_obs": pw[obs], "alt_size": pa[0.0],
                     "alt02": pa[0.02], "alt03": pa[0.03], "records": r["records"], "cells": r["cells"],
                     "p_enough": r["p_enough"]})
        L.append(f"| {lab} | {sc} | {D} | {'plan' if n_mult == 1 else f'x{n_mult:g} (pool cap)'} | {mode} | "
                 f"{r['records']:.1f} | {r['cells']:.1f} | {r['p_enough']:.2f} | {ver} | {pw[0.0]:.3f} | "
                 f"{pw[0.02]:.2f} | {pw[0.03]:.2f} | {pw[obs]:.2f} | {pa[0.0]:.3f} | {pa[0.02]:.2f} | {pa[0.03]:.2f} |")
        print(L[-1], f"{time.time() - t0:.0f}s", flush=True)

    # final design (author decision 2026-11-30): the 12 datasets of PLAN_ORDER with their n, 6 models, no Opus
    ms, lab = H.MODELS6, "6 (no Opus)"
    for sc in ("hard", "wide", "all9"):
        for ver, col in (("b", vb), ("a", "d_a")):
            run_cfg(ms, lab, sc, FINAL_D, ver, col)
    L += ["", "Sensitivity and reference rows (6 models, no Opus):\n", HDR, "|---" * 16 + "|"]
    run_cfg(ms, lab, "hard", FINAL_D, "b", vb, mode="random")
    run_cfg(ms, lab, "hard", FINAL_D, "a", "d_a", mode="random")
    run_cfg(ms, lab, "hard", 11, "b", vb)          # e.g. if one dataset turned out unusable
    for ver, col in (("b", vb), ("a", "d_a")):
        run_cfg(ms, lab, "hard", 6, ver, col)      # the earlier 6-dataset draft, same code and seeds scheme
    L += ["", "Fixed answerer effects used (version b, BLUP, centred): " + ", ".join(L_fx) + "\n"]
    pd.DataFrame(rows).to_csv(P.OUT / "heldout2_power.csv", index=False)
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {OUT_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

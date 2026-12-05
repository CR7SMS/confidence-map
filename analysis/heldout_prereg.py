"""Pre-registered held-out test of Peer Check (preregistration/preregistration_heldout.md). No API calls.

    python -m analysis.heldout_prereg --derive-weights   # re-derive FROZEN_W from the six ORIGINAL datasets (check only)
    python -m analysis.heldout_prereg                    # confirmatory analysis on the held-out tasks ->
                                                         #   reports/heldout_results.md + reports/tables/heldout_records.csv

Frozen definitions (do not edit after the pre-registration commit; any change is a deviation to be reported):
- Peer Check for answering model A and peer B, per item: p_B = c_B if B's VN answer == A's VN answer else 1 - c_B
  (c = verbalized_numeric confidence in [0, 1]); s = (c_A + p_B) / 2.  Learned-weight variant s_w = w c_A + (1-w) p_B
  with w = FROZEN_W[gap bin], fit on the six original datasets only (derive_weights()).
- Cells: every unordered pair of the 7 models x each held-out dataset; items = the dataset's seeded n=1000 sample
  where both models have a VN confidence.
- Cross-fitting: per cell, N_SPLITS random 2-fold item splits (numpy default_rng(seed).permutation, seeds 0..19);
  each half serves once as CALIBRATION half (C) and the other as EVALUATION half (E). On C only: answerer A = the
  model with the higher VN accuracy on C (exact tie -> the model listed first in analysis.paper_tables.MODELS);
  gap = 100 (acc_A - acc_B) on C; gap bin from BINS5; A's best self-only method chosen on C by AUROC among
  {VN, TL, SJ, (TL+VN)/2} (those available for A; scores re-expressed on A's VN answer). On E: AUROCs of s, s_w,
  A's VN and the chosen best self. One record per (cell, split, fold).
- Uncertainty: item bootstrap, NB = 2000 draws, numpy seed SEED + dataset index; the same multinomial item counts
  are used for every cell of a dataset, so all records of a dataset are resampled jointly; percentile 95% CIs.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from analysis import paper_tables as P
from analysis import review_checks as R

VN, TL, SJ = "verbalized_numeric", "token_logprobs", "llm_judge"
HELDOUT = ["paws", "strategyqa", "fever"]
ORIGINAL = ["sst2", "dynasent_r2", "mnli", "anli", "boolq", "winogrande"]
BINS5 = [(0, 1, "0-1"), (1, 2, "1-2"), (2, 5, "2-5"), (5, 10, "5-10"), (10, np.inf, ">10")]
PEER_ZONE = 2.0   # H1: calibration-half gap < 2 points
NEAR = 1.0        # H3: calibration-half gap < 1 point
N_SPLITS = 20
NB = 2000
SEED = 0
ALPHA = 0.05
MIN_ZONE_CELLS = 3
WGRID = R.WGRID

# w per gap bin, fit on the six ORIGINAL datasets (derive_weights(); 2026-11-30, before any held-out call).
# Derivation output (cells; mean AUROC at w vs at 0.5): 0-1 22 cells .8657 vs .8654; 1-2 13 .8427 vs .8412;
# 2-5 34 .8504 vs .8452; 5-10 25 .7423 vs .7321; >10 32 .7410 vs .6875 (126 cells).
FROZEN_W = {"0-1": 0.45, "1-2": 0.65, "2-5": 0.80, "5-10": 0.90, ">10": 1.00}


def bin5(gap: float) -> str:
    return R.bin_of(gap, BINS5)


# ============================================================================ frozen weights (six original datasets)

def derive_weights(c=None) -> dict:
    """Per BINS5 gap bin: w in WGRID maximising the mean full-sample AUROC of s_w over the original-six headline cells
    in that bin (answerer = more accurate model on all items; same rule as review_checks.lodo_weights but trained on
    all six datasets). Ties -> w closest to 0.5. Returns {bin: (w, n_cells, mean AUROC at w, mean AUROC at 0.5)}."""
    c = R.load_cells(c)
    cells_ = R.build_cells(c)
    out = {}
    rows = []
    for cl in cells_:
        if cl.t not in ORIGINAL:
            continue
        v = R.orient(cl, R.headline_A(cl))
        rows.append((bin5(R.headline_gap(cl)), np.array([R.auroc(w * v.cA + (1 - w) * v.pB, v.y) for w in WGRID])))
    for _, _, b in BINS5:
        M = np.vstack([g for bb, g in rows if bb == b])
        m = np.nanmean(M, axis=0)
        mx = m.max()
        w = min([w for w, x in zip(WGRID, m) if x >= mx - 1e-12], key=lambda x: (abs(x - 0.5), x))
        out[b] = (float(w), int(M.shape[0]), float(mx), float(m[list(WGRID).index(0.5)]))
    return out


# ============================================================================ held-out cells

def load_heldout(tasks=HELDOUT) -> dict:
    """(model, method, task) -> frame (answer, confidence, correct) for the held-out tasks (run selection as P.load:
    run_id ends __n1000_seed0, latest timestamp per (task, method, model))."""
    sel = P.load().copy()
    sel["item_id"] = sel["item_id"].astype(str)
    return P.cells(sel, tasks=list(tasks))


def build_cells(c: dict, tasks=HELDOUT, models=None) -> list[dict]:
    models = [m for m in (models or P.MODELS) if any((m, VN, t) in c for t in tasks)]
    out = []
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            for t in tasks:
                if (a, VN, t) not in c or (b, VN, t) not in c:
                    continue
                j = c[(a, VN, t)].join(c[(b, VN, t)], how="inner", lsuffix="_a", rsuffix="_b")
                j = j[j["confidence_a"].notna() & j["confidence_b"].notna()]
                ids = j.index.astype(str)
                cell = {"t": t, "order": (a, b), "ids": np.asarray(ids), "ans": {}, "conf": {}, "y": {}, "selfs": {}}
                for m, suf in ((a, "_a"), (b, "_b")):
                    ans = j["answer" + suf].astype(object).to_numpy()
                    cell["ans"][m], cell["conf"][m] = ans, j["confidence" + suf].to_numpy(float)
                    cell["y"][m] = j["correct" + suf].astype(bool).to_numpy()
                    selfs = {"VN": cell["conf"][m]}
                    for short, me in (("TL", TL), ("SJ", SJ)):
                        g = c.get((m, me, t))
                        if g is not None:
                            g = g.reindex(ids)
                            selfs[short] = R.on_answer(g["confidence"].to_numpy(float),
                                                       g["answer"].astype(object).to_numpy(), ans)
                    if "TL" in selfs:
                        selfs["TL+VN"] = (selfs["TL"] + selfs["VN"]) / 2
                    cell["selfs"][m] = selfs
                out.append(cell)
    return out


def choose_answerer(cell: dict, idx) -> str:
    a, b = cell["order"]
    acc_a, acc_b = cell["y"][a][idx].mean(), cell["y"][b][idx].mean()
    if acc_a != acc_b:
        return a if acc_a > acc_b else b
    order = list(P.MODELS)
    return min((a, b), key=lambda m: order.index(m) if m in order else len(order))


def best_self_on(selfs: dict, y, idx) -> str:
    best = None
    for k in ("VN", "TL", "SJ", "TL+VN"):  # fixed order: ties keep the earlier one
        if k not in selfs:
            continue
        v = R.auroc(selfs[k][idx], y[idx])
        if not np.isnan(v) and (best is None or v > best[1]):
            best = (k, v)
    return best[0]


def scores(cell: dict, A: str, w: float) -> dict:
    B = [m for m in cell["order"] if m != A][0]
    cA = cell["conf"][A]
    pB = R.peer_p(cell["ans"][A], cell["ans"][B], cell["conf"][B])
    return {"s": (cA + pB) / 2, "s_w": w * cA + (1 - w) * pB, "B": B, "y": cell["y"][A], **{
        f"self_{k}": v for k, v in cell["selfs"][A].items()}}


def records(cells_: list[dict], frozen_w=None) -> list[dict]:
    frozen_w = FROZEN_W if frozen_w is None else frozen_w
    out = []
    for ci, cell in enumerate(cells_):
        n = len(cell["ids"])
        for sd, (f1, f2) in enumerate(R.crossfit_splits(n, range(N_SPLITS))):
            for fold, (cal, ev) in enumerate(((f1, f2), (f2, f1))):
                A = choose_answerer(cell, cal)
                B = [m for m in cell["order"] if m != A][0]
                gap = 100 * (cell["y"][A][cal].mean() - cell["y"][B][cal].mean())
                b = bin5(gap)
                sc = scores(cell, A, frozen_w[b])
                bs = best_self_on(cell["selfs"][A], sc["y"], cal)
                out.append({"cell": ci, "dataset": cell["t"], "A": A, "B": B, "seed": sd, "fold": fold, "gap": gap,
                            "bin": b, "w": frozen_w[b], "best_self": bs, "ev": ev, "sc": sc})
    return out


def _delta_draws(s_new, s_old, y, W):
    """Full-sample and bootstrap AUROC(s_new) - AUROC(s_old) on the same items (NaN in either dropped)."""
    ok = ~(np.isnan(s_new) | np.isnan(s_old))
    s_new, s_old, y, W = s_new[ok], s_old[ok], y[ok], W[:, ok]
    full = R.auroc(s_new, y) - R.auroc(s_old, y)
    return full, P.auroc_weighted(s_new, y, W) - P.auroc_weighted(s_old, y, W)


def _aurc_full(s_new, s_old, y):
    ok = ~(np.isnan(s_new) | np.isnan(s_old))
    return R.aurc(s_new[ok], y[ok]) - R.aurc(s_old[ok], y[ok])


COMPARISONS = {  # name -> (new score, baseline score)
    "s_vs_VN": ("s", "self_VN"), "s_vs_best": ("s", "best"),
    "sw_vs_VN": ("s_w", "self_VN"), "sw_vs_best": ("s_w", "best"),
}


def evaluate(recs: list[dict], cells_: list[dict], nb=NB, seed=SEED) -> tuple[pd.DataFrame, dict]:
    """Per record: full-sample deltas on its evaluation half + bootstrap draws (dataset-shared item counts)."""
    universe = {t: sorted({i for c in cells_ if c["t"] == t for i in c["ids"]}) for t in {c["t"] for c in cells_}}
    pos = {t: {i: k for k, i in enumerate(u)} for t, u in universe.items()}
    Wt = {t: np.random.default_rng(seed + HELDOUT.index(t) if t in HELDOUT else seed)
          .multinomial(len(u), np.full(len(u), 1 / len(u)), size=nb).astype(float) for t, u in universe.items()}
    rows, draws = [], {k: [] for k in COMPARISONS}
    for r in recs:
        cell = cells_[r["cell"]]
        ev = r["ev"]
        W = Wt[r["dataset"]][:, [pos[r["dataset"]][i] for i in cell["ids"][ev]]]
        sc = r["sc"]
        y = sc["y"][ev]
        row = {k: v for k, v in r.items() if k not in ("ev", "sc")}
        for name, (new, old) in COMPARISONS.items():
            base = sc[f"self_{r['best_self']}"] if old == "best" else sc[old]
            full, d = _delta_draws(sc[new][ev], base[ev], y, W)
            row[name] = full
            row[name + "_aurc"] = _aurc_full(sc[new][ev], base[ev], y)
            draws[name].append(d)
        rows.append(row)
    return pd.DataFrame(rows), {k: np.vstack(v) if v else np.zeros((0, nb)) for k, v in draws.items()}


def pooled(df: pd.DataFrame, D: dict, mask, name: str) -> dict:
    m = np.asarray(mask, bool)
    if not m.any():
        return {"est": np.nan, "lo": np.nan, "hi": np.nan, "p_one_sided": np.nan, "n_records": 0, "n_cells": 0}
    x = np.nanmean(D[name][m], axis=0)
    x = x[~np.isnan(x)]
    return {"est": float(df.loc[m, name].mean()), "lo": float(np.percentile(x, 2.5)), "hi": float(np.percentile(x, 97.5)),
            "p_one_sided": float(((x <= 0).sum() + 1) / (len(x) + 1)),
            "n_records": int(m.sum()), "n_cells": int(df.loc[m, "cell"].nunique())}


def slope(df: pd.DataFrame, D: dict, name="s_vs_VN") -> dict:
    """OLS slope of the record gain on the calibration-half gap (points), all records; CI from the joint item draws."""
    X = np.column_stack([np.ones(len(df)), df["gap"].to_numpy(float)])
    pinv = np.linalg.pinv(X)
    est = float((pinv @ df[name].to_numpy(float))[1])
    G = D[name]
    ok = ~np.isnan(G).any(axis=0)
    b = (pinv @ G[:, ok])[1]
    return {"est": est, "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5)),
            "p_one_sided": float(((b >= 0).sum() + 1) / (len(b) + 1)), "n_records": len(df)}


def decide(df: pd.DataFrame, D: dict) -> dict:
    zone = df["gap"] < PEER_ZONE
    near = df["gap"] < NEAR
    h1 = pooled(df, D, zone, "s_vs_VN")
    h2 = slope(df, D, "s_vs_VN")
    q = R.bh_adjust([h1["p_one_sided"], h2["p_one_sided"]])
    h1["q_bh"], h2["q_bh"] = float(q[0]), float(q[1])
    if h1["n_cells"] < MIN_ZONE_CELLS:
        h1["verdict"] = "INCONCLUSIVE (fewer than 3 peer-zone cells)"
    else:
        h1["verdict"] = "CONFIRMED" if (h1["est"] > 0 and h1["lo"] > 0 and h1["q_bh"] < ALPHA) else "NOT CONFIRMED"
    h2["verdict"] = "CONFIRMED" if (h2["est"] < 0 and h2["hi"] < 0 and h2["q_bh"] < ALPHA) else "NOT CONFIRMED"
    h3 = pooled(df, D, near, "s_vs_best")
    h3["verdict"] = ("SUPPORTED (CI > 0)" if h3["lo"] > 0 else "CONTRADICTED (CI < 0)" if h3["hi"] < 0
                     else "NOT DETECTABLY DIFFERENT (CI contains 0)")
    sec = {"sw_zone_vs_VN": pooled(df, D, zone, "sw_vs_VN"), "sw_near_vs_best": pooled(df, D, near, "sw_vs_best"),
           "s_zone_vs_best": pooled(df, D, zone, "s_vs_best")}
    aurc = {"s_zone_vs_VN_aurc": float(df.loc[zone, "s_vs_VN_aurc"].mean()),
            "s_near_vs_best_aurc": float(df.loc[near, "s_vs_best_aurc"].mean())}
    bins = {b: pooled(df, D, df["bin"] == b, "s_vs_VN") for _, _, b in BINS5}
    return {"H1": h1, "H2": h2, "H3": h3, "secondary": sec, "aurc": aurc, "bins": bins}


def per_cell_bh(cells_: list[dict], frozen_w=None, nb=NB, seed=SEED) -> pd.DataFrame:
    """Secondary: per cell, split seed 0 fold 0 only (answerer/bin on C, test on E): paired item bootstrap of
    AUROC(s) - AUROC(A VN), two-sided p, BH over all cells at FDR 5%."""
    frozen_w = FROZEN_W if frozen_w is None else frozen_w
    rows = []
    for ci, cell in enumerate(cells_):
        cal, ev = R.crossfit_splits(len(cell["ids"]), [0])[0]
        A = choose_answerer(cell, cal)
        B = [m for m in cell["order"] if m != A][0]
        gap = 100 * (cell["y"][A][cal].mean() - cell["y"][B][cal].mean())
        sc = scores(cell, A, frozen_w[bin5(gap)])
        full, d = R.boot_dist(sc["self_VN"][ev], sc["y"][ev], sc["s"][ev], b=nb, seed=seed)
        rows.append({"cell": ci, "dataset": cell["t"], "A": A, "B": B, "gap": gap, "bin": bin5(gap), "delta": full,
                     "p": R.boot_p_two_sided(d)})
    T = pd.DataFrame(rows)
    T["q"] = R.bh_adjust(T["p"].to_numpy())
    return T


def render(res: dict, T: pd.DataFrame, df: pd.DataFrame) -> str:
    f = lambda d: f"{d['est']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"  # noqa: E731
    L = ["# Held-out Peer Check test (pre-registered: preregistration/preregistration_heldout.md)\n",
         f"Datasets: {', '.join(HELDOUT)}; records = cell x split x fold ({len(df)}); frozen w = {json.dumps(FROZEN_W)}\n",
         f"**H1** peer zone (C-gap < {PEER_ZONE:g}) gain of s over A's VN: {f(res['H1'])}; one-sided p "
         f"{res['H1']['p_one_sided']:.4f}, BH q {res['H1']['q_bh']:.4f}; {res['H1']['n_cells']} cells, "
         f"{res['H1']['n_records']} records -> **{res['H1']['verdict']}**\n",
         f"**H2** slope of gain on gap (per point): {f(res['H2'])}; one-sided p {res['H2']['p_one_sided']:.4f}, "
         f"BH q {res['H2']['q_bh']:.4f} -> **{res['H2']['verdict']}**\n",
         f"**H3** (secondary) C-gap < {NEAR:g}: s minus A's best self: {f(res['H3'])} -> {res['H3']['verdict']}\n",
         "Secondary: " + "; ".join(f"{k} {f(v)}" for k, v in res["secondary"].items()) + "\n",
         "AURC deltas (lower is better): " + "; ".join(f"{k} {v:+.4f}" for k, v in res["aurc"].items()) + "\n",
         "Gain of s over A's VN by C-gap bin: " + "; ".join(f"{b} {f(v)} ({v['n_cells']} cells)"
                                                             for b, v in res["bins"].items()) + "\n",
         f"Per-cell BH (seed 0 fold 0, FDR 5%): significantly better {int(((T['q'] < ALPHA) & (T['delta'] > 0)).sum())}, "
         f"significantly worse {int(((T['q'] < ALPHA) & (T['delta'] < 0)).sum())}, of {len(T)} cells.\n"]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--derive-weights", action="store_true")
    a = ap.parse_args(argv)
    if a.derive_weights:
        for b, (w, n, mx, m5) in derive_weights().items():
            print(f"{b}: w={w:.2f} cells={n} meanAUROC(w)={mx:.4f} meanAUROC(.5)={m5:.4f}")
        return 0
    if any(v is None for v in FROZEN_W.values()):
        raise SystemExit("FROZEN_W not set")
    c = load_heldout()
    cells_ = build_cells(c)
    recs = records(cells_)
    df, D = evaluate(recs, cells_)
    res = decide(df, D)
    T = per_cell_bh(cells_)
    (P.ROOT / "reports" / "heldout_results.md").write_text(render(res, T, df), encoding="utf-8")
    P.OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(P.OUT / "heldout_records.csv", index=False)
    T.to_csv(P.OUT / "heldout_cells_bh.csv", index=False)
    print(render(res, T, df))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

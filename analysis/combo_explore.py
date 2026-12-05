"""EXPLORATORY (hypothesis formed AFTER the pre-registered held-out results): "Double Check" (DC).

    python -m analysis.combo_explore            # -> reports/combo_explore.md + reports/tables/combo_*.csv
    python -m analysis.combo_explore --nb 200   # quick run (fewer bootstrap draws)

No API calls; read-only on results/ (predictions.parquet). Does not modify the frozen pre-registration
(analysis/heldout_prereg.py is only imported).

Definitions, answering model A and peer B, per item (binary tasks; every score expressed on A's VN answer):
  VN = A's verbalized_numeric confidence; SJ = A's llm_judge (self-judge) confidence; TL = token_logprobs;
  ADV = adversarial; MRG = adv_merged; TL+VN = (TL+VN)/2;
  p_B = c_B if B's VN answer == A's VN answer else 1 - c_B;  Peer s = (VN + p_B)/2;
  DC = (SJ + p_B)/2;  DC3 = (VN + SJ + p_B)/3;
  LDC = cross-fitted logistic regression on logit([VN, SJ, p_B] (+TL when A has TL));
  LS  = cross-fitted logistic regression on logit(A's self signals only: VN, SJ, TL, ADV, MRG where present);
  BS  = A's best self method chosen on the calibration half among {VN, SJ, TL, TL+VN, ADV, MRG} (present ones);
  BA  = best NON-DC alternative chosen on the calibration half among {VN, SJ, TL, TL+VN, ADV, MRG, LS, Peer s};
  BAo = the best non-DC alternative chosen on the EVALUATION half (oracle; conservative for DC).
Cells: unordered model pair x dataset (9 binary datasets: original 6 + held-out 3), items where both VN
confidences exist; within an orientation (A), items where every score present for A is non-missing.
Cross-fitting (as analysis.heldout_prereg): 20 random 2-fold splits; on the calibration half C only: A (more accurate,
heldout_prereg.choose_answerer), gap, gap bin, A's accuracy tier, BS, BA, LS/LDC weights, switch threshold tau;
everything is scored on the evaluation half E. One record per (cell, split, fold).
Uncertainty: (a) item bootstrap with dataset-shared multinomial counts (as the pre-registered analysis), averaged over
records -> per-cell and pooled CIs; (b) two-way cluster bootstrap (datasets x models, pigeonhole product weights
n_dataset * n_model(A) * n_model(B)) over records for pooled estimates. BH and BY across cells.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from analysis import heldout_prereg as H
from analysis import paper_tables as P
from analysis import review_checks as R
from analysis import v3_results as V

VN, SJM, TLM, ADVM, MRGM = "verbalized_numeric", "llm_judge", "token_logprobs", "adversarial", "adv_merged"
ORIGINAL, HELDOUT = list(H.ORIGINAL), list(H.HELDOUT)
ALL9 = ORIGINAL + HELDOUT
GROUPS = {"original-6": ORIGINAL, "held-out-3": HELDOUT, "all-9": ALL9}
BINS5 = H.BINS5
NAMES5 = [b[2] for b in BINS5]
PEER_ZONE = 2.0
N_SPLITS = 20
NB = 2000
SEED = 0
MARGIN = 0.02
TIERS = [(0, 85, "<85"), (85, 92, "85-92"), (92, np.inf, ">92")]
TIER_NAMES = [t[2] for t in TIERS]
ERRBINS = [(0, 20, "<20"), (20, 40, "20-40"), (40, 80, "40-80"), (80, 160, "80-160"), (160, np.inf, ">=160")]
ERR_NAMES = [t[2] for t in ERRBINS]
SELF_KEYS = ["VN", "SJ", "TL", "TL+VN", "ADV", "MRG"]
LS_FEATS = ["VN", "SJ", "TL", "ADV", "MRG"]
ALT_KEYS = ["VN", "SJ", "TL", "TL+VN", "ADV", "MRG", "LS", "Peer"]
SCORES = SELF_KEYS + ["pB", "Peer", "SJ+VN", "BS", "LS", "BA", "DC", "DC3", "LDC"]
BOOT_SCORES = ["DC", "VN", "SJ", "BS", "LS", "Peer", "BA", "DC3", "LDC"]
COMPARE = ["VN", "SJ", "BS", "LS", "Peer"]           # main question: DC minus each
EXTRA_COMPARE = ["BA"]                               # DC minus best alternative (chosen on C)
TAU_GRID = np.round(np.arange(0, 1.0001, 0.05), 2)   # tau = 0 never switches (DC >= 0)
RATES = (0.10, 0.20)
DEPTH = {"VN": 1, "TL": 1, "TL+VN": 1, "Peer s": 1, "SJ": 2, "MRG": 2, "ADV": 3, "DC": 2, "DC3": 2, "LDC (+TL)": 2,
         "LS": 3}


# ============================================================================ small helpers (tested)

def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def fit_logistic(X, y, l2: float = 1.0, iters: int = 100, tol: float = 1e-8) -> dict:
    """L2-penalised (intercept unpenalised) logistic regression by Newton-Raphson on standardised columns."""
    X = np.atleast_2d(np.asarray(X, float))
    if X.shape[0] != len(y):
        X = X.T
    y = np.asarray(y, float)
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    beta = np.zeros(Z.shape[1])
    pen = np.full(Z.shape[1], float(l2))
    pen[0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(Z @ beta, -35, 35)))
        g = Z.T @ (y - p) - pen * beta
        Hm = (Z * (p * (1 - p))[:, None]).T @ Z + np.diag(pen) + 1e-9 * np.eye(Z.shape[1])
        step = np.linalg.solve(Hm, g)
        beta = beta + step
        if np.abs(step).max() < tol:
            break
    return {"mu": mu, "sd": sd, "beta": beta}


def predict_logistic(m: dict, X) -> np.ndarray:
    X = np.atleast_2d(np.asarray(X, float))
    if X.shape[1] != len(m["mu"]):
        X = X.T
    eta = m["beta"][0] + ((X - m["mu"]) / m["sd"]) @ m["beta"][1:]
    return 1 / (1 + np.exp(-np.clip(eta, -35, 35)))


def flag_lowest(score, rate: float, seed: int = 0) -> np.ndarray:
    """Boolean mask flagging the round(rate * n) lowest-scoring items (random tie-break, fixed seed; NaN = lowest)."""
    s = np.asarray(score, float).copy()
    s[np.isnan(s)] = -np.inf
    n = len(s)
    k = int(round(rate * n))
    order = np.lexsort((np.random.default_rng(seed).random(n), s))
    out = np.zeros(n, bool)
    out[order[:k]] = True
    return out


def overlap(err, f1, f2, f12=None) -> dict:
    """Among errors (err True): recall of flag sets f1, f2 (and the combined score's flags f12), Jaccard of the
    flagged-error sets, share of errors flagged by exactly one of f1/f2, recall of the union."""
    e = np.asarray(err, bool)
    ne = int(e.sum())
    if ne == 0:
        return {"n_err": 0, "rec1": np.nan, "rec2": np.nan, "jacc": np.nan, "only_one": np.nan, "union": np.nan,
                "rec12": np.nan}
    a, b = np.asarray(f1, bool) & e, np.asarray(f2, bool) & e
    u = (a | b).sum()
    return {"n_err": ne, "rec1": a.sum() / ne, "rec2": b.sum() / ne,
            "jacc": float((a & b).sum() / u) if u else np.nan, "only_one": float((a ^ b).sum() / ne),
            "union": float(u / ne), "rec12": np.nan if f12 is None else float((np.asarray(f12, bool) & e).sum() / ne)}


def by_adjust(p) -> np.ndarray:
    """Benjamini-Yekutieli adjusted p-values (BH x sum_{i<=m} 1/i), NaN kept."""
    p = np.asarray(p, float)
    m = int((~np.isnan(p)).sum())
    if m == 0:
        return np.full(p.shape, np.nan)
    return np.minimum(R.bh_adjust(p) * np.sum(1.0 / np.arange(1, m + 1)), 1.0)


def twoway_weights(ds, mA, mB, nb: int = NB, seed: int = SEED) -> np.ndarray:
    """Pigeonhole two-way cluster bootstrap weights (nb x n rows): datasets and models are resampled independently
    with replacement; a row's weight = count(dataset) * count(model A) * count(model B)."""
    ds, mA, mB = np.asarray(ds, object), np.asarray(mA, object), np.asarray(mB, object)
    dk = sorted(set(ds))
    mk = sorted(set(mA) | set(mB))
    rng = np.random.default_rng(seed)
    cd = rng.multinomial(len(dk), np.full(len(dk), 1 / len(dk)), size=nb).astype(float)
    cm = rng.multinomial(len(mk), np.full(len(mk), 1 / len(mk)), size=nb).astype(float)
    di = np.array([dk.index(x) for x in ds])
    ai = np.array([mk.index(x) for x in mA])
    bi = np.array([mk.index(x) for x in mB])
    return cd[:, di] * cm[:, ai] * cm[:, bi]


def wmean_draws(x, W) -> np.ndarray:
    """Weighted mean of x under each row of W; rows with zero total weight -> NaN."""
    x = np.asarray(x, float)
    ok = ~np.isnan(x)
    W = W[:, ok]
    s = W.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s > 0, (W @ x[ok]) / s, np.nan)


def switch_answers(dc, cond, yA, yB, tau: float) -> np.ndarray:
    """Correctness after the switch rule: take B's answer where DC < tau and cond (B disagrees and c_B > c_A)."""
    return np.where(np.asarray(cond, bool) & (np.asarray(dc, float) < tau), yB, yA).astype(bool)


def choose_tau(dc, cond, yA, yB, grid=TAU_GRID) -> float:
    """tau maximising accuracy of the switched answers; ties -> the smallest tau (fewest switches)."""
    acc = np.array([switch_answers(dc, cond, yA, yB, t).mean() for t in grid])
    return float(grid[int(np.flatnonzero(acc >= acc.max() - 1e-12)[0])])


def bin_of(x: float, bins) -> str:
    return R.bin_of(x, bins)


def pct(a, q):
    a = np.asarray(a, float)
    a = a[~np.isnan(a)]
    return float(np.percentile(a, q)) if len(a) else np.nan


# ============================================================================ data

def load_c(tasks=ALL9) -> dict:
    sel = P.load().copy()
    sel["item_id"] = sel["item_id"].astype(str)
    return P.cells(sel, tasks=list(tasks))


def build_cells(c: dict, tasks=ALL9, models=None) -> list[dict]:
    """As heldout_prereg.build_cells, with ADV and MRG added to each model's self signals (all on its VN answer)."""
    models = [m for m in (models or P.MODELS) if any((m, VN, t) in c for t in tasks)]
    out = []
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            for t in tasks:
                if (a, VN, t) not in c or (b, VN, t) not in c:
                    continue
                j = c[(a, VN, t)].join(c[(b, VN, t)], how="inner", lsuffix="_a", rsuffix="_b")
                j = j[j["confidence_a"].notna() & j["confidence_b"].notna()]
                ids = np.asarray(j.index.astype(str))
                cell = {"t": t, "order": (a, b), "ids": ids, "ans": {}, "conf": {}, "y": {}, "selfs": {}}
                for m, suf in ((a, "_a"), (b, "_b")):
                    ans = j["answer" + suf].astype(object).to_numpy()
                    cell["ans"][m], cell["conf"][m] = ans, j["confidence" + suf].to_numpy(float)
                    cell["y"][m] = j["correct" + suf].astype(bool).to_numpy()
                    selfs = {"VN": cell["conf"][m]}
                    for short, me in (("SJ", SJM), ("TL", TLM), ("ADV", ADVM), ("MRG", MRGM)):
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


def orient_scores(cell: dict, A: str) -> tuple[str, dict, np.ndarray]:
    """(B, scores on A's VN answer, valid mask = every present score non-missing)."""
    B = [m for m in cell["order"] if m != A][0]
    s = dict(cell["selfs"][A])
    pB = R.peer_p(cell["ans"][A], cell["ans"][B], cell["conf"][B])
    s["pB"] = pB
    s["Peer"] = (s["VN"] + pB) / 2
    if "SJ" in s:
        s["DC"] = (s["SJ"] + pB) / 2
        s["DC3"] = (s["VN"] + s["SJ"] + pB) / 3
        s["SJ+VN"] = (s["SJ"] + s["VN"]) / 2
    valid = np.ones(len(pB), bool)
    for v in s.values():
        valid &= ~np.isnan(v)
    return B, s, valid


def _learned(s: dict, feats: list, cal, y) -> tuple[np.ndarray, dict]:
    X = np.column_stack([logit(s[k]) for k in feats])
    m = fit_logistic(X[cal], y[cal])
    return predict_logistic(m, X), m


# ============================================================================ records (cross-fitted)

def run_records(cells_: list[dict], n_splits: int = N_SPLITS, nb: int = NB, seed: int = SEED, verbose=False):
    """Returns (records frame, key frame K, ACC {score: (n_keys, nb) summed item-bootstrap AUROC draws})."""
    universe = {t: sorted({i for c in cells_ if c["t"] == t for i in c["ids"]}) for t in {c["t"] for c in cells_}}
    pos = {t: {i: k for k, i in enumerate(u)} for t, u in universe.items()}
    Wt = {t: np.random.default_rng(seed + (ALL9.index(t) if t in ALL9 else 0))
          .multinomial(len(u), np.full(len(u), 1 / len(u)), size=nb).astype(float) for t, u in universe.items()}
    rows, keys, acc = [], {}, {k: [] for k in BOOT_SCORES}
    cache = {}
    t0 = time.time()
    for ci, cell in enumerate(cells_):
        n = len(cell["ids"])
        for sd, (f1, f2) in enumerate(R.crossfit_splits(n, range(n_splits))):
            for fold, (cal0, ev0) in enumerate(((f1, f2), (f2, f1))):
                A = H.choose_answerer(cell, cal0)
                B = [m for m in cell["order"] if m != A][0]
                gap = 100 * (cell["y"][A][cal0].mean() - cell["y"][B][cal0].mean())
                accA_cal = 100 * cell["y"][A][cal0].mean()
                if (ci, A) not in cache:
                    cache[(ci, A)] = orient_scores(cell, A)
                _, s, valid = cache[(ci, A)]
                s = dict(s)
                cal, ev = cal0[valid[cal0]], ev0[valid[ev0]]
                y, yB = cell["y"][A], cell["y"][B]
                has_dc = "DC" in s
                # best self (C)
                bs = max(((k, R.auroc(s[k][cal], y[cal])) for k in SELF_KEYS if k in s), key=lambda kv: kv[1])[0]
                s["BS"] = s[bs]
                s["LS"], _ = _learned(s, [k for k in LS_FEATS if k in s], cal, y)
                coef_sj = np.nan
                if has_dc:
                    feats = ["VN", "SJ", "pB"] + (["TL"] if "TL" in s else [])
                    s["LDC"], mdl = _learned(s, feats, cal, y)
                    b = np.abs(mdl["beta"][1:])
                    coef_sj = float(b[1] / (b[1] + b[2])) if (b[1] + b[2]) > 0 else np.nan
                ba = max(((k, R.auroc(s[k][cal], y[cal])) for k in ALT_KEYS if k in s), key=lambda kv: kv[1])[0]
                s["BA"] = s[ba]
                yev = y[ev]
                nerr = int((~yev).sum())
                row = {"cell": ci, "dataset": cell["t"], "A": P.MODELS.get(A, A), "B": P.MODELS.get(B, B),
                       "seed": sd, "fold": fold, "gap": gap, "bin": bin_of(gap, BINS5), "accA_cal": accA_cal,
                       "tier": bin_of(accA_cal, TIERS), "accA_ev": 100 * yev.mean(), "accB_ev": 100 * yB[ev].mean(),
                       "n_ev": len(ev), "nerr_ev": nerr, "errbin": bin_of(nerr, ERRBINS), "has_dc": has_dc,
                       "has_tl": "TL" in s, "best_self": bs, "best_alt": ba, "coef_share_SJ": coef_sj}
                for k in SCORES:
                    if k in s:
                        row["auc_" + k] = R.auroc(s[k][ev], yev)
                        row["aurc_" + k] = R.aurc(s[k][ev], yev)
                    else:
                        row["auc_" + k] = row["aurc_" + k] = np.nan
                alts = [k for k in ALT_KEYS if k in s]
                bo = max(alts, key=lambda k: row["auc_" + k])
                row["auc_BAo"], row["aurc_BAo"], row["best_alt_oracle"] = row["auc_" + bo], row["aurc_" + bo], bo
                if has_dc:
                    cond = (cell["ans"][B] != cell["ans"][A]) & pd.notna(cell["ans"][B]) & \
                           (cell["conf"][B] > cell["conf"][A])
                    tau = choose_tau(s["DC"][cal], cond[cal], y[cal], yB[cal])
                    sw = switch_answers(s["DC"][ev], cond[ev], yev, yB[ev], tau)
                    row.update({"tau": tau, "acc_switch": 100 * sw.mean(),
                                "switch_rate": 100 * (cond[ev] & (s["DC"][ev] < tau)).mean()})
                    W = Wt[cell["t"]][:, [pos[cell["t"]][i] for i in cell["ids"][ev]]]
                    key = (ci, row["A"], row["B"], row["bin"], row["tier"], row["errbin"])
                    if key not in keys:
                        keys[key] = len(keys)
                        for k in BOOT_SCORES:
                            acc[k].append(np.zeros(nb))
                    kk = keys[key]
                    for k in BOOT_SCORES:
                        d = P.auroc_weighted(s[k][ev], yev, W)
                        acc[k][kk] += np.where(np.isnan(d), row["auc_" + k], d)
                rows.append(row)
        if verbose and ci % 10 == 0:
            print(f"cell {ci + 1}/{len(cells_)} {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    K = pd.DataFrame([dict(zip(["cell", "A", "B", "bin", "tier", "errbin"], k)) for k in keys])
    if len(K):
        K["dataset"] = [cells_[c]["t"] for c in K["cell"]]
        cnt = df[df["has_dc"]].groupby(["cell", "A", "B", "bin", "tier", "errbin"]).size()
        K["n"] = [int(cnt.loc[tuple(r)]) for r in K[["cell", "A", "B", "bin", "tier", "errbin"]].itertuples(index=False)]
    ACC = {k: np.vstack(v) if v else np.zeros((0, nb)) for k, v in acc.items()}
    for x in SCORES + ["BAo"]:
        if "auc_" + x in df:
            df["d_" + x] = df["auc_DC"] - df["auc_" + x]
            df["dr_" + x] = df["aurc_DC"] - df["aurc_" + x]
    return df, K, ACC


# ============================================================================ pooling

def filt(frame: pd.DataFrame, datasets=None, bins=None, tiers=None, errbins=None, cells=None, A=None) -> np.ndarray:
    m = np.ones(len(frame), bool)
    for col, v in (("dataset", datasets), ("bin", bins), ("tier", tiers), ("errbin", errbins), ("cell", cells),
                   ("A", A)):
        if v is not None:
            m &= frame[col].isin(list(v)).to_numpy()
    if "has_dc" in frame:
        m &= frame["has_dc"].to_numpy(bool)
    return m


def item_draws(K: pd.DataFrame, ACC: dict, mask, new: str, old: str) -> np.ndarray:
    m = np.asarray(mask, bool)
    if not m.any():
        return np.array([])
    n = K.loc[m, "n"].sum()
    return (ACC[new][m].sum(0) - ACC[old][m].sum(0)) / n


def summarize(est, draws_item=None, draws_cl=None) -> dict:
    out = {"est": est}
    for tag, d in (("i", draws_item), ("c", draws_cl)):
        if d is None or len(d) == 0:
            out.update({f"lo_{tag}": np.nan, f"hi_{tag}": np.nan, f"lo90_{tag}": np.nan, f"hi90_{tag}": np.nan,
                        f"p_{tag}": np.nan})
            continue
        out.update({f"lo_{tag}": pct(d, 2.5), f"hi_{tag}": pct(d, 97.5), f"lo90_{tag}": pct(d, 5),
                    f"hi90_{tag}": pct(d, 95), f"p_{tag}": R.boot_p_two_sided(d)})
    return out


class Pool:
    """Pooled estimates for one dataset group: record-mean point estimate; item-bootstrap and two-way cluster CIs."""

    def __init__(self, df, K, ACC, datasets, nb=NB, seed=SEED):
        self.df = df[df["dataset"].isin(datasets) & df["has_dc"]].reset_index(drop=True)
        self.K, self.ACC, self.datasets = K, ACC, list(datasets)
        self.W = twoway_weights(self.df["dataset"], self.df["A"], self.df["B"], nb, seed) if len(self.df) else None

    def delta(self, other: str, metric="auc", new: str = "DC", **f) -> dict:
        """mean(metric(new) - metric(other)) over records (AUROC: higher better; AURC: lower better)."""
        m = filt(self.df, **f)
        if not m.any():
            return {**summarize(np.nan), "records": 0, "cells": 0}
        x = (self.df.loc[m, f"{metric}_{new}"] - self.df.loc[m, f"{metric}_{other}"]).to_numpy(float)
        di = None
        if metric == "auc" and other in BOOT_SCORES and new in BOOT_SCORES:
            fk = {"datasets": self.datasets, **f}
            fk["datasets"] = [t for t in fk["datasets"] if t in self.datasets]
            di = item_draws(self.K, self.ACC, filt(self.K, **fk), new, other)
        dc = wmean_draws(x, self.W[:, m])
        return {**summarize(float(np.nanmean(x)), di, dc), "records": int(m.sum()),
                "cells": int(self.df.loc[m, "cell"].nunique())}

    def col(self, col: str, **f) -> dict:
        m = filt(self.df, **f)
        if not m.any():
            return {**summarize(np.nan), "records": 0, "cells": 0}
        x = self.df.loc[m, col].to_numpy(float)
        return {**summarize(float(np.nanmean(x)), None, wmean_draws(x, self.W[:, m])), "records": int(m.sum()),
                "cells": int(self.df.loc[m, "cell"].nunique())}


ZONES = [(b, {"bins": [b]}) for b in NAMES5] + [("peer zone <2", {"bins": ["0-1", "1-2"]}), ("all", {})]


# ============================================================================ per-cell tests

def per_cell(df, K, ACC, cells_) -> pd.DataFrame:
    rows = []
    for ci in sorted(K["cell"].unique()):
        km = (K["cell"] == ci).to_numpy()
        d = df[(df["cell"] == ci) & df["has_dc"]]
        cell = cells_[ci]
        A = H.choose_answerer(cell, np.arange(len(cell["ids"])))
        B = [m for m in cell["order"] if m != A][0]
        gap = 100 * (cell["y"][A].mean() - cell["y"][B].mean())
        r = {"cell": ci, "dataset": cell["t"], "A": P.MODELS[A], "B": P.MODELS[B], "gap_full": gap,
             "bin": bin_of(gap, BINS5), "accA_full": 100 * cell["y"][A].mean(), "records": len(d)}
        for x in COMPARE + EXTRA_COMPARE:
            dr = item_draws(K, ACC, km, "DC", x)
            r["d_" + x] = d["d_" + x].mean()
            r["p_" + x] = R.boot_p_two_sided(dr)
        rows.append(r)
    T = pd.DataFrame(rows)
    for g, ds in GROUPS.items():
        m = T["dataset"].isin(ds)
        for x in COMPARE + EXTRA_COMPARE:
            T.loc[m, f"qBH_{g}_{x}"] = R.bh_adjust(T.loc[m, "p_" + x].to_numpy())
            T.loc[m, f"qBY_{g}_{x}"] = by_adjust(T.loc[m, "p_" + x].to_numpy())
    return T


def cell_counts(T: pd.DataFrame, group: str) -> pd.DataFrame:
    g = T[T["dataset"].isin(GROUPS[group])]
    rows = []
    for b in NAMES5 + ["all"]:
        h = g if b == "all" else g[g["bin"] == b]
        r = {"bin (full-sample gap)": b, "cells": len(h)}
        for x in COMPARE + EXTRA_COMPARE:
            for adj in ("BH", "BY"):
                q = h[f"q{adj}_{group}_{x}"]
                r[f"{x} {adj} +/-"] = f"{int(((q <= .05) & (h['d_' + x] > 0)).sum())}/{int(((q <= .05) & (h['d_' + x] < 0)).sum())}"
        r["beats all 5 (BH)"] = int(np.all([(h[f"qBH_{group}_{x}"] <= .05) & (h["d_" + x] > 0) for x in COMPARE],
                                           axis=0).sum()) if len(h) else 0
        rows.append(r)
    return pd.DataFrame(rows)


# ============================================================================ regression (model strength)

def regression(df: pd.DataFrame, W: np.ndarray, ycol: str, xvar: str) -> pd.DataFrame:
    """OLS of ycol on [1, xvar, gap, dataset FE] over records; two-way cluster bootstrap (W rows) CIs."""
    d = df
    ds = sorted(d["dataset"].unique())
    X = np.column_stack([np.ones(len(d)), d[xvar].to_numpy(float), d["gap"].to_numpy(float)] +
                        [(d["dataset"] == t).to_numpy(float) for t in ds[1:]])
    y = d[ycol].to_numpy(float)
    ok = ~np.isnan(y)
    X, y, W = X[ok], y[ok], W[:, ok]
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    B = []
    for w in W:
        sw = np.sqrt(w)
        if w.sum() == 0:
            continue
        B.append(np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0][:3])
    B = np.array(B)
    rows = []
    for j, name in enumerate(["intercept (first dataset FE)", xvar, "gap"]):
        rows.append({"term": name, "coef": beta[j], "lo": pct(B[:, j], 2.5), "hi": pct(B[:, j], 97.5),
                     "p": R.boot_p_two_sided(B[:, j])})
    return pd.DataFrame(rows)


# ============================================================================ complementarity (descriptive)

def complementarity(cells_: list[dict], rates=RATES) -> pd.DataFrame:
    """Per cell, A = the more accurate model on all items (no other choice is made). Among A's errors / correct items:
    Spearman of SJ vs p_B and SJ vs VN; at fixed flag rates, overlap of the errors flagged by each score."""
    rows = []
    for ci, cell in enumerate(cells_):
        A = H.choose_answerer(cell, np.arange(len(cell["ids"])))
        B, s, valid = orient_scores(cell, A)
        if "SJ" not in s:
            continue
        y = cell["y"][A][valid]
        s = {k: v[valid] for k, v in s.items()}
        e = ~y
        gap = 100 * (cell["y"][A].mean() - cell["y"][B].mean())
        r = {"cell": ci, "dataset": cell["t"], "A": P.MODELS[A], "B": P.MODELS[B], "gap": gap, "bin": bin_of(gap, BINS5),
             "accA": 100 * y.mean(), "n": len(y), "n_err": int(e.sum()), "has_dc": True,
             "agree_rate": float((cell["ans"][A][valid] == cell["ans"][B][valid]).mean()),
             "errA_B_disagrees": float((cell["ans"][A][valid][e] != cell["ans"][B][valid][e]).mean()) if e.any() else np.nan}
        for lab, mm in (("err", e), ("cor", y)):
            r[f"rho_SJ_pB_{lab}"] = V.spearman(s["SJ"][mm], s["pB"][mm]) if mm.sum() > 2 else np.nan
            r[f"rho_SJ_VN_{lab}"] = V.spearman(s["SJ"][mm], s["VN"][mm]) if mm.sum() > 2 else np.nan
            r[f"rho_VN_pB_{lab}"] = V.spearman(s["VN"][mm], s["pB"][mm]) if mm.sum() > 2 else np.nan
        for rate in rates:
            tag = f"{int(rate * 100)}"
            F = {k: flag_lowest(s[k], rate, seed=ci) for k in ("SJ", "pB", "VN", "DC", "SJ+VN", "Peer")}
            o1 = overlap(e, F["SJ"], F["pB"], F["DC"])
            o2 = overlap(e, F["SJ"], F["VN"], F["SJ+VN"])
            r.update({f"rec_SJ@{tag}": o1["rec1"], f"rec_pB@{tag}": o1["rec2"], f"rec_VN@{tag}": o2["rec2"],
                      f"rec_DC@{tag}": o1["rec12"], f"rec_SJVN@{tag}": o2["rec12"],
                      f"rec_Peer@{tag}": overlap(e, F["Peer"], F["Peer"])["rec1"],
                      f"jacc_SJ_pB@{tag}": o1["jacc"], f"jacc_SJ_VN@{tag}": o2["jacc"],
                      f"only1_SJ_pB@{tag}": o1["only_one"], f"only1_SJ_VN@{tag}": o2["only_one"],
                      f"union_SJ_pB@{tag}": o1["union"], f"union_SJ_VN@{tag}": o2["union"]})
            r[f"jacc_diff@{tag}"] = r[f"jacc_SJ_pB@{tag}"] - r[f"jacc_SJ_VN@{tag}"]
            r[f"DC_minus_SJVN_rec@{tag}"] = r[f"rec_DC@{tag}"] - r[f"rec_SJVN@{tag}"]
            r[f"DC_minus_best1_rec@{tag}"] = r[f"rec_DC@{tag}"] - max(r[f"rec_SJ@{tag}"], r[f"rec_pB@{tag}"])
        r["rho_diff_err"] = r["rho_SJ_pB_err"] - r["rho_SJ_VN_err"]
        rows.append(r)
    return pd.DataFrame(rows)


def cell_cluster(C: pd.DataFrame, col: str, mask, nb=NB, seed=SEED) -> dict:
    m = np.asarray(mask, bool) & C[col].notna().to_numpy()
    if not m.any():
        return summarize(np.nan)
    d = C[m]
    W = twoway_weights(d["dataset"], d["A"], d["B"], nb, seed)
    return {**summarize(float(d[col].mean()), None, wmean_draws(d[col].to_numpy(float), W)), "cells": int(m.sum())}


# ============================================================================ cost

def component_costs(tasks=ALL9) -> dict:
    """(model short, method short, task) -> list-price USD per 1k items of the method's OWN (new) calls."""
    sel = P.load()
    sel = sel[sel["method"].isin([VN, SJM, TLM, ADVM, MRGM])]
    ru = P.run_usage(sel, tasks=list(tasks))
    out = {}
    for r in ru.itertuples():
        if r.model in P.MODELS and r.method in (VN, SJM, TLM, ADVM, MRGM):
            out[(P.MODELS[r.model], P.METHODS[r.method], r.task)] = 1000 * P._usd(r.tok, False) / r.n
    return out


def scheme_costs(row, cc: dict) -> dict:
    g = lambda m, me: cc.get((m, me, row["dataset"]), np.nan)  # noqa: E731
    A, B = row["A"], row["B"]
    vn, vb, sj, tl = g(A, "VN"), g(B, "VN"), g(A, "SJ"), g(A, "TL")
    out = {"VN": vn, "SJ": vn + sj, "TL": tl, "TL+VN": tl + vn, "ADV": vn + g(A, "ADV"), "MRG": vn + g(A, "MRG"),
           "Peer s": vn + vb, "DC": vn + vb + sj, "DC3": vn + vb + sj,
           "LDC (+TL)": vn + vb + sj + (tl if row["has_tl"] else 0.0)}
    bs = row["best_self"]
    out["best self (chosen)"] = {"VN": vn, "SJ": vn + sj, "TL": tl, "TL+VN": tl + vn, "ADV": out["ADV"], "MRG": out["MRG"]}[bs]
    out["LS (all self)"] = vn + sj + (tl if row["has_tl"] else 0) + np.nan_to_num(g(A, "ADV")) + np.nan_to_num(g(A, "MRG"))
    return out


# ============================================================================ render

def f3(d: dict, tag="i", nd=3) -> str:
    if d is None or np.isnan(d.get("est", np.nan)):
        return ""
    lo, hi = d.get(f"lo_{tag}", np.nan), d.get(f"hi_{tag}", np.nan)
    star = "*" if (not np.isnan(lo)) and (lo > 0 or hi < 0) else ""
    return f"{d['est']:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]{star}" if not np.isnan(lo) else f"{d['est']:+.{nd}f}"


def ci2(d: dict, nd=3) -> str:
    if np.isnan(d.get("est", np.nan)):
        return ""
    s = f"{d['est']:+.{nd}f} i[{d['lo_i']:+.{nd}f}, {d['hi_i']:+.{nd}f}]" if not np.isnan(d.get("lo_i", np.nan)) \
        else f"{d['est']:+.{nd}f}"
    if not np.isnan(d.get("lo_c", np.nan)):
        s += f" c[{d['lo_c']:+.{nd}f}, {d['hi_c']:+.{nd}f}]"
    return s


def _tbl(rows) -> str:
    return P.md(pd.DataFrame(rows)) if rows else "(none)"


def _n(x, nd=3):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def tost_flag(d: dict, tag: str) -> str:
    lo, hi = d.get(f"lo90_{tag}", np.nan), d.get(f"hi90_{tag}", np.nan)
    if np.isnan(lo):
        return ""
    if V.tost(lo, hi, MARGIN):
        return "EQUIV"
    if d.get(f"lo_{tag}", np.nan) > 0:
        return "better"
    if d.get(f"hi_{tag}", np.nan) < 0:
        return "worse"
    return "inconcl."


DATASETS_NOTE = """Candidate datasets, checked 2026-11-30 against the HF dataset pages / datasets-server statistics and the
source repos (no model was called; "unknown" = no citable number for these 7 models):

| Proposed dataset | Source | Items (binary) | Labels | License | Expected difficulty (published only) |
|---|---|---|---|---|---|
| **BBH-binary** (pool of 5 BIG-Bench Hard subtasks) | github.com/suzgunmirac/BIG-Bench-Hard (HF mirror `lukaemon/bbh`, split `test`) | causal_judgement 187 (Yes 97/No 90), formal_fallacies 250 (valid 133/invalid 117), navigate 250 (Yes 105/No 145), web_of_lies 250 (Yes 122/No 128), sports_understanding 250 (yes 115/no 135) = **1,187** | map to Yes/No (valid -> Yes) | MIT (repo; HF mirror card states none) | BBH paper (2022 models, CoT): causal_judgement 54-59%, formal_fallacies 50-58% (near chance), navigate 80-96%, web_of_lies 92-100%, sports 92-98%. Frontier numbers for our models: unknown. Expect saturation on the last three; the pool keeps causal_judgement + formal_fallacies (437 items) as the hard core, so stratify the seeded n = 1000 sample by subtask and report the hard-core subset as a secondary analysis. |
| **LegalBench-binary** (pool) | HF `nguha/legalbench` (test splits); task licenses from hazyresearch.stanford.edu/legalbench | candidates: overruling 2,394 (Yes 1216/No 1178, CC BY 4.0), cuad_audit_rights 1,216 (608/608, CC BY 4.0), definition_classification 1,337 (691/646, CC BY-SA 4.0), supply_chain_disclosure_best_practice_audits 379 (260/119, CC BY 4.0); proposal: 250 seeded items from each = **1,000** | Yes/No | per task (above); avoid the NC / SA tasks (learned_hands_*, consumer_contracts_qa, privacy_policy_entailment) unless the license fits | unknown for these models (paper PDF not readable; no per-task GPT-4 numbers verified). overruling is probably easy; verify difficulty with the published LegalBench leaderboard before freezing, NOT with our own calls. |
| **PubMedQA (yes/no)** | HF `qiaojin/PubMedQA`, config `pqa_labeled` (github.com/pubmedqa/pubmedqa) | 1,000 expert-labelled: yes 552, no 338, maybe 110 -> **890** after dropping "maybe" (62% yes) | yes/no | MIT | reasoning-required, 3-way incl. "maybe" (secondary source PMC10762511, Table 2): GPT-4 few-shot 80.4%, Med-PaLM 2 81.8%, Flan-PaLM 79.0%. Binary (maybe dropped) accuracy for our models: unknown. |

Why these: in the exploratory data DC's advantage lives where a near-equal peer exists (gap < 2), and the only
answerer for which DC was not ahead of best self in the peer zone was Opus at ~94-95% accuracy; harder data give every
model more errors to rank and keep the strongest models off the ceiling. All three are binary, so p_B is defined
exactly as before. Freeze before any call: the dataset list, the label mapping, the
seeded sample, the BBH stratification and the LegalBench task list."""


PREREG_PROPOSAL = """
## 9. Proposal: a NEW pre-registered test of DC on three harder binary datasets

Everything above is EXPLORATORY: the DC hypothesis was formed after the held-out results (H3 contradicted), and the
nine datasets used here are the ones it was formed on. A confirmatory test needs datasets no DC number has been
computed on. Proposal (to be frozen in a new preregistration/ file BEFORE any API call on these datasets):

{datasets}

**Design (unchanged from the held-out test unless stated).** Same 7 models; VN, SJ (self-judge) and TL (where
available) collected for every model on every new dataset, so DC exists for every answerer (no Opus gap). Seeded
n = 1000 per dataset (or all items if fewer). Cells = unordered model pair x dataset. 20 x 2-fold cross-fitting: on
the calibration half choose A (more accurate), the gap and its bin, A's best self method among {{VN, SJ, TL,
(TL+VN)/2}}, and the logistic weights of LS (self-only stack). Item bootstrap 2000, dataset-shared counts, percentile
CIs; BH across the primary hypotheses.

The exploratory data do NOT support restricting the claim to mid-tier answerers (Section 3: no accuracy slope; the
peer-zone gain over best self is similar in the < 85% and > 92% tiers); they support a PEER-ZONE claim (gap < 2)
and a weaker "the peer adds information beyond every self signal" claim (LDC > LS). The hypotheses are written
accordingly; the accuracy tier enters only as a secondary moderator.

**Primary hypotheses (one-sided, alpha 0.05, BH over H1-H3; records with calibration-half gap < 2 points):**
- **H1 (DC vs best self).** Mean AUROC(DC) - AUROC(A's best self, chosen on C) > 0, 95% item-bootstrap CI lower
  bound > 0. Minimum effect of interest +0.010. Exploratory estimate (all-9 peer zone): {h1_exp}.
- **H2 (DC vs self-judge).** AUROC(DC) - AUROC(SJ) > 0. Exploratory: {h2_exp}.
- **H3 (the peer adds information beyond the full self stack).** AUROC(LDC) - AUROC(LS) > 0, where LDC = cross-fitted
  logistic on logit[VN, SJ, p_B (+TL)] and LS = cross-fitted logistic on all of A's self signals collected.
  Exploratory: {h3_exp}.

**Secondary (reported, not BH-counted):**
- S1 non-inferiority of the fixed 50/50 DC to the learned self stack: 95% CI lower bound of DC - LS > -0.01
  (exploratory {s1_exp}).
- S2 DC - Peer s > 0 (exploratory {s2_exp}).
- S3 gap slope of DC - best self < 0 over all records (exploratory slope about -0.005 per point).
- S4 accuracy moderation: slope of DC - best self on answerer calibration-half accuracy within the peer zone; the
  exploratory prediction is NO slope (|slope| < 0.002 per point).
- S5 near-ceiling equivalence: for answerers > 92% in the peer zone, TOST at +-0.02 for DC - best self.
- Also report the two-way (dataset x model) cluster CI for H1-H3; with 3 datasets it is crude, so it is NOT the
  decision CI (as in the earlier pre-registration), but a claim of generality needs it to exclude 0 as well.
- Decision rule: "DC confirmed" = H1 and H2 confirmed and S1 holds. Fewer than 3 peer-zone cells -> INCONCLUSIVE
  (harder datasets spread accuracies, so a power check on the expected number of peer-zone cells, from published
  accuracies only, belongs in the pre-registration).
- Answer switching stays out of the confirmatory set (Section 6: no reliable accuracy gain to test).
"""


def render(c, cells_, df, K, ACC, nb=NB, datasets_note: str | None = None) -> str:
    L = []
    add = L.append
    nd_all = len(df)
    n_dc = int(df["has_dc"].sum())
    add("# EXPLORATORY: Double Check (DC = (SJ_A + p_B)/2) versus every alternative\n")
    add("> **EXPLORATORY.** The DC hypothesis was formed AFTER the pre-registered held-out results "
        "(reports/heldout_results.md: H1, H2 confirmed; H3 contradicted). Nothing here is confirmatory; all p-values "
        "and CIs are descriptive. Code: `analysis/combo_explore.py`; records: `reports/tables/combo_records.csv`.\n")
    add("**Definitions.** A = answering model, B = peer. VN = A's verbalized confidence; SJ = A's self-judge "
        "(method `llm_judge`, judge = A); TL = token log-prob; ADV/MRG = adversarial / merged adversarial; "
        "p_B = c_B if B's VN answer = A's else 1 - c_B; Peer s = (VN + p_B)/2; **DC = (SJ + p_B)/2**; DC3 = (VN + SJ + "
        "p_B)/3; LDC = cross-fitted logistic on logit[VN, SJ, p_B (+TL)]; LS = cross-fitted logistic on A's self "
        "signals only (VN, SJ, TL, ADV, MRG present); BS = best self method chosen on the calibration half among "
        "{VN, SJ, TL, (TL+VN)/2, ADV, MRG}; BA = best non-DC alternative chosen on the calibration half among {VN, SJ, "
        "TL, TL+VN, ADV, MRG, LS, Peer s}; BAo = best non-DC alternative picked on the EVALUATION half (an oracle, "
        "biased against DC).\n")
    add(f"**Data / design.** 9 binary datasets (original 6: {', '.join(ORIGINAL)}; held-out 3: {', '.join(HELDOUT)}), "
        f"7 models, {len(cells_)} cells (pair x dataset), 20 splits x 2 folds = {nd_all} records. A, gap, bin, "
        "accuracy tier, BS, BA, LS/LDC weights and the switch threshold are chosen on the calibration half; everything "
        f"is scored on the evaluation half. **{nd_all - n_dc} records have no DC** (answerer = Opus on the original 6, "
        f"where Opus has no SJ run) and are excluded from every DC table; {n_dc} records remain. Within a record, all "
        "scores are evaluated on the same items (items where any present score is missing are dropped; <1%).\n")
    add(f"**Uncertainty.** `i[...]` = item bootstrap ({nb} draws, multinomial counts shared by all cells of a dataset, "
        "averaged over records, so cross-fitting is inside the CI); `c[...]` = two-way cluster bootstrap over datasets "
        "x models (pigeonhole weights count(dataset) x count(model A) x count(model B)). With only 3 held-out datasets "
        "the cluster CI for the held-out group is crude. `*` = 95% CI excludes 0. Gap bins are calibration-half gaps "
        "(points). AUROC: higher is better; AURC: lower is better.\n")

    pools = {g: Pool(df, K, ACC, ds, nb=nb) for g, ds in GROUPS.items()}

    # ---------------------------------------------------------------- 1
    add("## 1. Scores compared (mean evaluation-half AUROC by gap bin)\n")
    add("Mean over DC-eligible records. TL and TL+VN only exist for GPT-4.1, Q235, Q30, Llama8 (mean over those "
        "records; `TL recs` gives the share).\n")
    sc_cols = ["VN", "SJ", "TL", "TL+VN", "BS", "LS", "pB", "Peer", "DC", "DC3", "LDC", "BA", "BAo"]
    for g, pl in pools.items():
        rows = []
        for zn, f in ZONES:
            m = filt(pl.df, **f)
            d = pl.df[m]
            r = {"bin": zn, "cells": d["cell"].nunique(), "records": len(d), "TL recs": _n(d["has_tl"].mean(), 2)}
            for k in sc_cols:
                r[k] = d["auc_" + k].mean()
            rows.append(r)
        add(f"### {g}\n\n" + _tbl(rows) + "\n")
    add("**AURC** (lower is better), same records:\n")
    for g, pl in pools.items():
        rows = []
        for zn, f in ZONES:
            d = pl.df[filt(pl.df, **f)]
            rows.append({"bin": zn, **{k: d["aurc_" + k].mean() for k in sc_cols}})
        add(f"### {g} (AURC)\n\n" + P.md(pd.DataFrame(rows), 4) + "\n")
    add("**Reading.** In the peer zone the ranking is roughly VN < SJ < best self < Peer s < LS ~ DC < DC3 < LDC; DC sits "
        "near the learned self-only stack and below the learned peer+self stack. From the 2-5 bin on, p_B weakens "
        "quickly and every combination that fixes the peer weight (Peer s, DC, DC3) falls behind the self-only stack, "
        "while LDC (weight learned on the calibration half) tracks the best alternative. AURC tells the same story.\n")

    # ---------------------------------------------------------------- 2
    add("## 2. Main question: does DC beat every alternative?\n")
    add("Entries: mean AUROC(DC) - AUROC(alternative) over records, `i[...]` item-bootstrap 95% CI, `c[...]` "
        "two-way cluster 95% CI. `beats all 5?` = item CI lower bound > 0 against all of VN, SJ, BS, LS, Peer s "
        "(and, in brackets, the same with the cluster CI).\n")
    main_res = {}
    for g, pl in pools.items():
        rows = []
        for zn, f in ZONES:
            r = {"bin": zn}
            ok_i, ok_c = True, True
            for x in COMPARE + EXTRA_COMPARE + ["BAo"]:
                d = pl.delta(x, **f)
                main_res[(g, zn, x)] = d
                r[f"DC-{x}"] = ci2(d)
                if x in COMPARE:
                    ok_i &= bool(d["lo_i"] > 0)
                    ok_c &= bool(d["lo_c"] > 0)
            r["cells"] = pl.delta("VN", **f)["cells"]
            r["beats all 5?"] = f"{'YES' if ok_i else 'no'} ({'YES' if ok_c else 'no'})"
            rows.append(r)
        add(f"### {g}\n\n" + _tbl(rows) + "\n")
    add("**Variants** (all-9 / original-6 / held-out-3; item CI): learned combinations versus DC and versus the "
        "self-only stack.\n")
    rows = []
    for g, pl in pools.items():
        for zn, f in [("peer zone <2", {"bins": ["0-1", "1-2"]}), ("2-5", {"bins": ["2-5"]}), ("all", {})]:
            rows.append({"group": g, "zone": zn, "DC3-DC": f3(pl.delta("DC", new="DC3", **f)),
                         "LDC-DC": f3(pl.delta("DC", new="LDC", **f)), "LDC-LS": f3(pl.delta("LS", new="LDC", **f)),
                         "LDC-BS": f3(pl.delta("BS", new="LDC", **f)), "DC3-BS": f3(pl.delta("BS", new="DC3", **f)),
                         "Peer-SJ": f3(pl.delta("SJ", new="Peer", **f))})
    add(_tbl(rows) + "\n")
    add("**AURC differences** DC - X (negative = DC better), cluster CI:\n")
    rows = []
    for g, pl in pools.items():
        for zn, f in [("peer zone <2", {"bins": ["0-1", "1-2"]}), ("2-5", {"bins": ["2-5"]}), ("5-10", {"bins": ["5-10"]}),
                      (">10", {"bins": [">10"]}), ("all", {})]:
            rows.append({"group": g, "zone": zn, **{f"DC-{x}": f3(pl.delta(x, metric="aurc", **f), "c", 4)
                                                     for x in COMPARE + ["BA"]}})
    add(_tbl(rows) + "\n")
    T = per_cell(df, K, ACC, cells_)
    T.to_csv(P.OUT / "combo_cells.csv", index=False)
    add("**Per-cell tests.** Per cell: mean over its DC-eligible records of the evaluation-half difference, item-"
        "bootstrap two-sided p; BH and BY at 5% across the cells of each group. Cells binned by full-sample gap. "
        "Entries `better/worse` = number of cells significantly in favour of / against DC.\n")
    for g in GROUPS:
        add(f"### {g}\n\n" + P.md(cell_counts(T, g)) + "\n")

    # reading 2
    pz = {g: {x: main_res[(g, "peer zone <2", x)] for x in COMPARE + ["BA", "BAo"]} for g in GROUPS}
    al = {g: {x: main_res[(g, "all", x)] for x in COMPARE + ["BA"]} for g in GROUPS}
    add("**Reading.** Peer zone, all 9 datasets: DC - VN " + ci2(pz["all-9"]["VN"]) + "; DC - SJ " + ci2(pz["all-9"]["SJ"])
        + "; DC - best self " + ci2(pz["all-9"]["BS"]) + "; DC - learned self-only " + ci2(pz["all-9"]["LS"])
        + "; DC - Peer s " + ci2(pz["all-9"]["Peer"]) + ". Held-out-3 peer zone: DC - best self "
        + ci2(pz["held-out-3"]["BS"]) + ", DC - LS " + ci2(pz["held-out-3"]["LS"]) + ". Across all gaps (all-9): DC - BS "
        + ci2(al["all-9"]["BS"]) + ", DC - LS " + ci2(al["all-9"]["LS"]) + ". See the bottom line (Section 8) for the "
        "verdict per comparison.\n")

    # ---------------------------------------------------------------- 3
    add("## 3. Model strength / room to improve\n")
    add("Tier = answerer's calibration-half VN accuracy. `vs` columns: DC minus the alternative; `TOST` = equivalence "
        f"at +-{MARGIN} (90% CI inside the margin) using item (i) / cluster (c) CIs; `better`/`worse` = 95% CI "
        "excludes 0; `inconcl.` otherwise.\n")
    tier_res = {}
    for g, pl in pools.items():
        for zlab, zf in (("peer zone <2", {"bins": ["0-1", "1-2"]}), ("all gaps", {})):
            rows = []
            for tn in TIER_NAMES:
                f = {**zf, "tiers": [tn]}
                r = {"tier": tn, "records": int(filt(pl.df, **f).sum()), "cells": pl.delta("VN", **f)["cells"],
                     "A models": ", ".join(sorted(pl.df.loc[filt(pl.df, **f), "A"].unique()))}
                for x in ("BA", "BS", "SJ", "LS", "Peer"):
                    d = pl.delta(x, **f)
                    tier_res[(g, zlab, tn, x)] = d
                    r[f"vs {x}"] = ci2(d)
                    if x in ("BA", "BS", "LS"):
                        r[f"TOST {x} i/c"] = f"{tost_flag(d, 'i')}/{tost_flag(d, 'c')}"
                rows.append(r)
            add(f"### {g}, {zlab}\n\n" + _tbl(rows) + "\n")
    add("**By number of A's errors** in the evaluation half (all-9; DC - BA and DC - BS, item / cluster CI):\n")
    rows = []
    for zlab, zf in (("peer zone <2", {"bins": ["0-1", "1-2"]}), ("all gaps", {})):
        for eb in ERR_NAMES:
            f = {**zf, "errbins": [eb]}
            d1, d2 = pools["all-9"].delta("BA", **f), pools["all-9"].delta("BS", **f)
            rows.append({"zone": zlab, "A errors": eb, "records": d1["records"], "cells": d1["cells"],
                         "DC-BA": ci2(d1), "DC-BS": ci2(d2), "TOST BS i/c": f"{tost_flag(d2, 'i')}/{tost_flag(d2, 'c')}"})
    add(_tbl(rows) + "\n")
    add("**Per answering model** (all-9; DC - BS and DC - LS; item CI):\n")
    rows = []
    for Am in sorted(pools["all-9"].df["A"].unique()):
        r = {"A": Am}
        for zlab, zf in (("zone", {"bins": ["0-1", "1-2"]}), ("all", {})):
            f = {**zf, "A": [Am]}
            d = pools["all-9"].delta("BS", **f)
            r[f"recs ({zlab})"] = d["records"]
            r[f"DC-BS ({zlab})"] = f3(d)
            r[f"DC-LS ({zlab})"] = f3(pools["all-9"].delta("LS", **f))
            r[f"DC-SJ ({zlab})"] = f3(pools["all-9"].delta("SJ", **f))
        r["mean acc (cal)"] = pools["all-9"].df.loc[pools["all-9"].df["A"] == Am, "accA_cal"].mean()
        rows.append(r)
    add(_tbl(rows) + "\n")
    add("**Regressions** (records; OLS with dataset fixed effects; two-way cluster bootstrap CIs). Outcome = AUROC(DC) - "
        "AUROC(BA) and AUROC(DC) - AUROC(BS); regressors: answerer calibration-half accuracy (points) or log2(#errors "
        "in the evaluation half), and the calibration-half gap (points).\n")
    reg_res = {}
    for g, pl in pools.items():
        d = pl.df.copy()
        d["log2_err"] = np.log2(d["nerr_ev"].clip(lower=1))
        d["d_BA_"] = d["auc_DC"] - d["auc_BA"]
        d["d_BS_"] = d["auc_DC"] - d["auc_BS"]
        rows = []
        for ycol in ("d_BA_", "d_BS_"):
            for xv in ("accA_cal", "log2_err"):
                RG = regression(d, pl.W, ycol, xv)
                reg_res[(g, ycol, xv)] = RG
                for _, rr in RG.iloc[1:].iterrows():
                    rows.append({"outcome": "DC-" + ycol[2:4], "x": xv, "term": rr["term"],
                                 "coef": f"{rr['coef']:+.4f} [{rr['lo']:+.4f}, {rr['hi']:+.4f}]", "p": rr["p"]})
        add(f"### {g}\n\n" + _tbl(rows) + "\n")
    t9 = {tn: tier_res[("all-9", "peer zone <2", tn, "BS")] for tn in TIER_NAMES}
    add("**Reading.** In the peer zone (all-9), DC - best self by tier: " + "; ".join(
        f"{tn}: {ci2(t9[tn])} ({tost_flag(t9[tn], 'i')}/{tost_flag(t9[tn], 'c')})" for tn in TIER_NAMES)
        + ". Regression slope of DC - BA on answerer accuracy (all-9): "
        + "{:+.4f} [{:+.4f}, {:+.4f}] per point".format(*reg_res[("all-9", "d_BA_", "accA_cal")].iloc[1][["coef", "lo", "hi"]])
        + "; on log2(errors): " + "{:+.4f} [{:+.4f}, {:+.4f}]".format(
            *reg_res[("all-9", "d_BA_", "log2_err")].iloc[1][["coef", "lo", "hi"]])
        + "; on the gap (same model): " + "{:+.4f} [{:+.4f}, {:+.4f}] per point".format(
            *reg_res[("all-9", "d_BA_", "accA_cal")].iloc[2][["coef", "lo", "hi"]])
        + ". Model strength does not moderate DC's advantage once the gap is controlled; the gap does. The per-model "
        "table shows the exception at the ceiling: for Opus (held-out only, since Opus has no SJ on the original 6) DC "
        "is slightly below Opus's own self-judge even in the peer zone, while Llama8 (weakest) gains most. The > 92% "
        "tier mixes Opus/Sonnet with mid-tier models on easy datasets (sst2, dynasent_r2), so the tier split is not a "
        "clean 'strong model' split.\n")

    # ---------------------------------------------------------------- 4
    add("## 4. Complementarity: do SJ and p_B flag different errors?\n")
    C = complementarity(cells_)
    C.to_csv(P.OUT / "combo_complementarity.csv", index=False)
    add("Descriptive, per cell (A = the more accurate model on all items; the only choice made). Spearman rho among A's "
        "errors and among A's correct items; at flag rates 10% / 20% (the lowest-scoring 10% / 20% of ALL items by each "
        "score, random tie-break): share of A's errors flagged (recall) by SJ, p_B, VN, DC, (SJ+VN)/2 and Peer s; "
        "Jaccard overlap of the error sets flagged by SJ and p_B versus by SJ and VN; share of errors flagged by exactly "
        "one of the two; recall of the union. Means over cells; `c[...]` = two-way cluster CI over cells.\n")
    comp_res = {}
    for g, ds in GROUPS.items():
        rows = []
        for zn, bins in (("peer zone <2", ["0-1", "1-2"]), ("2-5", ["2-5"]), ("5-10", ["5-10"]), (">10", [">10"]),
                         ("all", NAMES5)):
            m = C["dataset"].isin(ds) & C["bin"].isin(bins)
            d = C[m]
            r = {"zone": zn, "cells": int(m.sum()), "mean #err": d["n_err"].mean(),
                 "B disagrees on A errors": d["errA_B_disagrees"].mean(),
                 "rho(SJ,pB) err": d["rho_SJ_pB_err"].mean(), "rho(SJ,VN) err": d["rho_SJ_VN_err"].mean(),
                 "rho diff err": ci2(cell_cluster(C, "rho_diff_err", m, nb)),
                 "rho(SJ,pB) cor": d["rho_SJ_pB_cor"].mean(), "rho(SJ,VN) cor": d["rho_SJ_VN_cor"].mean()}
            comp_res[(g, zn, "rho")] = cell_cluster(C, "rho_diff_err", m, nb)
            rows.append(r)
        add(f"### {g}: rank correlations\n\n" + _tbl(rows) + "\n")
        for tag in ("10", "20"):
            rows = []
            for zn, bins in (("peer zone <2", ["0-1", "1-2"]), ("2-5", ["2-5"]), ("5-10", ["5-10"]), (">10", [">10"]),
                             ("all", NAMES5)):
                m = C["dataset"].isin(ds) & C["bin"].isin(bins)
                d = C[m]
                jd = cell_cluster(C, f"jacc_diff@{tag}", m, nb)
                dcv = cell_cluster(C, f"DC_minus_SJVN_rec@{tag}", m, nb)
                db1 = cell_cluster(C, f"DC_minus_best1_rec@{tag}", m, nb)
                comp_res[(g, zn, tag)] = (jd, dcv, db1)
                rows.append({"zone": zn, "cells": int(m.sum()), "rec SJ": d[f"rec_SJ@{tag}"].mean(),
                             "rec pB": d[f"rec_pB@{tag}"].mean(), "rec VN": d[f"rec_VN@{tag}"].mean(),
                             "rec DC": d[f"rec_DC@{tag}"].mean(), "rec (SJ+VN)/2": d[f"rec_SJVN@{tag}"].mean(),
                             "rec Peer s": d[f"rec_Peer@{tag}"].mean(),
                             "J(SJ,pB)": d[f"jacc_SJ_pB@{tag}"].mean(), "J(SJ,VN)": d[f"jacc_SJ_VN@{tag}"].mean(),
                             "J diff": ci2(jd), "only-one SJ/pB": d[f"only1_SJ_pB@{tag}"].mean(),
                             "only-one SJ/VN": d[f"only1_SJ_VN@{tag}"].mean(),
                             "union SJ|pB": d[f"union_SJ_pB@{tag}"].mean(), "union SJ|VN": d[f"union_SJ_VN@{tag}"].mean(),
                             "rec DC - rec (SJ+VN)/2": ci2(dcv), "rec DC - max(SJ,pB)": ci2(db1)})
            add(f"### {g}: flag rate {tag}%\n\n" + _tbl(rows) + "\n")
    add("**Reading.** All-9 peer zone: rho(SJ, p_B) - rho(SJ, VN) among errors " + ci2(comp_res[("all-9", "peer zone <2", "rho")])
        + "; at a 10% flag rate the Jaccard overlap difference J(SJ,pB) - J(SJ,VN) is " + ci2(comp_res[("all-9", "peer zone <2", "10")][0])
        + " and DC catches " + ci2(comp_res[("all-9", "peer zone <2", "10")][1]) + " more errors than (SJ+VN)/2 "
        "(share of A's errors).\n")

    # ---------------------------------------------------------------- 5
    add("## 5. Task-type pattern: which component dominates, per dataset\n")
    add("Mean evaluation-half AUROC of the two DC components and DC; `SJ share` = mean |standardised logistic "
        "coefficient| of SJ / (SJ + p_B) in the cross-fitted LDC (0.5 = equal); dominant = the component with the higher "
        "AUROC. Reasoning-heavy: strategyqa, anli, winogrande; perception / paraphrase / sentiment: paws, sst2, "
        "dynasent_r2; entailment / fact-check / reading: mnli, fever, boolq.\n")
    for zlab, zf in (("peer zone <2", {"bins": ["0-1", "1-2"]}), ("all gaps", {})):
        rows = []
        for t in ALL9:
            pl = pools["all-9"]
            m = filt(pl.df, datasets=[t], **zf)
            d = pl.df[m]
            if not len(d):
                continue
            r = {"dataset": t, "group": "held-out" if t in HELDOUT else "original", "cells": d["cell"].nunique(),
                 "records": len(d), "AUROC VN": d["auc_VN"].mean(), "AUROC SJ": d["auc_SJ"].mean(),
                 "AUROC pB": d["auc_pB"].mean(), "AUROC DC": d["auc_DC"].mean(),
                 "DC-SJ": f3(pl.delta("SJ", datasets=[t], **zf)), "DC-pB": f3(pl.delta("pB", datasets=[t], **zf)),
                 "DC-BS": f3(pl.delta("BS", datasets=[t], **zf)), "SJ share": d["coef_share_SJ"].mean()}
            r["dominant"] = "SJ" if r["AUROC SJ"] > r["AUROC pB"] else "p_B"
            rows.append(r)
        add(f"### {zlab}\n\n" + _tbl(rows) + "\n")
        if zlab == "peer zone <2":
            pzrows = rows
    pbd = [r["dataset"] for r in pzrows if r["dominant"] == "p_B"]
    sjd = [r["dataset"] for r in pzrows if r["dominant"] == "SJ"]
    add(f"**Reading.** In the peer zone p_B is the stronger component on {', '.join(pbd)} (sentiment, paraphrase, "
        f"entailment, reading) and SJ on {', '.join(sjd)} (the reasoning / world-knowledge tasks; winogrande has a single "
        "peer-zone record). Where SJ dominates strongly (strategyqa) DC adds nothing over SJ; where the two are close, DC "
        "gains the most. Over all gaps SJ dominates almost everywhere because a weaker peer's p_B degrades fast. Small "
        "cell counts per dataset: treat as descriptive.\n")

    # ---------------------------------------------------------------- 6
    add("## 6. Accuracy side check (EXPLORATORY, separate from the confidence question)\n")
    add("Switch rule: take B's answer when DC < tau AND B disagrees AND c_B > c_A; tau chosen on the calibration half "
        "(grid 0, 0.05, ..., 1; tau = 0 = never switch; ties -> smallest tau) to maximise calibration-half accuracy. On the "
        "evaluation half: accuracy change versus A alone and versus the better of A and B on that half (an oracle choice "
        "of model). Points; cluster CIs.\n")
    df["d_acc_A"] = df["acc_switch"] - df["accA_ev"]
    df["d_acc_best"] = df["acc_switch"] - np.maximum(df["accA_ev"], df["accB_ev"])
    df["never"] = (df["tau"] == 0).astype(float)
    sw_res = {}
    for g, pl in pools.items():
        pl.df = df[df["dataset"].isin(GROUPS[g]) & df["has_dc"]].reset_index(drop=True)
        rows = []
        for zn, f in ZONES:
            a, b = pl.col("d_acc_A", **f), pl.col("d_acc_best", **f)
            sw_res[(g, zn)] = (a, b)
            m = filt(pl.df, **f)
            rows.append({"bin": zn, "records": int(m.sum()), "acc A": pl.df.loc[m, "accA_ev"].mean(),
                         "acc switch": pl.df.loc[m, "acc_switch"].mean(), "switch - A": f3(a, "c"),
                         "switch - better of A,B": f3(b, "c"), "% items switched": pl.df.loc[m, "switch_rate"].mean(),
                         "share tau=0": pl.df.loc[m, "never"].mean(), "mean tau": pl.df.loc[m, "tau"].mean()})
        add(f"### {g}\n\n" + _tbl(rows) + "\n")
    a, b = sw_res[("all-9", "peer zone <2")]
    add(f"**Reading.** Peer zone (all-9): switch - A {f3(a, 'c')} points, switch - better model {f3(b, 'c')} points. "
        "The tuned rule switches about 1% of items (tau = 0, never switch, in about a third of records); the gain over "
        "A alone is a fraction of a point with a CI including 0, and it does not beat simply using the better model. "
        "Not a reliable accuracy lever on these data.\n")

    # ---------------------------------------------------------------- 7
    add("## 7. Cost and sequential depth\n")
    cc = component_costs()
    rows = []
    for m in P.MODELS.values():
        r = {"model": m}
        for me in ("VN", "SJ", "TL", "ADV", "MRG"):
            v = [cc[(m, me, t)] for t in ALL9 if (m, me, t) in cc]
            r[me] = np.mean(v) if v else np.nan
        rows.append(r)
    add("Own (new-call) list-price USD per 1,000 items, mean over the datasets where the method was run (SJ/ADV/MRG "
        "re-use the VN answer, so their stored usage is the extra calls only):\n\n" + P.md(pd.DataFrame(rows), 3) + "\n")
    dd = df[df["has_dc"]].copy()
    sc = pd.DataFrame([scheme_costs(r, cc) for r in dd.to_dict("records")], index=dd.index)
    dd = pd.concat([dd, sc.add_prefix("usd_")], axis=1)
    rows = []
    for g, ds in GROUPS.items():
        for zn, bins in (("peer zone <2", ["0-1", "1-2"]), ("all", NAMES5)):
            d = dd[dd["dataset"].isin(ds) & dd["bin"].isin(bins)]
            rows.append({"group": g, "zone": zn, **{k: d["usd_" + k].mean() for k in
                                                     ["VN", "SJ", "best self (chosen)", "LS (all self)", "Peer s", "DC",
                                                      "LDC (+TL)"]}})
    add("Scheme cost, list-price USD per 1,000 items (mean over DC-eligible records; A's calls + B's VN call where used; "
        "LS = every self method present for A):\n\n" + P.md(pd.DataFrame(rows), 3) + "\n")
    add("Sequential depth (model calls on the critical path): " + "; ".join(f"{k} {v}" for k, v in DEPTH.items())
        + ". DC = A's answer and B's answer in parallel (depth 1), then A's self-judge on A's answer (depth 2); "
        "B's call does not lengthen the path. LS needs ADV (depth 3) when ADV is present.\n")

    # ---------------------------------------------------------------- 8
    add("## 8. Bottom line\n")
    def verdict(d):
        if d["lo_i"] > 0 and d["lo_c"] > 0:
            return "**better** (both CIs > 0)"
        if d["lo_i"] > 0:
            return "better by item CI only (cluster CI includes 0)"
        if d["hi_i"] < 0:
            return "**worse**"
        return "not detectably different"
    lines = []
    for g in GROUPS:
        lines.append(f"- **{g}, peer zone (gap < 2):** " + "; ".join(
            f"vs {x}: {ci2(pz[g][x])} -> {verdict(pz[g][x])}" for x in COMPARE))
    for g in GROUPS:
        lines.append(f"- **{g}, all gaps:** " + "; ".join(f"vs {x}: {ci2(al[g][x])} -> {verdict(al[g][x])}" for x in COMPARE))
    tiers_txt = []
    for tn in TIER_NAMES:
        d = tier_res[("all-9", "peer zone <2", tn, "BS")]
        dl = tier_res[("all-9", "peer zone <2", tn, "LS")]
        tiers_txt.append(f"{tn}%: DC-BS {ci2(d)} [{tost_flag(d, 'i')}/{tost_flag(d, 'c')}], DC-LS {ci2(dl)} "
                         f"[{tost_flag(dl, 'i')}/{tost_flag(dl, 'c')}]")
    add("> **Does DC beat everything significantly? Where?**\n>\n" + "\n".join("> " + x for x in lines) + "\n>\n"
        "> **Where is it on par?** Peer zone (all-9) by answerer accuracy tier (TOST +-0.02, item/cluster): "
        + "; ".join(tiers_txt) + "\n>\n"
        "> **Is the complementarity real?** All-9 peer zone: rho(SJ,p_B) - rho(SJ,VN) among A's errors "
        + ci2(comp_res[("all-9", "peer zone <2", "rho")]) + "; Jaccard J(SJ,p_B) - J(SJ,VN) at 10% flags "
        + ci2(comp_res[("all-9", "peer zone <2", "10")][0]) + "; DC error recall minus (SJ+VN)/2 at 10% "
        + ci2(comp_res[("all-9", "peer zone <2", "10")][1]) + ".\n")
    zf = {"bins": ["0-1", "1-2"]}
    p9 = pools["all-9"]
    ldc_ls = p9.delta("LS", new="LDC", **zf)
    ldc_dc = p9.delta("DC", new="LDC", **zf)
    opus = {x: p9.delta(x, A=["Opus"], **zf) for x in ("BS", "LS", "SJ")}
    ce = C[C["bin"].isin(["0-1", "1-2"])]
    add("**Plain summary (EXPLORATORY).**\n")
    add(f"1. *Does DC beat everything?* No. In the peer zone (calibration-half gap < 2, all 9 datasets) DC clearly beats "
        f"A's VN ({ci2(pz['all-9']['VN'])}) and A's self-judge ({ci2(pz['all-9']['SJ'])}); it beats A's cross-fitted best "
        f"self method ({ci2(pz['all-9']['BS'])}) and Peer s ({ci2(pz['all-9']['Peer'])}) by the item bootstrap but not by "
        f"the dataset x model cluster bootstrap; and it TIES the learned self-only stack LS ({ci2(pz['all-9']['LS'])}). "
        f"Per cell, only {int(cell_counts(T, 'all-9').iloc[-1]['beats all 5 (BH)'])} of {len(T)} cells beat all five "
        "alternatives after BH. Outside the peer zone DC loses to SJ, best self and LS, increasingly with the gap "
        "(the gap, not the answerer's accuracy, is the moderator).\n")
    add(f"2. *Where is it on par?* Everywhere in the peer zone against LS (TOST +-0.02 met by the item CI in every "
        f"accuracy tier, not by the cluster CI). For the near-ceiling model (Opus, ~94% calibration accuracy, held-out "
        f"only) DC is slightly BELOW its own self-judge (DC - SJ {f3(opus['SJ'])}, DC - LS {f3(opus['LS'])}; DC - best self "
        f"{f3(opus['BS'])}), i.e. 'on par' within the +-0.02 margin, not better. The hypothesised 'best for mid-tier' "
        "shape is not in the data: the peer-zone gain over best self is similar for < 85% and > 92% answerers (> 92% "
        "is mostly mid-tier models on easy datasets), and the accuracy slope is null.\n")
    add(f"3. *Is the complementarity real?* Partly. Among A's errors, SJ and p_B are less rank-correlated than SJ and VN "
        f"({ce['rho_SJ_pB_err'].mean():.2f} vs {ce['rho_SJ_VN_err'].mean():.2f}; difference CI includes 0 under the "
        "cluster bootstrap), but at fixed 10% / 20% flag rates the overlap of the error sets they flag is about the same as "
        "for SJ vs VN (Jaccard difference ~0). What the peer adds is a STRONGER second signal (p_B recall "
        f"{ce['rec_pB@10'].mean():.2f} vs VN {ce['rec_VN@10'].mean():.2f} at 10%), so the union and DC recall rise "
        f"(DC {ce['rec_DC@10'].mean():.2f} vs (SJ+VN)/2 {ce['rec_SJVN@10'].mean():.2f}). The strongest evidence that p_B "
        f"carries information no self signal has is the learned stack: LDC - LS {f3(ldc_ls)} in the peer zone "
        f"(and LDC - DC {f3(ldc_dc)}), i.e. the peer helps on top of ALL self signals, but the fixed 50/50 DC does not "
        "capture that gain.\n")
    add("4. *Accuracy:* the DC switch rule changes accuracy by a fraction of a point, CIs include 0; not a lever.\n")
    add("5. *Cost:* DC costs SJ + one peer VN call (all-9 peer zone about $1.9 vs $1.4 per 1k items for SJ or best "
        "self, $2.5 for LS), depth 2 (same as SJ; LS with ADV is depth 3).\n")

    # ---------------------------------------------------------------- 9
    add(PREREG_PROPOSAL.format(
        datasets=datasets_note or "(dataset list: see the final report)",
        h1_exp=ci2(pz["all-9"]["BS"]), h2_exp=ci2(pz["all-9"]["SJ"]), h3_exp=f3(ldc_ls),
        s1_exp=ci2(pz["all-9"]["LS"]), s2_exp=ci2(pz["all-9"]["Peer"])))
    return "\n".join(L)


def compute(nb=NB, n_splits=N_SPLITS, verbose=True):
    c = load_c()
    cells_ = build_cells(c)
    df, K, ACC = run_records(cells_, n_splits=n_splits, nb=nb, verbose=verbose)
    return c, cells_, df, K, ACC


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nb", type=int, default=NB)
    ap.add_argument("--splits", type=int, default=N_SPLITS)
    a = ap.parse_args(argv)
    t0 = time.time()
    c, cells_, df, K, ACC = compute(nb=a.nb, n_splits=a.splits)
    print(f"records {len(df)}, keys {len(K)}, {time.time() - t0:.0f}s", flush=True)
    P.OUT.mkdir(parents=True, exist_ok=True)
    md = render(c, cells_, df, K, ACC, nb=a.nb, datasets_note=DATASETS_NOTE)
    (P.ROOT / "reports" / "combo_explore.md").write_text(md, encoding="utf-8")
    P.OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(P.OUT / "combo_records.csv", index=False)
    print(f"done {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""ADDED robustness checks after two mock ARR reviews of draft v4 (2026-12-05). Descriptive, NOT pre-registered;
no API calls (cached results only). Nothing here changes a registered decision.

    A  Test 3: peer-zone threshold sensitivity (|gap| < 1, 2, 3, 5 points), zone stability across the 40 halves,
       and the sampling noise of the half-sample gap.
    B  Test 3: L2 strength of the logistic stacks (0.01, 0.1, 1 = registered, 10, 100).
    C  Test 3: dollar cost of the peer's call vs the answerer's own resample call; peer-vs-resample contrast on the
       records where the peer is no more expensive (a dollar-matched subset).
    D  Development: Peer Check vs best self without Opus as the answering model; leave-one-dataset-out of the
       peer-zone gains.
    E  Development: self-consistency comparison (Section 3.3) over 20 cross-fitting splits instead of split 0, every
       score evaluated on exactly the same items.

    python -m analysis.review_round_checks          -> reports/review_round_checks.md
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from analysis import heldout2_prereg as H2
from analysis import heldout3_prereg as H3
from analysis import paper_tables as P
from analysis import review_checks as R
from analysis import v3_results as V

OUT_MD = P.ROOT / "reports" / "review_round_checks.md"
THRESH = (1.0, 2.0, 3.0, 5.0)
L2S = (0.01, 0.1, 1.0, 10.0, 100.0)


def fmt(d: dict) -> str:
    if not d or d.get("n_records", 0) == 0:
        return "no records"
    return (f"{d['est']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}], p {d['p_one_sided']:.4f}; {d['n_records']} rec, "
            f"{d['n_cells']} cells, {d['n_datasets']} ds")


# ============================================================================ A + B: test 3 halves

def test3_halves() -> tuple[pd.DataFrame, pd.DataFrame]:
    c = H2.load(H3.HELDOUT3)
    units = H2.build_units(c, H3.HELDOUT3, H3.MODELS6)
    rows, urows = [], []
    for u in units:
        y, yb, X, p = u["y"], u["yb"], u["X"], u["p"]
        Xp = np.column_stack([X, p])
        urows.append({"t": u["t"], "A": u["A"], "B": u["B"], "n": len(y), "full_gap": 100 * (yb.mean() - y.mean()),
                      "se_half_gap": 100 * np.std(yb.astype(float) - y.astype(float), ddof=1) / np.sqrt(len(y) / 2)})
        for sd, fold, cal, ev in H2.halves(len(y)):
            if y[cal].all() or (~y[cal]).all() or y[ev].all() or (~y[ev]).all():
                continue
            gap = 100 * (yb[cal].mean() - y[cal].mean())
            r = {"t": u["t"], "A": u["A"], "B": u["B"], "seed": sd, "fold": fold, "gap": round(float(gap), 6)}
            l2s = L2S if abs(gap) < max(THRESH) else (1.0,)
            for l2 in l2s:
                s_self = H2.eta(H2.fit_logistic(X[cal], y[cal], l2=l2), X[ev])
                s_peer = H2.eta(H2.fit_logistic(Xp[cal], y[cal], l2=l2), Xp[ev])
                r[f"d_l2_{l2:g}"] = R.auroc(s_peer, y[ev]) - R.auroc(s_self, y[ev])
            rows.append(r)
    return pd.DataFrame(rows), pd.DataFrame(urows)


def recs(Hh: pd.DataFrame, col: str, k: float) -> pd.DataFrame:
    Z = Hh[Hh["gap"].abs() < k]
    g = Z.groupby(["t", "A", "B"])
    T = g[col].mean().to_frame("d")
    T["nh"] = g.size()
    T = T[T["nh"] >= H2.MIN_HALVES].reset_index()
    T["cell"] = [t + "|" + "|".join(sorted((a, b))) for t, a, b in zip(T["t"], T["A"], T["B"])]
    return T


def section_a(Hh, U) -> list[str]:
    L = ["## A. Test 3: peer-zone threshold, zone stability, gap noise\n",
         "Contrast: version (a) SELF+P - SELF (registered L2 = 1), records = (A, B, dataset) with >= 10 of 40 halves "
         "inside the zone; registered two-way bootstrap (datasets x answerers). The registered zone is |gap| < 2.\n",
         "| Zone | Result |", "|---|---|"]
    for k in THRESH:
        L.append(f"| \\|gap\\| < {k:g} | {fmt(H2.pooled(recs(Hh, 'd_l2_1', k), 'd'))} |")
    for lo, hi in ((2, 3), (2, 5)):
        Z = Hh[(Hh["gap"].abs() >= lo) & (Hh["gap"].abs() < hi)]
        g = Z.groupby(["t", "A", "B"])
        T = g["d_l2_1"].mean().to_frame("d")
        T["nh"] = g.size()
        T = T[T["nh"] >= H2.MIN_HALVES].reset_index()
        T["cell"] = [t + "|" + "|".join(sorted((a, b))) for t, a, b in zip(T["t"], T["A"], T["B"])]
        L.append(f"| {lo} <= \\|gap\\| < {hi} (ring only) | {fmt(H2.pooled(T, 'd'))} |")
    # stability at the registered threshold
    ins = Hh.assign(inz=Hh["gap"].abs() < 2).groupby(["t", "A", "B"]).agg(n_in=("inz", "sum"), nh=("inz", "size")).reset_index()
    ins = ins.merge(U.rename(columns={"n": "n_items"}), on=["t", "A", "B"]).rename(columns={"nh": "n"})
    rec = ins[ins["n_in"] >= H2.MIN_HALVES]
    near = ins[ins["n_in"] > 0]
    L += ["\nZone stability at |gap| < 2 (40 halves per unit):\n",
          f"- Units with at least one half in the zone: {len(near)}; of these, records (>= 10 halves): {len(rec)}.",
          f"- Records with all 40 halves in the zone: {int((rec['n_in'] == rec['n']).sum())}; 30-39: "
          f"{int(((rec['n_in'] >= 30) & (rec['n_in'] < rec['n'])).sum())}; 20-29: {int(((rec['n_in'] >= 20) & (rec['n_in'] < 30)).sum())}; "
          f"10-19: {int(((rec['n_in'] >= 10) & (rec['n_in'] < 20)).sum())}. Median share of halves in the zone among records: "
          f"{(rec['n_in'] / rec['n']).median():.2f}.",
          f"- Units with 1-9 halves in the zone (not records): {int(((near['n_in'] > 0) & (near['n_in'] < 10)).sum())}.",
          f"- Full-sample |gap| of records: median {rec['full_gap'].abs().median():.2f}, max {rec['full_gap'].abs().max():.2f} points; "
          f"records whose full-sample |gap| >= 2: {int((rec['full_gap'].abs() >= 2).sum())}.",
          f"- Standard error of the half-sample gap (paired, per unit): median {U['se_half_gap'].median():.2f} points "
          f"(range {U['se_half_gap'].min():.2f}-{U['se_half_gap'].max():.2f}); among records median "
          f"{rec['se_half_gap'].median():.2f}.", ""]
    return L


def section_b(Hh) -> list[str]:
    L = ["## B. Test 3: L2 strength of the stacks (peer zone |gap| < 2)\n", "| L2 | Result |", "|---|---|"]
    for l2 in L2S:
        lab = f"{l2:g}" + (" (registered)" if l2 == 1.0 else "")
        L.append(f"| {lab} | {fmt(H2.pooled(recs(Hh, f'd_l2_{l2:g}', 2.0), 'd'))} |")
    return L + [""]


# ============================================================================ C: dollar cost of peer vs resample

def cost_per_item(t: str, method: str, model: str, version: str | None = None) -> float:
    f = P.ROOT / "cache" / t / f"{t}__{method}__{model.replace('/', '-')}.jsonl"
    if not f.exists():
        return np.nan
    last = {}
    with f.open(encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if version and r.get("prompt_version") != version:
                continue
            if isinstance(r.get("usage"), dict):
                last[str(r.get("item_id"))] = r
    vals = []
    for r in last.values():
        lst, _ = V.record_cost(r.get("model", model), r["usage"], None)
        vals.append(lst)
    return float(np.nanmean(vals)) if vals else np.nan


def section_c() -> list[str]:
    T = pd.read_csv(P.OUT / "heldout3_resample_records.csv")
    Z = T[T["zone"] == "peer"].copy()
    cache = {}

    def cpi(t, me, m, v=None):
        k = (t, me, m, v)
        if k not in cache:
            cache[k] = cost_per_item(t, me, m, v)
        return cache[k]

    Z["peer_cost"] = [cpi(t, H2.VN, b) for t, b in zip(Z["t"], Z["B"])]
    Z["rs_cost"] = [cpi(t, "vn_resample", a, "v1_t1") for t, a in zip(Z["t"], Z["A"])]
    Z["ratio"] = Z["peer_cost"] / Z["rs_cost"]
    cheap = Z[Z["ratio"] <= 1.0]
    dear = Z[Z["ratio"] > 1.0]
    L = ["## C. Test 3: dollar cost of the peer call vs the answerer's own resample call (list price)\n",
         f"Peer-zone records: {len(Z)}. Peer VN call cost / resample call cost: median {Z['ratio'].median():.2f}, "
         f"range {Z['ratio'].min():.2f}-{Z['ratio'].max():.2f}; peer no more expensive in {len(cheap)} records, more "
         f"expensive in {len(dear)}. Mean $ per 1k items: peer {1000 * Z['peer_cost'].mean():.3f}, resample "
         f"{1000 * Z['rs_cost'].mean():.3f}.\n",
         "| Records | SELF+P - SELF+RS |", "|---|---|",
         f"| all peer-zone | {fmt(H2.pooled(Z, 'd_peer_vs_rs'))} |",
         f"| peer no more expensive than the resample (dollar-matched or cheaper) | {fmt(H2.pooled(cheap, 'd_peer_vs_rs'))} |",
         f"| peer more expensive | {fmt(H2.pooled(dear, 'd_peer_vs_rs'))} |", ""]
    by = Z.groupby(["A", "B"]).agg(ratio=("ratio", "median"), rec=("ratio", "size"), d=("d_peer_vs_rs", "mean")).reset_index()
    L.append("Per (answerer, peer): median cost ratio, records, mean SELF+P - SELF+RS: " + "; ".join(
        f"{P.MODELS.get(a, a)}<-{P.MODELS.get(b, b)} {r:.2f}x ({n}) {d:+.3f}" for a, b, r, n, d in by.itertuples(index=False)))
    return L + [""]


# ============================================================================ D + E: development data

def boot_mean(df: pd.DataFrame, col: str, cluster: str = "dataset", nb: int = V.NB, seed: int = 0):
    d = df[df[col].notna()]
    if d.empty:
        return np.nan, np.nan, np.nan
    keys = sorted(d[cluster].unique())
    S = d.groupby(cluster)[col].sum().reindex(keys).to_numpy()
    N = d.groupby(cluster)[col].size().reindex(keys).to_numpy(float)
    rng = np.random.default_rng(seed)
    cnt = np.zeros((nb, len(keys)))
    idx = rng.integers(0, len(keys), (nb, len(keys)))
    np.add.at(cnt, (np.repeat(np.arange(nb), len(keys)), idx.ravel()), 1)
    m = (cnt @ S) / (cnt @ N)
    return float(d[col].mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def ci3(x) -> str:
    est, lo, hi = x
    return "n/a" if np.isnan(est) else f"{est:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def section_d(c) -> list[str]:
    cells_ = R.build_cells(c)
    CF = R.crossfit(cells_)
    CF["bin5"] = CF["gap_f"].map(V.bin5)
    H = R.headline_frame(cells_)
    H["bin5"] = H["gap"].map(V.bin5)
    L = ["## D. Development: best-self comparison without Opus answering; leave-one-dataset-out\n",
         "Cross-fitted records (20 splits x 2 halves per cell); means over records, 95% CI resampling datasets.\n",
         "| Subset | Bin | Records | 50/50 vs best self | 50/50 vs stated conf. |", "|---|---|---|---|---|"]
    has_opus = CF["pair"].str.contains("Opus")
    subsets = {"all (as in the paper)": CF, "Opus not answering": CF[CF["A_f"] != "Opus"],
               "no pair with Opus": CF[~has_opus]}
    for nm, df in subsets.items():
        for b, sel in (("0-1", df["bin5"] == "0-1"), ("1-2", df["bin5"] == "1-2"), ("<2", df["gap_f"] < 2)):
            g = df[sel]
            L.append(f"| {nm} | {b} | {len(g)} | {ci3(boot_mean(g, 'gain_best'))} | {ci3(boot_mean(g, 'gain_vn'))} |")
    z1 = CF[CF["bin5"] == "0-1"]
    L.append(f"\nShare of 0-1 records with Opus answering: {(z1['A_f'] == 'Opus').mean():.2f}; best self method chosen in "
             f"0-1 records: " + ", ".join(f"{k} {v:.2f}" for k, v in z1["best_f"].value_counts(normalize=True).items()) + ".\n")
    L += ["Leave one dataset out (headline frame, full-sample gap < 2 = the 35-cell peer zone; and cross-fitted 0-1 bin "
          "vs best self):\n", "| Dataset left out | Headline cells | Gain vs stated conf. (gap < 2) | CF 0-1 vs best self |",
          "|---|---|---|---|"]
    for t in ["(none)"] + sorted(H["dataset"].unique()):
        h = H[(H["gap"] < 2) & (H["dataset"] != t)]
        f = z1[z1["dataset"] != t]
        L.append(f"| {t} | {len(h)} | {ci3(boot_mean(h, 'gain'))} | {ci3(boot_mean(f, 'gain_best'))} |")
    return L + [""]


def section_e(sel, c) -> list[str]:
    sct, rst = V.sc_table(sel), V.rs_table(sel)
    cpi = V.cost_per_item(sel)
    ck = cpi.set_index(["model", "method", "task"])["list_per_1k"]
    vn_models = [m for m in P.MODELS if any((m, V.VN, t) in c for t in P.BINARY)]
    rows = []
    for A in V.SC_K:
        for t in P.BINARY:
            if (A, t) not in sct or (A, V.VN, t) not in c:
                continue
            a = c[(A, V.VN, t)]
            a = a[a["confidence"].notna()]
            ids = a.index
            cA = a["confidence"].to_numpy(float)
            yA = a["correct"].astype(bool).to_numpy()
            ansA = a["answer"].astype(object).to_numpy()
            s = sct[(A, t)].reindex(ids)
            k = V.SC_K[A]
            sh = np.array([V.share_on(x, r) for x, r in zip(s["samples"], ansA)])
            sh3 = np.array([V.share_on(x, r, 3) for x, r in zip(s["samples"], ansA)])
            selfs = {f"self-agree all k": (cA + sh) / 2, "self-agree k=3": (cA + sh3) / 2, "VN": cA}
            if (A, t) in rst:
                selfs["resampled VN"] = rst[(A, t)].reindex(ids)["rs_conf"].to_numpy(float)
            peers = {}
            for B in vn_models:
                if B == A or (B, V.VN, t) not in c:
                    continue
                b = c[(B, V.VN, t)].reindex(ids)
                pB = R.peer_p(ansA, b["answer"].astype(object).to_numpy(), b["confidence"].to_numpy(float))
                pB = np.where(b["confidence"].isna().to_numpy(), np.nan, pB)
                peers[P.MODELS[B]] = (pB, b["correct"].astype(float).to_numpy())
            sc_cost = ck.get((A, V.SC, t), np.nan)
            cheap = {P.MODELS[B] for B in vn_models if B != A and ck.get((B, V.VN, t), np.inf) <= sc_cost}
            for variant, kw in (("cost<=SC", {"allowed": cheap}), ("within +-2", {"two_sided": True})):
                for sd in range(R.N_SPLITS):
                    o, _ = V.best_peer_oof(cA, yA, peers, seed=sd, **kw)
                    m = np.isfinite(o)
                    if m.sum() <= 10:
                        continue
                    r = {"A": P.MODELS[A], "dataset": t, "variant": variant, "seed": sd, "cover": m.mean(),
                         "peer": R.auroc(o[m], yA[m])}
                    for nm, v in selfs.items():
                        mm = m & np.isfinite(v)
                        r[f"d {nm}"] = R.auroc(o[mm], yA[mm]) - R.auroc(v[mm], yA[mm])
                        if sd == 0:
                            r[f"d0 paper-style {nm}"] = R.auroc(o[m], yA[m]) - R.auroc(v[np.isfinite(v)], yA[np.isfinite(v)])
                    rows.append(r)
    S = pd.DataFrame(rows)
    L = ["## E. Development: self-consistency comparison over 20 splits, same items\n",
         "Peer chosen on one half (eligible: accuracy >= A's - 2 points; 'cost<=SC' also requires the peer's VN call "
         "to cost no more than A's k SC calls; 'within +-2' requires |gap| <= 2), scored on the other; every self score "
         "evaluated on exactly the items that have a cross-fitted peer score. Cell = (answerer, dataset); per cell the "
         "delta is averaged over the 20 splits; pooled mean over cells with a 95% CI resampling datasets; 'range over "
         "splits' = min-max of the pooled mean when each split is taken alone.\n",
         "| Variant | vs | Cells | 20-split mean [95% CI, datasets] | Range over splits | Cells > 0 | Split 0, same items | Split 0, paper-style |",
         "|---|---|---|---|---|---|---|---|"]
    for variant, g in S.groupby("variant", sort=False):
        for nm in ("self-agree all k", "self-agree k=3", "resampled VN", "VN"):
            col = f"d {nm}"
            if col not in g.columns:
                continue
            gg = g[g[col].notna()]
            if nm == "self-agree all k":
                gg = gg[gg["A"] != "Sonnet"]   # = the paper's "all five samples" (Sonnet ran k = 3)
            cell = gg.groupby(["A", "dataset"])[col].mean().reset_index()
            per_seed = gg.groupby("seed")[col].mean()
            s0 = gg[gg["seed"] == 0]
            p0 = s0[f"d0 paper-style {nm}"].mean() if f"d0 paper-style {nm}" in s0.columns else np.nan
            L.append(f"| {variant} | {nm} | {len(cell)} | {ci3(boot_mean(cell, col))} | {per_seed.min():+.3f} to "
                     f"{per_seed.max():+.3f} | {int((cell[col] > 0).sum())} of {len(cell)} | {s0[col].mean():+.3f} | {p0:+.3f} |")
    L.append("\n'self-agree all k' = all five samples, k = 5 models only (Sonnet ran k = 3); 'self-agree k=3' = the first "
             "three samples, Sonnet included. Coverage (share of items "
             f"with a cross-fitted peer score), mean: " + ", ".join(f"{v} {g['cover'].mean():.2f}" for v, g in S.groupby("variant")) + ".")
    return L + [""]


def main() -> int:
    L = ["# Robustness checks after the mock ARR reviews (ADDED, descriptive, not pre-registered)\n",
         "Method: analysis/review_round_checks.py (cached results only, no API calls). Test 3 uses the registered "
         "version (a) machinery of analysis/heldout2_prereg.py; development checks use analysis/review_checks.py and "
         "analysis/v3_results.py unchanged.\n"]
    import os
    import pickle
    cache = os.environ.get("RRC_CACHE")
    if cache and os.path.exists(cache):
        Hh, U = pickle.loads(open(cache, "rb").read())
    else:
        Hh, U = test3_halves()
        if cache:
            open(cache, "wb").write(pickle.dumps((Hh, U)))
    L += section_a(Hh, U) + section_b(Hh) + section_c()
    sel = V.load_sel()
    c = P.cells(sel)
    L += section_d(c) + section_e(sel, c)
    text = "\n".join(L) + "\n"
    OUT_MD.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

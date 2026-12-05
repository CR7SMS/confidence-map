"""Power check for the third pre-registered held-out test (preregistration/preregistration_heldout3.md). No API calls; reads
results/ and reports/tables/heldout2_records.csv only.

    python -m analysis.heldout3_power [--sims 1000]      # -> reports/heldout3_power.md, reports/tables/heldout3_power.csv

Primary contrast = version (a): cross-fitted AUROC(SELF+P) - AUROC(SELF) in the peer zone (analysis/heldout3_prereg.py,
machinery of analysis/heldout2_prereg.py). No model has been run on the 12 new datasets, so the number of peer-zone
records they will give is unknown; it is simulated from accuracy templates, as in analysis/heldout2_power.py:
1. Variance components (REML; d = mu + dataset + answerer + cell + residual) of the version-(a) peer-zone record
   contrast on test 2's 12 held-out datasets (reports/tables/heldout2_records.csv, 53 records) -- the closest evidence
   to new datasets; the existing-nine components (reports/heldout2_power.md section 2) are a sensitivity row.
2. Record counts: per simulated dataset the 6 models' accuracies are drawn from a template (scenarios of
   analysis/heldout2_power.py: `hard` = anli / winogrande / strategyqa, `wide` = the same with the spread x1.5, `all9`
   = any existing dataset; plus `test2` = any of test 2's 12 held-out datasets) + N(0, 2^2) jitter, calibration-half
   gaps from the pair's disagreement rate (fit on all 21 datasets already run), records where >= 10 of 40 halves fall
   in the zone. Validation: replaying test 2's 12 datasets' own accuracies vs the 27 peer-zone cells observed there.
3. The registered test (two-way cluster bootstrap, one-sided alpha .05, >= 3 cells and >= 2 datasets) on each
   simulated study, at true effects 0 (false-positive rate), +0.02, +0.03 and +0.031 (test 2's observed version-(a)
   estimate).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from analysis import heldout2_power as W2
from analysis import heldout2_prereg as H2
from analysis import heldout3_prereg as H3
from analysis import paper_tables as P

N_PLAN = {"proofwriter": 1000, "logicbench": 1000, "privacy_qa": 1000, "medec": 1000, "bigtom": 1000, "xcopa": 1000,
          "tabfact": 1000, "equibench": 974, "selfaware": 1000, "scitab": 868, "hc3": 1000, "supply_chain": 1000}
assert list(N_PLAN) == H3.HELDOUT3
OBS_TEST2 = 0.0314           # test 2, version (a), peer zone (reports/heldout2_results.md)
OBS_CELLS_TEST2 = 27         # peer-zone cells observed in test 2 (53 records, 12 datasets)
DELTAS = (0.0, 0.02, 0.03, 0.031)
# existing-nine REML components of d_a (reports/heldout2_power.md section 2), as variances
COMPS_EXISTING9 = {"t": 0.0, "A": 0.0245 ** 2, "cell": 0.0, "resid": 0.0443 ** 2}
OUT_MD = P.ROOT / "reports" / "heldout3_power.md"


def plan() -> list[tuple[str, int]]:
    return list(N_PLAN.items())


def accuracy_and_disagreement(models=H2.MODELS6):
    """VN accuracy (%) per model x dataset for the 21 datasets already run, and the pair disagreement frame."""
    tasks = H2.EXISTING9 + H2.HELDOUT2
    c = H2.load(tasks)
    acc = pd.DataFrame({t: {m: c[(m, H2.VN, t)]["correct"].mean() * 100 for m in models if (m, H2.VN, t) in c}
                        for t in tasks})
    units = H2.build_units(c, tasks, models)
    dis = pd.DataFrame([{"t": u["t"], "A": u["A"], "B": u["B"], "n": len(u["y"]), "eA": 1 - u["y"].mean(),
                         "eB": 1 - u["yb"].mean(), "dis": float((u["y"] != u["yb"]).mean())} for u in units])
    return acc, dis


def test2_records() -> pd.DataFrame:
    T = pd.read_csv(P.OUT / "heldout2_records.csv")
    return T[T["zone"] == "peer"].reset_index(drop=True)


def sim_accuracies(acc: pd.DataFrame, models, templates, wide: bool, rng) -> np.ndarray:
    t = templates[rng.integers(len(templates))]
    a = acc.loc[models, t].to_numpy(float)
    if wide:
        a = a.mean() + 1.5 * (a - a.mean())
    return np.clip(a + rng.normal(0, W2.JITTER, len(a)), 50.5, 99.5)


def simulate(acc, models, datasets, templates, wide, comps, deltas, kdis, sims, seed=1, nb=H2.NB, fixed_A=None):
    """As analysis.heldout2_power.simulate (same record model and random effects), with an explicit template list."""
    rng = np.random.default_rng(seed)
    hits = {d: 0 for d in deltas}
    ncell, nrec, nds = [], [], []
    nmap = dict(datasets)
    for _ in range(sims):
        recs = []
        for t, n in datasets:
            a = sim_accuracies(acc, models, templates, wide, rng)
            recs += [(t, A, B) for A, B, z in W2.sim_records(a, models, n, kdis, rng) if z == "peer"]
        cells = {(t, *sorted((A, B))) for t, A, B in recs}
        nrec.append(len(recs))
        ncell.append(len(cells))
        nds.append(len({r[0] for r in recs}))
        if not recs:
            continue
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
            r = H2.pooled(T, "x", nb)
            if H2.enough(r) and r["est"] > 0 and r["p_one_sided"] < H2.ALPHA:
                hits[d] += 1
    return {"power": {d: hits[d] / sims for d in deltas}, "records": float(np.mean(nrec)),
            "cells": float(np.mean(ncell)), "datasets": float(np.mean(nds)),
            "p_enough": float(np.mean([(c >= H2.MIN_CELLS) and (k >= H2.MIN_DATASETS) for c, k in zip(ncell, nds)]))}


def replay_cells(acc, models, tasks, n_of, kdis, sims, seed=7) -> float:
    """Expected peer-zone cells when the given datasets are replayed with their own observed accuracies."""
    rng = np.random.default_rng(seed)
    tot = []
    for _ in range(sims):
        cells = set()
        for t in tasks:
            for A, B, z in W2.sim_records(acc.loc[models, t].to_numpy(float), models, n_of[t], kdis, rng):
                if z == "peer":
                    cells.add((t, *sorted((A, B))))
        tot.append(len(cells))
    return float(np.mean(tot))


SCENARIOS = {  # name -> (templates, wide, label)
    "test2": (H2.HELDOUT2, False, "like test 2's twelve held-out datasets"),
    "hard": (W2.HARD, False, "as hard as anli / winogrande / strategyqa"),
    "wide": (W2.HARD, True, "hard, model spread 1.5x wider"),
    "all9": (H2.EXISTING9, False, "like the existing nine"),
}
HDR = ("| scenario | components | answerer effects | E[peer records] | E[peer cells] | P(>=3 cells, >=2 ds) "
       "| false-positive rate | power +0.02 | power +0.03 | power +0.031 (test 2 obs.) |")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=1000)
    a = ap.parse_args(argv)
    t0 = time.time()
    models = H2.MODELS6
    acc, dis = accuracy_and_disagreement(models)
    kdis = W2.gap_sd_model(dis)
    Z2 = test2_records()
    comp = W2.reml(Z2["d_a"].to_numpy(), {"t": Z2["t"].tolist(), "A": Z2["A"].tolist(), "cell": Z2["cell"].tolist()})
    bl = comp["blup"]["A"]
    centre = float(np.mean([bl[m] for m in Z2["A"]]))
    fixed = {m: v - centre for m, v in bl.items()}
    n2 = {t: int(dis.loc[dis["t"] == t, "n"].max()) for t in H2.HELDOUT2}
    rep2 = replay_cells(acc, models, H2.HELDOUT2, n2, kdis, 200)
    print(f"loaded + REML {time.time() - t0:.0f}s; kdis {kdis:.3f}; replay test2 {rep2:.1f} cells", flush=True)

    L = ["# Power check for held-out test 3 (cross-fitted peer-augmented self stack, version a)\n",
         "Code: `analysis/heldout3_power.py` (no API calls; reads `results/` and `reports/tables/heldout2_records.csv`). "
         "Contrast = AUROC(A's VN/TL/SJ logistic stack + p_B) - AUROC(the same stack without p_B), both cross-fitted "
         "on the calibration half (version a); peer zone = calibration-half |gap| < 2; the registered test of "
         "`analysis/heldout3_prereg.py` (two-way cluster bootstrap, one-sided alpha .05, >= 3 cells and >= 2 "
         "datasets).\n",
         "**Assumption.** No model has been called on the 12 new datasets, so their accuracies, and hence how many "
         "(answerer, peer) pairs land in the peer zone, are unknown. They are simulated from accuracy templates of "
         "the 21 datasets already run. The base case is `test2` (each new dataset looks like one of test 2's 12 "
         f"held-out datasets, which gave {OBS_CELLS_TEST2} peer-zone cells, 2.25 per dataset); the test-2 scenarios "
         "(`hard`, `wide`, `all9`) are kept for comparison.\n",
         "## 1. Inputs\n",
         f"Variance components of the version-(a) peer-zone record contrast on test 2's 12 datasets (REML, "
         f"{comp['n']} records): mean {comp['mean']:+.4f} (REML {comp['mu']:+.4f}); sd dataset "
         f"{np.sqrt(comp['t']):.4f}, sd answerer {np.sqrt(comp['A']):.4f}, sd cell {np.sqrt(comp['cell']):.4f}, sd "
         f"residual {np.sqrt(comp['resid']):.4f}. Existing nine (reports/heldout2_power.md): sd answerer 0.0245, sd "
         "residual 0.0443, dataset and cell 0.\n",
         "Fixed answerer effects (BLUPs of the test-2 REML, centred): "
         + ", ".join(f"{P.MODELS[m]} {fixed[m]:+.3f}" for m in models if m in fixed) + ".\n",
         f"Gap noise: disagreement rate ~= {kdis:.3f} x (err_A + err_B), least squares over all ordered pairs of the "
         f"6 models on the 21 datasets. Validation: replaying test 2's 12 datasets with their own observed "
         f"accuracies gives **{rep2:.1f}** expected peer-zone cells vs **{OBS_CELLS_TEST2} observed**.\n",
         "Planned n: " + ", ".join(f"{t} {n}" for t, n in N_PLAN.items()) + f" (total {sum(N_PLAN.values()):,}).\n",
         "VN accuracy (%) of the 6 models on test 2's datasets (the `test2` templates):\n",
         "| model | " + " | ".join(H2.HELDOUT2) + " |", "|---" * (len(H2.HELDOUT2) + 1) + "|"]
    L += [f"| {P.MODELS[m]} | " + " | ".join(f"{acc.loc[m, t]:.1f}" for t in H2.HELDOUT2) + " |" for m in models]
    L += ["", "## 2. Simulated power of the registered test (12 datasets, 6 models, version a)\n",
          f"{a.sims} simulated studies per row; record contrast = delta + dataset + answerer + cell effects + residual "
          "(residual variance x 1000/n). `fixed`: the 6 answerers' effects held at their test-2 BLUPs (same models "
          "as test 2); `random`: redrawn per study (pessimistic). False-positive rate = delta 0.\n", HDR,
          "|---" * 10 + "|"]
    rows = []

    def cfg(sc, comps, comp_lab, mode, seed):
        t1 = time.time()
        tpl, wide, lab = SCENARIOS[sc]
        r = simulate(acc, models, plan(), tpl, wide, comps, DELTAS, kdis, a.sims, seed=seed,
                     fixed_A=fixed if mode == "fixed" else None)
        pw = r["power"]
        rows.append({"scenario": sc, "components": comp_lab, "mode": mode, "records": r["records"],
                     "cells": r["cells"], "p_enough": r["p_enough"], "size": pw[0.0], "p02": pw[0.02],
                     "p03": pw[0.03], "p_obs": pw[0.031]})
        L.append(f"| {sc}: {lab} | {comp_lab} | {mode} | {r['records']:.1f} | {r['cells']:.1f} | {r['p_enough']:.2f} "
                 f"| {pw[0.0]:.3f} | {pw[0.02]:.2f} | {pw[0.03]:.2f} | {pw[0.031]:.2f} |")
        print(L[-1], f"{time.time() - t1:.0f}s", flush=True)

    for i, sc in enumerate(SCENARIOS):
        cfg(sc, comp, "test 2", "fixed", 3000 + i)
    cfg("test2", comp, "test 2", "random", 3100)
    cfg("hard", comp, "test 2", "random", 3101)
    cfg("test2", COMPS_EXISTING9, "existing nine", "fixed", 3200)
    pd.DataFrame(rows).to_csv(P.OUT / "heldout3_power.csv", index=False)
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {OUT_MD} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

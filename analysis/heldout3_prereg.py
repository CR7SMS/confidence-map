"""Pre-registered held-out test 3: in the peer zone, does adding a PEER's converted verbalized confidence to the
answerer's own self-signal stack help, with stacks CROSS-FITTED on a labelled half of the new dataset (version a)?
(preregistration/preregistration_heldout3.md). No API calls.

    python -m analysis.heldout3_prereg     # confirmatory analysis on the 12 held-out-3 datasets ->
                                           #   reports/heldout3_results.md, reports/tables/heldout3_records.csv

Every definition (signals, conversion, logit inputs, L2 logistic stacks, halves, zones, records, the two-way cluster
bootstrap, the inconclusive rule) is imported unchanged from analysis/heldout2_prereg.py (test 2, registered in commit
c7a0a5191c9917928de60a5473e5faa5a4dc55c9); only the dataset list and the decision change:
- PRIMARY (single test, no multiplicity correction): version (a) in the peer zone, pooled AUROC(SELF+P) - AUROC(SELF)
  over records; CONFIRMED iff estimate > 0 and one-sided p < ALPHA; INCONCLUSIVE if the peer-zone records come from
  fewer than MIN_CELLS cells or MIN_DATASETS datasets.
- Descriptive only (no decision): version (b) with test 2's FROZEN coefficients (not refit), AURC of version (a), the
  weaker-zone version (a) contrast, Peer Check - VN, per-dataset and per-answerer version (a) means.
Do not edit after the pre-registration commit; any change is a deviation to be reported.
"""

from __future__ import annotations

import argparse

import pandas as pd

from analysis import heldout2_prereg as H2
from analysis import paper_tables as P

HELDOUT3 = ["proofwriter", "logicbench", "privacy_qa", "medec", "bigtom", "xcopa", "tabfact", "equibench",
            "selfaware", "scitab", "hc3", "supply_chain"]
MODELS6 = H2.MODELS6                 # gpt-4.1, Sonnet 5.5, Q235, Q30, Llama8, DeepSeek-V3.2; no Opus
FROZEN = H2.FROZEN                   # test 2's frozen weights, used as registered there (descriptive version b)
# The frozen coefficients as written in preregistration/preregistration_heldout2.md / preregistration/preregistration_heldout3.md; checked
# against H2.FROZEN at run time so an edit of the test-2 file cannot silently change version (b) here.
FROZEN_AS_REGISTERED = {
    ("VN", "SJ"): ([1.5844, 0.1198, 0.2005], [1.4298, -0.0171, 0.163, 0.2195]),
    ("VN", "TL", "SJ"): ([0.5303, -0.0153, 0.1428, 0.136], [0.5398, -0.059, 0.122, 0.1168, 0.1745]),
}
PRIMARY = "d_a"
NB, SEED, ALPHA = H2.NB, H2.SEED, H2.ALPHA
MIN_CELLS, MIN_DATASETS = H2.MIN_CELLS, H2.MIN_DATASETS
RESULTS_MD = P.ROOT / "reports" / "heldout3_results.md"
RECORDS_CSV = "heldout3_records.csv"

VERDICT_TEXT = {
    "CONFIRMED": "the cross-fitted peer-augmented stack beats the self-only stack in the peer zone on twelve new task "
                 "families",
    "NOT CONFIRMED": "the cross-fitted peer gain was not shown on twelve new task families at this power",
    "INCONCLUSIVE": "too few peer-zone cells or datasets to test the claim",
}


def check_frozen() -> None:
    for m, f in FROZEN.items():
        want = FROZEN_AS_REGISTERED[tuple(f["keys"])]
        if (list(f["self"]), list(f["peer"])) != (list(want[0]), list(want[1])):
            raise SystemExit(f"FROZEN for {m} differs from the registered coefficients")


def _empty_records() -> pd.DataFrame:
    return pd.DataFrame(columns=["t", "A", "B", "zone", "cell", "nh", PRIMARY])


def decide(T: pd.DataFrame, nb: int = NB, seed: int = SEED) -> dict:
    """Primary = version (a) in the peer zone (one-sided, ALPHA). Everything else descriptive."""
    if T.empty or "zone" not in T.columns:
        T = _empty_records()
    Z = T[T["zone"] == "peer"]
    Wk = T[T["zone"] == "weaker"]
    pr = H2.pooled(Z, PRIMARY, nb, seed)
    if not H2.enough(pr):
        pr["verdict"] = "INCONCLUSIVE"
    else:
        pr["verdict"] = "CONFIRMED" if (pr["est"] > 0 and pr["p_one_sided"] < ALPHA) else "NOT CONFIRMED"
    desc = {"version_b_frozen": H2.pooled(Z, "d_b", nb, seed),
            "aurc_version_a": H2.pooled(Z, "d_a_aurc", nb, seed),
            "weaker_zone_version_a": H2.pooled(Wk, "d_a", nb, seed),
            "peer_check_minus_vn": H2.pooled(Z, "pc_vs_vn", nb, seed)}
    by_ds = {t: (float(g[PRIMARY].mean()), len(g)) for t, g in Z.groupby("t")}
    by_A = {P.MODELS.get(a, a): (float(g[PRIMARY].mean()), len(g)) for a, g in Z.groupby("A")}
    return {"primary": pr, "descriptive": desc, "by_dataset": by_ds, "by_answerer": by_A}


def run(c: dict, tasks=HELDOUT3, models=MODELS6, frozen=None, nb: int = NB):
    frozen = FROZEN if frozen is None else frozen
    units = H2.build_units(c, tasks, models)
    rows = [r for u in units for r in H2.eval_unit(u, frozen)]
    T = H2.records(rows)
    return units, T, decide(T, nb)


def _fmt(d: dict) -> str:
    if d["n_records"] == 0:
        return "no records"
    return (f"{d['est']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]; one-sided p {d['p_one_sided']:.4f}; "
            f"{d['n_records']} records, {d['n_cells']} cells, {d['n_datasets']} datasets")


def render(res: dict, T: pd.DataFrame) -> str:
    pr = res["primary"]
    d = res["descriptive"]
    L = ["# Held-out test 3: cross-fitted peer-augmented self stack (pre-registered: preregistration/preregistration_heldout3.md)\n",
         f"Datasets: {', '.join(HELDOUT3)}; models: {', '.join(P.MODELS.get(m, m) for m in MODELS6)}\n",
         f"**Primary (version a, cross-fitted)** peer zone AUROC(SELF+P) - AUROC(SELF): {_fmt(pr)} -> "
         f"**{pr['verdict']}**: {VERDICT_TEXT[pr['verdict']]}.\n",
         "Descriptive only (no decision):\n",
         f"- version (b), test 2's frozen weights (test 2's primary, not confirmed there): {_fmt(d['version_b_frozen'])}",
         f"- AURC, version (a) (negative = better): {_fmt(d['aurc_version_a'])}",
         f"- weaker zone (peer 2-10 points weaker), version (a): {_fmt(d['weaker_zone_version_a'])}",
         f"- peer zone, Peer Check (VN_A + p_B)/2 - VN_A: {_fmt(d['peer_check_minus_vn'])}\n",
         "Per dataset (version a, mean over peer-zone records): " +
         ("; ".join(f"{t} {v:+.4f} ({n} rec)" for t, (v, n) in res["by_dataset"].items()) or "none") + "\n",
         "Per answerer (version a, mean over peer-zone records): " +
         ("; ".join(f"{a} {v:+.4f} ({n} rec)" for a, (v, n) in res["by_answerer"].items()) or "none") + "\n"]
    return "\n".join(L)


def main(argv=None) -> int:
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    check_frozen()
    c = H2.load(HELDOUT3)
    if not any(k[1] == H2.VN and k[2] in HELDOUT3 for k in c):
        raise SystemExit("no verbalized_numeric results on the held-out-3 datasets yet; nothing written")
    units, T, res = run(c)
    RESULTS_MD.write_text(render(res, T), encoding="utf-8")
    P.OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(P.OUT / RECORDS_CSV, index=False)
    print(render(res, T))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

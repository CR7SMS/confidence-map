"""Held-out test 3, ADDED descriptive analysis (NOT pre-registered; added 2026-12-02 after the primary was confirmed):
is the peer's gain just "a second call"? Same-call-budget control = vn_resample (methods/vn_resample.py): one extra
VN call on the answerer A itself at T=1, converted onto A's VN answer exactly as the peer's p_B is (p_self).

Everything is test 3's version (a) machinery, imported unchanged from analysis/heldout2_prereg.py: same units, same
20 x 2 halves, same zones (from the PEER's calibration-half gap, so the record set is test 3's), same L2 logistic
stacks cross-fitted on the calibration half, same records and two-way cluster bootstrap. Stacks on the same items:

    SELF        A's own signals (VN, SJ, TL where available)             (test 3's self-only stack)
    SELF+P      SELF + logit(p_B)                                        (test 3's peer stack)
    SELF+RS     SELF + logit(p_self)                                     (same-budget self control)
    SELF+RS+P   SELF + logit(p_self) + logit(p_B)

Items without a usable resample are dropped from the unit (reported), so SELF / SELF+P are re-evaluated on the same
items; d_peer is printed as a check against test 3's +0.0325. No decision; no API calls.

    python -m analysis.heldout3_resample                    # 12 test-3 datasets -> reports/heldout3_resample.md
    python -m analysis.heldout3_resample --tasks sst2 mnli  # any datasets with vn_resample cached (check only)
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from analysis import heldout2_prereg as H2
from analysis import heldout3_prereg as H3
from analysis import paper_tables as P
from analysis import review_checks as R

RS_METHOD, RS_VERSION = "vn_resample", "v1_t1"
OUT_MD = P.ROOT / "reports" / "heldout3_resample.md"
OUT_CSV = "heldout3_resample_records.csv"

CONTRASTS = {  # column -> (label, new, old)
    "d_peer": ("SELF+P - SELF (test 3's contrast, re-evaluated on items with a resample)", "auc_peer", "auc_self"),
    "d_rs": ("SELF+RS - SELF (what a second call on A itself adds)", "auc_rs", "auc_self"),
    "d_peer_vs_rs": ("**SELF+P - SELF+RS (peer vs same-budget resample)**", "auc_peer", "auc_rs"),
    "d_both_vs_rs": ("SELF+RS+P - SELF+RS (does the peer add beyond the resample)", "auc_both", "auc_rs"),
    "d_avg_pc_vs_rs": ("averaged scores: (VN+p_B)/2 - (VN+p_self)/2", "auc_pc", "auc_rsavg"),
}


def load_p_self(tasks, models) -> dict:
    """(model, task) -> Series item_id -> p_self, read from the vn_resample cache (last record per item)."""
    out = {}
    for m in models:
        for t in tasks:
            f = P.ROOT / "cache" / t / f"{t}__{RS_METHOD}__{m.replace('/', '-')}.jsonl"
            if not f.exists():
                continue
            d = {}
            with f.open(encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    if r.get("prompt_version") != RS_VERSION:
                        continue
                    ps = (r.get("extra") or {}).get("p_self")
                    d[str(r["item_id"])] = np.nan if ps is None else float(ps)
            if d:
                out[(m, t)] = pd.Series(d)
    return out


def attach(units: list[dict], ps: dict) -> tuple[list[dict], list[dict]]:
    """Keep units whose answerer has a resample on the task; subset every item array to items with p_self."""
    keep, info = [], []
    for u in units:
        s = ps.get((u["A"], u["t"]))
        if s is None:
            continue
        v = s.reindex(pd.Index(u["ids"]).astype(str)).to_numpy(float)
        ok = ~np.isnan(v)
        info.append({"t": u["t"], "A": u["A"], "B": u["B"], "n": len(ok), "dropped": int((~ok).sum())})
        w = dict(u)
        for k in ("ids", "y", "yb", "X", "p", "vn", "sj", "pB"):
            w[k] = u[k][ok]
        w["ps"] = v[ok]
        w["rs"] = H2.logit(v[ok])
        keep.append(w)
    return keep, info


def eval_unit(u: dict, n_splits: int = H2.N_SPLITS) -> list[dict]:
    y, yb, X = u["y"], u["yb"], u["X"]
    stacks = {"self": X, "peer": np.column_stack([X, u["p"]]), "rs": np.column_stack([X, u["rs"]]),
              "both": np.column_stack([X, u["rs"], u["p"]])}
    pc, rsavg = (u["vn"] + u["pB"]) / 2, (u["vn"] + u["ps"]) / 2
    rows = []
    for sd, fold, cal, ev in H2.halves(len(y), n_splits):
        if y[cal].all() or (~y[cal]).all() or y[ev].all() or (~y[ev]).all():
            continue
        gap = 100 * (yb[cal].mean() - y[cal].mean())
        ye = y[ev]
        r = {"t": u["t"], "A": u["A"], "B": u["B"], "seed": sd, "fold": fold, "gap": gap, "zone": H2.zone_of(gap),
             "auc_pc": R.auroc(pc[ev], ye), "auc_rsavg": R.auroc(rsavg[ev], ye)}
        for k, Z in stacks.items():
            r[f"auc_{k}"] = R.auroc(H2.eta(H2.fit_logistic(Z[cal], y[cal]), Z[ev]), ye)
        for c, (_, new, old) in CONTRASTS.items():
            r[c] = r[new] - r[old]
        rows.append(r)
    return rows


def _fmt(d: dict) -> str:
    if d["n_records"] == 0:
        return "no records"
    return (f"{d['est']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]; one-sided p {d['p_one_sided']:.4f}; "
            f"{d['n_records']} records, {d['n_cells']} cells, {d['n_datasets']} datasets")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", default=H3.HELDOUT3)
    a = ap.parse_args(argv)
    official = a.tasks == H3.HELDOUT3
    ps = load_p_self(a.tasks, H3.MODELS6)
    if not ps:
        raise SystemExit("no vn_resample results cached on these datasets yet; nothing written")
    c = H2.load(a.tasks)
    units, info = attach(H2.build_units(c, a.tasks, H3.MODELS6), ps)
    T = H2.records([r for u in units for r in eval_unit(u)])
    missing = sorted({f"{P.MODELS.get(m, m)}/{t}" for m in H3.MODELS6 for t in a.tasks if (m, t) not in ps})
    I = pd.DataFrame(info)
    L = ["# Held-out test 3: peer vs same-budget self resample (ADDED, descriptive, not pre-registered)\n",
         "Method: analysis/heldout3_resample.py. Test 3's version (a) machinery unchanged; zones from the peer's gap. "
         "One-sided p tests > 0; no decision is attached to any line.\n",
         f"Datasets: {', '.join(a.tasks)}. Answerer x dataset without a resample: {', '.join(missing) or 'none'}. "
         f"Items dropped for a missing/unparsed resample: {int(I['dropped'].sum()) if len(I) else 0} of "
         f"{int(I['n'].sum()) if len(I) else 0} unit-items.\n"]
    for zone in ("peer", "weaker"):
        Z = T[T["zone"] == zone] if len(T) else T
        L.append(f"## {zone} zone\n")
        for col, (label, _, _) in CONTRASTS.items():
            L.append(f"- {label}: {_fmt(H2.pooled(Z, col))}")
        if zone == "peer" and len(Z):
            L.append("\nPer answerer, mean SELF+P - SELF+RS: " + "; ".join(
                f"{P.MODELS.get(m, m)} {g['d_peer_vs_rs'].mean():+.4f} ({len(g)} rec)" for m, g in Z.groupby("A")))
            L.append("Per dataset, mean SELF+P - SELF+RS: " + "; ".join(
                f"{t} {g['d_peer_vs_rs'].mean():+.4f} ({len(g)} rec)" for t, g in Z.groupby("t")))
        L.append("")
    text = "\n".join(L)
    if official:
        OUT_MD.write_text(text, encoding="utf-8")
        P.OUT.mkdir(parents=True, exist_ok=True)
        T.to_csv(P.OUT / OUT_CSV, index=False)
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

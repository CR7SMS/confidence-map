"""Held-out test 3, ADDED sensitivity analysis (NOT pre-registered; added 2026-12-05 after two mock ARR reviews):
does the confirmed primary (version a, peer zone, SELF+P - SELF = +0.0325) survive bootstraps that also treat the
PEER model as a cluster? The registered interval (analysis/heldout2_prereg.pooled) resamples datasets and answering
models only; the same peer appears in several records, so that interval may be too narrow.

Reads reports/tables/heldout3_records.csv (written by analysis/heldout3_prereg.py); no API calls; the estimate itself is
unchanged by any of these, only its interval and p.

    registered   datasets x answerers, independent (as registered)
    three-way    datasets x answerers x peers, each resampled independently; weight = c(d) c(A) c(B)
    model-id     datasets x models, ONE model resample shared by both roles; weight = c(d) c(A) c(B)
    LOMO / LODO  leave one model out (as answerer AND peer) / leave one dataset out; registered interval

    python -m analysis.heldout3_robustness      -> reports/heldout3_robustness.md
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis import heldout2_prereg as H2
from analysis import paper_tables as P

COL = "d_a"
IN_CSV = P.OUT / "heldout3_records.csv"
OUT_MD = P.ROOT / "reports" / "heldout3_robustness.md"


def _counts(keys, rng, nb):
    k = sorted(set(keys))
    return k, rng.multinomial(len(k), np.full(len(k), 1 / len(k)), size=nb).astype(float)


def boot(Z: pd.DataFrame, scheme: str, nb: int = H2.NB, seed: int = H2.SEED) -> dict:
    x = Z[COL].to_numpy(float)
    rng = np.random.default_rng(seed)
    dk, cd = _counts(Z["t"], rng, nb)
    W = cd[:, [dk.index(v) for v in Z["t"]]]
    if scheme == "two-way":
        ak, ca = _counts(Z["A"], rng, nb)
        W = W * ca[:, [ak.index(v) for v in Z["A"]]]
    elif scheme == "datasets":
        pass
    elif scheme == "three-way":
        ak, ca = _counts(Z["A"], rng, nb)
        bk, cb = _counts(Z["B"], rng, nb)
        W = W * ca[:, [ak.index(v) for v in Z["A"]]] * cb[:, [bk.index(v) for v in Z["B"]]]
    elif scheme == "model-id":
        mk, cm = _counts(pd.concat([Z["A"], Z["B"]]), rng, nb)
        W = W * cm[:, [mk.index(v) for v in Z["A"]]] * cm[:, [mk.index(v) for v in Z["B"]]]
    den = W.sum(1)
    D = (W @ x)[den > 0] / den[den > 0]
    return {"est": float(x.mean()), "lo": float(np.percentile(D, 2.5)), "hi": float(np.percentile(D, 97.5)),
            "p": float(((D <= 0).sum() + 1) / (len(D) + 1)), "empty": int((den == 0).sum())}


def main() -> int:
    T = pd.read_csv(IN_CSV)
    Z = T[T["zone"] == "peer"].reset_index(drop=True)
    L = ["# Held-out test 3: sensitivity of the confirmed primary to peer-model clustering "
         "(ADDED, descriptive, not pre-registered)\n",
         f"Method: analysis/heldout3_robustness.py on reports/tables/heldout3_records.csv. Contrast: version (a) "
         f"SELF+P - SELF, peer zone; {len(Z)} records, {Z['cell'].nunique()} cells, {Z['t'].nunique()} datasets, "
         f"{Z['A'].nunique()} answerers, {Z['B'].nunique()} peers. {H2.NB} bootstrap draws; one-sided p tests > 0.\n",
         "| Bootstrap | Estimate | 95% CI | one-sided p |", "|---|---|---|---|"]
    reg = H2.pooled(Z, COL)
    L.append(f"| registered: datasets x answerers (H2.pooled) | {reg['est']:+.4f} | [{reg['lo']:+.4f}, {reg['hi']:+.4f}] "
             f"| {reg['p_one_sided']:.4f} |")
    for s, lab in (("datasets", "datasets only"),
                   ("two-way", "re-implemented check: datasets x answerers"),
                   ("three-way", "datasets x answerers x peers"),
                   ("model-id", "datasets x models (one model draw for both roles)")):
        r = boot(Z, s)
        L.append(f"| {lab} | {r['est']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['p']:.4f} |"
                 + (f" ({r['empty']} empty draws dropped)" if r["empty"] else ""))
    models = sorted(set(Z["A"]) | set(Z["B"]))
    L += ["\n## Leave one model out (as answerer and as peer), registered bootstrap\n",
          "| Model left out | Records | Estimate | 95% CI | one-sided p |", "|---|---|---|---|---|"]
    for m in models:
        S = Z[(Z["A"] != m) & (Z["B"] != m)]
        r = H2.pooled(S, COL)
        L.append(f"| {P.MODELS.get(m, m)} | {len(S)} | {r['est']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] | "
                 f"{r['p_one_sided']:.4f} |")
    L += ["\n## Leave one dataset out, registered bootstrap\n",
          "| Dataset left out | Records | Estimate | 95% CI | one-sided p |", "|---|---|---|---|---|"]
    for t in sorted(Z["t"].unique()):
        S = Z[Z["t"] != t]
        r = H2.pooled(S, COL)
        L.append(f"| {t} | {len(S)} | {r['est']:+.4f} | [{r['lo']:+.4f}, {r['hi']:+.4f}] | {r['p_one_sided']:.4f} |")
    text = "\n".join(L) + "\n"
    OUT_MD.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

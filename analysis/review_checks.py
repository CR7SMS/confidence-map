"""Free checks answering two external reviews of the Peer Check paper (no API calls; read-only on results/).

    python -m analysis.review_checks        # writes reports/review_checks.md (+ reports/tables/review_checks_cells.csv)

Peer Check for answering model A, peer B, per item: p_B = c_B if B's VN answer == A's VN answer else 1 - c_B;
s = (c_A + p_B) / 2 (c_A = A's VN confidence); s_w = w c_A + (1 - w) p_B.
Peer-zone policy (headline): per unordered model pair and dataset, the more accurate model answers (A);
gap = acc_A - acc_B in points, accuracy = the model's VN accuracy on all its items (as analysis.map_lomo.DataV2).
Self-only methods (TL, VN, SJ, ADV) are scored on A's VN answer: conf if the method's answer == A's VN answer
else 1 - conf (only changes TL in practice; SJ/ADV reuse the VN answer except a few Q235/Q30 items).

Sections 1-8 follow the reviewer list; see reports/review_checks.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from analysis import paper_tables as P
from analysis.binary_qwen235 import aurc_step
from analysis.calibration import brier as _brier
from analysis.calibration import ece as _ece

VN = "verbalized_numeric"
SELF = {"TL": "token_logprobs", "VN": VN, "SJ": "llm_judge", "ADV": "adversarial"}
BINS = [(0, 1, "0-1"), (1, 2, "1-2"), (2, 3, "2-3"), (3, 5, "3-5"), (5, 10, "5-10"), (10, np.inf, ">10")]
BIN_NAMES = [b[2] for b in BINS]
HEADLINE = {"0-1": (0.068, 21), "1-2": (0.041, 12), "2-3": (0.015, 14), "3-5": (0.017, 16), "5-10": (0.004, 23),
            ">10": (-0.051, 28)}
FAMILY = {"Sonnet": "claude", "Opus": "claude", "Q235": "qwen", "Q30": "qwen"}
WGRID = np.round(np.arange(0, 1.0001, 0.05), 2)
N_SPLITS = 20
NB = 2000
OUT_MD = P.ROOT / "reports" / "review_checks.md"


# ============================================================================ core helpers (tested)

def _rank(s: np.ndarray) -> np.ndarray:
    """Average ranks (1-based) for ties."""
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ends = np.cumsum(cnt)
    return (ends - (cnt - 1) / 2.0)[inv]


def auroc(conf, correct) -> float:
    """Rank AUROC of confidence vs correctness; NaN confidences dropped; ties get half credit; NaN if one class empty."""
    s = np.asarray(conf, float)
    y = np.asarray(correct, bool)
    ok = ~np.isnan(s)
    s, y = s[ok], y[ok]
    p = int(y.sum())
    n = len(y) - p
    if p == 0 or n == 0:
        return float("nan")
    r = _rank(s)
    return float((r[y].sum() - p * (p + 1) / 2) / (p * n))


def aurc(conf, correct) -> float:
    """Stepwise AURC (tie groups accepted together; missing confidence last) = analysis.binary_qwen235.aurc_step."""
    return aurc_step(list(np.asarray(conf, float)), np.asarray(correct, float))


def ece(conf, correct, n_bins: int = 15) -> float:
    """Expected calibration error, equal-width bins (default 15), NaN confidences dropped."""
    c, y = np.asarray(conf, float), np.asarray(correct, float)
    ok = ~np.isnan(c)
    return _ece(np.clip(c[ok], 0, 1), y[ok], n_bins)


def brier(conf, correct) -> float:
    c, y = np.asarray(conf, float), np.asarray(correct, float)
    ok = ~np.isnan(c)
    return _brier(c[ok], y[ok])


def selective_accuracy(conf, correct, coverage: float) -> float:
    """Accuracy on the top `coverage` share of items by confidence; a tie group straddling the cut is taken
    fractionally (= expectation under random tie-breaking). Missing confidences rank last."""
    c = np.asarray(conf, float).copy()
    y = np.asarray(correct, float)
    c[np.isnan(c)] = -np.inf
    n = len(c)
    k = coverage * n
    if k <= 0:
        return float("nan")
    order = np.argsort(-c, kind="stable")
    cs, ys = c[order], y[order]
    ends = np.r_[np.flatnonzero(cs[1:] != cs[:-1]), n - 1]
    starts = np.r_[0, ends[:-1] + 1]
    taken = good = 0.0
    for s, e in zip(starts, ends):
        size = e - s + 1
        if taken + size <= k + 1e-12:
            taken += size
            good += ys[s:e + 1].sum()
        else:
            frac = k - taken
            good += frac * ys[s:e + 1].mean()
            taken = k
            break
    return float(good / k)


def crossfit_splits(n: int, seeds=range(N_SPLITS)) -> list[tuple[np.ndarray, np.ndarray]]:
    """2-fold random item splits, one per seed: (fold1 indices, fold2 indices), disjoint, covering 0..n-1."""
    out = []
    for sd in seeds:
        perm = np.random.default_rng(sd).permutation(n)
        h = n // 2
        out.append((np.sort(perm[:h]), np.sort(perm[h:])))
    return out


def peer_p(ans_a, ans_b, conf_b) -> np.ndarray:
    """p_B: B's VN confidence if B's answer equals A's (A's answer not missing), else 1 - it."""
    a = np.asarray(ans_a, object)
    b = np.asarray(ans_b, object)
    cb = np.asarray(conf_b, float)
    same = (a == b) & pd.notna(a)
    return np.where(same, cb, 1.0 - cb)


def on_answer(conf, method_answer, ref_answer) -> np.ndarray:
    """Re-express a method's confidence (about its own answer) as confidence in ref_answer (binary tasks):
    conf if the answers match, 1 - conf if not, NaN if the method gave no answer."""
    c = np.asarray(conf, float)
    m = np.asarray(method_answer, object)
    r = np.asarray(ref_answer, object)
    out = np.where(m == r, c, 1.0 - c)
    return np.where(pd.notna(m), out, np.nan)


def fit_weight(c_a, p_b, y, grid=WGRID) -> tuple[float, float]:
    """w maximising AUROC(w c_a + (1-w) p_b); ties -> w closest to 0.5. Returns (w, AUROC)."""
    c_a, p_b = np.asarray(c_a, float), np.asarray(p_b, float)
    vals = np.array([auroc(w * c_a + (1 - w) * p_b, y) for w in grid])
    mx = np.nanmax(vals)
    cand = [w for w, v in zip(grid, vals) if v >= mx - 1e-12]
    w = min(cand, key=lambda x: (abs(x - 0.5), x))
    return float(w), float(mx)


def bin_of(gap: float, bins=None) -> str:
    bins = BINS if bins is None else bins
    for lo, hi, name in bins:
        if lo <= gap < hi:
            return name
    return bins[0][2] if gap < 0 else bins[-1][2]


# ============================================================================ data

@dataclass
class Cell:
    a: str
    b: str
    t: str
    n: int
    ans: dict
    conf: dict
    y: dict
    selfs: dict                     # model -> {TL/VN/SJ/ADV: confidence on that model's VN answer}
    own_acc: dict                   # model -> VN accuracy on all its items
    own_auc: dict = field(default_factory=dict)   # model -> {method: AUROC on the method's own answers}

    @property
    def pair(self) -> str:
        return f"{self.a}~{self.b}"


@dataclass
class View:
    A: str
    B: str
    cA: np.ndarray
    cB: np.ndarray
    pB: np.ndarray
    y: np.ndarray
    yB: np.ndarray
    ansA: np.ndarray
    ansB: np.ndarray
    selfA: dict


def orient(cell: Cell, A: str) -> View:
    B = cell.b if A == cell.a else cell.a
    return View(A, B, cell.conf[A], cell.conf[B], peer_p(cell.ans[A], cell.ans[B], cell.conf[B]), cell.y[A],
                cell.y[B], cell.ans[A], cell.ans[B], cell.selfs[A])


def headline_A(cell: Cell) -> str:
    return cell.a if cell.own_acc[cell.a] >= cell.own_acc[cell.b] else cell.b


def headline_gap(cell: Cell) -> float:
    A = headline_A(cell)
    B = cell.b if A == cell.a else cell.a
    return 100 * (cell.own_acc[A] - cell.own_acc[B])   # unrounded, as in the headline


def load_cells(c=None):
    if c is None:
        sel = P.load().copy()
        sel["item_id"] = sel["item_id"].astype(str)
        c = P.cells(sel)
    return c


def build_cells(c, self_methods=None) -> list[Cell]:
    self_methods = SELF if self_methods is None else self_methods
    models = [m for m in P.MODELS if any((m, VN, t) in c for t in P.BINARY)]
    cells_ = []
    for i, a in enumerate(models):
        for b in models[i + 1:]:
            for t in P.BINARY:
                if (a, VN, t) not in c or (b, VN, t) not in c:
                    continue
                va, vb = c[(a, VN, t)], c[(b, VN, t)]
                j = va.join(vb, how="inner", lsuffix="_a", rsuffix="_b")
                j = j[j["confidence_a"].notna() & j["confidence_b"].notna()]
                ids = j.index
                sa, sb = P.MODELS[a], P.MODELS[b]
                ans = {sa: j["answer_a"].astype(object).to_numpy(), sb: j["answer_b"].astype(object).to_numpy()}
                conf = {sa: j["confidence_a"].to_numpy(float), sb: j["confidence_b"].to_numpy(float)}
                y = {sa: j["correct_a"].astype(bool).to_numpy(), sb: j["correct_b"].astype(bool).to_numpy()}
                selfs, own_acc, own_auc = {}, {}, {}
                for m, sm in ((a, sa), (b, sb)):
                    own_acc[sm] = float(c[(m, VN, t)]["correct"].mean())
                    selfs[sm] = {"VN": conf[sm]}
                    own_auc[sm] = {}
                    for short, me in self_methods.items():
                        g = c.get((m, me, t))
                        if g is None:
                            continue
                        own_auc[sm][short] = P.auroc(g["confidence"], g["correct"])
                        if short == "VN":
                            continue
                        gg = g.reindex(ids)
                        selfs[sm][short] = on_answer(gg["confidence"].to_numpy(float), gg["answer"].astype(object).to_numpy(), ans[sm])
                cells_.append(Cell(sa, sb, t, len(ids), ans, conf, y, selfs, own_acc, own_auc))
    return cells_


def best_self(selfA: dict, y: np.ndarray, idx=None) -> tuple[str, float]:
    best = None
    for k, v in selfA.items():
        a = auroc(v if idx is None else v[idx], y if idx is None else y[idx])
        if not np.isnan(a) and (best is None or a > best[1]):
            best = (k, a)
    return best


def headline_frame(cells_: list[Cell]) -> pd.DataFrame:
    rows = []
    for cl in cells_:
        A = headline_A(cl)
        v = orient(cl, A)
        g = headline_gap(cl)
        bs, bv = best_self(v.selfA, v.y)
        own = cl.own_auc[A]
        paper_best = max(own.values())
        rows.append({"pair": cl.pair, "A": A, "B": v.B, "dataset": cl.t, "n": cl.n, "gap": g, "bin": bin_of(g),
                     "accA": cl.own_acc[A], "accB": cl.own_acc[v.B], "AUROC_A_VN": auroc(v.cA, v.y),
                     "AUROC_B_VN": auroc(v.cB, v.yB), "AUROC_s": auroc((v.cA + v.pB) / 2, v.y),
                     "AUROC_pB": auroc(v.pB, v.y), "best_self": bs, "AUROC_best_self": bv,
                     "AUROC_best_self_paperstyle": paper_best,
                     "same_family": int(FAMILY.get(A) is not None and FAMILY.get(A) == FAMILY.get(v.B))})
    d = pd.DataFrame(rows)
    d["gain"] = d["AUROC_s"] - d["AUROC_A_VN"]
    d["gain_best"] = d["AUROC_s"] - d["AUROC_best_self"]
    return d


# ============================================================================ bootstrap helpers

def cluster_boot_bin_means(df: pd.DataFrame, col: str, bincol: str, cluster: str, nb=NB, seed=0, names=None) -> dict:
    """Percentile 95% CI of the per-bin mean of `col`, resampling clusters (with all their rows) with replacement."""
    BIN_NAMES = globals()["BIN_NAMES"] if names is None else list(names)
    keys = sorted(df[cluster].unique())
    kidx = {k: i for i, k in enumerate(keys)}
    S = np.zeros((len(keys), len(BIN_NAMES)))
    N = np.zeros_like(S)
    for (k, b), g in df.groupby([cluster, bincol]):
        if b in BIN_NAMES:
            S[kidx[k], BIN_NAMES.index(b)] = g[col].sum()
            N[kidx[k], BIN_NAMES.index(b)] = g[col].notna().sum()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(keys), (nb, len(keys)))
    cnt = np.zeros((nb, len(keys)))
    np.add.at(cnt, (np.repeat(np.arange(nb), len(keys)), draws.ravel()), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = (cnt @ S) / (cnt @ N)
    out = {}
    for i, b in enumerate(BIN_NAMES):
        x = m[:, i][~np.isnan(m[:, i])]
        out[b] = (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))) if len(x) else (np.nan, np.nan)
    return out


def boot_delta(sa, sb, y, b=NB, seed=0, q=(2.5, 97.5)):
    """Paired item bootstrap of AUROC(sb) - AUROC(sa) on the same items; NaN in either dropped.
    Returns (delta, lo, hi) with percentiles q."""
    sa, sb, y = np.asarray(sa, float), np.asarray(sb, float), np.asarray(y, bool)
    ok = ~(np.isnan(sa) | np.isnan(sb))
    sa, sb, y = sa[ok], sb[ok], y[ok]
    n = len(y)
    if n < 2 or y.all() or (~y).all():
        return np.nan, np.nan, np.nan
    w = P._counts(n, b, seed)
    d = P.auroc_weighted(sb, y, w) - P.auroc_weighted(sa, y, w)
    d = d[~np.isnan(d)]
    return auroc(sb, y) - auroc(sa, y), float(np.percentile(d, q[0])), float(np.percentile(d, q[1]))


def boot_dist(sa, ya, sb, yb=None, b=NB, seed=0):
    """Paired item bootstrap draws of AUROC(sb, yb) - AUROC(sa, ya) on the same item resamples (arrays aligned by item;
    yb defaults to ya, so different correctness labels are allowed). NaN in either score dropped.
    Returns (full-sample delta, draws array with NaN draws removed)."""
    sa, sb = np.asarray(sa, float), np.asarray(sb, float)
    ya = np.asarray(ya, bool)
    yb = ya if yb is None else np.asarray(yb, bool)
    ok = ~(np.isnan(sa) | np.isnan(sb))
    sa, sb, ya, yb = sa[ok], sb[ok], ya[ok], yb[ok]
    n = len(sa)
    if n < 2:
        return np.nan, np.array([])
    w = P._counts(n, b, seed)
    d = P.auroc_weighted(sb, yb, w) - P.auroc_weighted(sa, ya, w)
    return auroc(sb, yb) - auroc(sa, ya), d[~np.isnan(d)]


def boot_p_two_sided(draws) -> float:
    """Two-sided bootstrap p-value for H0: delta = 0, from the bootstrap distribution of the delta:
    p = min(1, 2 min((#{d <= 0} + 1) / (B + 1), (#{d >= 0} + 1) / (B + 1)))."""
    d = np.asarray(draws, float)
    d = d[~np.isnan(d)]
    if len(d) == 0:
        return float("nan")
    lo = ((d <= 0).sum() + 1) / (len(d) + 1)
    hi = ((d >= 0).sum() + 1) / (len(d) + 1)
    return float(min(1.0, 2 * min(lo, hi)))


def bh_adjust(p) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values (q-values); NaN entries stay NaN and are not counted in m.
    Reject at FDR alpha where q <= alpha."""
    p = np.asarray(p, float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    m = len(pv)
    if m == 0:
        return out
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    res = np.empty(m)
    res[order] = np.minimum(q, 1.0)
    out[ok] = res
    return out


class using_bins:
    """Context manager: temporarily replace the module-level gap bins (BINS, BIN_NAMES) used by bin_of,
    bin_table, cluster_boot_bin_means, counts_section, regression_section and the ensemble/selective tables."""

    def __init__(self, bins):
        self.bins = list(bins)

    def __enter__(self):
        g = globals()
        self.old = (g["BINS"], g["BIN_NAMES"])
        g["BINS"], g["BIN_NAMES"] = self.bins, [b[2] for b in self.bins]
        return self

    def __exit__(self, *exc):
        g = globals()
        g["BINS"], g["BIN_NAMES"] = self.old
        return False


def fmt_ci(x, lo, hi, nd=3):
    return "" if np.isnan(x) else f"{x:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


# ============================================================================ 1 + 3: cross-fitting and learned weight

def crossfit(cells_: list[Cell]) -> pd.DataFrame:
    rows = []
    for cl in cells_:
        hA = headline_A(cl)
        hbin = bin_of(headline_gap(cl))
        for sd, (f1, f2) in enumerate(crossfit_splits(cl.n)):
            for fold, (f, e) in enumerate(((f1, f2), (f2, f1))):
                acc_f = {m: cl.y[m][f].mean() for m in (cl.a, cl.b)}
                A = cl.a if acc_f[cl.a] > acc_f[cl.b] else (cl.b if acc_f[cl.b] > acc_f[cl.a] else hA)
                v = orient(cl, A)
                gap_f = 100 * (acc_f[A] - acc_f[v.B])
                bs, _ = best_self(v.selfA, v.y, f)
                w, _ = fit_weight(v.cA[f], v.pB[f], v.y[f])
                ye = v.y[e]
                s_e = auroc(((v.cA + v.pB) / 2)[e], ye)
                vn_e = auroc(v.cA[e], ye)
                best_e = auroc(v.selfA[bs][e], ye)
                sw_e = auroc((w * v.cA + (1 - w) * v.pB)[e], ye)
                # same half, choices made on it (in-sample) -> isolates leakage from the half-sample noise
                acc_e = {m: cl.y[m][e].mean() for m in (cl.a, cl.b)}
                Ae = cl.a if acc_e[cl.a] > acc_e[cl.b] else (cl.b if acc_e[cl.b] > acc_e[cl.a] else hA)
                ve = orient(cl, Ae)
                gap_e = 100 * (acc_e[Ae] - acc_e[ve.B])
                bse, bve = best_self(ve.selfA, ve.y, e)
                s_ie = auroc(((ve.cA + ve.pB) / 2)[e], ve.y[e])
                rows.append({"pair": cl.pair, "dataset": cl.t, "seed": sd, "fold": fold, "headline_A": hA,
                             "headline_bin": hbin, "A_f": A, "flip": A != hA, "gap_f": gap_f, "bin_f": bin_of(gap_f),
                             "best_f": bs, "w_f": w, "AUROC_s": s_e, "AUROC_VN": vn_e, "AUROC_best": best_e,
                             "AUROC_sw": sw_e, "gain_vn": s_e - vn_e, "gain_best": s_e - best_e,
                             "gain_sw_vn": sw_e - vn_e, "gain_sw_best": sw_e - best_e,
                             "bin_e": bin_of(gap_e), "is_gain_vn": s_ie - auroc(ve.cA[e], ve.y[e]), "is_gain_best": s_ie - bve})
    return pd.DataFrame(rows)


def lodo_weights(cells_: list[Cell], H: pd.DataFrame) -> pd.DataFrame:
    """w per gap bin fitted on the OTHER datasets (maximise mean full-sample AUROC of s_w over training cells in the bin),
    applied to the held-out cell; paired bootstrap of s_w and s vs A's VN."""
    grid_auc = {}
    views = {}
    for cl in cells_:
        v = orient(cl, headline_A(cl))
        views[(cl.pair, cl.t)] = v
        grid_auc[(cl.pair, cl.t)] = np.array([auroc(w * v.cA + (1 - w) * v.pB, v.y) for w in WGRID])
    rows = []
    for _, r in H.iterrows():
        tr = H[(H["dataset"] != r["dataset"]) & (H["bin"] == r["bin"])]
        M = np.nanmean(np.vstack([grid_auc[(p, t)] for p, t in zip(tr["pair"], tr["dataset"])]), axis=0)
        mx = M.max()
        w = min([w for w, m in zip(WGRID, M) if m >= mx - 1e-12], key=lambda x: (abs(x - 0.5), x))
        v = views[(r["pair"], r["dataset"])]
        sw = w * v.cA + (1 - w) * v.pB
        s = (v.cA + v.pB) / 2
        d1, l1, h1 = boot_delta(v.cA, sw, v.y)
        d0, l0, h0 = boot_delta(v.cA, s, v.y)
        bs = r["best_self"]
        db, lb, hb = boot_delta(v.selfA[bs], sw, v.y)
        rows.append({"pair": r["pair"], "dataset": r["dataset"], "bin": r["bin"], "w_lodo": float(w),
                     "AUROC_sw": auroc(sw, v.y), "gain_sw_vn": d1, "lo_sw": l1, "hi_sw": h1,
                     "gain_s_vn": d0, "lo_s": l0, "hi_s": h0, "gain_sw_best": db, "lo_swb": lb, "hi_swb": hb})
    return pd.DataFrame(rows)


# ============================================================================ 2: regression

def design(d: pd.DataFrame, spec: str) -> tuple[np.ndarray, list[str]]:
    cols = [np.ones(len(d))]
    names = ["const"]
    cols.append(d["gap"].to_numpy(float)); names.append("gap (per pt)")
    if spec in ("base", "full"):
        cols.append(d["AUROC_A_VN"].to_numpy(float)); names.append("A VN AUROC")
    if spec == "full":
        cols.append(d["AUROC_B_VN"].to_numpy(float)); names.append("B VN AUROC")
        cols.append(d["same_family"].to_numpy(float)); names.append("same family")
        for t in P.BINARY[1:]:
            cols.append((d["dataset"] == t).to_numpy(float)); names.append(f"FE {t}")
    return np.column_stack(cols), names


def ols_fit(y, X) -> np.ndarray:
    return np.linalg.lstsq(X, np.asarray(y, float), rcond=None)[0]


def ols_boot(d: pd.DataFrame, spec: str, cluster: str, nb=NB, seed=0) -> np.ndarray:
    keys = sorted(d[cluster].unique())
    groups = {k: d[d[cluster] == k] for k in keys}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(nb):
        s = pd.concat([groups[k] for k in rng.choice(keys, len(keys))])
        X, _ = design(s, spec)
        out.append(ols_fit(s["gain"], X))
    return np.array(out)


def regression_section(H: pd.DataFrame) -> tuple[str, dict]:
    parts, key = [], {}
    corr = np.corrcoef(H["gap"], H["AUROC_A_VN"])[0, 1]
    corrB = np.corrcoef(H["gap"], H["AUROC_B_VN"])[0, 1]
    for label, sub in (("all cells", H), ("without Llama8 (A or B)", H[(H.A != "Llama8") & (H.B != "Llama8")])):
        for spec in ("gap", "base", "full"):
            X, names = design(sub, spec)
            b = ols_fit(sub["gain"], X)
            r = sub["gain"].to_numpy() - X @ b
            r2 = 1 - (r @ r) / (((sub["gain"] - sub["gain"].mean()) ** 2).sum())
            bp = ols_boot(sub, spec, "pair")
            bd = ols_boot(sub, spec, "dataset")
            rows = []
            for i, nm in enumerate(names):
                if nm.startswith("FE") or nm == "const":
                    continue
                lp, hp = np.percentile(bp[:, i], [2.5, 97.5])
                ld, hd = np.percentile(bd[:, i], [2.5, 97.5])
                rows.append({"term": nm, "coef": b[i], "95% CI (resample model pairs)": f"[{lp:+.4f}, {hp:+.4f}]",
                             "95% CI (resample datasets)": f"[{ld:+.4f}, {hd:+.4f}]"})
                key[(label, spec, nm)] = (b[i], lp, hp, ld, hd)
            parts.append(f"**{label}, spec `{spec}`** ({len(sub)} cells, {sub['pair'].nunique()} pair clusters; R^2 = {r2:.2f})\n\n"
                         + P.md(pd.DataFrame(rows), 4) + "\n")
    # leave one dataset out
    rows = []
    for t in P.BINARY:
        sub = H[H["dataset"] != t]
        X, names = design(sub, "full")
        b = ols_fit(sub["gain"], X)
        Xb, _ = design(sub, "gap")
        bb = ols_fit(sub["gain"], Xb)
        r = {"dropped": t, "cells": len(sub), "gap slope (gap only)": bb[1], "gap slope (full)": b[1],
             "A VN slope (full)": b[2]}
        for bn in BIN_NAMES:
            g = sub[sub["bin"] == bn]["gain"]
            r[f"mean gain {bn}"] = g.mean() if len(g) else np.nan
        rows.append(r)
    lodo = pd.DataFrame(rows)
    key["lodo"] = lodo
    key["corr"] = (corr, corrB)
    return "\n".join(parts), key


# ============================================================================ 4: self-signal combination

def self_combo_section(cells_: list[Cell], H: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    hk = H.set_index(["pair", "dataset"])
    for cl in cells_:
        r0 = hk.loc[(cl.pair, cl.t)]
        v = orient(cl, r0["A"])
        if "TL" not in v.selfA:
            continue
        tl = v.selfA["TL"]
        ok = ~np.isnan(tl)
        ra = np.full(len(tl), np.nan)
        n_ok = ok.sum()
        ra[ok] = (_rank(tl[ok]) + _rank(v.cA[ok])) / (2 * n_ok)
        selfavg = (tl + v.cA) / 2
        peertl = (tl + v.pB) / 2
        s = (v.cA + v.pB) / 2
        d1, l1, h1 = boot_delta(selfavg, peertl, v.y, b=1000)
        d2, l2, h2 = boot_delta(ra, peertl, v.y, b=1000)
        rows.append({"pair": cl.pair, "A": v.A, "B": v.B, "dataset": cl.t, "gap": r0["gap"], "bin": r0["bin"],
                     "A VN": auroc(v.cA, v.y), "TL(on VN ans)": auroc(tl, v.y), "self avg (TL+VN)/2": auroc(selfavg, v.y),
                     "self rank-avg": auroc(ra, v.y), "Peer s": auroc(s, v.y), "Peer+TL (TL+pB)/2": auroc(peertl, v.y),
                     "d_vs_avg": d1, "lo_avg": l1, "hi_avg": h1, "d_vs_rank": d2, "lo_rank": l2, "hi_rank": h2})
    d = pd.DataFrame(rows)
    return d, d[d["gap"] <= 2]


# ============================================================================ 5: two-model ensemble

def ensemble(v: View):
    agree = (v.ansA == v.ansB) & pd.notna(v.ansA)
    pickA = agree | (v.cA >= v.cB)
    y = np.where(pickA, v.y, v.yB)
    c_mean = np.where(agree, (v.cA + v.cB) / 2, 0.5 + np.abs(v.cA - v.cB) / 2)
    c_win = np.where(agree, (v.cA + v.cB) / 2, np.maximum(v.cA, v.cB))
    return y, c_mean, c_win, agree


def ensemble_section(cells_: list[Cell], H: pd.DataFrame) -> pd.DataFrame:
    rows = []
    hk = H.set_index(["pair", "dataset"])
    for cl in cells_:
        r0 = hk.loc[(cl.pair, cl.t)]
        v = orient(cl, r0["A"])
        ye, cm, cw, agree = ensemble(v)
        s = (v.cA + v.pB) / 2
        rows.append({"pair": cl.pair, "A": v.A, "B": v.B, "dataset": cl.t, "gap": r0["gap"], "bin": r0["bin"],
                     "agree": agree.mean(), "acc A": v.y.mean(), "acc B": v.yB.mean(), "acc ens": ye.mean(),
                     "AURC A VN": aurc(v.cA, v.y), "AURC Peer s": aurc(s, v.y),
                     "AURC ens (0.5+abs(dc)/2)": aurc(cm, ye), "AURC ens (winner conf)": aurc(cw, ye),
                     "AUROC Peer s": auroc(s, v.y), "AUROC ens (0.5+abs(dc)/2)": auroc(cm, ye), "AUROC ens (winner)": auroc(cw, ye)})
    return pd.DataFrame(rows)


# ============================================================================ 6: selective prediction + calibration

def selective_section(cells_: list[Cell], H: pd.DataFrame, L: pd.DataFrame) -> pd.DataFrame:
    rows = []
    hk = H.set_index(["pair", "dataset"])
    lk = L.set_index(["pair", "dataset"])
    for cl in cells_:
        r0 = hk.loc[(cl.pair, cl.t)]
        v = orient(cl, r0["A"])
        w = lk.loc[(cl.pair, cl.t), "w_lodo"]
        scores = {"A VN": (v.cA, v.y), f"A best self": (v.selfA[r0["best_self"]], v.y),
                  "Peer s": ((v.cA + v.pB) / 2, v.y), "Peer s_w (LODO w)": (w * v.cA + (1 - w) * v.pB, v.y),
                  "B alone (B VN, B answers)": (v.cB, v.yB)}
        for name, (sc, y) in scores.items():
            rows.append({"pair": cl.pair, "dataset": cl.t, "bin": r0["bin"], "score": name, "AUROC": auroc(sc, y),
                         "AURC": aurc(sc, y), "selacc@80": selective_accuracy(sc, y, 0.8),
                         "selacc@90": selective_accuracy(sc, y, 0.9), "ECE15": ece(sc, y), "Brier": brier(sc, y),
                         "acc": float(np.mean(y))})
    return pd.DataFrame(rows)


# ============================================================================ 7: judge vs agreement

JUDGES = [("gpt-4.1", "llm_judge_by_sonnet55", "claude-sonnet-5-5"), ("claude-sonnet-5-5", "llm_judge_by_opus55", "claude-opus-5-5")]


def judge_section(c) -> pd.DataFrame:
    rows = []
    for A, me, J in JUDGES:
        for t in P.BINARY:
            if (A, me, t) not in c or (A, VN, t) not in c or (J, VN, t) not in c:
                continue
            a, jv, jg = c[(A, VN, t)], c[(J, VN, t)], c[(A, me, t)]
            x = a.join(jv, how="inner", lsuffix="_a", rsuffix="_j").join(
                jg[["answer", "confidence"]].rename(columns={"answer": "ans_judge", "confidence": "conf_judge"}), how="inner")
            x = x[x["confidence_a"].notna() & x["confidence_j"].notna() & x["conf_judge"].notna()]
            ansA = x["answer_a"].astype(object).to_numpy()
            y = x["correct_a"].astype(bool).to_numpy()
            pB = peer_p(ansA, x["answer_j"].astype(object).to_numpy(), x["confidence_j"].to_numpy(float))
            js = on_answer(x["conf_judge"].to_numpy(float), x["ans_judge"].astype(object).to_numpy(), ansA)
            dis = ~((ansA == x["answer_j"].astype(object).to_numpy()) & pd.notna(ansA))
            d90 = boot_delta(pB, js, y, b=NB, q=(5, 95))
            d95 = boot_delta(pB, js, y, b=NB)
            dd = boot_delta(pB[dis], js[dis], y[dis], b=NB)
            rows.append({"answerer": P.MODELS[A], "judge": P.MODELS[J], "dataset": t, "n": len(y),
                         "AUROC judge": auroc(js, y), "AUROC agreement pB": auroc(pB, y),
                         "judge - pB": d95[0], "95% CI": f"[{d95[1]:+.3f}, {d95[2]:+.3f}]",
                         "90% CI": f"[{d90[1]:+.3f}, {d90[2]:+.3f}]",
                         "TOST +-0.02": "equivalent" if (d90[1] > -0.02 and d90[2] < 0.02) else "not shown",
                         "n disagree": int(dis.sum()), "A correct in disagree": int(y[dis].sum()),
                         "AUROC judge (disagree)": auroc(js[dis], y[dis]), "AUROC pB (disagree)": auroc(pB[dis], y[dis]),
                         "diff on disagree [95% CI]": fmt_ci(*dd), "_d": d95[0], "_hi90": d90[2], "_lo_dis": dd[1], "_hi_dis": dd[2]})
    return pd.DataFrame(rows)


# ============================================================================ 8: counts

def counts_section(H: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for bn in BIN_NAMES:
        g = H[H["bin"] == bn]
        rows.append({"bin": bn, "cells": len(g), "unordered pairs": g["pair"].nunique(),
                     "datasets": g["dataset"].nunique(), "same-family cells": int(g["same_family"].sum()),
                     "mean A VN AUROC": g["AUROC_A_VN"].mean(), "mean B VN AUROC": g["AUROC_B_VN"].mean(),
                     "A models (cells)": ", ".join(f"{k} {v}" for k, v in g["A"].value_counts().items()),
                     "B models (cells)": ", ".join(f"{k} {v}" for k, v in g["B"].value_counts().items())})
    return pd.DataFrame(rows)


def resample_coverage(c) -> pd.DataFrame:
    rows = []
    for (m, me, t), g in c.items():
        if me == "vn_resample" and t in P.BINARY:
            n_vn = len(c[(m, VN, t)]) if (m, VN, t) in c else 0
            rows.append({"model": P.MODELS.get(m, m), "dataset": t, "rows": len(g), "scored": int(g["confidence"].notna().sum()),
                         "VN rows": n_vn, "complete": len(g) >= n_vn > 0})
    return pd.DataFrame(rows).sort_values(["model", "dataset"]) if rows else pd.DataFrame()


# ============================================================================ report

def bin_table(df, bincol, cols, ci=None) -> pd.DataFrame:
    rows = []
    for bn in BIN_NAMES:
        g = df[df[bincol] == bn]
        r = {"gap bin (pts)": bn, "records": len(g)}
        for c_ in cols:
            r[c_] = g[c_].mean() if len(g) else np.nan
            if ci and c_ in ci:
                lo, hi = ci[c_][bn]
                r[c_ + " 95% CI (pairs)"] = f"[{lo:+.3f}, {hi:+.3f}]"
        rows.append(r)
    return pd.DataFrame(rows)


def main(c=None):
    c = load_cells(c)
    cells_ = build_cells(c)
    H = headline_frame(cells_)
    out = ["# Review checks (free analyses, no API calls)\n",
           "Reproduce: `python -m analysis.review_checks` (code: `analysis/review_checks.py`, tests: `tests/test_review_checks.py`). "
           "Data: `results/predictions.parquet`, run rule `__n(?:1000|480)_seed0$`, latest run per (task, method, model), item_id deduped. "
           "Peer Check s = (c_A + p_B)/2. Cells = unordered model pair x dataset; A = more accurate model (VN accuracy on all of its items, "
           "as in the headline). Self-only methods are scored on A's VN answer (TL: conf if TL's answer == VN's else 1 - conf), so every "
           "AUROC in a cell uses the same correctness labels. Cells share items and models, so cell counts overstate independent evidence; "
           f"cluster bootstraps over the {H['pair'].nunique()} unordered model pairs are used where a CI is given.\n"]
    # coverage
    cov = H.groupby("dataset").size()
    out.append(f"Coverage: {len(H)} pair-dataset cells from {H['pair'].nunique()} unordered pairs; cells per dataset: "
               + ", ".join(f"{t} {cov.get(t, 0)}" for t in P.BINARY)
               + ". DeepSeek-V3.2 has VN on " + ", ".join(t for t in P.BINARY if ("deepinfra/deepseek-ai/DeepSeek-V3.2", VN, t) in c)
               + " only.\n")
    hb = H.groupby("bin")["gain"].agg(["mean", "size"])
    near10 = H[(H["gap"] > 9.99) & (H["gap"] < 10.01)]
    out.append("Headline reproduced: " + "; ".join(f"{b} {hb.loc[b, 'mean']:+.3f} ({int(hb.loc[b, 'size'])})" for b in BIN_NAMES if b in hb.index)
               + (f". Boundary note: {len(near10)} cell(s) at gap 10.0 points ({', '.join(near10['pair'] + ' ' + near10['dataset'])}; "
                  f"float value {near10['gap'].iloc[0]:.12f}) fall in 5-10 only through floating-point rounding." if len(near10) else ".") + "\n")

    # ---------------- 1
    CF = crossfit(cells_)
    ci = {k: cluster_boot_bin_means(CF, k, "bin_f", "pair") for k in ("gain_vn", "gain_best")}
    t1 = bin_table(CF, "bin_f", ["gain_vn", "gain_best"], ci)
    t1["cell-equivalents"] = t1["records"] / (2 * N_SPLITS)
    t1.insert(1, "headline gain vs VN (full sample)", [hb.loc[b, "mean"] if b in hb.index else np.nan for b in BIN_NAMES])
    full = H.groupby("bin")[["gain", "gain_best"]].mean()
    t1.insert(2, "full-sample in-sample gain vs best self", [full.loc[b, "gain_best"] for b in BIN_NAMES])
    half = CF.groupby("bin_e")[["is_gain_vn", "is_gain_best"]].mean()
    t1["half-sample in-sample gain vs VN"] = [half.loc[b, "is_gain_vn"] if b in half.index else np.nan for b in BIN_NAMES]
    t1["half-sample in-sample gain vs best self"] = [half.loc[b, "is_gain_best"] if b in half.index else np.nan for b in BIN_NAMES]
    t1 = t1.rename(columns={"gain_vn": "CROSS-FIT gain vs A VN", "gain_best": "CROSS-FIT gain vs A best self",
                            "gain_vn 95% CI (pairs)": "CF vs VN 95% CI", "gain_best 95% CI (pairs)": "CF vs best 95% CI"})
    flip = CF["flip"].mean()
    binmove = (CF["bin_f"] != CF["headline_bin"]).mean()
    pz = CF[CF["bin_f"].isin(["0-1", "1-2"])]
    pz_h = H[H["bin"].isin(["0-1", "1-2"])]
    out.append("## 1. Cross-fitting (leakage of answerer / best-self / bin choice)\n")
    out.append(f"2-fold cross-fitting, {N_SPLITS} random item splits (seeds 0-{N_SPLITS - 1}) per cell. On fold 1: the answerer (higher fold-1 accuracy; "
               "tie -> headline answerer), A's best self-only method among available TL/VN/SJ/ADV (highest fold-1 AUROC, on A's VN answer), the fold-1 "
               "gap and its bin. Evaluated on fold 2; then swapped. Each (cell, split, fold) is one record, binned by its fold-1 gap; "
               "'cell-equivalents' = records / 40. 'Half-sample in-sample' makes all choices on the evaluation half itself (same noise level "
               "as cross-fitting, but leaky): the gap between it and the cross-fit column is the leakage; the gap between it and the full-sample "
               f"column is half-sample noise. CIs: resample the {H['pair'].nunique()} unordered model pairs, 2000 reps.\n")
    out.append(P.md(t1) + "\n")
    out.append(f"Answerer flips (fold-1 more-accurate model != headline A) in {100 * flip:.1f}% of records; fold-1 bin differs from the headline bin in "
               f"{100 * binmove:.1f}%. Best self-only picked on fold 1: " + ", ".join(f"{k} {v:.0%}" for k, v in CF["best_f"].value_counts(normalize=True).items())
               + ".\n")
    pz_cf_vn, pz_cf_b = pz["gain_vn"].mean(), pz["gain_best"].mean()
    out.append(f"Peer zone (gap < 2): headline (full sample) mean gain vs VN {pz_h['gain'].mean():+.3f}, vs best self {pz_h['gain_best'].mean():+.3f}; "
               f"cross-fitted vs VN {pz_cf_vn:+.3f}, vs best self {pz_cf_b:+.3f}. For reference, the paper-style best self (each method "
               f"scored on its OWN answers, so TL uses TL's labels) gives a full-sample peer-zone gain of "
               f"{(pz_h['AUROC_s'] - pz_h['AUROC_best_self_paperstyle']).mean():+.3f}.\n")
    out.append("**Reading.** " + reading1(t1, pz_h, pz_cf_vn, pz_cf_b) + "\n")

    # ---------------- 2
    txt2, key2 = regression_section(H)
    out.append("## 2. Continuous gap model and the baseline-quality confound\n")
    out.append(f"OLS over the {len(H)} headline cells: gain (AUROC_s - AUROC_A_VN) on gap (points), A's VN AUROC, B's VN AUROC, same-family dummy "
               "(Sonnet/Opus; Q235/Q30) and dataset fixed effects (`full`); `base` = gap + A VN AUROC; `gap` = gap only. "
               f"95% percentile CIs from cluster bootstraps (2000 reps) resampling unordered model pairs ({H['pair'].nunique()} clusters) or datasets ({H['dataset'].nunique()} clusters).\n")
    corr, corrB = key2["corr"]
    out.append(f"Correlation over cells: gap vs A VN AUROC {corr:+.2f}; gap vs B VN AUROC {corrB:+.2f}.\n")
    out.append(txt2)
    out.append("Leave-one-dataset-out (refit, bin means without that dataset):\n\n" + P.md(key2["lodo"], 4) + "\n")
    out.append("**Reading.** " + reading2(key2, H) + "\n")

    # ---------------- 3
    L = lodo_weights(cells_, H)
    ci3 = {k: cluster_boot_bin_means(CF, k, "bin_f", "pair") for k in ("gain_sw_vn", "gain_sw_best")}
    t3 = bin_table(CF, "bin_f", ["w_f", "gain_sw_vn", "gain_sw_best"], ci3)
    t3 = t3.rename(columns={"w_f": "mean fitted w (fold 1)", "gain_sw_vn": "CF s_w gain vs A VN", "gain_sw_best": "CF s_w gain vs A best self",
                            "gain_sw_vn 95% CI (pairs)": "vs VN 95% CI", "gain_sw_best 95% CI (pairs)": "vs best 95% CI"})
    t3.insert(2, "CF s (w=.5) gain vs VN", t1["CROSS-FIT gain vs A VN"].to_numpy())
    rows = []
    for bn in BIN_NAMES:
        g = L[L["bin"] == bn]
        rows.append({"gap bin": bn, "cells": len(g), "LODO w (mean; range)": f"{g['w_lodo'].mean():.2f} ({g['w_lodo'].min():.2f}-{g['w_lodo'].max():.2f})",
                     "s_w gain vs VN": g["gain_sw_vn"].mean(), "s_w sig worse than VN": int((g["hi_sw"] < 0).sum()),
                     "s_w sig better than VN": int((g["lo_sw"] > 0).sum()),
                     "s (50/50) gain vs VN": g["gain_s_vn"].mean(), "s sig worse than VN": int((g["hi_s"] < 0).sum()),
                     "s_w gain vs best self (in-sample best)": g["gain_sw_best"].mean(), "s_w sig worse than best self": int((g["hi_swb"] < 0).sum())})
    t3b = pd.DataFrame(rows)
    wd = CF.groupby("bin_f")["w_f"].describe()[["25%", "50%", "75%"]]
    out.append("## 3. Learned weight s_w = w c_A + (1-w) p_B\n")
    out.append("(a) Cross-fitted: w from the grid 0, .05, ..., 1 maximising fold-1 AUROC (ties -> closest to .5), same 20 splits and fold-1 answerer "
               "as Section 1, evaluated on fold 2.\n\n" + P.md(t3) + "\n")
    out.append("Fold-1 w quartiles by bin: " + "; ".join(f"{b} {wd.loc[b, '25%']:.2f}/{wd.loc[b, '50%']:.2f}/{wd.loc[b, '75%']:.2f}" for b in BIN_NAMES if b in wd.index) + ".\n")
    out.append("(b) Leave-one-dataset-out: one w per gap bin, chosen to maximise the mean full-sample AUROC of s_w over the cells of that bin on the "
               "other 5 datasets, applied to the held-out cell (headline answerer and bin). 'sig' = paired item bootstrap (2000) 95% CI excludes 0.\n\n"
               + P.md(t3b) + "\n")
    out.append("**Reading.** " + reading3(t3, t3b) + "\n")

    # ---------------- 4
    S_all, S = self_combo_section(cells_, H)
    cols4 = ["A VN", "TL(on VN ans)", "self avg (TL+VN)/2", "self rank-avg", "Peer s", "Peer+TL (TL+pB)/2"]
    t4 = pd.DataFrame([{"subset": nm, "cells": len(d), **{k: d[k].mean() for k in cols4},
                        "Peer+TL > self avg": f"{int((d['d_vs_avg'] > 0).sum())}/{len(d)} (sig+ {int((d['lo_avg'] > 0).sum())}, sig- {int((d['hi_avg'] < 0).sum())})",
                        "Peer+TL > rank-avg": f"{int((d['d_vs_rank'] > 0).sum())}/{len(d)} (sig+ {int((d['lo_rank'] > 0).sum())}, sig- {int((d['hi_rank'] < 0).sum())})"}
                       for nm, d in (("peer zone gap <= 2", S), ("all gaps", S_all))])
    out.append("## 4. Self-signal combination baseline (models with TL)\n")
    out.append("Cells where A has TL (A in GPT-4.1, Q235, Q30, Llama8). Self-combination = (TL_on_VN_answer + VN)/2 and the rank average "
               "(mean of the two normalised ranks); Peer+TL = (TL_on_VN_answer + p_B)/2. Paired item bootstrap per cell, 1000 reps.\n")
    out.append(P.md(t4) + "\n")
    s4 = S.copy()
    s4["Peer+TL - self avg [95% CI]"] = [fmt_ci(a, b, c_) for a, b, c_ in zip(s4["d_vs_avg"], s4["lo_avg"], s4["hi_avg"])]
    s4["Peer+TL - rank-avg [95% CI]"] = [fmt_ci(a, b, c_) for a, b, c_ in zip(s4["d_vs_rank"], s4["lo_rank"], s4["hi_rank"])]
    s4["gap"] = s4["gap"].round(2)
    out.append("Peer-zone cells:\n\n" + P.md(s4[["A", "B", "dataset", "gap"] + cols4 + ["Peer+TL - self avg [95% CI]", "Peer+TL - rank-avg [95% CI]"]]) + "\n")
    out.append("**Reading.** " + reading4(S, S_all) + "\n")

    # ---------------- 5
    E = ensemble_section(cells_, H)
    cols5 = ["agree", "acc A", "acc B", "acc ens", "AURC A VN", "AURC Peer s", "AURC ens (0.5+abs(dc)/2)", "AURC ens (winner conf)",
             "AUROC Peer s", "AUROC ens (0.5+abs(dc)/2)"]
    t5 = E.groupby("bin")[cols5].mean().reindex(BIN_NAMES).reset_index()
    t5.insert(1, "cells", E.groupby("bin").size().reindex(BIN_NAMES).to_numpy())
    t5["ens acc > A acc"] = [int((E[E.bin == b]["acc ens"] > E[E.bin == b]["acc A"]).sum()) for b in BIN_NAMES]
    t5["ens AURC < Peer AURC"] = [int((E[E.bin == b]["AURC ens (0.5+abs(dc)/2)"] < E[E.bin == b]["AURC Peer s"]).sum()) for b in BIN_NAMES]
    out.append("## 5. Two-model answer-level ensemble\n")
    out.append("Ensemble answer: the common answer if A and B agree (confidence = (c_A + c_B)/2); else the answer of the more confident model "
               "(ties -> A), confidence = 0.5 + |c_A - c_B|/2 (= the averaged probability of the chosen label) or the winner's own confidence. "
               "Peer Check keeps A's answers. AURC = stepwise area under the risk-coverage curve (lower = better; includes the accuracy level). "
               "Means over cells.\n")
    out.append(P.md(t5) + "\n")
    out.append("**Reading.** " + reading5(E) + "\n")

    # ---------------- 6
    SP = selective_section(cells_, H, L)
    m6 = SP.groupby(["bin", "score"])[["acc", "AUROC", "AURC", "selacc@80", "selacc@90", "ECE15", "Brier"]].mean().reset_index()
    m6["bin"] = pd.Categorical(m6["bin"], BIN_NAMES, ordered=True)
    order = ["A VN", "A best self", "Peer s", "Peer s_w (LODO w)", "B alone (B VN, B answers)"]
    m6["score"] = pd.Categorical(m6["score"], order, ordered=True)
    m6 = m6.sort_values(["bin", "score"])
    piv = SP.pivot_table(index=["pair", "dataset"], columns="score", values=["AUROC", "AURC", "selacc@90", "ECE15", "Brier"])
    agree_rank = ((piv[("AUROC", "Peer s")] > piv[("AUROC", "A VN")]) == (piv[("AURC", "Peer s")] < piv[("AURC", "A VN")])).mean()
    agree_rank_b = ((piv[("AUROC", "Peer s")] > piv[("AUROC", "A best self")]) == (piv[("AURC", "Peer s")] < piv[("AURC", "A best self")])).mean()
    out.append("## 6. Selective prediction and calibration\n")
    out.append("Per cell then averaged within headline gap bins. A best self = A's best of TL/VN/SJ/ADV on the full sample (in-sample, optimistic for A). "
               "s_w uses the leave-one-dataset-out w of Section 3b. B alone = B's VN confidence on B's own answers (different answers, so its AURC "
               "includes B's lower accuracy). selacc@x = accuracy on the x% most confident items (ties split fractionally). ECE: 15 equal-width bins.\n")
    out.append(P.md(m6.rename(columns={"bin": "gap bin"})) + "\n")
    out.append(f"Over the {len(H)} cells, the sign of Peer s vs A VN agrees between AUROC and AURC in {agree_rank:.0%} of cells "
               f"(Peer s vs A best self: {agree_rank_b:.0%}).\n")
    out.append("**Reading.** " + reading6(m6) + "\n")

    # ---------------- 7
    J = judge_section(c)
    out.append("## 7. Judge vs agreement, disagreement-only subset, and equivalence\n")
    out.append("Judge score = the judge's confidence that A's VN answer is right (llm_judge_by_sonnet55: Sonnet judging GPT-4.1; llm_judge_by_opus55: "
               "Opus judging Sonnet). Agreement p_B uses the judge model's own VN run. Disagree = judge model's VN answer != A's VN answer; on that "
               "subset A is right exactly when the judge model's own answer is wrong, so n is small and one class can be tiny. "
               "TOST-style equivalence: paired item bootstrap (2000), 90% CI of AUROC(judge) - AUROC(p_B) inside +-0.02.\n")
    out.append(P.md(J[[k for k in J.columns if not k.startswith("_")]]) + "\n")
    out.append("**Reading.** " + reading7(J) + "\n")

    # ---------------- 8
    C8 = counts_section(H)
    RC = resample_coverage(c)
    out.append("## 8. Counts and wording facts\n")
    out.append(P.md(C8) + "\n")
    out.append(f"Totals: {len(H)} cells, {H['pair'].nunique()} unordered pairs, {int(H['same_family'].sum())} same-family cells.\n")
    out.append("Sampling settings (from the code):\n"
               "- VN for OpenAI / OpenAI-compatible models (GPT-4.1, Q235, Q30, Llama8, DeepSeek): client default temperature 0.0 "
               "(`models/base.py` ModelClient default `temperature=0.0`, sent by `models/openai_client.py`); JSON mode on. Qwen3-30B-A3B is "
               "sent with `chat_template_kwargs.enable_thinking = False` (`models/openai_compat.py`).\n"
               "- Claude (Sonnet 5.5, Opus 5.5): `models/anthropic_client.py` sends no sampling parameters at all (the Claude 5 API rejects "
               "`temperature`), so VN uses the model's default sampling.\n"
               "- vn_resample (`methods/vn_resample.py`): byte-identical VN prompt, one extra call at temperature 1.0 for OpenAI-style clients; "
               "for Claude the temperature is ignored (default sampling) and the request carries `request_tag = 'vn_resample_1'`, sent as "
               "`metadata.user_id`, only so the batch cache does not return the cached VN reply. The answer is the cached VN answer.\n"
               "- TL (`methods/token_logprobs.py`): greedy (temperature 0), prompt asks for the bare label; confidence = exp(sum of log-probs of "
               "all generated output tokens) = sequence probability of the GENERATED label string. It is NOT normalised over the two labels "
               "(the first-token top-5 alternatives are only stored in `extra`). To score A's VN answer we use conf if TL's label == VN's label "
               "else 1 - conf, which assumes the other label gets the remaining mass.\n")
    if not RC.empty:
        out.append("vn_resample coverage (binary tasks): " + "; ".join(f"{r.model} {r.dataset} {r.scored}/{r['VN rows']}" + ("" if r.complete else " (partial)")
                                                             for _, r in RC.iterrows()) + ".\n")
    out.append("**Reading.** " + reading8(C8, H) + "\n")

    OUT_MD.write_text("\n".join(out), encoding="utf-8")
    P.OUT.mkdir(parents=True, exist_ok=True)
    H.merge(L, on=["pair", "dataset", "bin"]).to_csv(P.OUT / "review_checks_cells.csv", index=False)
    print("review_checks:", len(H), "cells ->", OUT_MD)
    return {"H": H, "CF": CF, "L": L, "S": S, "E": E, "SP": SP, "J": J, "C8": C8, "key2": key2}


# ============================================================================ readings (numbers filled from the data)

def reading1(t1, pz_h, cf_vn, cf_b):
    r = t1.set_index("gap bin (pts)")
    cf, hl = r["CROSS-FIT gain vs A VN"], r["headline gain vs VN (full sample)"]
    cfb, isb = r["CROSS-FIT gain vs A best self"], r["full-sample in-sample gain vs best self"]
    return (f"The claim survives. Cross-fitted gains over A's VN by bin: " + ", ".join(f"{b} {cf[b]:+.3f}" for b in BIN_NAMES)
            + f" (headline " + ", ".join(f"{hl[b]:+.3f}" for b in BIN_NAMES) + f"); the largest move is {np.nanmax(np.abs(cf - hl)):.3f}, and the "
            f"half-sample in-sample column is within {np.nanmax(np.abs(cf - r['half-sample in-sample gain vs VN'])):.3f} of the cross-fit column, so "
            "choosing the answerer and bin on test labels leaked almost nothing (the remaining differences from the headline are half-sample noise "
            "and bin reassignment). The choice of the best self-only method did leak, in A's favour: "
            f"cross-fitted, Peer Check beats A's best self-only by {cfb['0-1']:+.3f} [CI in table] in 0-1 and {cfb['1-2']:+.3f} in 1-2 (in-sample "
            f"{isb['0-1']:+.3f} / {isb['1-2']:+.3f}). The decline with the gap and the >10 loss ({cf['>10']:+.3f} vs VN, {cfb['>10']:+.3f} vs best self) "
            "are unchanged. Quote the cross-fitted columns.")


def reading2(k, H):
    g = k[("all cells", "full", "gap (per pt)")]
    a = k[("all cells", "full", "A VN AUROC")]
    bb = k[("all cells", "full", "B VN AUROC")]
    g0 = k[("all cells", "gap", "gap (per pt)")]
    gn = k[("without Llama8 (A or B)", "full", "gap (per pt)")]
    ok = g[2] < 0 and g[4] < 0
    lodo = k["lodo"]
    aVN = H.groupby("bin")["AUROC_A_VN"].mean()
    return ((("The gap effect survives the baseline-quality control. " if ok else
              "The gap effect does NOT clearly survive the baseline-quality control. ")
             + f"Gap-only slope {g0[0]:+.4f} AUROC per point [{g0[1]:+.4f}, {g0[2]:+.4f}] (pair clusters); with A's VN AUROC, B's VN AUROC, "
             f"same-family and dataset FE it is {g[0]:+.4f} [{g[1]:+.4f}, {g[2]:+.4f}] (pairs) / [{g[3]:+.4f}, {g[4]:+.4f}] (datasets), i.e. about "
             f"{10 * g[0]:+.3f} AUROC per 10 points; without Llama8 {gn[0]:+.4f} [{gn[1]:+.4f}, {gn[2]:+.4f}]; leave-one-dataset-out "
             f"{lodo['gap slope (full)'].min():+.4f} to {lodo['gap slope (full)'].max():+.4f}. Baseline quality is a second, independent driver: "
             f"A's VN AUROC enters at {a[0]:+.3f} per AUROC unit [{a[1]:+.3f}, {a[2]:+.3f}] (a 0.1 better self-score -> {0.1 * a[0]:+.3f} less gain), "
             f"B's VN AUROC is {bb[0]:+.3f} [{bb[1]:+.3f}, {bb[2]:+.3f}] (n.s.). The reviewer's specific mechanism (strong answerer whose VN is already good) "
             f"does not explain the >10 bin: A's mean VN AUROC there is {aVN['>10']:.3f}, below the 0-1 bin's {aVN['0-1']:.3f}. "
             f"The >10 bin mean is negative in every leave-one-dataset-out fold ({lodo['mean gain >10'].min():+.3f} to {lodo['mean gain >10'].max():+.3f})."))


def reading3(t3, t3b):
    r = t3.set_index("gap bin (pts)")
    rb = t3b.set_index("gap bin")
    return (f"The >10 reversal is an artefact of the fixed 50/50 weight. Cross-fitted, s_w gains over A's VN in every bin "
            + ", ".join(f"{b} {r.loc[b, 'CF s_w gain vs A VN']:+.3f}" for b in BIN_NAMES)
            + f" (>10: {r.loc['>10', 'CF s (w=.5) gain vs VN']:+.3f} with 50/50), and the fitted weight on A rises smoothly with the gap "
            + ", ".join(f"{r.loc[b, 'mean fitted w (fold 1)']:.2f}" for b in BIN_NAMES)
            + f". With leave-one-dataset-out bin weights s_w is significantly worse than A's VN in {int(t3b['s_w sig worse than VN'].sum())}/{int(t3b['cells'].sum())} cells "
            f"({int(rb.loc['>10', 's_w sig worse than VN'])} in >10) vs {int(t3b['s sig worse than VN'].sum())}/{int(t3b['cells'].sum())} for 50/50 "
            f"({int(rb.loc['>10', 's sig worse than VN'])} in >10). But at w ~ {rb.loc['>10', 'LODO w (mean; range)'].split()[0]} the peer is effectively ignored: "
            f"s_w adds ~0 over VN in >10 and still loses to A's best self-only ({r.loc['>10', 'CF s_w gain vs A best self']:+.3f} cross-fitted). "
            "So: say 'a weaker peer adds nothing and must be down-weighted', not 'a weaker peer hurts'. Against A's best self-only the learned "
            f"weight does not move the boundary: {r.loc['2-3', 'CF s_w gain vs A best self']:+.3f} in 2-3, {r.loc['3-5', 'CF s_w gain vs A best self']:+.3f} in 3-5.")


def reading4(S, S_all):
    a, b = S["Peer+TL (TL+pB)/2"].mean(), S["self avg (TL+VN)/2"].mean()
    return (f"The peer claim survives in the peer zone, with a smaller margin. In the {len(S)} peer-zone cells (gap <= 2) where A has TL, Peer+TL "
            f"averages {a:.3f} vs {b:.3f} for the same-model (TL+VN)/2 and {S['self rank-avg'].mean():.3f} for the rank average (plain Peer s "
            f"{S['Peer s'].mean():.3f}); Peer+TL wins {int((S['d_vs_avg'] > 0).sum())}/{len(S)} cells vs the self average "
            f"(sig+ {int((S['lo_avg'] > 0).sum())}, sig- {int((S['hi_avg'] < 0).sum())}) and {int((S['d_vs_rank'] > 0).sum())}/{len(S)} vs the rank average "
            f"(sig+ {int((S['lo_rank'] > 0).sum())}, sig- {int((S['hi_rank'] < 0).sum())}); largest win: "
            f"{S.loc[S['d_vs_avg'].idxmax(), 'A']} with {S.loc[S['d_vs_avg'].idxmax(), 'B']} on {S.loc[S['d_vs_avg'].idxmax(), 'dataset']} "
            f"({S['d_vs_avg'].max():+.3f}). Over all gaps ({len(S_all)} cells) the self-combination is better "
            f"({S_all['self avg (TL+VN)/2'].mean():.3f} vs {S_all['Peer+TL (TL+pB)/2'].mean():.3f}; Peer+TL sig- in {int((S_all['hi_avg'] < 0).sum())}). "
            f"The self-combination must be added as a baseline; only {len(S)} cells and {S['A'].nunique()} answering models support the peer-zone comparison.")


def reading5(E):
    pz = E[E["gap"] < 2]
    hi = E[E["bin"] == ">10"]
    em, ew, ps = "AURC ens (0.5+abs(dc)/2)", "AURC ens (winner conf)", "AURC Peer s"
    return (f"Discarding the peer's answer costs nothing. In the peer zone (gap < 2, {len(pz)} cells) the ensemble's accuracy is "
            f"{pz['acc ens'].mean():.3f} vs A's {pz['acc A'].mean():.3f} (higher in {int((pz['acc ens'] > pz['acc A']).sum())}/{len(pz)} cells) and its "
            f"AURC {pz[em].mean():.4f} equals Peer Check's {pz[ps].mean():.4f} (the models agree on {pz['agree'].mean():.0%} of items); with the "
            f"winner's own confidence the AURC is much worse ({pz[ew].mean():.4f}). As the gap grows the ensemble loses accuracy "
            f"(>10: {hi['acc ens'].mean():.3f} vs {hi['acc A'].mean():.3f}; AURC {hi[em].mean():.4f} vs Peer {hi[ps].mean():.4f}); it beats A's "
            f"accuracy in {int(((E['gap'] >= 5) & (E['acc ens'] > E['acc A'])).sum())} of {int((E['gap'] >= 5).sum())} cells with gap >= 5. Caveat: A is the more accurate model by construction (full-sample labels). The paper can say "
            "the peer's answer adds no accuracy at equal capability, so using it only as a check loses nothing.")


def reading6(m6):
    g = m6.set_index(["bin", "score"])
    f = lambda b, s, c_: g.loc[(b, s), c_]
    return ("The AUROC conclusions hold under AURC and selective accuracy. Peer zone: AURC Peer s "
            f"{f('0-1', 'Peer s', 'AURC'):.4f} / {f('1-2', 'Peer s', 'AURC'):.4f} vs A VN {f('0-1', 'A VN', 'AURC'):.4f} / {f('1-2', 'A VN', 'AURC'):.4f} "
            f"(0-1 / 1-2), about equal to A's in-sample best self ({f('0-1', 'A best self', 'AURC'):.4f} / {f('1-2', 'A best self', 'AURC'):.4f}); "
            f"selacc@90 in 0-1 {f('0-1', 'Peer s', 'selacc@90'):.3f} vs {f('0-1', 'A VN', 'selacc@90'):.3f}. In >10 Peer s is worse than A VN "
            f"(AURC {f('>10', 'Peer s', 'AURC'):.4f} vs {f('>10', 'A VN', 'AURC'):.4f}) and s_w recovers A VN ({f('>10', 'Peer s_w (LODO w)', 'AURC'):.4f}). "
            f"Calibration: in the peer zone s is as calibrated as VN (ECE {f('0-1', 'Peer s', 'ECE15'):.3f} vs {f('0-1', 'A VN', 'ECE15'):.3f}) with lower "
            f"Brier ({f('0-1', 'Peer s', 'Brier'):.3f} vs {f('0-1', 'A VN', 'Brier'):.3f}); in >10 the 50/50 s is badly calibrated "
            f"(ECE {f('>10', 'Peer s', 'ECE15'):.3f} vs {f('>10', 'A VN', 'ECE15'):.3f}), which s_w fixes ({f('>10', 'Peer s_w (LODO w)', 'ECE15'):.3f}). "
            "B alone is worse than A VN on every metric in every bin.")


def reading7(J):
    eq = (J["TOST +-0.02"] == "equivalent").sum()
    pos = (J["_d"] > 0).sum()
    sigd = ((J["_lo_dis"] > 0) | (J["_hi_dis"] < 0)).sum()
    return (f"'Judge = agreement' holds only as 'within ~0.01, judge never worse'. On all items the judge minus agreement AUROC is "
            f"{J['_d'].min():+.3f} to {J['_d'].max():+.3f} ({pos}/{len(J)} positive); equivalence within +-0.02 is shown in {eq}/{len(J)} cells "
            f"({', '.join(J[J['TOST +-0.02'] == 'equivalent']['answerer'] + ' ' + J[J['TOST +-0.02'] == 'equivalent']['dataset'])}); the others have upper "
            f"90% bounds {J[J['TOST +-0.02'] != 'equivalent']['_hi90'].min():+.3f} to {J[J['TOST +-0.02'] != 'equivalent']['_hi90'].max():+.3f}, so a small "
            f"judge advantage cannot be excluded there. On disagreement items (n {J['n disagree'].min()}-{J['n disagree'].max()}) the judge is ahead in "
            f"{int((J['AUROC judge (disagree)'] > J['AUROC pB (disagree)']).sum())}/{len(J)} cells but significant in only {sigd} ("
            + ", ".join(J[(J['_lo_dis'] > 0) | (J['_hi_dis'] < 0)]['answerer'] + " " + J[(J['_lo_dis'] > 0) | (J['_hi_dis'] < 0)]['dataset'])
            + "); this is where the judge's extra reading of A's answer would show, and the evidence is weak. Say "
            f"'equivalent within 0.02 on {eq} of {len(J)} cells, never significantly worse, possibly a small judge edge on disagreements'.")


def reading8(C8, H):
    r = C8.set_index("bin")
    return (f"Bins differ in who is in them. The >10 bin ({int(r.loc['>10', 'cells'])} cells, {int(r.loc['>10', 'unordered pairs'])} unordered pairs) "
            f"is mostly a strong answerer with a weak peer (B: {r.loc['>10', 'B models (cells)']}; A: {r.loc['>10', 'A models (cells)']}); the 0-1 bin "
            f"({int(r.loc['0-1', 'cells'])} cells, {int(r.loc['0-1', 'unordered pairs'])} pairs) holds {int(r.loc['0-1', 'same-family cells'])} of the "
            f"{int(H['same_family'].sum())} same-family cells. Quote 'cells (unordered pairs)' per bin: "
            + ", ".join(f"{b} {int(r.loc[b, 'cells'])} ({int(r.loc[b, 'unordered pairs'])})" for b in BIN_NAMES)
            + f"; total {len(H)} cells from {H['pair'].nunique()} pairs. Wording: Claude VN = default sampling (no temperature), others temperature 0; "
            "vn_resample = temperature 1.0 (Claude: default sampling + request tag); TL = probability of the generated label sequence, not normalised "
            "over the two labels.")


if __name__ == "__main__":
    main()

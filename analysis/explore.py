"""Exploratory analysis of what drives the confidence-method ranking, built
only from the stored results (no API calls; read-only on results/).

    python -m analysis.explore [--b 1000] [--methods both|auto|core]

Method set: the original 10 (CORE_METHODS) plus every other method the data supports (discover_methods: a
selected run on >= 50% of the 10 explore variants for each of the 3 core models; currently llm_judge_x and
verbalized_top2; the judge-ablation judges llm_judge_by_* fail because each skips its own model). Default
`both` writes reports/explore.md (+ explore_*.csv) for the extended set and reports/explore_core10.md (+
explore_*_core10.csv) for the original 10, which reproduces the pre-extension outputs; explore.md opens with a
core-10 vs extended table of the headline numbers. Balanced-design sections (1, 3, the core rank table in 4, 7)
use the core 10 plus extras present in all 24 core cells (llm_judge_x); verbalized_top2 only enters the
sections that use whatever methods a cell has.

Run selection = Matrix 1's (analysis/compare.py): full-label-set runs with
n_requested >= 100, superseded prompt versions dropped, then
pick_runs(n_cap=200). Scored over the Matrix 1 unit (field for SROIE /
BC5CDR, item elsewhere), units without a confidence dropped, a constant
confidence scored as AUROC 0.5 (as analysis/diagnostics.py does).

Per-item predictions are streamed from results/predictions.parquet in
batches, keeping only (item, unit, confidence, correct) of the selected runs
as small numpy arrays, so the large JSON columns are never held in memory.

Sections (reports/explore.md):
1. variance decomposition of AUROC (method, model, benchmark, task type and
   their interactions), each term's sum of squares next to the part expected
   from item-sampling noise alone (paired item bootstrap);
2. ranking agreement (Kendall tau-b / Spearman) between cells;
3. label budget: pick the best method on k labelled items;
4. model-scale slice; 5. difficulty slice; 6. metric slice; 7. error overlap;
then "What the data suggests".

CSVs: reports/explore_runs.csv (one row per run: metrics recomputed from the
per-unit data), reports/explore_pairs.csv (ranking agreement per cell pair),
reports/explore_label_budget.csv (section 3 per cell and k).
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from analysis.aggregate import drop_superseded, pick_runs

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
PAPER_DIR = ROOT / "reports"

# The original 10 methods: the frozen baseline every earlier explore.md was computed on. `--methods core` (and
# the *_core10 outputs) use exactly these.
CORE_METHODS = ["verbalized_numeric", "verbalized_categorical", "self_consistency", "p_true", "token_logprobs",
                "llm_judge", "adversarial", "p_true_bc", "verbalized_bc", "single_call"]
SHORT = {"verbalized_numeric": "VN", "verbalized_categorical": "VC", "self_consistency": "SC", "p_true": "PT",
         "token_logprobs": "TL", "llm_judge": "LJ", "adversarial": "ADV", "p_true_bc": "PTbc",
         "verbalized_bc": "VBbc", "single_call": "S1"}
# Config for methods beyond the core 10: display labels (a method not listed gets its initials) and the
# order they are appended in. Whether a method is *included* is decided from the data, see discover_methods().
EXTRA_SHORT = {"llm_judge_x": "XJ", "verbalized_top2": "T2"}
# Inclusion rule for a non-core method: it must have a selected run in at least COVERAGE_MIN of the 10 explore
# variants (8 paired benchmarks + 2 flips) for EACH of the 3 core models. So a method that only exists for one
# answering model (e.g. the judge-ablation judges llm_judge_by_<judge>, which skip their own model) is left out,
# while one that exists for every core model on over half the variants (verbalized_top2: 6/10) is in.
COVERAGE_MIN = 0.5
# Live method list (mutated in place by configure(); other modules that copied it at import time are unaffected).
# BAL = the methods every balanced-design section (1, 3, 4's core table, 7) uses: the ones present in all 24
# core cells (8 paired benchmarks x 3 core models). For the core 10 it is the whole list.
METHODS = list(CORE_METHODS)
BAL = list(CORE_METHODS)
MODELS = {"deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo": "Llama-8B",
          "deepinfra/meta-llama/Llama-3.3-70B-Instruct-Turbo": "Llama-70B",
          "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507": "Qwen-235B",
          "deepinfra/Qwen/Qwen3-30B-A3B": "Qwen-30B",   # scaling add-on: not core, no sc/adversarial off code
          "gpt-4.1-mini": "gpt-4.1-mini"}
CORE_MODELS = ["Llama-8B", "Llama-70B", "Qwen-235B"]
TYPES = {"intent": ["banking77", "clinc150"], "extraction": ["sroie", "bc5cdr"],
         "code": ["humanevalplus", "mbppplus"], "judging": ["rewardbench", "mtbench_human"], "tool": ["bfcl_mt"]}
FLIP = {"rewardbench": "rewardbench-flip", "mtbench_human": "mtbench_human-flip"}
BENCH_OF = {**{b: b for bs in TYPES.values() for b in bs}, **{f: b for b, f in FLIP.items()}}
TYPE_OF = {b: t for t, bs in TYPES.items() for b in bs}
VARIANTS = list(BENCH_OF)
PAIRED = [b for t, bs in TYPES.items() if len(bs) == 2 for b in bs]  # the 8 benchmarks with a same-type partner
B_DEFAULT = 1000
SEED = 0
KS = (10, 25, 50, 100)
TOL = 0.02
MIN_COMMON = 5          # methods two cells must share to compare their rankings
MIN_CLASS = 5           # errors and corrects a difficulty bin needs for an AUROC
OTHER = "other benchmark's winner"

RUN_COLS = ["run_id", "task", "variant", "label_subsampled", "method", "model", "prompt_version", "n", "complete",
            "n_scored", "unit", "n_items", "accuracy", "auroc", "auroc_note", "ece", "brier", "cov_at_p95"]


# =========================================================================== pure helpers

def rankdata(x: Sequence[float]) -> np.ndarray:
    """Average ranks (1-based, ties share the mean rank)."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    r = np.empty(len(x))
    starts = np.r_[0, np.flatnonzero(np.diff(xs)) + 1]
    ends = np.r_[starts[1:], len(x)]
    for s, e in zip(starts, ends):
        r[order[s:e]] = (s + e - 1) / 2 + 1
    return r


def kendall_tau_b(x: Sequence[float], y: Sequence[float]) -> float:
    """Kendall tau-b (ties corrected); nan if either side is constant."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    iu = np.triu_indices(len(x), 1)
    dx = np.sign(x[:, None] - x[None, :])[iu]
    dy = np.sign(y[:, None] - y[None, :])[iu]
    den = math.sqrt(float((dx != 0).sum()) * float((dy != 0).sum()))
    return float((dx * dy).sum() / den) if den > 0 else math.nan


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    a, b = rankdata(x), rankdata(y)
    a, b = a - a.mean(), b - b.mean()
    d = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else math.nan


def auroc(conf: Sequence[float], correct: Sequence[float], w: Sequence[float] | None = None) -> float:
    """Weighted Mann-Whitney AUROC of confidence for correct vs wrong (ties
    count 1/2; constant confidence -> 0.5); nan if a class has no weight."""
    c, y = np.asarray(conf, float), np.asarray(correct, float)
    w = np.ones_like(c) if w is None else np.asarray(w, float)
    return float(auroc_batch(_sort_info(c, y), w[None, :])[0])


def _sort_info(c: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(order, tie-group starts, sorted labels) for auroc_batch."""
    order = np.argsort(c, kind="mergesort")
    cs = c[order]
    starts = np.r_[0, np.flatnonzero(np.diff(cs)) + 1] if len(cs) else np.zeros(0, int)
    return order, starts, y[order]


def auroc_batch(info: tuple[np.ndarray, np.ndarray, np.ndarray], W: np.ndarray) -> np.ndarray:
    """AUROC for each row of unit weights W (R, n) at fixed confidences:
    the bootstrap / subsample workhorse (one sort, then group sums)."""
    order, starts, ys = info
    if len(order) == 0:
        return np.full(W.shape[0], np.nan)
    Ws = W[:, order]
    gp = np.add.reduceat(Ws * ys, starts, axis=1)
    gn = np.add.reduceat(Ws * (1 - ys), starts, axis=1)
    below = np.cumsum(gn, axis=1) - gn
    num = (gp * (below + 0.5 * gn)).sum(axis=1)
    den = gp.sum(axis=1) * gn.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def average_precision(score: Sequence[float], positive: Sequence[bool]) -> float:
    """Area under the precision-recall curve (step / average-precision form)
    for ranking positives by descending score; tied scores enter together."""
    s, p = np.asarray(score, float), np.asarray(positive, bool)
    P = int(p.sum())
    if P == 0 or len(s) == 0:
        return math.nan
    order = np.argsort(-s, kind="mergesort")
    ss, ps = s[order], p[order]
    ends = np.r_[np.flatnonzero(np.diff(ss)) + 1, len(ss)]
    tp = np.cumsum(ps)[ends - 1]
    prev = np.r_[0, tp[:-1]]
    return float(((tp - prev) / P * tp / ends).sum())


def ece(conf: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    b = np.minimum((conf * n_bins).astype(int), n_bins - 1)
    tot = 0.0
    for k in range(n_bins):
        m = b == k
        if m.any():
            tot += m.sum() * abs(y[m].mean() - conf[m].mean())
    return float(tot / len(conf)) if len(conf) else math.nan


def coverage_at_precision(conf: np.ndarray, y: np.ndarray, target: float = 0.95) -> float:
    """Largest share of units auto-approved (confidence >= t) whose approved
    set has precision >= target (0 if no threshold reaches it); same rule as
    harness.metrics over the scored units."""
    if len(conf) == 0:
        return math.nan
    order = np.argsort(-conf, kind="mergesort")
    cs, ys = conf[order], y[order]
    ends = np.r_[np.flatnonzero(np.diff(cs)) + 1, len(cs)]
    prec = np.cumsum(ys)[ends - 1] / ends
    ok = prec >= target - 1e-12
    return float(ends[ok].max() / len(cs)) if ok.any() else 0.0


def betainc_reg(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b) (continued fraction)."""
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x > (a + 1) / (a + b + 2):
        return 1.0 - betainc_reg(b, a, 1 - x)

    def cf(a, b, x):
        tiny = 1e-300
        qab, qap, qam = a + b, a + 1, a - 1
        c, d = 1.0, 1 - qab * x / qap
        d = 1 / (d if abs(d) > tiny else tiny)
        h = d
        for m in range(1, 300):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1 + aa * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1 + aa * d
            d = 1 / (d if abs(d) > tiny else tiny)
            c = 1 + aa / c
            c = c if abs(c) > tiny else tiny
            de = d * c
            h *= de
            if abs(de - 1) < 1e-12:
                break
        return h
    return math.exp(lbt) * cf(a, b, x) / a


def f_sf(F: float, d1: float, d2: float) -> float:
    """P(F_{d1,d2} > F)."""
    if not (F > 0) or d1 <= 0 or d2 <= 0:
        return math.nan
    return betainc_reg(d2 / 2, d1 / 2, d2 / (d2 + d1 * F))


def _orth(X: np.ndarray, tol: float = 1e-9) -> np.ndarray:
    U, s, _ = np.linalg.svd(X, full_matrices=False)
    return U[:, s > tol * max(1.0, s[0] if len(s) else 1.0)]


def one_hot(labels: Sequence) -> np.ndarray:
    lv = {v: i for i, v in enumerate(dict.fromkeys(labels))}
    X = np.zeros((len(labels), len(lv)))
    X[np.arange(len(labels)), [lv[v] for v in labels]] = 1
    return X


def sequential_ss(y: np.ndarray, terms: list[tuple[str, Sequence]], noise: np.ndarray | None = None) -> list[dict]:
    """Sequential (type I) sums of squares: each term = one factor-level
    labelling of the observations, entered after the grand mean and all
    earlier terms (an interaction is entered as the combined labels of its
    factors after its marginals, so its increment is the pure interaction).
    In a balanced design this is the classical orthogonal ANOVA, independent
    of order. noise: (R, n) bootstrap deviations of y; each term's noise SS
    is the mean SS the same projection gives those deviations (the part of
    the term expected from item-sampling noise alone)."""
    n = len(y)
    X = np.ones((n, 1))
    Q = _orth(X)
    fit = Q @ (Q.T @ y)
    nfit = None if noise is None else (noise @ Q) @ Q.T
    rows, total = [], float(((y - y.mean()) ** 2).sum())
    for name, labels in terms:
        X = np.hstack([X, one_hot(list(labels))])
        Q2 = _orth(X)
        fit2 = Q2 @ (Q2.T @ y)
        r = {"term": name, "df": Q2.shape[1] - Q.shape[1], "ss": float(((fit2 - fit) ** 2).sum())}
        if noise is not None:
            nfit2 = (noise @ Q2) @ Q2.T
            r["noise_ss"] = float(((nfit2 - nfit) ** 2).sum(axis=1).mean())
            nfit = nfit2
        rows.append(r)
        Q, fit = Q2, fit2
    res = {"term": "residual", "df": n - Q.shape[1], "ss": float(((y - fit) ** 2).sum())}
    if noise is not None:
        res["noise_ss"] = float(((noise - nfit) ** 2).sum(axis=1).mean())
    rows.append(res)
    for r in rows:
        r["ms"] = r["ss"] / r["df"] if r["df"] else math.nan
        r["share"] = r["ss"] / total if total else math.nan
        if noise is not None:
            r["excess"] = r["ss"] - r["noise_ss"]
    return rows


def jaccard(a: set, b: set) -> float:
    u = len(a | b)
    return len(a & b) / u if u else math.nan


def flag_lowest(conf: np.ndarray, n_flag: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of the n_flag lowest confidences, ties at the cut broken at random."""
    if n_flag <= 0:
        return np.zeros(0, int)
    key = np.lexsort((rng.random(len(conf)), conf))
    return key[:n_flag]


def pick_with_ties(A: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Row-wise argmax of A (R, M); nan = no information (-inf), ties broken at random."""
    Z = np.where(np.isnan(A), -np.inf, A) + rng.random(A.shape) * 1e-9
    return Z.argmax(axis=1)


def perfect_matchings(xs: list) -> Iterable[list[tuple]]:
    if not xs:
        yield []
        return
    a = xs[0]
    for i in range(1, len(xs)):
        rest = xs[1:i] + xs[i + 1:]
        for m in perfect_matchings(rest):
            yield [(a, xs[i])] + m


def pct_ci(v: Sequence[float], alpha: float = 0.05) -> tuple[float, float]:
    v = np.asarray([x for x in v if not math.isnan(x)], float)
    if not len(v):
        return math.nan, math.nan
    return float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))


# =========================================================================== cells

@dataclass
class Cell:
    """One (variant, model): per method a confidence / correctness per
    (item, unit slot), nan where the method has no confidence for that unit."""
    variant: str
    model: str
    methods: list[str]
    items: list[str]
    slots: list[str]
    conf: np.ndarray            # (M, I, S)
    correct: np.ndarray         # (M, I, S) 1 / 0 / nan
    run_ids: dict[str, str] = field(default_factory=dict)

    @property
    def bench(self) -> str:
        return BENCH_OF.get(self.variant, self.variant)

    @property
    def ttype(self) -> str:
        return TYPE_OF.get(self.bench, "?")

    def valid(self, mi: int) -> np.ndarray:
        return ~np.isnan(self.conf[mi]) & ~np.isnan(self.correct[mi])

    def flat(self, mi: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(conf, correct, item index) over the method's valid units."""
        v = self.valid(mi)
        ii = np.broadcast_to(np.arange(len(self.items))[:, None], v.shape)
        return self.conf[mi][v], self.correct[mi][v], ii[v]

    def aurocs(self) -> np.ndarray:
        return np.array([auroc(*self.flat(i)[:2]) for i in range(len(self.methods))])

    def accuracy(self, method: str = "verbalized_numeric") -> float:
        mi = self.methods.index(method) if method in self.methods else 0
        return float(np.nanmean(self.correct[mi]))


def make_cell(variant: str, model: str, per_method: dict[str, list[tuple[str, str, float, bool]]],
              run_ids: dict[str, str] | None = None) -> Cell:
    """per_method: method -> [(item_id, unit, conf or nan, correct)]."""
    methods = [m for m in METHODS if m in per_method] + [m for m in per_method if m not in METHODS]
    items = list(dict.fromkeys(u[0] for m in methods for u in per_method[m]))
    slots = sorted({u[1] for m in methods for u in per_method[m]})
    ix, sx = {v: i for i, v in enumerate(items)}, {v: i for i, v in enumerate(slots)}
    conf = np.full((len(methods), len(items), len(slots)), np.nan)
    cor = np.full_like(conf, np.nan)
    for mi, m in enumerate(methods):
        for it, un, c, y in per_method[m]:
            conf[mi, ix[it], sx[un]] = c
            cor[mi, ix[it], sx[un]] = float(y)
    return Cell(variant, model, methods, items, slots, conf, cor, dict(run_ids or {}))


# =========================================================================== loading (read-only)

def load_run_rows(path: Path = RESULTS_DIR / "runs.csv") -> list[dict]:
    from harness.store import _parse
    csv.field_size_limit(2**31 - 1)
    out = []
    with path.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            d = {c: _parse(c, r.get(c, "")) for c in RUN_COLS}
            d["n_requested"], d["n"] = d.pop("n"), d.pop("n_scored")
            d["label_subsampled"] = bool(d["label_subsampled"])
            d["unit"] = d["unit"] or "item"
            d["n_items"] = d["n_items"] or d["n"]
            out.append(d)
    return out


def select_runs(rows: list[dict], methods: Sequence[str] | None = None) -> list[dict]:
    """Matrix 1's run selection, restricted to `methods` (default: the live METHODS list)."""
    methods = METHODS if methods is None else methods
    full = drop_superseded([r for r in rows if not r["label_subsampled"] and r["n_requested"] >= 100])
    return [r for r in pick_runs(full, n_cap=200)
            if r["variant"] in VARIANTS and r["model"] in MODELS and r["method"] in methods]


def discover_methods(rows: list[dict]) -> tuple[list[str], list[dict]]:
    """Which non-core methods the data supports (rule: COVERAGE_MIN above).

    Looks at every method that has selected runs (same selection as select_runs, no method filter), and for each
    non-core one counts, per core model, the share of the 10 explore variants (PAIRED + flips) it has a run on.
    Returns (included extras in a stable order: EXTRA_SHORT order, then alphabetical; coverage table rows)."""
    sel = select_runs(rows, methods=sorted({r["method"] for r in rows}))
    variants = list(PAIRED) + list(FLIP.values())
    have: dict[str, set] = {}
    for r in sel:
        have.setdefault(r["method"], set()).add((r["variant"], MODELS[r["model"]]))
    table, keep = [], []
    for m in sorted(have):
        if m in CORE_METHODS:
            continue
        per_model = {mdl: sum((v, mdl) in have[m] for v in variants) / len(variants) for mdl in CORE_MODELS}
        ok = min(per_model.values()) >= COVERAGE_MIN
        table.append({"method": m, "per_model": per_model, "included": ok, "n_cells": len(have[m])})
        if ok:
            keep.append(m)
    keep.sort(key=lambda m: (list(EXTRA_SHORT).index(m) if m in EXTRA_SHORT else len(EXTRA_SHORT), m))
    return keep, table


def short_label(m: str) -> str:
    return SHORT.get(m) or EXTRA_SHORT.get(m) or "".join(w[0] for w in m.split("_")).upper()


def configure(methods: Sequence[str]) -> None:
    """Set the live method list (in place) and BAL; labels for extras come from EXTRA_SHORT / initials."""
    METHODS[:] = list(methods)
    for m in METHODS:
        SHORT.setdefault(m, short_label(m))
    BAL[:] = list(CORE_METHODS)  # refined by balanced_methods() once the cells exist


def balanced_methods(cells) -> list[str]:
    """The balanced-design method set: the core 10 (always, as before) plus every extra method present in all
    core cells (8 paired benchmarks x 3 core models)."""
    keys = [(v, m) for v in PAIRED for m in CORE_MODELS if (v, m) in cells]
    return [m for m in METHODS if m in CORE_METHODS or all(m in cells[k].methods for k in keys)]


def restrict(c: "Cell", methods: Sequence[str]) -> "Cell":
    """The cell keeping only `methods` (in that order), those it has."""
    ms = [m for m in methods if m in c.methods]
    idx = [c.methods.index(m) for m in ms]
    return Cell(c.variant, c.model, ms, c.items, c.slots, c.conf[idx], c.correct[idx],
                {m: c.run_ids[m] for m in ms if m in c.run_ids})


def load_units(sel: list[dict], path: Path = RESULTS_DIR / "predictions.parquet",
               batch_size: int = 4096) -> dict[str, list[tuple[str, str, float, bool]]]:
    """run_id -> [(item_id, unit, confidence or nan, correct)], streamed in
    batches; only the selected runs' rows are decoded, structured runs
    (unit != item) through their task's own grader (task.units)."""
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    from tasks import get_task
    want = {r["run_id"]: r for r in sel}
    tasks = {}
    out: dict[str, list] = {rid: [] for rid in want}
    pf = pq.ParquetFile(path)
    ids = pa.array(sorted(want), pa.string())
    for batch in pf.iter_batches(batch_size=batch_size,
                                 columns=["run_id", "item_id", "confidence", "correct", "answer", "gold", "extra"]):
        batch = batch.filter(pc.is_in(batch.column("run_id"), value_set=ids))
        if batch.num_rows == 0:
            continue
        cols = {c: batch.column(c).to_pylist() for c in ("run_id", "item_id", "confidence", "correct")}
        struct_rows = [i for i, rid in enumerate(cols["run_id"]) if want[rid]["unit"] != "item"]
        if struct_rows:
            ans, gold, extra = (batch.column(c).to_pylist() for c in ("answer", "gold", "extra"))
        for i, rid in enumerate(cols["run_id"]):
            r = want[rid]
            if r["unit"] == "item":
                c = cols["confidence"][i]
                out[rid].append((cols["item_id"][i], "", math.nan if c is None else float(c), bool(cols["correct"][i])))
                continue
            t = tasks.setdefault(r["task"], get_task(r["task"]))
            rec = {"item_id": cols["item_id"][i], "answer": ans[i], "gold": gold[i],
                   "extra": json.loads(extra[i]) if extra[i] else {}}
            for u in t.units(rec):
                c = u["confidence"]
                out[rid].append((u["item_id"], str(u["unit"]), math.nan if c is None else float(c), bool(u["correct"])))
        del batch
    return out


def build_cells(sel: list[dict], units: dict[str, list], problems: list[str]) -> dict[tuple[str, str], Cell]:
    by: dict[tuple[str, str], dict[str, dict]] = {}
    for r in sel:
        by.setdefault((r["variant"], MODELS[r["model"]]), {})[r["method"]] = r
    cells = {}
    for (v, mdl), runs in sorted(by.items()):
        nval = {m: sum(not math.isnan(u[2]) for u in units[r["run_id"]]) for m, r in runs.items()}
        top = max(nval.values()) if nval else 0
        keep = {}
        for m, r in runs.items():
            if nval[m] < 0.8 * top:
                problems.append(f"{v} / {mdl} / {m}: only {nval[m]} of {top} units scored (partial run "
                                f"{r['run_id']}); dropped from the cell")
                continue
            keep[m] = r
        if len(keep) < 2:
            continue
        cells[(v, mdl)] = make_cell(v, mdl, {m: units[r["run_id"]] for m, r in keep.items()},
                                    {m: r["run_id"] for m, r in keep.items()})
    return cells


# =========================================================================== bootstrap

def bootstrap_aurocs(cells: dict[tuple[str, str], Cell], b: int = B_DEFAULT, seed: int = SEED) -> dict:
    """{cell key: (b, M) AUROCs}: item bootstrap drawn once per benchmark and
    shared by every cell (model, A/B order) of that benchmark, so the noise is
    paired the way the data are (same items)."""
    rng = np.random.default_rng(seed)
    universe: dict[str, list[str]] = {}
    for c in cells.values():
        universe.setdefault(c.bench, [])
        universe[c.bench] = list(dict.fromkeys(universe[c.bench] + c.items))
    counts = {bn: rng.multinomial(len(its), np.full(len(its), 1 / len(its)), size=b).astype(float)
              for bn, its in sorted(universe.items())}
    pos = {bn: {it: i for i, it in enumerate(its)} for bn, its in universe.items()}
    out = {}
    for k, c in cells.items():
        cnt = counts[c.bench][:, [pos[c.bench][it] for it in c.items]]   # (b, I)
        A = np.empty((b, len(c.methods)))
        for mi in range(len(c.methods)):
            conf, y, ii = c.flat(mi)
            A[:, mi] = auroc_batch(_sort_info(conf, y), cnt[:, ii])
        out[k] = A
    return out


# =========================================================================== section 1

def _core_keys(cells, variants=PAIRED, models=CORE_MODELS, methods=None):
    methods = BAL if methods is None else methods
    keys = [(v, m) for v in variants for m in models]
    ok = all(k in cells and all(mm in cells[k].methods for mm in methods) for k in keys)
    return keys if ok else [k for k in keys if k in cells and all(mm in cells[k].methods for mm in methods)]


def long_table(cells, boot, keys, methods=None) -> tuple[list[dict], np.ndarray | None]:
    obs, noise = [], []
    for k in keys:
        c = cells[k]
        au = c.aurocs()
        for mi, m in enumerate(c.methods):
            if methods is not None and m not in methods:
                continue
            obs.append({"method": m, "model": c.model, "bench": c.bench, "variant": c.variant,
                        "type": c.ttype, "auroc": float(au[mi]), "cell": k})
            if boot is not None:
                bb = boot[k][:, mi]
                noise.append(bb - np.nanmean(bb))
    N = None if boot is None else np.nan_to_num(np.array(noise).T)
    return obs, N


def decomposition(obs: list[dict], noise: np.ndarray | None, balanced: bool = True) -> list[dict]:
    y = np.array([o["auroc"] for o in obs])
    g = lambda *ks: [tuple(o[k] for k in ks) for o in obs]  # noqa: E731
    if balanced:
        terms = [("method", g("method")), ("model", g("model")), ("type", g("type")),
                 ("benchmark(type)", g("bench")),
                 ("method×model", g("method", "model")), ("method×type", g("method", "type")),
                 ("model×type", g("model", "type")), ("method×benchmark(type)", g("method", "bench")),
                 ("model×benchmark(type)", g("model", "bench")),
                 ("method×model×type", g("method", "model", "type"))]
    else:
        terms = [("cell (model × variant) means", g("cell")), ("method", g("method")),
                 ("method×model", g("method", "model")), ("method×type", g("method", "type")),
                 ("method×benchmark(type)", g("method", "bench"))]
    rows = sequential_ss(y, terms, noise)
    res = rows[-1]
    for r in rows:
        r["F"] = r["ms"] / res["ms"] if r is not res and res["ms"] > 0 else math.nan
        r["p"] = f_sf(r["F"], r["df"], res["df"]) if r is not res else math.nan
    if balanced:
        rows[-1]["term"] = "residual = method×model×benchmark(type)"
    return rows


def section1(cells, boot) -> tuple[str, dict]:
    keys = _core_keys(cells)
    obs, N = long_table(cells, boot, keys, BAL)
    rows = decomposition(obs, N, balanced=True)
    # flip as a replicate: judging benchmarks, seeded + flip as a 2-level "order" factor
    jk = [(v, m) for b in FLIP for v in (b, FLIP[b]) for m in CORE_MODELS if (v, m) in cells]
    jobs, jN = long_table(cells, boot, jk, BAL)
    for o in jobs:
        o["order"] = "flip" if o["variant"] in FLIP.values() else "seeded"
    yj = np.array([o["auroc"] for o in jobs])
    gj = lambda *ks: [tuple(o[k] for k in ks) for o in jobs]  # noqa: E731
    jrows = sequential_ss(yj, [("method", gj("method")), ("model", gj("model")), ("benchmark", gj("bench")),
                               ("order", gj("order")), ("method×model", gj("method", "model")),
                               ("method×benchmark", gj("method", "bench")),
                               ("model×benchmark", gj("model", "bench")),
                               ("model×order", gj("model", "order")), ("benchmark×order", gj("bench", "order")),
                               ("method×model×benchmark", gj("method", "model", "bench")),
                               ("method×order", gj("method", "order"))], jN)
    # all available cells (unbalanced: gpt-4.1-mini, bfcl_mt, missing methods)
    allk = [k for k in cells if k[0] in TYPE_OF and len(cells[k].methods) >= 5]
    aobs, aN = long_table(cells, boot, allk)
    arows = decomposition(aobs, aN, balanced=False)

    def tab(rs):
        lines = ["| term | df | SS | share of SS | MS | noise SS (bootstrap) | SS − noise | F vs residual | p |",
                 "|---|---|---|---|---|---|---|---|---|"]
        for r in rs:
            lines.append(f"| {r['term']} | {r['df']} | {r['ss']:.3f} | {100 * r['share']:.1f}% | {r['ms']:.4f} | "
                         f"{r.get('noise_ss', math.nan):.3f} | {r.get('excess', math.nan):+.3f} | "
                         f"{_f(r.get('F', math.nan), 2)} | {_p(r.get('p', math.nan))} |")
        return "\n".join(lines)

    d = {r["term"]: r for r in rows}
    mt, mb, res = d["method×type"], d["method×benchmark(type)"], rows[-1]
    steps = [("one global ranking", "method"), ("+ per model", "method×model"), ("+ per task type", "method×type"),
             ("+ per task type × model", "method×model×type"), ("+ per benchmark", "method×benchmark(type)"),
             ("+ per benchmark × model (= the cell itself)", res["term"])]
    meth_ss = sum(d[t]["ss"] for _, t in steps)
    meth_ex = sum(d[t]["excess"] for _, t in steps)
    cum, cum_ex, step_rows = 0.0, 0.0, []
    for lab, t in steps:
        cum += d[t]["ss"]
        cum_ex += d[t]["excess"]
        step_rows.append((lab, t, d[t]["ss"] / meth_ss, cum / meth_ss, d[t]["excess"] / meth_ex, cum_ex / meth_ex,
                          d[t]["ms"], d[t]["noise_ss"] / d[t]["df"]))
    jd = {r["term"]: r for r in jrows}
    sh = lambda t, k="ss": d[t][k] / (meth_ss if k == "ss" else meth_ex)  # noqa: E731
    summary = {
        "n_obs": len(obs), "rows": rows, "jrows": jrows, "arows": arows, "steps": step_rows,
        "share_method": sh("method"), "share_mt": sh("method×type"), "share_mb": sh("method×benchmark(type)"),
        "share_md": sh("method×model"), "share_mdt": sh("method×model×type"), "share_res": sh(res["term"]),
        "ex_method": sh("method", "excess"), "ex_mt": sh("method×type", "excess"),
        "ex_mb": sh("method×benchmark(type)", "excess"), "ex_md": sh("method×model", "excess"),
        "ex_mdt": sh("method×model×type", "excess"), "ex_res": sh(res["term"], "excess"),
        "ms_mt": mt["ms"], "ms_mb": mb["ms"], "ms_res": res["ms"], "noise_ms_mb": mb["noise_ss"] / mb["df"],
        "noise_ms_mt": mt["noise_ss"] / mt["df"], "noise_ms_res": res["noise_ss"] / res["df"],
        "p_mb": mb["p"], "p_mt": mt["p"], "jd": jd, "arows": arows,
        "ms_morder": jd["method×order"]["ms"], "noise_ms_morder": jd["method×order"]["noise_ss"] / jd["method×order"]["df"],
        "ms_mbench_j": jd["method×benchmark"]["ms"],
        "noise_ms_mbench_j": jd["method×benchmark"]["noise_ss"] / jd["method×benchmark"]["df"],
    }
    md = [f"Balanced core: {len(keys)} cells = 8 benchmarks with a same-type partner (seeded order) × 3 DeepInfra "
          f"models, all {len(BAL)} methods ({len(obs)} AUROCs). Factors: method ({len(BAL)}), model (3), task type (4), "
          "benchmark nested in type (2 per type). Sequential sums of squares on one-hot designs; the design is "
          "balanced, so this is the classical orthogonal ANOVA and the order does not matter. With one AUROC per "
          "(method, model, benchmark) the method×model×benchmark(type) interaction is the residual.",
          "",
          "**Noise SS** = the sum of squares the same term picks up from item-sampling noise alone: every run's "
          "AUROC re-computed on paired item-bootstrap resamples (one draw of items per benchmark, shared by all "
          "models and methods), the deviations projected exactly like the data. **SS − noise** is what is left "
          "for real structure (a method-of-moments stand-in for a mixed model; statsmodels is not installed).",
          "", tab(rows), "",
          "**Reading it plainly.** Only the terms that contain *method* bear on which method to use (the others "
          "move every method of a cell up or down together). Their total is the within-cell spread of AUROC "
          "across methods. The table adds them one at a time, as 'what you are allowed to know when you choose "
          "a ranking' (the terms are orthogonal, so the shares add up and the order only changes the reading). "
          "'Noise-corrected' uses SS − noise.", "",
          "| what you know when picking the ranking | term | share of method-related SS | cumulative | "
          "noise-corrected share | cumulative (corrected) | MS | MS from noise alone |",
          "|---|---|---|---|---|---|---|---|"]
    md += [f"| {lab} | {t} | {100 * a:.0f}% | {100 * b:.0f}% | {100 * c:.0f}% | {100 * e:.0f}% | {ms:.4f} | {nm:.4f} |"
           for lab, t, a, b, c, e, ms, nm in step_rows]
    md += ["",
           f"- Knowing the **type** (pooled over models) explains method + method×type = "
           f"{100 * (summary['ex_method'] + summary['ex_mt']):.0f}% of the noise-corrected method variation; "
           f"knowing the **benchmark** instead adds method×benchmark(type) = {100 * summary['ex_mb']:.0f}% more "
           f"(MS {mb['ms']:.4f} vs {summary['noise_ms_mb']:.4f} from noise alone, F test against the residual "
           f"p = {_p(mb['p'])}). Knowing the **model** is worth more than knowing the benchmark: method×model "
           f"{100 * summary['ex_md']:.0f}% and method×model×type {100 * summary['ex_mdt']:.0f}%.",
           f"- The residual (benchmark × model specific) has MS {res['ms']:.4f}, of which "
           f"{summary['noise_ms_res']:.4f} is expected from item noise alone.",
           ""]
    md += [
          "### Seeded vs flipped A/B order as a replicate (judging only)",
          f"rewardbench and mtbench_human, both orders, 3 models, {len(BAL)} methods ({len(jobs)} AUROCs). Order is a factor "
          "crossed with benchmark; method×order and the remaining interactions tell how much the ranking moves "
          "when only the A/B order of the same items changes.", "", tab(jrows), "",
          f"In judging, method×order has MS {summary['ms_morder']:.4f} (noise alone {summary['noise_ms_morder']:.4f}; "
          "the two orders share items, so this noise is small) and method×benchmark has MS "
          f"{summary['ms_mbench_j']:.4f} (noise alone {summary['noise_ms_mbench_j']:.4f}): flipping the A/B order "
          "of the same pairs moves the ranking "
          + ("at least as much as" if summary["ms_morder"] >= summary["ms_mbench_j"] else "less than")
          + " switching benchmark does.", "",
          "### Robustness: all available cells (unbalanced)",
          f"{len(allk)} cells incl. gpt-4.1-mini (7 methods, 6 variants), bfcl_mt and the flip variants; cell means "
          "entered first (so only within-cell method differences remain), then method, method×model, method×type, "
          "method×benchmark(type). Sequential, so each term is 'given the ones above'. Flip variants count as the "
          "same benchmark as their seeded twin.", "", tab(arows)]
    return "\n".join(md), summary


# =========================================================================== section 2

def _pair_stats(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    return kendall_tau_b(a, b), spearman(a, b)


def cell_pairs(cells) -> list[dict]:
    """All cell pairs in categories (a) same type / same model / other
    benchmark, (b) other type / same model, (c) same benchmark / other model
    (seeded orders only), (d) seeded vs flip, same model."""
    seeded = [k for k in cells if k[0] in TYPE_OF]
    out = []
    for k1, k2 in itertools.combinations(sorted(seeded), 2):
        c1, c2 = cells[k1], cells[k2]
        if c1.model == c2.model:
            cat = "a" if c1.ttype == c2.ttype else "b"
        elif c1.bench == c2.bench:
            cat = "c"
        else:
            continue
        out.append({"cat": cat, "k1": k1, "k2": k2})
    for b, f in FLIP.items():
        for m in MODELS.values():
            if (b, m) in cells and (f, m) in cells:
                out.append({"cat": "d", "k1": (b, m), "k2": (f, m)})
    return out


def _common(c1: Cell, c2: Cell) -> tuple[list[int], list[int], list[str]]:
    ms = [m for m in c1.methods if m in c2.methods]
    return [c1.methods.index(m) for m in ms], [c2.methods.index(m) for m in ms], ms


def half_split_agreement(cells, pairs: list[dict], b: int = 200, seed: int = SEED) -> dict:
    """Ranking agreement at n/2 with disjoint items: per split, each
    benchmark's items are halved; a cell vs itself = half 1 vs half 2 (the
    replicate ceiling), a pair = cell 1 on one half vs cell 2 on the other."""
    rng = np.random.default_rng(seed)
    universe: dict[str, list[str]] = {}
    for c in cells.values():
        universe[c.bench] = list(dict.fromkeys(universe.get(c.bench, []) + c.items))
    H = {}
    for bn, its in sorted(universe.items()):
        h = np.zeros((b, len(its)))
        idx = np.argsort(rng.random((b, len(its))), axis=1)[:, : len(its) // 2]
        np.put_along_axis(h, idx, 1.0, axis=1)
        H[bn] = h
    pos = {bn: {it: i for i, it in enumerate(its)} for bn, its in universe.items()}
    need = {p["k1"] for p in pairs} | {p["k2"] for p in pairs}
    A1, A2 = {}, {}
    for k in need:
        c = cells[k]
        h = H[c.bench][:, [pos[c.bench][it] for it in c.items]]
        cols1, cols2 = [], []
        for mi in range(len(c.methods)):
            conf, y, ii = c.flat(mi)
            info = _sort_info(conf, y)
            cols1.append(auroc_batch(info, h[:, ii]))
            cols2.append(auroc_batch(info, 1 - h[:, ii]))
        A1[k], A2[k] = np.column_stack(cols1), np.column_stack(cols2)
    cats = ("same", "a", "b", "c", "d")
    vals: dict[str, list[float]] = {c: [] for c in cats}
    win: dict[str, list[float]] = {c: [] for c in cats}
    reg: dict[str, list[float]] = {c: [] for c in cats}

    def compare(X: np.ndarray, Y: np.ndarray) -> tuple[float, float, float]:
        """(tau, same winner, regret on Y of X's winner) per row, averaged."""
        t = np.nanmean([kendall_tau_b(X[r], Y[r]) for r in range(b)])
        Xn, Yn = np.where(np.isnan(X), -np.inf, X), np.where(np.isnan(Y), -np.inf, Y)
        wx, wy = Xn.argmax(axis=1), Yn.argmax(axis=1)
        rg = Yn.max(axis=1) - Yn[np.arange(b), wx]
        return float(t), float((wx == wy).mean()), float(np.nanmean(np.where(np.isfinite(rg), rg, np.nan)))

    for k in need:
        t, w, g = compare(A1[k], A2[k])
        vals["same"].append(t), win["same"].append(w), reg["same"].append(g)
    for p in pairs:
        i1, i2, _ = _common(cells[p["k1"]], cells[p["k2"]])
        r1 = compare(A1[p["k1"]][:, i1], A2[p["k2"]][:, i2])
        r2 = compare(A1[p["k2"]][:, i2], A2[p["k1"]][:, i1])
        vals[p["cat"]].append((r1[0] + r2[0]) / 2)
        win[p["cat"]].append((r1[1] + r2[1]) / 2)
        reg[p["cat"]].append((r1[2] + r2[2]) / 2)
    m = lambda d: {c: float(np.nanmean(v)) if v else math.nan for c, v in d.items()}  # noqa: E731
    return {"tau": m(vals), "same_winner": m(win), "regret": m(reg), "n": {c: len(v) for c, v in vals.items()}}


CAT_LABEL = {"a": "(a) same type, same model, other benchmark", "b": "(b) other type, same model",
             "c": "(c) same benchmark, other model", "d": "(d) seeded vs flipped order, same model"}


def section2(cells, boot, b_split: int = 200, seed: int = SEED) -> tuple[str, dict, list[dict]]:
    au = {k: c.aurocs() for k, c in cells.items()}
    pairs = [p for p in cell_pairs(cells) if len(_common(cells[p["k1"]], cells[p["k2"]])[2]) >= MIN_COMMON]
    for p in pairs:
        i1, i2, ms = _common(cells[p["k1"]], cells[p["k2"]])
        p["n_methods"] = len(ms)
        p["tau"], p["rho"] = _pair_stats(au[p["k1"]][i1], au[p["k2"]][i2])
        w1 = ms[int(np.nanargmax(au[p["k1"]][i1]))]
        w2 = ms[int(np.nanargmax(au[p["k2"]][i2]))]
        p["same_winner"] = w1 == w2
        a2 = au[p["k2"]][i2]
        a1 = au[p["k1"]][i1]
        p["transfer_regret"] = float(np.nanmax(a2) - a2[ms.index(w1)] + np.nanmax(a1) - a1[ms.index(w2)]) / 2
        p["core"] = p["k1"][1] in CORE_MODELS and p["k2"][1] in CORE_MODELS
    B = next(iter(boot.values())).shape[0]
    cats = ["a", "b", "c", "d"]

    def means(sub, vals_of):
        return {c: float(np.nanmean([vals_of(p) for p in sub if p["cat"] == c])) for c in cats}

    stats = {}
    for scope, sub in (("all", pairs), ("core", [p for p in pairs if p["core"]])):
        obs_tau = means(sub, lambda p: p["tau"])
        obs_rho = means(sub, lambda p: p["rho"])
        bt = np.full((B, 4), np.nan)
        br = np.full((B, 4), np.nan)
        for bi in range(B):
            vals = {c: ([], []) for c in cats}
            for p in sub:
                i1, i2, _ = _common(cells[p["k1"]], cells[p["k2"]])
                t, r = _pair_stats(boot[p["k1"]][bi, i1], boot[p["k2"]][bi, i2])
                vals[p["cat"]][0].append(t)
                vals[p["cat"]][1].append(r)
            bt[bi] = [np.nanmean(vals[c][0]) if vals[c][0] else np.nan for c in cats]
            br[bi] = [np.nanmean(vals[c][1]) if vals[c][1] else np.nan for c in cats]
        # pair-level bootstrap (resample pairs within category): between-pair heterogeneity
        rng = np.random.default_rng(seed)
        pb = {}
        for c in cats:
            v = np.array([p["tau"] for p in sub if p["cat"] == c])
            v = v[~np.isnan(v)]
            pb[c] = pct_ci([rng.choice(v, len(v)).mean() for _ in range(B)]) if len(v) else (math.nan, math.nan)
        va = np.array([p["tau"] for p in sub if p["cat"] == "a"])
        vb = np.array([p["tau"] for p in sub if p["cat"] == "b"])
        diff_pair = pct_ci([rng.choice(va, len(va)).mean() - rng.choice(vb, len(vb)).mean() for _ in range(B)])
        stats[scope] = {
            "n": {c: sum(p["cat"] == c for p in sub) for c in cats}, "tau": obs_tau, "rho": obs_rho,
            "tau_ci_item": {c: pct_ci(bt[:, i]) for i, c in enumerate(cats)},
            "rho_ci_item": {c: pct_ci(br[:, i]) for i, c in enumerate(cats)},
            "tau_ci_pair": pb,
            "diff_ab_item": (obs_tau["a"] - obs_tau["b"], pct_ci(bt[:, 0] - bt[:, 1])),
            "diff_ab_pair": diff_pair,
            "same_winner": means(sub, lambda p: float(p["same_winner"])),
            "transfer_regret": means(sub, lambda p: p["transfer_regret"]),
        }
    # exact permutation over the 105 ways to pair the 8 benchmarks into 4 "types" (core models)
    taus = {}
    for p in pairs:
        if p["cat"] in "ab" and p["core"] and p["k1"][0] in PAIRED and p["k2"][0] in PAIRED:
            taus.setdefault(frozenset((p["k1"][0], p["k2"][0])), []).append(p["tau"])
    true = {frozenset(bs) for t, bs in TYPES.items() if len(bs) == 2}
    perm = []
    for mt in perfect_matchings(list(PAIRED)):
        perm.append((np.mean([np.nanmean(taus[frozenset(pp)]) for pp in mt]), {frozenset(pp) for pp in mt} == true))
    vals = np.array([v for v, _ in perm])
    tv = [v for v, t in perm if t][0]
    perm_p = float((vals >= tv - 1e-12).mean())
    stats["perm"] = {"true": float(tv), "p": perm_p, "n": len(perm), "min": float(vals.min()), "max": float(vals.max()),
                     "rank": int((vals > tv + 1e-12).sum()) + 1}
    stats["half"] = half_split_agreement(cells, [p for p in pairs if p["core"]], b_split, seed + 1)
    pair_tau = {}
    for t, bs in TYPES.items():
        if len(bs) == 2:
            pair_tau[t] = taus.get(frozenset(bs), [])
    stats["pair_tau"] = pair_tau

    lines = []
    for scope, title in (("core", "3 DeepInfra models"), ("all", "all models incl. gpt-4.1-mini (where present)")):
        s = stats[scope]
        lines += [f"**{title}**", "",
                  "| comparison | pairs | mean Kendall τ-b | 95% CI (item bootstrap) | 95% CI (resample pairs) | "
                  "mean Spearman ρ | 95% CI (item) | same winner | winner-transfer regret |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for c in cats:
            lines.append(f"| {CAT_LABEL[c]} | {s['n'][c]} | {s['tau'][c]:.2f} | {_ci(s['tau_ci_item'][c])} | "
                         f"{_ci(s['tau_ci_pair'][c])} | {s['rho'][c]:.2f} | {_ci(s['rho_ci_item'][c])} | "
                         f"{100 * s['same_winner'][c]:.0f}% | {s['transfer_regret'][c]:.3f} |")
        d, ci = s["diff_ab_item"]
        lines += ["", f"(a) − (b): Δτ = {d:+.2f}, item-bootstrap CI {_ci(ci)}, pair-resampling CI "
                      f"{_ci(s['diff_ab_pair'])}.", ""]
    pm = stats["perm"]
    lines += [
        "Winner-transfer regret = AUROC lost by using the other cell's best method (averaged both ways).",
        "",
        f"**Is the real type pairing special?** Over all {pm['n']} ways to pair the 8 benchmarks into 4 'types', "
        f"the real pairing's mean within-pair τ (3 core models) is {pm['true']:.2f}, rank {pm['rank']} of {pm['n']} "
        f"(range {pm['min']:.2f} to {pm['max']:.2f}; exact permutation p = {pm['p']:.2f}). Per type: "
        + ", ".join(f"{t} τ = {', '.join(f'{x:.2f}' for x in v)}" for t, v in pair_tau.items()) + " (one per model).",
        "",
        "",
        f"**Noise ceiling, at matched sample size.** Each benchmark's items are split at random into two halves "
        f"({b_split} splits). Every cell is scored on each half; a pair of cells is compared as cell 1 on one "
        "half vs cell 2 on the other (both ways, averaged), so no comparison shares items. 'Same cell' (split-half "
        "τ of one cell with itself) is the agreement two replicate runs with *no* real difference would show at "
        "n/2; the categories below it are directly comparable to it (all at n/2, 3 core models).", "",
        "| comparison | cells / pairs | mean τ at n/2 | share of the same-cell ceiling | same winner | "
        "winner-transfer regret |", "|---|---|---|---|---|---|"]
    hs = stats["half"]
    for c in ["same", *cats]:
        lab = "same cell, two disjoint halves (ceiling)" if c == "same" else CAT_LABEL[c]
        lines.append(f"| {lab} | {hs['n'][c]} | {hs['tau'][c]:.2f} | {hs['tau'][c] / hs['tau']['same']:.2f} | "
                     f"{100 * hs['same_winner'][c]:.0f}% | {hs['regret'][c]:.3f} |")
    lines += [
        "",
        "Item-bootstrap CIs add resampling noise on top of the observed noise, so their centres sit a little "
        "below the observed means; they show measurement uncertainty only. The pair-resampling CIs reflect "
        "spread between pairs but treat pairs as independent (they are not: pairs share cells).",
    ]
    return "\n".join(lines), stats, pairs


# =========================================================================== section 3

def label_budget(cell: Cell, ks: Sequence[int] = KS, b: int = B_DEFAULT, seed: int = SEED,
                 defaults: dict[str, str | None] | None = None) -> list[dict]:
    """Pick the method with the best AUROC on k labelled items (sampled
    without replacement, b times); regret on the full cell."""
    rng = np.random.default_rng(seed)
    full = cell.aurocs()
    best = float(np.nanmax(full))
    infos = [_sort_info(*cell.flat(mi)[:2]) for mi in range(len(cell.methods))]
    iis = [cell.flat(mi)[2] for mi in range(len(cell.methods))]
    nI = len(cell.items)
    out = []
    for k in ks:
        if k >= nI:
            continue
        sel = np.zeros((b, nI))
        idx = np.argsort(rng.random((b, nI)), axis=1)[:, :k]
        np.put_along_axis(sel, idx, 1.0, axis=1)
        A = np.column_stack([auroc_batch(infos[mi], sel[:, iis[mi]]) for mi in range(len(cell.methods))])
        pick = pick_with_ties(A, rng)
        reg = best - full[pick]
        # held-out: the pick and every default scored on the items NOT in the draw
        R = np.column_stack([auroc_batch(infos[mi], 1 - sel[:, iis[mi]]) for mi in range(len(cell.methods))])
        rbest = np.max(np.where(np.isnan(R), -np.inf, R), axis=1)
        rbest = np.where(np.isfinite(rbest), rbest, np.nan)
        ho = {"pick": rbest - R[np.arange(b), pick]}
        for name, m in (defaults or {}).items():
            if m is not None and m in cell.methods:
                ho[name] = rbest - R[:, cell.methods.index(m)]
        out.append({"k": k, "regret_mean": float(reg.mean()), "regret_median": float(np.median(reg)),
                    "p_ok": float((reg <= TOL + 1e-12).mean()), "p_best": float((reg <= 1e-12).mean()),
                    "p_noinfo": float(np.isnan(A).all(axis=1).mean()),
                    **{f"heldout_{n}": float(np.nanmean(v)) for n, v in ho.items()},
                    **{f"heldout_ok_{n}": float(np.nanmean(v <= TOL + 1e-12)) for n, v in ho.items()}})
    for name, m in (defaults or {}).items():
        if m is not None and m in cell.methods:
            reg = best - full[cell.methods.index(m)]
            out.append({"k": name, "regret_mean": float(reg), "regret_median": float(reg),
                        "p_ok": float(reg <= TOL + 1e-12), "p_best": float(reg <= 1e-12), "p_noinfo": 0.0})
    return out


def _partner(cell_key, cells):
    v, m = cell_key
    b = BENCH_OF[v]
    t = TYPE_OF[b]
    if len(TYPES[t]) != 2:
        return None
    ob = [x for x in TYPES[t] if x != b][0]
    ov = FLIP[ob] if v in FLIP.values() else ob
    return (ov, m) if (ov, m) in cells else None


def section3(cells, b: int = B_DEFAULT, seed: int = SEED) -> tuple[str, dict, list[dict]]:
    keys = [(v, m) for v in VARIANTS for m in CORE_MODELS
            if (v, m) in cells and all(x in cells[(v, m)].methods for x in BAL) and _partner((v, m), cells)]
    bal_cells = {k: restrict(cells[k], BAL) for k in keys}
    bal_cells.update({_partner(k, cells): restrict(cells[_partner(k, cells)], BAL) for k in keys})
    rows = []
    for i, k in enumerate(keys):
        c = bal_cells[k]
        pk = _partner(k, cells)
        other = None
        if pk:
            pa = bal_cells[pk].aurocs()
            common = [m for m in bal_cells[pk].methods if m in c.methods]
            other = max(common, key=lambda m: pa[bal_cells[pk].methods.index(m)])
        res = label_budget(c, b=b, seed=seed + i, defaults={"always single_call": "single_call",
                                                              "always token_logprobs": "token_logprobs",
                                                              "always self_consistency": "self_consistency",
                                                              "other benchmark's winner": other})
        for r in res:
            rows.append({"variant": k[0], "model": k[1], **r})
    order = [*KS, "always single_call", "always token_logprobs", "always self_consistency", "other benchmark's winner"]
    agg = {}
    for o in order:
        rs = [r for r in rows if r["k"] == o]
        if rs:
            agg[o] = {"n": len(rs), "regret_mean": float(np.mean([r["regret_mean"] for r in rs])),
                      "regret_median": float(np.median([r["regret_median"] for r in rs])),
                      "p_ok": float(np.mean([r["p_ok"] for r in rs])), "p_best": float(np.mean([r["p_best"] for r in rs])),
                      "p_noinfo": float(np.mean([r["p_noinfo"] for r in rs]))}
    lines = [f"{len(keys)} cells (3 DeepInfra models × 10 variants: 8 benchmarks + 2 flipped orders; all {len(BAL)} methods). "
             f"For each k, {b} seeded draws of k items without replacement (all of an item's units come with it); "
             "pick the method with the best AUROC on the draw (ties and one-class draws broken at random); "
             "regret = full-cell best AUROC − the pick's full-cell AUROC. P(regret ≤ 0.02) and P(pick = best) are "
             "averaged over draws and cells. Fixed defaults use no labels.", "",
             "| rule | cells | mean regret | median regret | P(regret ≤ 0.02) | P(pick = best) | P(draw has one class) |",
             "|---|---|---|---|---|---|---|"]
    for o, a in agg.items():
        lab = f"pick on k = {o} labelled items" if isinstance(o, int) else o
        lines.append(f"| {lab} | {a['n']} | {a['regret_mean']:.3f} | {a['regret_median']:.3f} | "
                     f"{100 * a['p_ok']:.0f}% | {100 * a['p_best']:.0f}% | {100 * a['p_noinfo']:.1f}% |")
    # per type
    lines += ["", "Mean regret by task type:", "",
              "| rule | " + " | ".join(t for t in TYPES if t != "tool") + " |", "|---|" + "---|" * 4]
    by_type = {}
    for o in order:
        cells_t = []
        for t in [t for t in TYPES if t != "tool"]:
            rs = [r["regret_mean"] for r in rows if r["k"] == o and TYPE_OF[BENCH_OF[r["variant"]]] == t]
            by_type[(o, t)] = float(np.mean(rs)) if rs else math.nan
            cells_t.append(f"{np.mean(rs):.3f}" if rs else "—")
        lab = f"k = {o}" if isinstance(o, int) else o
        lines.append(f"| {lab} | " + " | ".join(cells_t) + " |")
    # held-out version: the full-cell regret above lets the k labelled items count twice (they are part of
    # the cell the regret is measured on); here everything is scored on the remaining n − k items only.
    names = ["pick", "always single_call", "always token_logprobs", "always self_consistency", OTHER]
    ho = {}
    for k in KS:
        rs = [r for r in rows if r["k"] == k]
        for nm in names:
            v = [r.get(f"heldout_{nm}") for r in rs if r.get(f"heldout_{nm}") is not None]
            ok = [r.get(f"heldout_ok_{nm}") for r in rs if r.get(f"heldout_ok_{nm}") is not None]
            ho[(k, nm)] = (float(np.mean(v)), float(np.mean(ok))) if v else (math.nan, math.nan)
    lines += ["", "**Held-out check.** Same draws, but the pick and every fixed default are scored on the n − k items "
                  "that were *not* labelled, against the best method on those same items (that oracle is itself a "
                  "noisy max, so all regrets here are inflated by the same amount; compare rows within a column). "
                  "Mean regret / P(regret ≤ 0.02):", "",
              "| rule | " + " | ".join(f"k = {k} (rest n − {k})" for k in KS) + " |", "|---|" + "---|" * len(KS)]
    for nm in names:
        lab = "pick on the k labelled items" if nm == "pick" else nm
        lines.append(f"| {lab} | " + " | ".join(f"{ho[(k, nm)][0]:.3f} / {100 * ho[(k, nm)][1]:.0f}%" for k in KS) + " |")
    agg["heldout"] = ho
    agg["by_type"] = by_type
    return "\n".join(lines), agg, rows


# =========================================================================== section 4

def section4(cells, pairs) -> tuple[str, dict]:
    au = {k: c.aurocs() for k, c in cells.items()}
    winners = {k: c.methods[int(np.nanargmax(au[k]))] for k, c in cells.items()}
    bench = [b for b in TYPE_OF]
    models = list(MODELS.values())
    lines = ["**Winner per cell** (seeded order; † = cell lacks some methods; gap = best − runner-up AUROC):", "",
             "| benchmark | type | " + " | ".join(models) + " |", "|---|---|" + "---|" * len(models)]
    for bn in bench:
        row = []
        for m in models:
            k = (bn, m)
            if k not in cells:
                row.append("—")
                continue
            a = np.sort(au[k][~np.isnan(au[k])])[::-1]
            row.append(f"{SHORT[winners[k]]} {a[0]:.2f} (+{a[0] - a[1]:.2f})" + ("†" if not all(x in cells[k].methods for x in BAL) else ""))
        lines.append(f"| {bn} | {TYPE_OF[bn]} | " + " | ".join(row) + " |")
    # winner stability: distinct winners across models (per benchmark) vs across benchmarks of a type (per model)
    across_models = [len({winners[(bn, m)] for m in CORE_MODELS}) for bn in PAIRED]
    across_bench = [len({winners[(b, m)] for b in TYPES[t]}) for t in TYPES if len(TYPES[t]) == 2 for m in CORE_MODELS]
    # method x model: mean within-cell centred AUROC over the 8 paired benchmarks
    eff = {m: {} for m in METHODS}
    for mdl in models:
        for m in METHODS:
            v = []
            for bn in PAIRED:
                k = (bn, mdl)
                if k in cells and m in cells[k].methods:
                    a = au[k]
                    v.append(a[cells[k].methods.index(m)] - np.nanmean(a))
            eff[m][mdl] = (float(np.mean(v)), float(np.std(v, ddof=1) / math.sqrt(len(v))) if len(v) > 1 else math.nan,
                           len(v)) if v else None
    lines += ["", f"Distinct winners among the 3 core models, per benchmark: mean {np.mean(across_models):.2f} "
                  f"(of max 3; {sum(x == 1 for x in across_models)}/8 benchmarks have one winner for all models). "
                  f"Distinct winners between the 2 benchmarks of a type, per model: mean {np.mean(across_bench):.2f} "
                  f"(of max 2; {sum(x == 1 for x in across_bench)}/12 type×model combos agree).", "",
              "**Method × model**: AUROC minus the cell's mean over its methods, averaged over the 8 paired benchmarks "
              "(± 1 s.e. over benchmarks; gpt-4.1-mini has only 5 of them — banking77, clinc150, sroie, "
              "humanevalplus, rewardbench — and ≤ 7 methods, so its column is centred on fewer methods).", "",
              "| method | " + " | ".join(models) + " | 8B − mean(70B, 235B) |", "|---|" + "---|" * (len(models) + 1)]
    for m in METHODS:
        row = []
        for mdl in models:
            e = eff[m][mdl]
            row.append("—" if e is None else f"{e[0]:+.3f} ± {e[1]:.3f}" + (f" (n={e[2]})" if e[2] != 8 else ""))
        e8, e70, e235 = (eff[m][x] for x in CORE_MODELS)
        dd = e8[0] - (e70[0] + e235[0]) / 2 if e8 and e70 and e235 else math.nan
        lines.append(f"| {m} | " + " | ".join(row) + f" | {dd:+.3f} |")
    # how often each method is at / near the top (24 balanced core cells)
    core = _core_keys(cells)
    aub = {k: restrict(cells[k], BAL).aurocs() for k in core}
    lines += ["", f"**How often each method is at or near the top** ({len(core)} core cells: 8 paired benchmarks × 3 "
                  f"DeepInfra models, all {len(BAL)} methods; rank 1 = best AUROC):", "",
              "| method | mean rank | best | within 0.02 of best | top 3 | worst rank | " +
              " | ".join(f"mean rank {m}" for m in CORE_MODELS) + " |", "|---|---|---|---|---|---|" + "---|" * 3]
    near = {}
    for m in BAL:
        ranks, best, nr, top3, by_m = [], 0, 0, 0, {x: [] for x in CORE_MODELS}
        for k in core:
            a = aub[k]
            i = BAL.index(m)
            rk = 1 + int((a > a[i] + 1e-12).sum())
            ranks.append(rk)
            by_m[k[1]].append(rk)
            best += rk == 1
            nr += a[i] >= np.nanmax(a) - TOL - 1e-12
            top3 += rk <= 3
        near[m] = {"mean_rank": float(np.mean(ranks)), "best": best, "near": nr, "top3": top3, "worst": max(ranks),
                   "by_model": {x: float(np.mean(v)) for x, v in by_m.items()}}
        lines.append(f"| {m} | {np.mean(ranks):.1f} | {best} | {nr} | {top3} | {max(ranks)} | " +
                     " | ".join(f"{np.mean(by_m[x]):.1f}" for x in CORE_MODELS) + " |")
    # SC vs TL by model and benchmark
    lines += ["", "**self_consistency − token_logprobs AUROC** per benchmark and model:", "",
              "| benchmark | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
    for bn in bench:
        row = []
        for mdl in models:
            k = (bn, mdl)
            if k in cells and {"self_consistency", "token_logprobs"} <= set(cells[k].methods):
                a = au[k]
                row.append(f"{a[cells[k].methods.index('self_consistency')] - a[cells[k].methods.index('token_logprobs')]:+.3f}")
            else:
                row.append("—")
        lines.append(f"| {bn} | " + " | ".join(row) + " |")
    return "\n".join(lines), {"winners": winners, "eff": eff, "across_models": across_models,
                               "across_bench": across_bench, "near": near, "n_core": len(core)}


# =========================================================================== section 5

def section5(cells, seed: int = SEED, n_perm: int = 200) -> tuple[str, dict]:
    au = {k: c.aurocs() for k, c in cells.items()}
    keys = [k for k in cells if len(cells[k].methods) >= 7]
    rows = []
    for k in keys:
        c, a = cells[k], au[k]
        err = 1 - c.accuracy()
        s = np.sort(a[~np.isnan(a)])[::-1]
        g = lambda m: a[c.methods.index(m)] if m in c.methods else math.nan  # noqa: E731
        rows.append({"key": k, "err": err, "winner": c.methods[int(np.nanargmax(a))], "best": s[0],
                     "gap_runner": s[0] - s[1], "gap_median": s[0] - float(np.median(s)), "spread": float(np.std(s)),
                     "gap_S1": s[0] - g("single_call"), "gap_TL": s[0] - g("token_logprobs"),
                     "gap_SC": s[0] - g("self_consistency"), "model": k[1]})
    E = np.array([r["err"] for r in rows])
    lines = [f"**Across cells** ({len(rows)} cells with ≥ 7 methods, all models, seeded and flipped). Error rate = "
             "1 − verbalized_numeric's accuracy (the shared answer). Spearman ρ with the error rate, pooled and "
             "within model (mean of the per-model ρ over the 3 core models, ~12 cells each: error rate is strongly "
             "tied to model size, so the pooled ρ partly measures 'small model'). gap_X = best AUROC − X's.", "",
             "| quantity | pooled ρ with error rate | mean within-model ρ | mean |", "|---|---|---|---|"]

    def within(xs_, ys_, models_):
        rs_ = []
        for mdl in CORE_MODELS:
            ii = [i for i, m_ in enumerate(models_) if m_ == mdl and not math.isnan(ys_[i])]
            if len(ii) > 4:
                rs_.append(spearman([xs_[i] for i in ii], [ys_[i] for i in ii]))
        return float(np.mean(rs_)) if rs_ else math.nan

    corr, corr_w = {}, {}
    mods = [r["model"] for r in rows]
    for q in ("best", "gap_runner", "gap_median", "spread", "gap_S1", "gap_TL", "gap_SC"):
        v = np.array([r[q] for r in rows])
        ok = ~np.isnan(v)
        corr[q] = spearman(E[ok], v[ok])
        corr_w[q] = within(list(E), list(v), mods)
        lines.append(f"| {q} | {corr[q]:+.2f} (n={ok.sum()}) | {corr_w[q]:+.2f} | {np.nanmean(v):.3f} |")
    # per-method centred AUROC vs error rate
    lines += ["", "Per method, ρ(error rate, AUROC − cell mean):", "", "| method | pooled ρ | within-model ρ | n |",
              "|---|---|---|---|"]
    mcorr, mcorr_w = {}, {}
    for m in METHODS:
        xs, ys, ms_ = [], [], []
        for r in rows:
            c = cells[r["key"]]
            if m in c.methods:
                a = au[r["key"]]
                xs.append(r["err"])
                ys.append(a[c.methods.index(m)] - np.nanmean(a))
                ms_.append(r["model"])
        mcorr[m] = spearman(xs, ys) if len(xs) > 3 else math.nan
        mcorr_w[m] = within(xs, ys, ms_)
        lines.append(f"| {m} | {mcorr[m]:+.2f} | {mcorr_w[m]:+.2f} | {len(xs)} |")
    # winners by error tertile
    q1, q2 = np.quantile(E, [1 / 3, 2 / 3])
    lines += ["", f"Winners by error-rate tertile (cut at {q1:.2f}, {q2:.2f}):", "",
              "| tertile | cells | winners |", "|---|---|---|"]
    for lab, lo, hi in (("low error", -1, q1), ("mid", q1, q2), ("high error", q2, 2)):
        ws = [r["winner"] for r in rows if lo < r["err"] <= hi]
        cnt = sorted({w: ws.count(w) for w in ws}.items(), key=lambda x: -x[1])
        lines.append(f"| {lab} | {len(ws)} | " + ", ".join(f"{SHORT[w]} {n}" for w, n in cnt) + " |")

    # within benchmark: difficulty = other models' mean correctness on the unit
    rng = np.random.default_rng(seed)
    wrows = []
    for k in [k for k in keys if k[1] in CORE_MODELS or k[1] == "gpt-4.1-mini"]:
        c = cells[k]
        others = [cells[(k[0], m)] for m in MODELS.values() if m != k[1] and (k[0], m) in cells]
        if not others:
            continue
        ix = {it: i for i, it in enumerate(c.items)}
        sx = {s: i for i, s in enumerate(c.slots)}
        tot = np.zeros((len(c.items), len(c.slots)))
        cnt = np.zeros_like(tot)
        for o in others:
            for ii, it in enumerate(o.items):
                if it not in ix:
                    continue
                for si, sl in enumerate(o.slots):
                    if sl not in sx:
                        continue
                    v = o.correct[:, ii, si]
                    v = v[~np.isnan(v)]
                    tot[ix[it], sx[sl]] += v.sum()
                    cnt[ix[it], sx[sl]] += len(v)
        with np.errstate(invalid="ignore"):
            diff = 1 - tot / np.where(cnt > 0, cnt, np.nan)   # others' error share on the unit
        finite = diff[~np.isnan(diff)]
        if len(finite) < 30:
            continue
        cuts = np.quantile(finite, [1 / 3, 2 / 3])
        if cuts[0] == cuts[1]:  # heavy ties: two bins (others all right vs not)
            bins = np.where(np.isnan(diff), -1, (diff > cuts[0]).astype(int) * 2)
        else:
            bins = np.where(np.isnan(diff), -1, np.digitize(diff, cuts, right=True))
        A = np.full((3, len(c.methods)), np.nan)
        for bi in range(3):
            for mi in range(len(c.methods)):
                v = c.valid(mi) & (bins == bi)
                y = c.correct[mi][v]
                if y.sum() >= MIN_CLASS and (1 - y).sum() >= MIN_CLASS:
                    A[bi, mi] = auroc(c.conf[mi][v], y)
        full = au[k]
        rec = {"key": k, "A": A, "full": full, "sizes": [(bins == bi).sum() for bi in range(3)]}
        ok = [bi for bi in range(3) if (~np.isnan(A[bi])).sum() >= MIN_COMMON]
        rec["tau_bin_full"] = {bi: kendall_tau_b(A[bi][~np.isnan(A[bi])], full[~np.isnan(A[bi])]) for bi in ok}
        pair = [bi for bi in (0, 2) if bi in ok] if 0 in ok and 2 in ok else ([0, 1] if 0 in ok and 1 in ok else
                                                                               ([1, 2] if 1 in ok and 2 in ok else []))
        if pair:
            m_ok = ~np.isnan(A[pair[0]]) & ~np.isnan(A[pair[1]])
            rec["tau_easy_hard"] = kendall_tau_b(A[pair[0]][m_ok], A[pair[1]][m_ok]) if m_ok.sum() >= MIN_COMMON else math.nan
            rec["pair"] = pair
            # null: random bins with the same number of (reference-answer) errors and corrects as the real
            # easy / hard bins, so the null bins are as unbalanced (and as noisy) as the real ones
            ref = c.methods.index("verbalized_numeric") if "verbalized_numeric" in c.methods else 0
            yref = c.correct[ref].ravel()
            flatb = bins.ravel()
            null, gnull = [], []
            strata = [np.flatnonzero(((flatb == pair[0]) | (flatb == pair[1])) & (yref == s)) for s in (0, 1)]
            sizes = [[int(((flatb == bi) & (yref == s)).sum()) for bi in pair] for s in (0, 1)]
            rest_units = [np.flatnonzero(((flatb == bi)) & np.isnan(yref)) for bi in pair]
            for _ in range(n_perm):
                fake = np.full(bins.size, -1)
                for s in (0, 1):
                    perm = rng.permutation(strata[s])
                    fake[perm[: sizes[s][0]]] = 0
                    fake[perm[sizes[s][0]:]] = 1
                for j in (0, 1):
                    fake[rest_units[j]] = j
                fake = fake.reshape(bins.shape)
                AA = np.full((2, len(c.methods)), np.nan)
                for j in range(2):
                    for mi in range(len(c.methods)):
                        v = c.valid(mi) & (fake == j)
                        y = c.correct[mi][v]
                        if y.sum() >= MIN_CLASS and (1 - y).sum() >= MIN_CLASS:
                            AA[j, mi] = auroc(c.conf[mi][v], y)
                mm = ~np.isnan(AA[0]) & ~np.isnan(AA[1])
                null.append(kendall_tau_b(AA[0][mm], AA[1][mm]) if mm.sum() >= MIN_COMMON else math.nan)
                gnull.append((AA[1] - np.nanmean(AA[1])) - (AA[0] - np.nanmean(AA[0])))
            rec["tau_null"] = float(np.nanmean(null))
            rec["gain_null"] = np.array(gnull)   # (n_perm, M)
            rec["win_easy"] = c.methods[int(np.nanargmax(A[pair[0]]))]
            rec["win_hard"] = c.methods[int(np.nanargmax(A[pair[1]]))]
            rec["mean_easy"] = {m: A[pair[0], i] for i, m in enumerate(c.methods)}
            rec["mean_hard"] = {m: A[pair[1], i] for i, m in enumerate(c.methods)}
        wrows.append(rec)
    usable = [r for r in wrows if "pair" in r and not math.isnan(r.get("tau_easy_hard", math.nan))]
    te = np.array([r["tau_easy_hard"] for r in usable])
    tn = np.array([r["tau_null"] for r in usable])
    lines += ["", "**Within benchmarks.** A unit's difficulty = the share of the *other* models' runs (all their "
                  "methods' answers) that get that unit wrong; the cell's own correctness is never used for the bin. "
                  "Units are split into difficulty tertiles (two bins when ties make tertiles collapse); a method "
                  f"gets an AUROC in a bin with ≥ {MIN_CLASS} errors and ≥ {MIN_CLASS} correct. The easiest and "
                  "hardest usable bins are compared, against a null of random bins with the same numbers of errors "
                  "and of correct units (by verbalized_numeric's answer) as the real bins, so the null is as "
                  f"unbalanced and as noisy as the real split ({n_perm} permutations per cell).", "",
              f"Usable cells: {len(usable)} of {len(wrows)}. Mean τ(easy-bin ranking, hard-bin ranking) = "
              f"{np.mean(te):.2f}; balance-matched random bins give {np.mean(tn):.2f}; "
              f"difference {np.mean(te - tn):+.2f} (cells where τ < null: {(te < tn).sum()}/{len(usable)}).", ""]
    # which methods gain on hard units
    gain = {m: [] for m in METHODS}
    gnull = {m: [] for m in METHODS}
    for r in usable:
        c = cells[r["key"]]
        for m in METHODS:
            if m in r["mean_easy"] and not math.isnan(r["mean_easy"][m]) and not math.isnan(r["mean_hard"][m]):
                e = np.nanmean(list(r["mean_easy"].values()))
                h = np.nanmean(list(r["mean_hard"].values()))
                gain[m].append((r["mean_hard"][m] - h) - (r["mean_easy"][m] - e))
                gnull[m].append(r["gain_null"][:, c.methods.index(m)])
    lines += ["Per method, (AUROC − bin mean) in the hard bin minus the same in the easy bin, averaged over usable "
              "cells (positive = relatively better on hard units), next to the same statistic on the balance-matched "
              "random bins. The null is not centred on 0: the matched 'hard' bin holds more of the reference "
              "answer's errors, and that composition alone shifts methods' relative AUROC (most for the methods that "
              "make their own answer). The difficulty effect is observed − null mean; p = two-sided permutation "
              "p of the observed value under the null.", "",
              "| method | observed | null mean [95% range] | observed − null | p | cells |", "|---|---|---|---|---|---|"]
    gain_p, gain_ex = {}, {}
    for m in METHODS:
        if gain[m]:
            nd = np.nanmean(np.column_stack(gnull[m]), axis=1)
            nd = nd[~np.isnan(nd)]
            obs_g = float(np.mean(gain[m]))
            gain_p[m] = float(min(1.0, 2 * min((nd <= obs_g + 1e-12).mean(), (nd >= obs_g - 1e-12).mean())))
            gain_ex[m] = obs_g - float(nd.mean())
            lo, hi = pct_ci(nd)
            lines.append(f"| {m} | {obs_g:+.3f} | {nd.mean():+.3f} [{lo:+.3f}, {hi:+.3f}] | {gain_ex[m]:+.3f} | "
                         f"{_p(gain_p[m])} | {len(gain[m])} |")
    lines += ["", "Winner on easy vs hard units: " + ", ".join(
        f"{r['key'][0]}/{r['key'][1]} {SHORT[r['win_easy']]}→{SHORT[r['win_hard']]}" for r in usable) + "."]
    return "\n".join(lines), {"rows": rows, "corr": corr, "corr_w": corr_w, "mcorr": mcorr, "mcorr_w": mcorr_w,
                               "tau_eh": float(np.mean(te)) if len(te) else math.nan,
                               "tau_null": float(np.mean(tn)) if len(tn) else math.nan, "n_usable": len(usable),
                               "n_below": int((te < tn).sum()),
                               "gain": {m: float(np.mean(v)) for m, v in gain.items() if v}, "gain_p": gain_p,
                               "gain_ex": gain_ex}


# =========================================================================== section 6

METRICS = {"auroc": +1, "auprc_err": +1, "cov95": +1, "ece": -1, "brier": -1}
PROB_METHODS = ["verbalized_numeric", "p_true", "token_logprobs", "llm_judge", "adversarial", "p_true_bc",
                "verbalized_bc", "single_call",
                "llm_judge_x", "verbalized_top2"]   # extras (a probability each); only present in the extended pass


def run_metrics(c: Cell, mi: int) -> dict[str, float]:
    conf, y, _ = c.flat(mi)
    return {"auroc": auroc(conf, y), "auprc_err": average_precision(-conf, y == 0), "cov95": coverage_at_precision(conf, y),
            "ece": ece(np.clip(conf, 0, 1), y), "brier": float(np.mean((conf - y) ** 2)) if len(y) else math.nan,
            "accuracy": float(y.mean()) if len(y) else math.nan, "n_units": int(len(y)),
            "err_rate": float(1 - y.mean()) if len(y) else math.nan}


def section6(cells) -> tuple[str, dict, list[dict]]:
    keys = [k for k in cells if len(cells[k].methods) >= 7]
    per = {k: {m: run_metrics(cells[k], i) for i, m in enumerate(cells[k].methods)} for k in keys}
    names = list(METRICS)
    res = {}
    for scope, ms_filter in (("all methods", None), ("probability-like only", PROB_METHODS)):
        T = {(a, b): [] for a in names for b in names}
        W = {(a, b): [] for a in names for b in names}
        for k in keys:
            ms = [m for m in cells[k].methods if ms_filter is None or m in ms_filter]
            if len(ms) < MIN_COMMON:
                continue
            V = {n: np.array([METRICS[n] * per[k][m][n] for m in ms]) for n in names}
            for a in names:
                for b in names:
                    t = kendall_tau_b(V[a], V[b])
                    if not math.isnan(t):
                        T[(a, b)].append(t)
                    if not (np.isnan(V[a]).all() or np.isnan(V[b]).all()) and np.unique(V[a]).size > 1 and np.unique(V[b]).size > 1:
                        W[(a, b)].append(float(np.nanargmax(V[a]) == np.nanargmax(V[b])))
        res[scope] = (T, W)
    lines = [f"{len(keys)} cells with ≥ 7 methods. Within each cell, methods are ranked by each metric (AUROC, "
             "AUPRC with errors as the positive class and 1 − confidence as the score, coverage at 95% precision, "
             "ECE and Brier on the raw confidence — lower is better for the last two). Mean Kendall τ-b between "
             "the rankings over cells (n cells where both rankings are non-constant); 'same winner' = share of "
             "cells where the two metrics pick the same best method. ECE / Brier treat every confidence as a "
             "probability; the 'probability-like' rows drop self_consistency (vote share) and "
             "verbalized_categorical (3 mapped levels). Brier also rewards accuracy, which differs for the methods "
             "that make their own answer (SC, TL, VC, S1).", ""]
    for scope, (T, W) in res.items():
        lines += [f"**{scope}** (τ / same winner):", "", "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
        for a in names:
            lines.append(f"| {a} | " + " | ".join(
                "—" if a == b else f"{np.mean(T[(a, b)]):.2f} / {100 * np.mean(W[(a, b)]):.0f}% (n={len(T[(a, b)])})"
                for b in names) + " |")
        lines.append("")
    # how often cov95 is all-zero
    z = sum(all(per[k][m]["cov95"] == 0 for m in per[k]) for k in keys)
    z_runs = [per[k][m]["cov95"] == 0 for k in keys for m in per[k]]
    wins = {n: {} for n in names}
    for k in keys:
        for n in names:
            vals = {m: METRICS[n] * per[k][m][n] for m in per[k] if not math.isnan(per[k][m][n])}
            if vals and len(set(vals.values())) > 1:
                w = max(vals, key=vals.get)
                wins[n][w] = wins[n].get(w, 0) + 1
    lines += [f"Coverage@95 is 0 (no threshold reaches 95% precision) for {100 * np.mean(z_runs):.0f}% of runs, and "
              f"for every method in {z}/{len(keys)} cells, so its ranking has many ties at 0 (τ-b handles ties).", "",
              "Winner counts per metric:", "",
              "| metric | winners |", "|---|---|"]
    for n in names:
        lines.append(f"| {n} | " + ", ".join(f"{SHORT[w]} {c}" for w, c in sorted(wins[n].items(), key=lambda x: -x[1])) + " |")
    flat = [{"variant": k[0], "model": k[1], "method": m, **v} for k in keys for m, v in per[k].items()]
    return "\n".join(lines), {"res": res, "wins": wins, "zero_cov": z, "zero_cov_runs": float(np.mean(z_runs))}, flat


# =========================================================================== section 7

def error_overlap(c: Cell, rng: np.random.Generator) -> dict[tuple[str, str], dict]:
    """For each method pair: on units both get wrong (each with its own
    answer) and both scored, which of them each method flags among its
    lowest-confidence units (flag budget = the method's own error count)."""
    M_ = len(c.methods)
    flags, orders = [], []
    for mi in range(M_):
        v = c.valid(mi)
        conf = c.conf[mi][v]
        nerr = int((c.correct[mi][v] == 0).sum())
        idx = np.flatnonzero(v.ravel())
        order = idx[flag_lowest(conf, len(conf), rng)]   # flat unit indices, least confident first
        f = np.zeros(v.size, bool)
        f[order[:nerr]] = True
        flags.append(f)
        orders.append(order)

    def flagged(mi: int, budget: int) -> np.ndarray:
        f = np.zeros(c.conf[mi].size, bool)
        f[orders[mi][:budget]] = True
        return f
    out = {}
    for a, b in itertools.combinations(range(M_), 2):
        both = (c.valid(a) & c.valid(b)).ravel()
        E = both & (c.correct[a].ravel() == 0) & (c.correct[b].ravel() == 0)
        nE = int(E.sum())
        if nE < MIN_CLASS:
            continue
        Ca, Cb = set(np.flatnonzero(E & flags[a])), set(np.flatnonzero(E & flags[b]))
        nU = int((flags[a] | flags[b]).sum())
        inter = len(Ca & Cb)
        exp_i = len(Ca) * len(Cb) / nE
        u_exp = len(Ca) + len(Cb) - exp_i
        ca = c.conf[a].ravel()[both]
        cb = c.conf[b].ravel()[both]
        out[(c.methods[a], c.methods[b])] = {
            "n_err": nE, "recall_a": len(Ca) / nE, "recall_b": len(Cb) / nE, "jaccard": jaccard(Ca, Cb),
            "jaccard_indep": exp_i / u_exp if u_exp > 0 else math.nan,
            "union_recall": len(Ca | Cb) / nE, "best_recall": max(len(Ca), len(Cb)) / nE,
            # the union flags more units than either method alone, so also give each method on its own a
            # budget equal to the union's size
            "best_recall_matched": max(int((E & flagged(a, nU)).sum()), int((E & flagged(b, nU)).sum())) / nE,
            "union_budget_ratio": nU / max(1, int(max(flags[a].sum(), flags[b].sum()))),
            "conf_rho": spearman(ca, cb) if np.unique(ca).size > 1 and np.unique(cb).size > 1 else math.nan}
    return out


def section7(cells, seed: int = SEED, stacking_csv: Path = PAPER_DIR / "stacking.csv") -> tuple[str, dict]:
    keys = [k for k in cells if k[1] in CORE_MODELS and all(x in cells[k].methods for x in BAL)
            and len(cells[k].methods) >= len(BAL)]
    nb = len(BAL)
    rng = np.random.default_rng(seed)
    cells = {k: restrict(cells[k], BAL) for k in keys}   # balanced method set (extras with partial coverage dropped)
    per = {k: error_overlap(cells[k], rng) for k in keys}
    agg: dict[tuple[str, str], dict[str, list]] = {}
    for k, d in per.items():
        for pair, s in d.items():
            a = agg.setdefault(tuple(sorted(pair, key=BAL.index)), {})
            for q, v in s.items():
                a.setdefault(q, []).append(v)
    mean = {p: {q: float(np.nanmean(v)) for q, v in s.items()} for p, s in agg.items()}
    J = np.full((nb, nb), np.nan)
    J0 = np.full((nb, nb), np.nan)
    R = np.full((nb, nb), np.nan)
    for (a, b), s in mean.items():
        i, j = BAL.index(a), BAL.index(b)
        J[i, j] = J[j, i] = s["jaccard"]
        J0[i, j] = J0[j, i] = s["jaccard_indep"]
        R[i, j] = R[j, i] = s["conf_rho"]
    lines = [f"{len(keys)} cells (3 DeepInfra models, all {nb} methods, incl. flipped orders and bfcl_mt where complete). "
             "Each method flags its lowest-confidence units, as many as its own errors (a perfect method would "
             "flag exactly its errors; ties at the cut broken at random). For a pair of methods, on the units "
             "*both* get wrong, 'caught' = flagged. Jaccard = |caught by both| / |caught by either|; 'indep.' = the "
             "Jaccard expected if the two methods caught errors independently at their own catch rates. "
             "Upper triangle: observed Jaccard; lower triangle: observed − independent.", "",
             "| | " + " | ".join(SHORT[m] for m in BAL) + " |", "|---|" + "---|" * nb]
    for i, m in enumerate(BAL):
        row = []
        for j in range(nb):
            if i == j:
                row.append("—")
            elif j > i:
                row.append(f"{J[i, j]:.2f}")
            else:
                row.append(f"{J[i, j] - J0[i, j]:+.2f}")
        lines.append(f"| {SHORT[m]} | " + " | ".join(row) + " |")
    lines += ["", "Mean Spearman correlation of the two methods' confidences on shared units (upper) :", "",
              "| | " + " | ".join(SHORT[m] for m in BAL) + " |", "|---|" + "---|" * nb]
    for i, m in enumerate(BAL):
        lines.append(f"| {SHORT[m]} | " + " | ".join("—" if i == j else (f"{R[i, j]:.2f}" if j > i else "")
                                                     for j in range(nb)) + " |")
    # complementarity: pairs whose union catches most beyond the better single
    comp = sorted(((s["union_recall"] - s["best_recall_matched"], p, s) for p, s in mean.items()), key=lambda x: -x[0])
    lines += ["", "Pairs ranked by complementarity. 'Union' flags a unit if *either* method flags it, so it spends a "
                  "bigger flag budget than either method alone (budget ratio column); the fair comparison is the "
                  "better of the two methods given that same budget on its own ('matched'). union − matched > 0 "
                  "means the second method finds errors the first would not find even with the extra flags.", "",
              "| pair | union recall | best single (own budget) | best single (union's budget) | union − matched | "
              "budget ratio | Jaccard | indep. Jaccard | conf ρ |", "|---|---|---|---|---|---|---|---|---|"]
    for row in comp[:8] + [None] + comp[-5:]:
        if row is None:
            lines.append("| … | | | | | | | | |")
            continue
        g, p, s = row
        lines.append(f"| {SHORT[p[0]]} + {SHORT[p[1]]} | {s['union_recall']:.2f} | {s['best_recall']:.2f} | "
                     f"{s['best_recall_matched']:.2f} | {g:+.3f} | {s['union_budget_ratio']:.2f} | {s['jaccard']:.2f} | "
                     f"{s['jaccard_indep']:.2f} | {s['conf_rho']:.2f} |")
    n_pos = sum(g > 0 for g, _, _ in comp)
    lines += ["", f"union − matched is positive for {n_pos} of {len(comp)} pairs "
                  f"(mean {np.mean([g for g, _, _ in comp]):+.3f})."]
    overall_j = float(np.nanmean([s["jaccard"] for s in mean.values()]))
    overall_j0 = float(np.nanmean([s["jaccard_indep"] for s in mean.values()]))
    # relate to stacking (existing reports/stacking.csv, within-cell CV, tier T3 vs best expensive single)
    st_lines, st = [], {}
    if stacking_csv.exists():
        import pandas as pd
        d = pd.read_csv(stacking_csv)
        d = d[(d.scheme == "within") & (d.tier == "T3")]
        alias = {"Llama-3.1-8B": "Llama-8B", "Llama-3.3-70B": "Llama-70B", "Qwen3-235B": "Qwen-235B"}
        xs, ys, n = [], [], 0
        for _, r in d.iterrows():
            k = (r["task"], alias.get(r["model"], r["model"]))
            if k not in per or not per[k]:
                continue
            c = cells[k]
            a = c.aurocs()
            top = [c.methods[i] for i in np.argsort(-np.nan_to_num(a, nan=-1))[:3]]
            js = [per[k][p]["jaccard"] for p in per[k] if p[0] in top and p[1] in top]
            if js and not math.isnan(r["d_expensive"]):
                xs.append(float(np.nanmean(js)))
                ys.append(float(r["d_expensive"]))
        if len(xs) > 3:
            st = {"n": len(xs), "rho": spearman(xs, ys), "mean_gain": float(np.mean(ys))}
            st_lines = [f"Against the existing stacking results (reports/stacking.csv, within-cell 5-fold CV, tier T3 "
                        f"stacked − best single expensive method; {len(xs)} overlapping cells): Spearman ρ between "
                        f"the mean Jaccard of the cell's top-3 methods and the stacking gain = {st['rho']:+.2f} "
                        f"(mean gain {st['mean_gain']:+.3f}). T3 also contains cross-model signals, so this only "
                        "loosely tests the complementarity story."]
    lines += ["", f"Mean over all pairs: Jaccard {overall_j:.2f} vs {overall_j0:.2f} if independent.", ""] + st_lines
    return "\n".join(lines), {"mean": mean, "J": overall_j, "J0": overall_j0, "stack": st, "comp": comp,
                               "n_comp_pos": n_pos, "comp_mean": float(np.mean([g for g, _, _ in comp]))}


# =========================================================================== formatting

def _f(x: Any, nd: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def _p(x: float) -> str:
    if x is None or math.isnan(x):
        return ""
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def _ci(ci: tuple[float, float]) -> str:
    return "n/a" if math.isnan(ci[0]) else f"[{ci[0]:.2f}, {ci[1]:.2f}]"


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})


# =========================================================================== main

def run_pass(rows: list[dict], methods: Sequence[str], args, tag: str = "", top_md: Sequence[str] = ()) -> dict:
    """One full explore run on `methods`; writes reports/explore<tag>.md and the CSVs (same tag). Returns the
    headline numbers (for the core-vs-extended comparison)."""
    configure(methods)
    problems: list[str] = []
    sel = select_runs(rows)
    print(f"[{tag or 'extended'}] {len(methods)} methods; {len(sel)} runs selected; streaming per-unit predictions ...")
    units = load_units(sel)
    cells = build_cells(sel, units, problems)
    BAL[:] = balanced_methods(cells)
    del units
    # sanity: recomputed AUROC vs runs.csv
    by_id = {r["run_id"]: r for r in sel}
    for k, c in cells.items():
        for mi, m in enumerate(c.methods):
            r = by_id[c.run_ids[m]]
            mine = auroc(*c.flat(mi)[:2])
            ref = r["auroc"] if r["auroc"] is not None else (0.5 if "constant" in str(r.get("auroc_note") or "") else None)
            if ref is None or abs(mine - ref) > 1e-6:
                problems.append(f"{k[0]} / {k[1]} / {m}: recomputed AUROC {mine:.4f} vs runs.csv {ref}")
            if r["auroc"] is None:
                problems.append(f"{k[0]} / {k[1]} / {m}: constant confidence (runs.csv AUROC n/a) — scored 0.5")
    print(f"{len(cells)} cells; bootstrapping (b={args.b}) ...")
    boot = bootstrap_aurocs(cells, b=args.b)
    print("section 1"); s1, r1 = section1(cells, boot)
    print("section 2"); s2, r2, pairs = section2(cells, boot)
    print("section 3"); s3, r3, lb_rows = section3(cells, b=args.b)
    print("section 4"); s4, r4 = section4(cells, pairs)
    print("section 5"); s5, r5 = section5(cells)
    print("section 6"); s6, r6, run_rows = section6(cells)
    print("section 7"); s7, r7 = section7(cells)
    summary = suggest(r1, r2, r3, r4, r5, r6, r7)
    coverage = ["| benchmark | type | " + " | ".join(MODELS.values()) + " |", "|---|---|" + "---|" * len(MODELS)]
    for v in VARIANTS:
        coverage.append(f"| {v} | {TYPE_OF[BENCH_OF[v]]} | " + " | ".join(
            str(len(cells[(v, m)].methods)) if (v, m) in cells else "—" for m in MODELS.values()) + " |")
    md = ["# Exploratory analysis: what explains the method ranking?", "",
          "Generated by `python -m analysis.explore` from results/runs.csv and results/predictions.parquet "
          "(Matrix 1's runs, n ≤ 200; no API calls). AUROC is over the Matrix 1 unit (field for SROIE / BC5CDR, "
          f"item elsewhere); bootstrap / subsample draws = {args.b}, seed {SEED}. bfcl (single-turn) is excluded "
          "(too easy); bfcl_mt is the only tool-use benchmark, so it has no same-type partner.", "",
          "Methods: " + ", ".join(f"{SHORT[m]} = {m}" for m in METHODS) + ". Note single_call's confidence is the "
          "answer-span token probability of its one call (conf_tl), i.e. the same kind of signal as token_logprobs.",
          *(["", f"Balanced-design sections (1, 3, the core rank table in 4, 7) use the {len(BAL)} methods present in all "
              "24 core cells: " + ", ".join(SHORT[m] for m in BAL) + ". The other sections use whatever methods a cell "
              "has."] if len(BAL) != len(METHODS) else []),
          *top_md,
          "", "Methods per cell:", "", "\n".join(coverage), "",
          "## 1. Variance decomposition of AUROC", "", s1, "",
          "## 2. Ranking agreement", "", s2, "",
          "## 3. Label budget for picking a method", "", s3, "",
          "## 4. Model-scale slice", "", s4, "",
          "## 5. Difficulty slice", "", s5, "",
          "## 6. Metric slice", "", s6, "",
          "## 7. Error overlap", "", s7, "",
          "## Data notes", "", "\n".join(f"- {p}" for p in problems) or "- none", "",
          "## What the data suggests", "", summary, ""]
    (PAPER_DIR / f"explore{tag}.md").write_text("\n".join(md), encoding="utf-8")
    write_csv(PAPER_DIR / f"explore_runs{tag}.csv", run_rows)
    write_csv(PAPER_DIR / f"explore_pairs{tag}.csv", [{"cat": p["cat"], "variant1": p["k1"][0], "model1": p["k1"][1],
                                                       "variant2": p["k2"][0], "model2": p["k2"][1],
                                                       **{k: p[k] for k in ("n_methods", "tau", "rho", "same_winner",
                                                                            "transfer_regret")}} for p in pairs])
    write_csv(PAPER_DIR / f"explore_label_budget{tag}.csv", lb_rows)
    print(f"wrote reports/explore{tag}.md, explore_runs{tag}.csv, explore_pairs{tag}.csv, explore_label_budget{tag}.csv")
    return headline(r1, r2, r3, r4, r5, r7, len(METHODS), len(BAL), len(cells))


def headline(r1, r2, r3, r4, r5, r7, n_methods, n_bal, n_cells) -> dict:
    """The explore numbers quoted as headlines (suggest()), for the core-vs-extended comparison."""
    c2, hs, ho, nr = r2["core"], r2["half"], r3["heldout"], r4["near"]
    h = {"methods in the run": n_methods, "methods in balanced sections": n_bal, "cells": n_cells,
         "§1 noise-corrected method variance: global ranking": r1["ex_method"],
         "§1   + per task type": r1["ex_mt"], "§1   + per model": r1["ex_md"],
         "§1   + per type × model": r1["ex_mdt"], "§1   + per benchmark": r1["ex_mb"],
         "§1 residual (benchmark × model) share": r1["ex_res"],
         "§2 τ same benchmark-type, other benchmark (a), n/2": hs["tau"]["a"],
         "§2 τ other type (b), n/2": hs["tau"]["b"], "§2 τ same benchmark, other model (c), n/2": hs["tau"]["c"],
         "§2 τ two halves of the same cell, n/2": hs["tau"]["same"],
         "§2 (a) − (b) at full n": c2["diff_ab_item"][0]}
    for k in KS:
        h[f"§3 held-out regret, pick on k = {k}"] = ho[(k, "pick")][0]
    h["§3 held-out regret, always single_call (k = 50)"] = ho[(50, "always single_call")][0]
    h["§4 single_call mean rank (balanced cells)"] = nr["single_call"]["mean_rank"]
    h["§4 token_logprobs mean rank (balanced cells)"] = nr["token_logprobs"]["mean_rank"]
    h["§5 τ(easy, hard bins)"] = r5["tau_eh"]
    h["§7 mean Jaccard of caught errors"] = r7["J"]
    return h


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--b", type=int, default=B_DEFAULT, help="bootstrap / subsample draws")
    ap.add_argument("--methods", choices=["both", "auto", "core"], default="both",
                    help="core = the original 10 methods only (-> *_core10 files); auto = the 10 plus every extra method the "
                         "data supports (discover_methods; -> the standard file names); both (default) = run each")
    args = ap.parse_args(argv)
    import warnings
    warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
    rows = load_run_rows()
    extras, cov = discover_methods(rows)
    for r in cov:
        print(f"  candidate method {r['method']}: coverage per core model "
              + ", ".join(f"{m} {100 * v:.0f}%" for m, v in r["per_model"].items())
              + (" -> included" if r["included"] else f" -> left out (< {100 * COVERAGE_MIN:.0f}% on some core model)"))
    try:
        if args.methods == "core" or (args.methods == "auto" and not extras):
            run_pass(rows, CORE_METHODS, args, "" if args.methods == "auto" else "_core10")
        elif args.methods == "auto":
            run_pass(rows, CORE_METHODS + extras, args, "", method_rule_md(extras, cov))
        else:
            hc = run_pass(rows, CORE_METHODS, args, "_core10")
            if not extras:
                run_pass(rows, CORE_METHODS, args, "")
                return
            top = method_rule_md(extras, cov)
            # the extended run's own numbers are only known after it; write the comparison in a second step
            he = run_pass(rows, CORE_METHODS + extras, args, "", top)
            cmp_md = comparison_md(hc, he, extras)
            p = PAPER_DIR / "explore.md"
            txt = p.read_text(encoding="utf-8")
            marker = "\n## 1. Variance decomposition of AUROC"
            p.write_text(txt.replace(marker, "\n" + cmp_md + "\n" + marker, 1), encoding="utf-8")
            print("added the core-10 vs extended headline comparison to reports/explore.md")
    finally:
        configure(CORE_METHODS)   # leave the module in its default state


def method_rule_md(extras: list[str], cov: list[dict]) -> list[str]:
    out = ["", "### Which methods are in this run", "",
           f"The 10 original methods are always in. Any other method with selected runs is added if it has a run on at "
           f"least {100 * COVERAGE_MIN:.0f}% of the 10 explore variants (8 paired benchmarks + 2 flips) for **each** of the 3 "
           "core models (`discover_methods`; labels in `EXTRA_SHORT`). Methods that exist for only some answering models "
           "(the judge-ablation judges `llm_judge_by_*`, which skip their own model) fail the rule. A method with partial "
           "variant coverage (verbalized_top2: classification, judging, when2call) enters the sections that use 'whatever "
           "methods a cell has' (2, 4's winner / effect tables, 5, 6) but not the balanced-design ones.", "",
           "| candidate method | " + " | ".join(f"coverage {m}" for m in CORE_MODELS) + " | cells with a run | in? |",
           "|---|" + "---|" * (len(CORE_MODELS) + 2)]
    for r in cov:
        out.append(f"| {r['method']} | " + " | ".join(f"{100 * r['per_model'][m]:.0f}%" for m in CORE_MODELS)
                   + f" | {r['n_cells']} | {'yes' if r['included'] else 'no'} |")
    return out


def comparison_md(hc: dict, he: dict, extras: list[str]) -> str:
    lines = ["## Headline numbers: original 10 methods vs the extended method set", "",
             f"Same code, same data; the 'core-10' column is the previous method set (also written to explore_core10.md "
             f"and the *_core10.csv files), 'extended' adds {', '.join(extras)}. Differences come from the added "
             "methods only.", "",
             "| quantity | core-10 | extended | Δ |", "|---|---|---|---|"]
    for k, a in hc.items():
        b = he.get(k)
        if isinstance(a, int) and isinstance(b, int):
            lines.append(f"| {k} | {a} | {b} | {b - a:+d} |")
        else:
            lines.append(f"| {k} | {_f(a)} | {_f(b)} | {_f(b - a) if b is not None and a is not None else 'n/a'} |")
    return "\n".join(lines) + "\n"


def suggest(r1, r2, r3, r4, r5, r6, r7) -> str:
    """Candidate headlines with their evidence; the numbers are filled from
    this run, the wording was written after reading them (re-check it if the
    data change)."""
    c2, hs, ho, nr, eff = r2["core"], r2["half"], r3["heldout"], r4["near"], r4["eff"]
    arows = {r["term"]: r for r in r1["arows"]}
    T, _ = r6["res"]["all methods"]
    t = lambda a, b: float(np.mean(T[(a, b)]))  # noqa: E731
    sc = eff["self_consistency"]
    lines = [
        "Ranked by how well the evidence holds up.", "",
        "**1. The ranking is a property of task type × model; the benchmark adds little, and 'the winner does not "
        "replicate' is mostly noise.** (strong)",
        f"- Two benchmarks of the same type, same model, agree at τ = {hs['tau']['a']:.2f} at n/2, which is "
        f"{100 * hs['tau']['a'] / hs['tau']['same']:.0f}% of the τ = {hs['tau']['same']:.2f} that two disjoint halves of "
        f"the *same* cell reach (§2). Other-type pairs reach {100 * hs['tau']['b'] / hs['tau']['same']:.0f}%. At full n, "
        f"(a) − (b) = {c2['diff_ab_item'][0]:+.2f} τ (item-bootstrap CI {_ci(c2['diff_ab_item'][1])}). The real "
        f"pairing of benchmarks into types ranks {r2['perm']['rank']} of {r2['perm']['n']} possible pairings "
        f"(p = {r2['perm']['p']:.2f}).",
        f"- Variance (§1, noise-corrected): one global ranking explains {100 * r1['ex_method']:.0f}% of the within-cell "
        f"method variation; per type adds {100 * r1['ex_mt']:.0f}%, per model {100 * r1['ex_md']:.0f}%, per type×model "
        f"{100 * r1['ex_mdt']:.0f}%. Per benchmark adds only {100 * r1['ex_mb']:.0f}%: MS {r1['ms_mb']:.4f} vs "
        f"{r1['noise_ms_mb']:.4f} from item noise, p = {_p(r1['p_mb'])} balanced, and "
        f"p = {_p(arows['method×benchmark(type)']['p'])} with all cells.",
        f"- Winners are unstable even with no real difference: two halves of one cell pick the same winner "
        f"{100 * hs['same_winner']['same']:.0f}% of the time, and same-type benchmark pairs {100 * hs['same_winner']['a']:.0f}% "
        f"(full n: {100 * c2['same_winner']['a']:.0f}%). The best method leads the runner-up by "
        f"{np.mean([r['gap_runner'] for r in r5['rows']]):.3f} AUROC on average. A 'best method per benchmark' "
        "table is mostly reading noise; rankings and tiers replicate, the top-1 does not.",
        "- Caveats: 4 types × 2 benchmarks × 3 models; the noise model is item resampling only (prompt or seed "
        "variation is not in it).",
        "",
        "**2. One cheap token-probability confidence is a robust default; labelled data buys little.** (moderate–strong; "
        "code is the exception)",
        f"- single_call (one call; its confidence is the answer's token probability) has mean rank "
        f"{nr['single_call']['mean_rank']:.1f}/{len(BAL)} over the 24 core cells. It is within 0.02 of the best in "
        f"{nr['single_call']['near']}/24 cells and never ranks below {nr['single_call']['worst']}. token_logprobs: rank "
        f"{nr['token_logprobs']['mean_rank']:.1f}, worst {nr['token_logprobs']['worst']}. Their effect is about the same "
        f"for every model (§4). p_true_bc ties on mean rank ({nr['p_true_bc']['mean_rank']:.1f}) but costs an extra call.",
        f"- Held-out label budget (§3): picking the best method on k labelled items has regret "
        f"{ho[(10, 'pick')][0]:.3f} / {ho[(25, 'pick')][0]:.3f} / {ho[(50, 'pick')][0]:.3f} / {ho[(100, 'pick')][0]:.3f} "
        f"at k = 10 / 25 / 50 / 100. Always using single_call: {ho[(10, 'always single_call')][0]:.3f} / "
        f"{ho[(25, 'always single_call')][0]:.3f} / {ho[(50, 'always single_call')][0]:.3f} / "
        f"{ho[(100, 'always single_call')][0]:.3f} on the same held-out items. Labels only start to pay at k ≈ 50, "
        "and then by about 0.01 AUROC. Reusing the other benchmark's winner is no better than single_call. The "
        "in-sample table overstates the value of labels: it scores the pick partly on its own labelled items.",
        f"- Exception: on code, single_call's regret is {r3['by_type'][('always single_call', 'code')]:.3f} and "
        f"self_consistency's is {r3['by_type'][('always self_consistency', 'code')]:.3f}. Its functional clustering of "
        "executed outputs is a different signal there.",
        "",
        "**3. Model scale reshuffles the ranking as much as task type does; sampling methods help small models.** "
        "(moderate)",
        f"- At n/2, the same benchmark on another model agrees only τ = {hs['tau']['c']:.2f}, as low as other-type pairs "
        f"({hs['tau']['b']:.2f}) (§2). method×model + method×model×type together account for "
        f"{100 * (r1['ex_md'] + r1['ex_mdt']):.0f}% of the noise-corrected method variance (§1).",
        f"- self_consistency relative to the cell mean: {sc['Llama-8B'][0]:+.3f} for Llama-8B vs "
        f"{sc['Llama-70B'][0]:+.3f} / {sc['Qwen-235B'][0]:+.3f} for the 70B / 235B. Its mean rank is "
        + " / ".join(f"{nr['self_consistency']['by_model'][m]:.1f}" for m in CORE_MODELS)
        + " for 8B / 70B / 235B (§4). "
        f"llm_judge shows the same pattern ({eff['llm_judge']['Llama-8B'][0]:+.3f} vs ≈ 0). adversarial and "
        f"verbalized_bc go the other way ({eff['adversarial']['Llama-8B'][0]:+.3f} / {eff['verbalized_bc']['Llama-8B'][0]:+.3f} "
        f"for 8B, ≥ 0 for Qwen-235B).",
        f"- Model size and error rate are confounded. Within one model, self_consistency still gains on higher-error "
        f"cells (ρ = {r5['mcorr_w']['self_consistency']:+.2f}; best − SC gap ρ = {r5['corr_w']['gap_SC']:+.2f}, §5). So "
        "'helps when the model errs a lot' and 'helps small models' cannot be separated with 3 models.",
        "",
        "**4. 'Best confidence method' depends on the metric: discrimination and calibration rankings are "
        "unrelated.** (strong, but expected)",
        f"- Mean within-cell τ (§6): AUROC vs ECE {t('auroc', 'ece'):.2f}, vs Brier {t('auroc', 'brier'):.2f}, vs AUPRC on "
        f"errors {t('auroc', 'auprc_err'):.2f}, vs coverage@95 {t('auroc', 'cov95'):.2f}. ECE is mostly won by the coarse "
        f"verbalized_categorical ({r6['wins']['ece'].get('verbalized_categorical', 0)} cells) while its AUROC ranks last. "
        "Any headline must name its metric; calibration needs its own (post-hoc) treatment.",
        "",
        "**5. Methods catch overlapping but not identical errors, and difficulty shifts the ranking.** (weak / "
        "exploratory)",
        f"- Error overlap (§7): mean Jaccard of caught errors {r7['J']:.2f} vs {r7['J0']:.2f} if independent. But OR-ing "
        f"two methods' flags beats the better method given the same flag budget in only {r7['n_comp_pos']}/{len(r7['comp'])} pairs "
        f"(mean {r7['comp_mean']:+.3f}). The overlap of the lowest-confidence sets does not explain stacking gains; any "
        "complementarity must sit in finer score structure or in the cross-model signals stacking also uses"
        + (f" (ρ with stacking gain {r7['stack']['rho']:+.2f}, n = {r7['stack']['n']}: noise)." if r7.get("stack") else "."),
        f"- Difficulty (§5): rankings on the easiest vs hardest units (difficulty from the *other* models) agree "
        f"τ = {r5['tau_eh']:.2f} vs {r5['tau_null']:.2f} for balance-matched random splits "
        f"({r5['n_below']}/{r5['n_usable']} cells below). Per-method shifts are small and mixed: verbal / sample methods "
        "gain on hard units, p_true_bc and single_call lose. Suggestive only: many bins have few errors.",
        "",
        "**What is noise.** Individual winners (§4 table; most top gaps ≤ 0.02). Benchmark-specific preferences "
        f"within a type, beyond ~{100 * r1['ex_mb']:.0f}% of the method variance. In judging, the ranking difference "
        f"between rewardbench and mtbench_human (method×benchmark MS {r1['ms_mbench_j']:.4f} vs "
        f"{r1['noise_ms_mbench_j']:.4f} from noise). The A/B-order effect there is "
        f"{r1['ms_morder'] / r1['noise_ms_morder']:.1f}× its noise level: real, but small. The stacking-vs-overlap "
        "correlation.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    main()

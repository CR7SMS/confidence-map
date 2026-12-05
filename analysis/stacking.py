"""Cheap vs expensive confidence: cross-model agreement and stacking, built
only from the stored results (no API calls, read-only on results/ and cache/).

    python -m analysis.stacking [--b 2000]

Question: can CHEAP signals match or beat the EXPENSIVE methods
(self_consistency = 5 calls, adversarial = critic + re-rate)?

Primary answer and label
- The primary answer of a (task, model) cell is its verbalized_numeric (VN)
  answer: greedy (T = 0) and the one p_true / llm_judge / adversarial /
  p_true_bc / verbalized_bc re-use. Every analysis here predicts whether
  THAT answer (or unit of it) is correct, so all signals share one label.
- Units: SROIE field; BFCL predicted call (+ one "missed call" unit per call
  short, no confidence, never approved, as in Matrix 1); item elsewhere.
  Clusters for bootstrap / folds = item (receipt, request, problem, pair).

Signals per unit (methods with their own answer are aligned to the VN answer)
- vn, pt, lj, adv, ptbc, vbc: the method's confidence (same answer).
- vc, tl (own answer call): conf if the method's answer agrees with VN's,
  else -conf (every disagreement ranks below every agreement); *_agree flags.
  Code with undecidable agreement (no cached signature): the method's own conf.
- sc: share of the 5 T=1 samples that agree with the VN answer (classification:
  label; SROIE: normalized field; BFCL: a sample contains an equivalent call;
  code: same behaviour signature on the test inputs, from the exec caches).
  sc_native = the method's own confidence (about its own majority answer).
- cross-model: x_<model> = does another model's VN answer agree with this
  unit (label equality / normalize_field equality / call_key match /
  behaviour signature); x_cheap = the cheapest other model (Llama-3.1-8B for
  every other target); x_vote = share of the other models that agree.
- len = length of the unit's answer text.
Code agreement needs both programs' signatures in the exec cache (only
programs that were also a self-consistency sample were ever signature-run);
no code is executed here, so code agreement has partial coverage (reported).

Stacking: L2 logistic regression (numpy Newton, lambda = 1, intercept free)
on within-cell percentile-rank features (label-free transform; missing =
0.5). Tiers by cost (see TIERS); a one-feature tier is used as is. Evaluation
(all item-disjoint): (i) within-cell 5-fold CV grouped by item; (ii)
leave-one-task-out within a model (rewardbench and rewardbench-flip are one
family: held out together); (iii) leave-one-model-out within a task, crossed
with 5 item folds so a test item never appears in training under another model.

Comparisons: paired cluster bootstrap (analysis.uncertainty) of AUROC and
coverage@95 differences, DeLong (uncertainty.delong_test), Holm across cells.
Costs from the stored usage records at harness/pricing.py list prices.

History signals (analysis/knn.py): nearest-neighbour "trust score"
confidence from the same task's labelled past items, embedded LOCALLY
(fastembed / ONNX, CPU; cache in data/knn_embeddings/, gitignored). knn_* /
trust_* / knnans_* use the same model's other item folds as history,
knnx_* the other models' labels on the same task. They are out-of-fold
features; inside within-cell stacking they are recomputed per outer fold
(training rows: inner OOF within the training folds), and in LOMO the
training cells' kNN columns use only their kept (non-test-fold) items, so no
test label ever reaches a feature. Tiers H-kNN / *+kNN add them (no extra
LLM call). Section 4 = kNN standalone, section 5 = learning curve
(reports/figures/knn_learning_curve.png, reports/stacking_knn.csv).

single_call (one call: answer + token logprobs + verbalized confidence):
its per-item / per-unit TL / VN / VC confidences (see single_call_signals for
the record layouts understood) become s1_tl / s1_vn / s1_vc (aligned to the
VN answer) and tier T0-single; left out while no single_call runs exist.
New tasks in the results tables (VN runs for >= 2 models) are added to TASKS
automatically (kind 'units' if the task object has grade_units, else
'label'); EXCLUDE_TASKS lists the deliberate exceptions (bfcl_mt).

Writes reports/stacking.md, reports/stacking.csv (stacking cells),
reports/stacking_agreement.csv, reports/stacking_frontier.csv,
reports/stacking_knn.csv and reports/figures/stacking_frontier.png,
knn_learning_curve.png. Methods that appear later in the results (e.g.
p_true_bc / verbalized_bc on more tasks) are picked up automatically on
re-run.

    python -m analysis.stacking [--b 2000] [--embed-model BAAI/bge-small-en-v1.5] [--no-knn]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from analysis import diagnostics as D
from analysis import uncertainty as U
from harness import pricing

ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = ROOT / "reports"
FIG_DIR = PAPER_DIR / "figures"

TASKS = list(D.TASKS)  # extended in load() by new tasks found in the results tables
VARIANT_TASK: dict[str, str] = {}  # variant -> registry task name (filled by load())
EXCLUDE_TASKS = {"bfcl_mt"}  # multi-turn trajectories: analysed elsewhere (answer = a trajectory)
MODELS = D.MODELS  # full name -> short
FULL_OF = {v: k for k, v in MODELS.items()}
FAMILY = {"rewardbench-flip": "rewardbench"}
N_CAP = {"mbppplus": 376}  # every other task: largest run with n <= 200 (Matrix 1)
EXEC_CACHES = {"humanevalplus": ROOT / "cache" / "humanevalplus_exec" / "exec.jsonl",
               "mbppplus": ROOT / "cache" / "mbppplus_exec" / "exec.jsonl"}
CHEAP_CHECKER = "Llama-3.1-8B"
METHODS = D.METHODS + ["p_true_bc", "verbalized_bc", "single_call", "llm_judge_x"]
FEAT_OF = {"verbalized_numeric": "vn", "verbalized_categorical": "vc", "token_logprobs": "tl", "p_true": "pt",
           "llm_judge": "lj", "adversarial": "adv", "self_consistency": "sc", "p_true_bc": "ptbc",
           "verbalized_bc": "vbc", "single_call": "s1", "llm_judge_x": "xj"}
# llm_judge_x (cross-model judge, DeepSeek-V3.2) feeds only the tier T1-xjudge; it is not in SINGLE / T2 / T3,
# so every pre-existing tier and reference is unchanged by its presence.
SAME_ANSWER = {"p_true", "llm_judge", "adversarial", "p_true_bc", "verbalized_bc", "llm_judge_x"}
OWN_ANSWER = {"verbalized_categorical", "token_logprobs"}
SINGLE = ["vn", "vc", "tl", "pt", "lj", "adv", "sc", "ptbc", "vbc"]
EXPENSIVE = ["sc", "adv"]
# single_call (one call: answer + token logprobs + verbalized confidence): its signals, aligned to the VN answer
S1_SIGNALS = ("tl", "vn", "vc")
S1_FEATS = [f"s1_{s}" for s in S1_SIGNALS]
# nearest-neighbour "history" signals (analysis/knn.py): name -> (score kind, embedding mode)
KNN_FEATS = {"knn_in": ("knn", "in"), "knn_ia": ("knn", "ia"), "trust_in": ("trust", "in"),
             "trust_ia": ("trust", "ia"), "knnans_in": ("knnans", "in"), "knnans_ia": ("knnans", "ia"),
             "hist_prior": ("prior", "in")}  # hist_prior: only where units have groups (SROIE fields)
KNNX_FEATS = {"knnx_in": ("knn", "in"), "knnx_ia": ("knn", "ia")}  # history = OTHER models' labels, same task
KNN_TIER = ["knn_in", "knn_ia", "trust_in", "trust_ia"]  # pre-specified kNN features of the +kNN tiers
LABEL = {"vn": "verbalized_numeric", "vc": "verbalized_categorical", "tl": "token_logprobs", "pt": "p_true",
         "lj": "llm_judge", "adv": "adversarial", "sc": "self_consistency", "ptbc": "p_true_bc",
         "vbc": "verbalized_bc", "xj": "llm_judge_x (cross-model judge)", "x_cheap": "xmodel (a) cheap checker", "x_best": "xmodel (b) best checker",
         "x_vote": "xmodel (c) vote share", "s1_tl": "single_call TL", "s1_vn": "single_call VN",
         "s1_vc": "single_call VC", "knn_in": "kNN (input)", "knn_ia": "kNN (input+answer)",
         "trust_in": "trust ratio (input)", "trust_ia": "trust ratio (input+answer)",
         "knnans_in": "kNN same-answer (input)", "knnans_ia": "kNN same-answer (input+answer)",
         "knnx_in": "kNN other models' labels (input)", "knnx_ia": "kNN other models' labels (input+answer)",
         "hist_prior": "history base rate of the unit's field (no similarity)"}
BINARY = {"vc_agree", "tl_agree", "x_cheap", "s1_agree"}  # + every x_<model> except x_vote

# tier -> (features, methods whose calls it pays for, cross-model checkers: "cheap" / "all")
TIERS: dict[str, tuple[list[str], list[str], str | None]] = {
    "T0-1call": (["vn"], ["verbalized_numeric"], None),  # one feature: used as is, nothing fitted
    "T0": (["vn", "vc", "vc_agree", "tl", "tl_agree", "len"],
           ["verbalized_numeric", "verbalized_categorical", "token_logprobs"], None),
    "T1-xmodel": (["vn", "vc", "vc_agree", "tl", "tl_agree", "len", "x_cheap"],
                  ["verbalized_numeric", "verbalized_categorical", "token_logprobs"], "cheap"),
    "T1-ptrue": (["vn", "vc", "vc_agree", "tl", "tl_agree", "len", "pt", "ptbc", "vbc"],
                 ["verbalized_numeric", "verbalized_categorical", "token_logprobs", "p_true", "p_true_bc",
                  "verbalized_bc"], None),
    "T2": (["vn", "vc", "vc_agree", "tl", "tl_agree", "len", "x_cheap", "pt", "ptbc", "vbc", "lj"],
           ["verbalized_numeric", "verbalized_categorical", "token_logprobs", "p_true", "p_true_bc",
            "verbalized_bc", "llm_judge"], "cheap"),
    "T3": (["vn", "vc", "vc_agree", "tl", "tl_agree", "len", "x_cheap", "pt", "ptbc", "vbc", "lj", "sc",
            "sc_native", "adv", "x_vote"], [m for m in METHODS if m not in ("single_call", "llm_judge_x")], "all"),
    # T0 + the cross-model judge (llm_judge_x: DeepSeek-V3.2 rates the VN answer); placed beside T1-xmodel
    "T1-xjudge": (["vn", "vc", "vc_agree", "tl", "tl_agree", "len", "xj"],
                  ["verbalized_numeric", "verbalized_categorical", "token_logprobs", "llm_judge_x"], None),
}
_T0 = ["vn", "vc", "vc_agree", "tl", "tl_agree", "len"]
_T0M = ["verbalized_numeric", "verbalized_categorical", "token_logprobs"]
TIERS.update({
    # "history" tiers: + nearest-neighbour signals from the same task's labelled past items (no extra LLM call)
    "H-kNN": (list(KNN_TIER), ["verbalized_numeric"], None),
    "T0-1call+kNN": (["vn"] + KNN_TIER, ["verbalized_numeric"], None),
    "T0+kNN": (_T0 + KNN_TIER, _T0M, None),
    "T1-xmodel+kNN": (_T0 + ["x_cheap"] + KNN_TIER, _T0M, "cheap"),
    "T1-ptrue+kNN": (_T0 + ["pt", "ptbc", "vbc"] + KNN_TIER,
                     _T0M + ["p_true", "p_true_bc", "verbalized_bc"], None),
    # single_call: answer + token logprobs + verbalized confidence from ONE call
    "T0-single": (list(S1_FEATS), ["single_call"], None),
    "T0-single+kNN": (S1_FEATS + KNN_TIER, ["single_call"], None),
})
BASE_TIERS = ["T0-1call", "T0", "T1-xmodel", "T1-xjudge", "T1-ptrue", "T2", "T3"]


def tier_applies(cell: "Cell", tier: str) -> bool:
    """single_call tiers need a single_call signal, kNN tiers kNN features;
    otherwise the tier is left out for the cell (not imputed as constant)."""
    if tier.startswith("T0-single") and not any(f in cell.feats for f in S1_FEATS):
        return False
    if tier == "T1-xjudge" and "xj" not in cell.feats:  # no cross-judge run in this cell: left out, not imputed
        return False
    if "kNN" in tier and not any(f in cell.feats for f in KNN_TIER):
        return False
    return True


SCHEMES = ["within", "loto", "lomo"]
SCHEME_LABEL = {"within": "(i) within-cell 5-fold CV", "loto": "(ii) leave-one-task-out (same model)",
                "lomo": "(iii) leave-one-model-out (same task, item-disjoint)"}
LAMBDA = 1.0
K_FOLDS = 5
SEED = 0
FEW_ERRORS = 15  # cells with fewer wrong units are flagged
MIN_COVERAGE = 0.6  # a signal must have a value on >= 60% of units to be a cell's "best" reference / frontier point


# --------------------------------------------------------------------------- pure helpers

def read_jsonl_tolerant(path: Path, tries: int = 4, wait: float = 2.0) -> list[dict]:
    """All parseable lines of a JSONL file another process may be appending
    to: torn / partial lines are skipped; a failed open is retried."""
    text = ""
    for i in range(tries):
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace")
            break
        except OSError:
            if i == tries - 1:
                raise
            time.sleep(wait)
    out = []
    for ln in text.splitlines():
        if not ln.strip():
            continue
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            continue
    return out


def exec_signatures(rows: list[dict]) -> dict[str, str]:
    """exec-cache key -> behaviour signature ("RUN_FAILED" if the run did not
    produce one), for the signature-kind entries (as tasks/humanevalplus.py)."""
    import re
    from tasks.humanevalplus import SIG, SIG_KIND
    pat = re.compile(SIG + r"([0-9a-f]{64})")
    out = {}
    for r in rows:
        if r.get("kind") != SIG_KIND or "key" not in r:
            continue
        m = pat.search(r.get("stdout") or "")
        out[r["key"]] = m.group(1) if r.get("status") == "ok" and m else "RUN_FAILED"
    return out


def code_sig(sigs: dict[str, str], item_id: str, code: str | None) -> str | None:
    if code is None:
        return None
    from tasks.humanevalplus import SIG_KIND, ExecCache
    return sigs.get(ExecCache.key(SIG_KIND, str(item_id), code))


def agree_code(code_a: str | None, sig_a: str | None, code_b: str | None, sig_b: str | None) -> bool | None:
    """Functional agreement of two programs: identical text -> True; both
    signatures known -> equal signatures; otherwise unknown (None)."""
    if code_a is None or code_b is None:
        return False
    if code_a == code_b:
        return True
    if sig_a is not None and sig_b is not None:
        return sig_a == sig_b
    return None


def aligned(agree: bool | None, conf: float | None) -> float:
    """A method's confidence in ITS answer, turned into evidence about the
    primary answer: conf if they agree, -conf if not (NaN if unknown)."""
    if agree is None:
        return math.nan
    c = 0.5 if conf is None or (isinstance(conf, float) and math.isnan(conf)) else float(conf)
    return c if agree else -c


def pct_rank(x: np.ndarray) -> np.ndarray:
    """Percentile rank in [0, 1] (ties averaged) over the non-NaN values; NaN kept."""
    x = np.asarray(x, dtype=float)
    out = np.full(x.shape, np.nan)
    ok = ~np.isnan(x)
    if ok.sum() == 1:
        out[ok] = 0.5
    elif ok.sum() > 1:
        out[ok] = (D.rankdata(x[ok]) - 1) / (ok.sum() - 1)
    return out


def item_folds(item_ids: Sequence[str], k: int = K_FOLDS, seed: int = SEED) -> dict[str, int]:
    """Item -> fold, seeded permutation of the distinct items (round-robin)."""
    uniq = sorted(set(map(str, item_ids)))
    perm = np.random.default_rng(seed).permutation(len(uniq))
    return {uniq[j]: i % k for i, j in enumerate(perm)}


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def fit_logreg(X: np.ndarray, y: np.ndarray, lam: float = LAMBDA, iters: int = 100) -> np.ndarray:
    """L2-penalized logistic regression (intercept unpenalized) by Newton's
    method. Returns [intercept, w...]. One class only -> constant model."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, d = X.shape
    w = np.zeros(d + 1)
    if n == 0 or y.min() == y.max():
        w[0] = 0.0 if n == 0 else (30.0 if y[0] == 1 else -30.0)
        return w
    Xb = np.column_stack([np.ones(n), X])
    R = lam * np.eye(d + 1)
    R[0, 0] = 0.0
    for _ in range(iters):
        p = _sigmoid(Xb @ w)
        g = Xb.T @ (p - y) + R @ w
        H = (Xb * (p * (1 - p))[:, None]).T @ Xb + R + 1e-9 * np.eye(d + 1)
        step = np.linalg.solve(H, g)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def predict_logreg(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, float)
    return _sigmoid(w[0] + X @ w[1:])


def _pair_scores(p: dict, q: dict, cost: str, score: str) -> tuple[float, float, float, float] | None:
    """(cost_p, score_p, cost_q, score_q), averaged over the models both points
    have when they carry per-model values ("_per": {model: (score, cov, usd, calls)})."""
    if "_per" in p and "_per" in q:
        common = sorted(set(p["_per"]) & set(q["_per"]))
        if not common:
            return None
        idx = {"auroc": 0, "cov95": 1, "usd": 2, "calls": 3}
        ci, si = idx[cost], idx[score]
        f = lambda d, i: float(np.mean([d[m][i] for m in common]))  # noqa: E731
        return f(p["_per"], ci), f(p["_per"], si), f(q["_per"], ci), f(q["_per"], si)
    if None in (p.get(cost), p.get(score), q.get(cost), q.get(score)):
        return None
    return p[cost], p[score], q[cost], q[score]


def dominated(points: list[dict], cost: str = "usd", score: str = "auroc") -> set[str]:
    """Names of points for which another point is no more expensive and at
    least as good, and strictly better in one of the two (compared on the
    models both points have, when per-model values are given)."""
    out = set()
    for p in points:
        for q in points:
            if q is p:
                continue
            s = _pair_scores(p, q, cost, score)
            if s is None:
                continue
            cp, sp, cq, sq = s
            if cq <= cp + 1e-12 and sq >= sp - 1e-12 and (cq < cp - 1e-12 or sq > sp + 1e-12):
                out.add(p["name"])
                break
    return out


def binary_summary(score: Sequence[float | None], correct: Sequence[bool]) -> dict[str, Any]:
    """Agree-subset share and accuracy of a {0, 1} (or 0..1 vote) score:
    'agree' = top score value (1)."""
    s = np.array([np.nan if v is None else v for v in score], float)
    y = np.asarray(correct, bool)
    have = ~np.isnan(s)
    top = have & (s >= 1 - 1e-9)
    rest = have & ~top
    return {"coverage_known": float(have.mean()) if s.size else math.nan,
            "agree_share": float(top.sum() / len(s)) if s.size else math.nan,
            "agree_acc": float(y[top].mean()) if top.any() else math.nan,
            "disagree_acc": float(y[rest].mean()) if rest.any() else math.nan,
            "n_distinct": int(len(np.unique(s[have]))) if have.any() else 0}


# --------------------------------------------------------------------------- loading

def select_runs(rows: list[dict]) -> dict[tuple[str, str, str], dict]:
    """(model short, task, method) -> run: full label set, the largest scored
    run with n_requested <= the task's cap (200; mbppplus 376); ties ->
    complete, larger n_requested, later prompt_version."""
    best: dict[tuple, tuple] = {}
    for r in rows:
        if r["label_subsampled"] or r["variant"] not in TASKS or r["model"] not in MODELS \
                or r["method"] not in METHODS or r["n_requested"] < 100:
            continue
        if r["n_requested"] > N_CAP.get(r["variant"], 200):
            continue
        key = (MODELS[r["model"]], r["variant"], r["method"])
        rank = (r["n"], bool(r["complete"]), r["n_requested"], str(r.get("prompt_version") or ""))
        if key not in best or rank > best[key][0]:
            best[key] = (rank, r)
    return {k: v[1] for k, v in best.items()}


def discover_tasks(rows: list[dict]) -> list[str]:
    """Append to TASKS every new task variant of the results tables that has
    full-label-set verbalized_numeric runs (n >= 100) for at least two of the
    MODELS (e.g. a new extraction or pairwise-judging task). Returns the new ones."""
    for r in rows:
        VARIANT_TASK.setdefault(r["variant"], r["task"])
    vn = Counter()
    for r in rows:
        if r["method"] == "verbalized_numeric" and r["model"] in MODELS and not r["label_subsampled"] \
                and r["n_requested"] >= 100:
            vn[(r["variant"], r["model"])] += 1
    per = Counter(v for v, _ in vn)
    new = sorted(v for v, c in per.items() if c >= 2 and v not in TASKS and v not in EXCLUDE_TASKS)
    TASKS.extend(new)
    for v in new:  # an A/B-flipped variant is one family with its seeded variant (held out together in LOTO)
        if v.endswith("-flip"):
            FAMILY.setdefault(v, v[: -len("-flip")])
    return new


def load() -> tuple[dict, dict[str, list[dict]]]:
    import harness.store as store
    runs = D._retry(store.load_runs)
    rows = []
    for d in runs:
        meta, m = d["meta"], d["metrics"]
        rows.append({"run_id": meta["run_id"], "task": meta["task"], "variant": meta.get("variant", meta["task"]),
                     "method": meta["method"], "model": meta["model"], "n": m["n"],
                     "n_requested": meta.get("n_requested", m["n"]), "complete": meta["complete"],
                     "label_subsampled": bool(meta.get("label_subsampled")), "unit": m.get("unit") or "item",
                     "n_items": m.get("n_items") or m["n"], "accuracy": m["accuracy"], "auroc": m["auroc"],
                     "auroc_note": m.get("auroc_note"), "prompt_version": meta.get("prompt_version")})
    discover_tasks(rows)
    sel = select_runs(rows)
    preds = D._retry(store.load_predictions)
    return sel, preds


KNOWN_KIND = {"sroie": "fields", "bfcl": "calls", "humanevalplus": "code", "mbppplus": "code",
              "banking77": "label", "clinc150": "label", "rewardbench": "label", "rewardbench-flip": "label"}
_KIND_CACHE: dict[str, str] = {}


def task_obj_of(task: str):
    """The task object of a variant (registry name), or None if it cannot be built."""
    try:
        return D._task(VARIANT_TASK.get(task, task))
    except Exception:
        return None


def kind_of(task: str) -> str:
    """fields (SROIE) / calls (BFCL) / code / label; a NEW task with
    per-unit grading (a StructuredTask: grade_units) is 'units' (generic
    per-unit extraction), anything else (e.g. pairwise judging) 'label'."""
    if task in KNOWN_KIND:
        return KNOWN_KIND[task]
    if task not in _KIND_CACHE:
        obj = task_obj_of(task)
        _KIND_CACHE[task] = "units" if obj is not None and hasattr(obj, "grade_units") else "label"
    return _KIND_CACHE[task]


def norm_unit_value(v: Any) -> str | None:
    """Generic comparable form of a unit value (new extraction tasks)."""
    if v is None:
        return None
    if isinstance(v, (list, tuple)):  # a set-valued field (e.g. entity lists): order-free
        v = sorted({norm_unit_value(x) or "" for x in v})
    s = v if isinstance(v, str) else json.dumps(v, sort_keys=True, ensure_ascii=False)
    return " ".join(s.split()).strip().lower()


def unit_values(task_obj, answer: str | None, gold: str) -> dict[str, str | None]:
    """{unit key: normalised value} of an answer (generic 'units' kind)."""
    if task_obj is None or answer is None:
        return {}
    try:
        return {u["key"]: norm_unit_value(u["value"]) for u in task_obj.grade_units(answer, gold)
                if u["key"] is not None}
    except Exception:
        return {}


def rec_cost(model: str, rec: dict) -> tuple[float, float]:
    """(usd, own calls) of one record, without any re-used answer call."""
    u = rec.get("usage") or {}
    c = pricing.usage_cost(model, u)
    return (c or 0.0), float(u.get("n_calls") or 0)


# --------------------------------------------------------------------------- per-answer views

def _json(s: str | None):
    if s is None:
        return None
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return None


class View:
    """Comparable view of one record's answer, per task kind."""

    def __init__(self, kind: str, rec: dict, sigs: dict[str, str], task_obj=None):
        self.kind, self.rec = kind, rec
        self.answer = rec.get("answer")
        ex = rec.get("extra") or {}
        self.uc = ex.get("unit_confidence") or {}
        self.conf = rec.get("confidence")
        if kind == "units":
            self.uvals = unit_values(task_obj, self.answer, rec.get("gold"))
        elif kind == "fields":
            from tasks.sroie import FIELDS, normalize_field
            a = _json(self.answer)
            self.fields = None if a is None else {f: normalize_field(f, a.get(f)) for f in FIELDS}
        elif kind == "calls":
            from tasks.bfcl import call_key
            calls = _json(self.answer) or []
            self.calls = [call_key(c) for c in calls]
            self.call_conf: dict[str, float] = {}
            for i, k in enumerate(self.calls):
                c = self.uc.get(str(i))
                if c is not None:
                    self.call_conf[k] = max(self.call_conf.get(k, -1.0), float(c))
        elif kind == "code":
            self.sig = code_sig(sigs, rec["item_id"], self.answer)

    def unit_conf(self, key: str | None) -> float | None:
        if self.kind in ("fields", "calls", "units"):
            return None if key is None else self.uc.get(key)
        return self.conf

    def agrees(self, kind: str, unit_value: Any, field: str | None, other_code: str | None = None,
               other_sig: str | None = None) -> bool | None:
        """Does THIS answer agree with a unit of the primary answer?"""
        if kind == "label":
            return self.answer is not None and unit_value is not None and self.answer == unit_value
        if kind == "units":
            return unit_value is not None and self.uvals.get(field) == unit_value
        if kind == "fields":
            return self.fields is not None and unit_value is not None and self.fields[field] == unit_value
        if kind == "calls":
            return unit_value in set(self.calls)
        return agree_code(other_code, other_sig, self.answer, self.sig)

    def own_conf_for(self, kind: str, unit_value: Any, field: str | None, agree: bool | None) -> float | None:
        if kind in ("fields", "units"):
            return self.uc.get(field)
        if kind == "calls":
            if agree:
                return self.call_conf.get(unit_value)
            return max(self.call_conf.values()) if self.call_conf else None
        return self.conf


def sc_share(kind: str, rec: dict, unit_value: Any, field: str | None, vn_code: str | None,
             vn_sig: str | None, sigs: dict[str, str], task_obj=None) -> tuple[float, bool]:
    """Share of the self-consistency samples that agree with a primary-answer
    unit; (value, used_fallback). Code without the primary answer's signature
    falls back to the method's own (native) confidence."""
    ex = rec.get("extra") or {}
    n = int(ex.get("n_samples") or 5)
    samples = ex.get("samples") or []
    if kind == "label":
        return sum(s is not None and s == unit_value for s in samples) / n, False
    if kind == "units":
        hit = 0
        for s in samples:
            s = s if isinstance(s, str) or s is None else json.dumps(s)
            hit += unit_value is not None and unit_values(task_obj, s, rec.get("gold")).get(field) == unit_value
        return hit / n, False
    if kind == "fields":
        votes = (ex.get("votes") or {}).get(field) or {}
        return (votes.get(unit_value, 0) / n if unit_value is not None else 0.0), False
    if kind == "calls":
        from tasks.bfcl import call_key
        hit = 0
        for s in samples:
            calls = _json(s) if isinstance(s, str) else s
            if isinstance(calls, list) and unit_value in {call_key(c) for c in calls if isinstance(c, dict)}:
                hit += 1
        return hit / n, False
    # code
    if vn_code is None:
        return 0.0, False
    agree = [agree_code(vn_code, vn_sig, s, code_sig(sigs, rec["item_id"], s)) for s in samples]
    if vn_sig is None and not any(agree):
        c = rec.get("confidence")
        return (math.nan if c is None else float(c)), True
    return sum(bool(a) for a in agree) / n, False


S1_ALIASES = {"tl": ("tl", "token_logprobs", "token_logprob", "logprobs", "logprob"),
              "vn": ("vn", "verbalized_numeric", "verbalized", "numeric", "verbal"),
              "vc": ("vc", "verbalized_categorical", "categorical")}
CATEGORICAL = {"high": 0.9, "medium": 0.6, "low": 0.3, "very high": 0.97, "very low": 0.1}


def _as_conf(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return None if isinstance(v, float) and math.isnan(v) else float(v)
    if isinstance(v, str):
        s = v.strip().lower()
        if s in CATEGORICAL:
            return CATEGORICAL[s]
        try:
            return float(s)
        except ValueError:
            return None
    return None


def single_call_signals(rec: dict) -> dict[str, tuple[float | None, dict[str, float]]]:
    """{signal (tl / vn / vc): (item-level confidence, {unit key: confidence})}
    from a single_call record. Looked up in `extra` under any of these layouts
    (alias = e.g. tl / token_logprobs, vn / verbalized_numeric, vc / ...):
      extra[f"conf_{alias}"] = float, extra[f"unit_conf_{alias}"] = {unit: float}  (methods/single_call.py)
      extra["confidences" | "signals" | "signal_confidence"][alias] = float or {unit: float}
      extra["unit_confidences" | "unit_signals"][alias] = {unit: float}
      extra[f"{alias}_confidence" | f"confidence_{alias}" | alias] = float or {unit: float}
      extra[f"unit_confidence_{alias}" | f"{alias}_unit_confidence"] = {unit: float}
    A nested {"confidence": x, "unit_confidence": {...}} value is also understood."""
    ex = rec.get("extra") or {}
    out: dict[str, tuple[float | None, dict[str, float]]] = {}

    def absorb(val, item, units):
        if isinstance(val, dict):
            if "confidence" in val or "unit_confidence" in val:
                c = _as_conf(val.get("confidence"))
                item = item if c is None else c
                for k, x in (val.get("unit_confidence") or {}).items():
                    if _as_conf(x) is not None:
                        units[str(k)] = _as_conf(x)
            else:
                for k, x in val.items():
                    if _as_conf(x) is not None:
                        units[str(k)] = _as_conf(x)
        else:
            c = _as_conf(val)
            item = item if c is None else c
        return item

    for sig, aliases in S1_ALIASES.items():
        item, units = None, {}
        for a in aliases:
            for box in ("confidences", "signals", "signal_confidence", "unit_confidences", "unit_signals"):
                d = ex.get(box)
                if isinstance(d, dict) and a in d:
                    item = absorb(d[a], item, units)
            for k in (f"conf_{a}", f"unit_conf_{a}", f"{a}_confidence", f"confidence_{a}", a,
                      f"unit_confidence_{a}", f"{a}_unit_confidence"):
                if k in ex:
                    item = absorb(ex[k], item, units)
        if item is not None or units:
            out[sig] = (item, units)
    return out


# --------------------------------------------------------------------------- cells

class Cell:
    def __init__(self, task: str, model: str):
        self.task, self.model = task, model
        self.items: list[str] = []      # per unit
        self.unit: list[str] = []
        self.correct: list[bool] = []
        self.scorable: list[bool] = []  # False = BFCL missed call (no confidence anywhere)
        self.feats: dict[str, np.ndarray] = {}
        self.cost: dict[str, dict[str, float]] = {}  # method -> {"usd", "calls", "reuses_vn"} per item
        self.native_auroc: dict[str, float | None] = {}
        self.notes: dict[str, Any] = {}
        self.n_items = 0
        # nearest-neighbour inputs, per unit (None for unscorable units)
        self.text: dict[str, list[str | None]] = {"in": [], "ia": []}
        self.group: list[str] = []
        self.anskey: list[str | None] = []
        self.knn_units: dict[str, Any] = {}   # mode -> knn.Units over the scorable units
        self._kcache: dict[tuple, np.ndarray] = {}

    @property
    def y(self) -> np.ndarray:
        return np.asarray(self.correct, bool)

    @property
    def n_errors(self) -> int:
        return int(sum((not c) and s for c, s in zip(self.correct, self.scorable)))

    def conf(self, name: str) -> list[float | None]:
        v = self.feats.get(name)
        if v is None:
            return [None] * len(self.correct)
        return [None if (not s or math.isnan(x)) else float(x) for x, s in zip(v, self.scorable)]


_RB_CACHE: dict[str, dict[str, tuple[str, str, str]]] = {}
TXT_IN, TXT_RESP, TXT_ANS = 1500, 700, 800  # character budgets (the embedder truncates at 512 tokens anyway)


def rb_items(task: str) -> dict[str, tuple[str, str, str]]:
    """Pairwise-judging item id -> (prompt, response A, response B) in this
    variant's A/B order, from the local dataset copy (the stored record input
    is the prompt only), for RewardBench and any RewardBench-style task (e.g.
    a second pairwise-judging dataset); {} if unavailable."""
    if task not in _RB_CACHE:
        _RB_CACHE[task] = {}
        try:
            from tasks.rewardbench import RewardBench
            base = RewardBench() if FAMILY.get(task, task) == "rewardbench" else task_obj_of(task)
            if isinstance(base, RewardBench):
                t = type(base)(ab_order="flipped") if task.endswith("-flip") else base
                _RB_CACHE[task] = {str(it.id): (it.input, it.meta["response_a"], it.meta["response_b"])
                                   for it in t.all_items()}
        except Exception:
            _RB_CACHE[task] = {}
    return _RB_CACHE[task]


def unit_text(task: str, kind: str, rec: dict, field: str | None, shown: str | None,
              rb: dict[str, tuple[str, str, str]]) -> tuple[str, str]:
    """(input text, input+answer text) of one unit for the embedder. The input
    is what the agent saw (RewardBench: prompt + both responses); the answer
    part is this unit's answer (label / verdict + preferred response / code /
    SROIE field = value / BFCL call JSON)."""
    inp = str(rec.get("input") or "")
    ans = "" if shown is None else str(shown)
    r = rb.get(str(rec.get("item_id")))
    if r is not None:
        p, a, b = r
        t_in = f"{p[:TXT_IN]}\n\nResponse A: {a[:TXT_RESP]}\n\nResponse B: {b[:TXT_RESP]}"
        pref = a if ans.strip().upper() == "A" else b if ans.strip().upper() == "B" else ""
        return t_in, f"{p[:TXT_IN]}\n\nPreferred response ({ans}): {pref[:TXT_ANS]}"
    if kind in ("fields", "units") and field is not None:
        return inp[:TXT_IN * 2], f"{field} = {ans[:TXT_ANS]}\n\n{inp[:TXT_IN * 2]}"
    if kind == "calls":
        return inp[:TXT_IN], f"{inp[:TXT_IN]}\n\nCall: {ans[:TXT_ANS]}"
    if kind == "code":
        return inp[:TXT_IN], f"{inp[:TXT_IN]}\n\n{ans[:TXT_IN]}"
    return inp[:TXT_IN], f"{inp[:TXT_IN]}\n\nAnswer: {ans[:TXT_ANS]}"


def build_cells(sel: dict, preds: dict[str, list[dict]]) -> dict[tuple[str, str], Cell]:
    sig_cache = {t: exec_signatures(read_jsonl_tolerant(p)) for t, p in EXEC_CACHES.items() if p.exists()}
    vn_recs: dict[tuple[str, str], dict[str, dict]] = {}
    for (model, task, method), r in sel.items():
        if method == "verbalized_numeric":
            vn_recs[(model, task)] = {str(x["item_id"]): x for x in preds.get(r["run_id"]) or []}
    cells = {}
    for (model, task), vn in sorted(vn_recs.items()):
        kind = kind_of(task)
        sigs = sig_cache.get(task, {})
        cell = Cell(task, model)
        task_obj = D._task(task) if kind in ("fields", "calls") else task_obj_of(task) if kind == "units" else None
        rb = rb_items(task)
        runs = {m: sel.get((model, task, m)) for m in METHODS}
        recs = {m: {str(x["item_id"]): x for x in preds.get(r["run_id"]) or []} for m, r in runs.items() if r}
        others = [o for o in MODELS.values() if o != model and (o, task) in vn_recs]
        items = sorted(vn)
        cell.n_items = len(items)
        F: dict[str, list[float]] = {k: [] for k in
                                     ["vn", "len", "vc", "vc_agree", "tl", "tl_agree", "pt", "lj", "adv", "ptbc",
                                      "vbc", "xj", "sc", "sc_native", "s1_agree"] + S1_FEATS + [f"x_{o}" for o in others]}
        mismatch = Counter()
        sc_fallback = [0, 0]
        for it in items:
            rec = vn[it]
            v = View(kind, rec, sigs, task_obj)
            # units of the primary answer:
            # (unit name, key, value, length, correct, field, shown answer text, neighbour group, answer key)
            units = []
            if kind in ("label", "code"):
                ans = rec.get("answer")
                units.append(("", "", ans, len(ans or ""), bool(rec["correct"]), None, ans, "",
                              ans if kind == "label" else None))
            elif kind == "fields":
                a = _json(rec.get("answer")) or {}
                for u in task_obj.grade_units(rec.get("answer"), rec["gold"]):
                    f = u["key"]
                    units.append((u["unit"], f, None if v.fields is None else v.fields[f],
                                  len(str(a.get(f) or "")), bool(u["correct"]), f, a.get(f), f, None))
            elif kind == "units":
                for u in task_obj.grade_units(rec.get("answer"), rec["gold"]):
                    k = u["key"]
                    if k is None:
                        units.append((u["unit"], None, None, 0, False, None, None, "", None))
                    else:
                        units.append((u["unit"], k, v.uvals.get(k), len(str(u["value"] or "")), bool(u["correct"]),
                                      k, u["value"], str(u.get("group") or k), None))
            else:
                calls = _json(rec.get("answer")) or []
                for u in task_obj.grade_units(rec.get("answer"), rec["gold"]):
                    k = u["key"]
                    if k is None:
                        units.append((u["unit"], None, None, 0, False, None, None, "", None))
                    else:
                        c = calls[int(k)]
                        units.append((u["unit"], k, v.calls[int(k)], len(json.dumps(c)), bool(u["correct"]), None,
                                      json.dumps(c, sort_keys=True), "",
                                      c.get("name") if isinstance(c, dict) else None))
            mviews = {m: View(kind, recs[m][it], sigs, task_obj) for m in recs
                      if it in recs[m] and m != "verbalized_numeric"}
            xviews = {o: View(kind, vn_recs[(o, task)][it], sigs, task_obj) for o in others
                      if it in vn_recs[(o, task)]}
            s1 = single_call_signals(recs["single_call"][it]) if "single_call" in mviews else {}
            for m in SAME_ANSWER:
                if m in mviews and mviews[m].answer != rec.get("answer"):
                    mismatch[m] += 1
            for uname, key, value, length, corr, field, shown, group, akey in units:
                cell.items.append(it)
                cell.unit.append(uname)
                cell.correct.append(corr)
                miss = kind in ("calls", "units") and key is None
                cell.scorable.append(not miss)
                if miss:
                    for k in F:
                        F[k].append(math.nan)
                    cell.text["in"].append(None)
                    cell.text["ia"].append(None)
                    cell.group.append("")
                    cell.anskey.append(None)
                    continue
                t_in, t_ia = unit_text(task, kind, rec, field, shown, rb)
                cell.text["in"].append(t_in)
                cell.text["ia"].append(t_ia)
                cell.group.append(group)
                cell.anskey.append(akey)
                # single_call: own answer; each signal aligned to the VN answer like vc / tl
                if s1:
                    mv = mviews["single_call"]
                    ag = mv.agrees(kind, value, field, rec.get("answer"), getattr(v, "sig", None))
                    F["s1_agree"].append(math.nan if ag is None else float(ag))
                    for sg in S1_SIGNALS:
                        if sg not in s1:
                            F[f"s1_{sg}"].append(math.nan)
                            continue
                        ic, uc = s1[sg]
                        r2 = dict(recs["single_call"][it])
                        r2["confidence"] = ic
                        r2["extra"] = {**(r2.get("extra") or {}), "unit_confidence": uc}
                        oc = View(kind, r2, sigs, task_obj).own_conf_for(kind, value, field, ag)
                        F[f"s1_{sg}"].append(aligned(ag, oc) if ag is not None else
                                             (math.nan if oc is None else float(oc)))
                else:
                    F["s1_agree"].append(math.nan)
                    for sg in S1_SIGNALS:
                        F[f"s1_{sg}"].append(math.nan)
                c = v.unit_conf(key)
                F["vn"].append(math.nan if c is None else float(c))
                F["len"].append(float(length))
                for m in OWN_ANSWER:
                    f = FEAT_OF[m]
                    if m not in mviews:
                        F[f].append(math.nan)
                        F[f + "_agree"].append(math.nan)
                        continue
                    mv = mviews[m]
                    ag = mv.agrees(kind, value, field, rec.get("answer"), getattr(v, "sig", None))
                    oc = mv.own_conf_for(kind, value, field, ag)
                    # code with undecidable agreement: fall back to the method's own confidence
                    F[f].append(aligned(ag, oc) if ag is not None else (math.nan if oc is None else float(oc)))
                    F[f + "_agree"].append(math.nan if ag is None else float(ag))
                for m in SAME_ANSWER:
                    f = FEAT_OF[m]
                    cc = mviews[m].unit_conf(key) if m in mviews else None
                    F[f].append(math.nan if cc is None else float(cc))
                if "self_consistency" in mviews:
                    scv = mviews["self_consistency"]
                    s, fb = sc_share(kind, recs["self_consistency"][it], value, field, rec.get("answer"),
                                     getattr(v, "sig", None), sigs, task_obj)
                    sc_fallback[0] += fb
                    sc_fallback[1] += 1
                    F["sc"].append(s)
                    if kind == "calls":
                        nc = scv.call_conf.get(value, max(scv.call_conf.values()) if scv.call_conf else None)
                    else:
                        nc = scv.unit_conf(field if kind in ("fields", "units") else key)
                    F["sc_native"].append(math.nan if nc is None else float(nc))
                else:
                    F["sc"].append(math.nan)
                    F["sc_native"].append(math.nan)
                for o in others:
                    if o not in xviews:
                        F[f"x_{o}"].append(math.nan)
                        continue
                    ag = xviews[o].agrees(kind, value, field, rec.get("answer"), getattr(v, "sig", None))
                    F[f"x_{o}"].append(math.nan if ag is None else float(ag))
        cell.feats = {k: np.asarray(x, float) for k, x in F.items() if not np.isnan(np.asarray(x, float)).all()}
        # costs per item (on this cell's items), own calls only; re-used VN call flagged
        for m, rr in recs.items():
            cs = [rec_cost(FULL_OF[model], rr[it]) for it in items if it in rr]
            reuse = any(((rr[it].get("usage") or {}).get("n_calls_reused") or 0) > 0 for it in items if it in rr)
            if cs:
                cell.cost[m] = {"usd": float(np.mean([c[0] for c in cs])), "calls": float(np.mean([c[1] for c in cs])),
                                "reuses_vn": reuse or m in SAME_ANSWER}
        for m, r in runs.items():
            if r:
                cell.native_auroc[m] = D.run_auroc(r)
        cell.notes = {"same_answer_mismatch": dict(mismatch), "others": others,
                      "sc_code_fallback": sc_fallback if kind == "code" else None,
                      "s1_signals": sorted({s for it in items if it in recs.get("single_call", {})
                                            for s in single_call_signals(recs["single_call"][it])})}
        cells[(model, task)] = cell
    # cross-model derived features (need the other cells' costs)
    for (model, task), cell in cells.items():
        others = cell.notes["others"]
        xcost = {o: cells[(o, task)].cost.get("verbalized_numeric", {}).get("usd") for o in others}
        cheap = CHEAP_CHECKER if CHEAP_CHECKER in others else \
            min((o for o in others if xcost[o] is not None), key=lambda o: xcost[o], default=None)
        cell.notes["cheap_checker"] = cheap
        cell.notes["checker_cost"] = {o: cells[(o, task)].cost.get("verbalized_numeric") for o in others}
        if cheap is not None and f"x_{cheap}" in cell.feats:
            cell.feats["x_cheap"] = cell.feats[f"x_{cheap}"]
        xs = [cell.feats[f"x_{o}"] for o in others if f"x_{o}" in cell.feats]
        if xs:
            with np.errstate(invalid="ignore"):
                M = np.vstack(xs)
                cnt = (~np.isnan(M)).sum(0)
                cell.feats["x_vote"] = np.where(cnt > 0, np.nansum(M, 0) / np.maximum(cnt, 1), np.nan)
    return cells


# --------------------------------------------------------------------------- nearest-neighbour history signals

def _sc_index(cell: Cell) -> np.ndarray:
    return np.flatnonzero(np.asarray(cell.scorable, bool))


def _unit_folds(cell: Cell, seed: int = SEED) -> np.ndarray:
    """Fold of each scorable unit: the same item folds as stack_within."""
    items = np.asarray(cell.items)[_sc_index(cell)]
    f = item_folds(items, K_FOLDS, seed)
    return np.array([f[i] for i in items])


def _full_feat(cell: Cell, vals: np.ndarray) -> np.ndarray:
    out = np.full(len(cell.correct), np.nan)
    out[_sc_index(cell)] = vals
    return out


def attach_knn(cells: dict, embedder, seed: int = SEED, verbose: bool = False) -> dict[str, Any]:
    """Embed every scorable unit (input / input+answer), then add the
    out-of-fold kNN features of KNN_FEATS (history = the cell's other item
    folds, same model) and KNNX_FEATS (history = the other models' units on
    the same task, minus the fold's items) to cell.feats. Returns timing info."""
    from analysis import knn as K
    t0 = time.time()
    for cell in cells.values():
        sc = _sc_index(cell)
        for mode in ("in", "ia"):
            texts = [cell.text[mode][i] for i in sc]
            E = np.asarray(embedder(texts), float) if texts else np.zeros((0, 1))
            cell.knn_units[mode] = K.Units(K.normalise(E) if len(E) else E,
                                           np.asarray(cell.correct, bool)[sc], np.asarray(cell.items, str)[sc],
                                           np.asarray(cell.group, str)[sc], np.asarray(cell.anskey, object)[sc])
    t_embed = time.time() - t0
    t1 = time.time()
    for (model, task), cell in sorted(cells.items()):
        if not len(_sc_index(cell)):
            continue
        folds = _unit_folds(cell, seed)
        params = {}
        for name, (kind, mode) in KNN_FEATS.items():
            u = cell.knn_units[mode]
            if kind == "knnans" and all(a is None for a in u.ans):
                continue
            if kind == "prior" and len(set(u.groups)) <= 1:
                continue
            cell.feats[name] = _full_feat(cell, K.oof(u, folds, kind, None, seed))
            params[name] = K.select_param(u, kind, seed)
        for name, (kind, mode) in KNNX_FEATS.items():
            pool = [c.knn_units[mode] for (m2, t2), c in cells.items() if t2 == task and m2 != model
                    and len(c.knn_units.get(mode, ())) > 0]
            if pool:
                cell.feats[name] = _full_feat(cell, K.oof_external(cell.knn_units[mode], folds,
                                                                   K.Units.concat(pool), kind, seed))
        cell.notes["knn_params"] = params
        if verbose:
            print(f"  knn {model}/{task}: {params}")
    return {"embed_s": t_embed, "score_s": time.time() - t1,
            "n_embedded": getattr(embedder, "n_computed", None), "model_s": getattr(embedder, "seconds", None)}


def knn_fold_override(cell: Cell, feats: Sequence[str], test_mask: np.ndarray, seed: int = SEED
                      ) -> dict[str, np.ndarray]:
    """Leak-free kNN columns for one outer fold of within-cell stacking:
    test units scored against the training units (parameter chosen on them);
    training units scored out-of-fold WITHIN the training units with that
    parameter. test_mask is over the scorable units. Values over the scorable
    units (pct-ranked later by design)."""
    from analysis import knn as K
    out = {}
    tr, te = np.flatnonzero(~test_mask), np.flatnonzero(test_mask)
    key0 = tuple(te.tolist())
    for f in feats:
        if f not in KNN_FEATS or f not in cell.feats:
            continue
        ck = ("within", f, hash(key0))
        if ck not in cell._kcache:
            kind, mode = KNN_FEATS[f]
            u = cell.knn_units[mode]
            utr = u.take(tr)
            p = K.select_param(utr, kind, seed)
            v = np.full(len(u), np.nan)
            v[te] = K.predict(u.take(te), utr, kind, p, seed)
            v[tr] = K.oof(utr, K.inner_folds(utr.items, min(K_FOLDS, len(set(utr.items))), seed), kind, p, seed)
            cell._kcache[ck] = v
        out[f] = cell._kcache[ck]
    return out


def knn_subset_override(cell: Cell, feats: Sequence[str], keep: np.ndarray, seed: int = SEED
                        ) -> dict[str, np.ndarray]:
    """kNN columns of a TRAINING cell restricted to the units in `keep` (over
    scorable units): out-of-fold within the kept units only, so no label of a
    dropped item (e.g. the LOMO test fold's items) is used. NaN elsewhere."""
    from analysis import knn as K
    out = {}
    idx = np.flatnonzero(keep)
    for f in feats:
        if f not in KNN_FEATS or f not in cell.feats:
            continue
        ck = ("subset", f, hash(tuple(idx.tolist())))
        if ck not in cell._kcache:
            kind, mode = KNN_FEATS[f]
            u = cell.knn_units[mode].take(idx)
            v = np.full(len(keep), np.nan)
            if len(idx):
                v[idx] = K.oof(u, K.inner_folds(u.items, min(K_FOLDS, len(set(u.items))), seed), kind, None, seed)
            cell._kcache[ck] = v
        out[f] = cell._kcache[ck]
    return out


# --------------------------------------------------------------------------- costs

def method_cost(cell: Cell, m: str) -> dict[str, float] | None:
    """Total per-item cost of a single method used alone, including the VN
    answer call it re-uses (and, for an aligned own-answer signal, the VN
    answer it is aligned to)."""
    c = cell.cost.get(m)
    vn = cell.cost.get("verbalized_numeric")
    if c is None or vn is None:
        return None
    if m == "verbalized_numeric":
        return dict(c)
    return {"usd": c["usd"] + vn["usd"], "calls": c["calls"] + vn["calls"]}


def checker_cost(cells: dict, cell: Cell, which: str) -> dict[str, float]:
    others = cell.notes["others"] if which == "all" else [cell.notes["cheap_checker"]] if \
        cell.notes.get("cheap_checker") else []
    usd = calls = 0.0
    for o in others:
        c = cell.notes["checker_cost"].get(o)
        if c:
            usd += c["usd"]
            calls += c["calls"]
    return {"usd": usd, "calls": calls}


def tier_cost(cells: dict, cell: Cell, tier: str) -> dict[str, float]:
    feats, methods, checkers = TIERS[tier]
    usd = calls = 0.0
    for m in methods:
        has = FEAT_OF[m] in cell.feats or (m == "single_call" and any(f in cell.feats for f in S1_FEATS))
        if m in cell.cost and (m == "verbalized_numeric" or has):
            usd += cell.cost[m]["usd"]
            calls += cell.cost[m]["calls"]
    if checkers:
        x = checker_cost(cells, cell, checkers)
        usd += x["usd"]
        calls += x["calls"]
    return {"usd": usd, "calls": calls}


def xmodel_cost(cells: dict, cell: Cell, which: str) -> dict[str, float]:
    vn = cell.cost["verbalized_numeric"]
    x = checker_cost(cells, cell, which)
    return {"usd": vn["usd"] + x["usd"], "calls": vn["calls"] + x["calls"]}


# --------------------------------------------------------------------------- stacking

def design(cell: Cell, feats: list[str], override: dict[str, np.ndarray] | None = None) -> np.ndarray:
    """Scorable units x tier features: percentile ranks within the cell
    (binary agreement flags kept as 0/1), missing -> 0.5. override: feature
    -> values over the scorable units (fold-specific kNN columns), ranked
    over their non-NaN entries."""
    sc = np.asarray(cell.scorable, bool)
    cols = []
    for f in feats:
        if override and f in override:
            col = pct_rank(override[f])
            col[np.isnan(col)] = 0.5
            cols.append(col)
            continue
        v = cell.feats.get(f)
        if v is None:
            cols.append(np.full(sc.sum(), 0.5))
            continue
        v = v[sc]
        binary = f in BINARY or (f.startswith("x_") and f != "x_vote")
        col = v.copy() if binary else pct_rank(v)
        col[np.isnan(col)] = 0.5
        cols.append(col)
    return np.column_stack(cols) if cols else np.zeros((sc.sum(), 0))


def _full(cell: Cell, p: np.ndarray) -> list[float | None]:
    out, it = [], iter(p)
    for s in cell.scorable:
        out.append(float(next(it)) if s else None)
    return out


def stack_within(cell: Cell, feats: list[str], seed: int = SEED) -> list[float | None]:
    if len(feats) == 1:  # a single signal is its own (monotone) score; fitting it only adds CV noise
        return _full(cell, design(cell, feats)[:, 0])
    X = design(cell, feats)
    sc = np.asarray(cell.scorable, bool)
    y = cell.y[sc].astype(float)
    items = np.asarray(cell.items)[sc]
    fold = item_folds(items, K_FOLDS, seed)
    fa = np.array([fold[i] for i in items])
    has_knn = any(f in KNN_FEATS and f in cell.feats for f in feats)
    p = np.zeros(len(y))
    for k in range(K_FOLDS):
        te = fa == k
        if not te.any():
            continue
        Xk = design(cell, feats, knn_fold_override(cell, feats, te, seed)) if has_knn else X
        w = fit_logreg(Xk[~te], y[~te])
        p[te] = predict_logreg(w, Xk[te])
    return _full(cell, p)


def stack_transfer(train: list[Cell], test: Cell, feats: list[str], seed: int = SEED,
                   item_disjoint: bool = False) -> list[float | None]:
    """Train on other cells, predict `test`. item_disjoint: 5 item folds, and
    training units whose item is in the test fold are dropped (LOMO)."""
    Xt = design(test, feats)
    sct = np.asarray(test.scorable, bool)
    if len(feats) == 1:
        return _full(test, Xt[:, 0])
    if not train:
        return [None] * len(test.correct)
    Xs = [design(c, feats) for c in train]
    ys = [c.y[np.asarray(c.scorable, bool)].astype(float) for c in train]
    its = [np.asarray(c.items)[np.asarray(c.scorable, bool)] for c in train]
    X, y, I = np.vstack(Xs), np.concatenate(ys), np.concatenate(its)
    if not item_disjoint:
        return _full(test, predict_logreg(fit_logreg(X, y), Xt))
    titems = np.asarray(test.items)[sct]
    fold = item_folds(titems, K_FOLDS, seed)
    fa = np.array([fold[i] for i in titems])
    has_knn = any(f in KNN_FEATS for f in feats)
    p = np.zeros(len(titems))
    for k in range(K_FOLDS):
        te = fa == k
        if not te.any():
            continue
        keep = np.array([fold.get(i, -1) != k for i in I])
        if has_knn:
            # training cells' kNN columns recomputed from their kept units only (no test-fold item labels)
            Xk, yk = [], []
            for c, yc, ic in zip(train, ys, its):
                kc = np.array([fold.get(i, -1) != k for i in ic])
                Xc = design(c, feats, knn_subset_override(c, feats, kc, seed))
                Xk.append(Xc[kc])
                yk.append(yc[kc])
            w = fit_logreg(np.vstack(Xk), np.concatenate(yk))
        else:
            w = fit_logreg(X[keep], y[keep])
        p[te] = predict_logreg(w, Xt[te])
    return _full(test, p)


def run_stacking(cells: dict) -> dict[tuple[str, str, str, str], list[float | None]]:
    """(scheme, tier, model, task) -> stacked confidence per unit."""
    out = {}
    for (model, task), cell in cells.items():
        for tier, (feats, _, _) in TIERS.items():
            if not tier_applies(cell, tier):
                continue
            out[("within", tier, model, task)] = stack_within(cell, feats)
            fam = FAMILY.get(task, task)
            tr = [c for (m2, t2), c in cells.items() if m2 == model and FAMILY.get(t2, t2) != fam
                  and tier_applies(c, tier)]
            out[("loto", tier, model, task)] = stack_transfer(tr, cell, feats)
            tr = [c for (m2, t2), c in cells.items() if t2 == task and m2 != model and tier_applies(c, tier)]
            out[("lomo", tier, model, task)] = stack_transfer(tr, cell, feats, item_disjoint=True)
    return out


# --------------------------------------------------------------------------- comparisons

def paired_diff(cell: Cell, a: list, b: list, b_draws: int, seed: int) -> dict[str, Any]:
    """AUROC and cov@95 of a and b on the same units (units where b has no
    confidence but a does are dropped), paired cluster bootstrap of a - b,
    DeLong on AUROC."""
    keep = [i for i in range(len(a)) if not (b[i] is None and a[i] is not None)]
    cl = [cell.items[i] for i in keep]
    y = [cell.correct[i] for i in keep]
    ca, cb = [a[i] for i in keep], [b[i] for i in keep]
    pa, pb = U.point_metrics(ca, y), U.point_metrics(cb, y)
    res = {"auroc_a": pa["auroc"], "auroc_b": pb["auroc"], "cov95_a": pa["cov95"], "cov95_b": pb["cov95"],
           "n_units": len(keep), "n_errors": int(round(pa["n_errors"]))}
    if pa["auroc"] is None or pb["auroc"] is None:
        return {**res, "d_auroc": None, "lo": None, "hi": None, "p": None, "d_cov95": None}
    universe = sorted(set(cl), key=str)
    counts = U.cluster_draws(len(universe), b_draws, seed)
    W = U.unit_weights(cl, universe, counts)
    da, db = U.weighted_metrics(ca, y, W), U.weighted_metrics(cb, y, W)
    lo, hi, _ = U.ci(da["auroc"] - db["auroc"])
    clo, chi, _ = U.ci(da["cov95"] - db["cov95"])
    try:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dl = U.delong_test((cl, ca, y), (cl, cb, y))
        p = None if dl["p"] is None or math.isnan(dl["p"]) else dl["p"]
    except Exception:  # degenerate (e.g. constant scores)
        p = None
    return {**res, "d_auroc": pa["auroc"] - pb["auroc"], "lo": lo, "hi": hi, "p": p,
            "d_cov95": pa["cov95"] - pb["cov95"], "cov_lo": clo, "cov_hi": chi}


def coverage(cell: Cell, name: str) -> float:
    v = cell.feats.get(name)
    if v is None:
        return 0.0
    sc = np.asarray(cell.scorable, bool)
    return float((~np.isnan(v[sc])).mean()) if sc.any() else 0.0


def best_of(cell: Cell, names: Sequence[str], min_cov: float = MIN_COVERAGE) -> str | None:
    sc = {n: U.point_metrics(cell.conf(n), cell.correct)["auroc"] for n in names
          if n in cell.feats and coverage(cell, n) >= min_cov}
    sc = {k: v for k, v in sc.items() if v is not None}
    return max(sc, key=sc.get) if sc else None


# --------------------------------------------------------------------------- formatting

def f3(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def pc(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.0f}%"


def ci_s(point, lo, hi) -> str:
    if point is None:
        return "n/a"
    return f"{point:.3f}" + (f" [{lo:.2f}, {hi:.2f}]" if lo is not None else "")


def sgn(point, lo=None, hi=None) -> str:
    if point is None:
        return "n/a"
    return f"{point:+.3f}" + (f" [{lo:+.2f}, {hi:+.2f}]" if lo is not None else "")


def cell_flag(cell: Cell) -> str:
    f = ""
    if cell.task == "bfcl":
        f += "†"
    if cell.n_errors < FEW_ERRORS:
        f += "‡"
    return f


def _cells_sorted(cells: dict):
    return sorted(cells.items(), key=lambda kv: (TASKS.index(kv[0][1]), kv[0][0]))


# --------------------------------------------------------------------------- sections

def section_setup(cells: dict, sel: dict) -> str:
    out = ["## Data and costs\n",
           "Runs: Matrix 1's selection (full label set, largest n ≤ 200; MBPP+ largest n ≤ 376, which is n = 376 for "
           "its three models; gpt-4.1-mini has no MBPP+ runs). Item samples are nested and shared, so every model's "
           "answer exists for the same items. Primary answer = verbalized_numeric (greedy, T = 0).\n",
           "**Calls per item and $ per 1,000 items** (own calls of each method measured from its stored usage "
           "records, mean over the cell's items and over models; p_true / llm_judge / adversarial / *_bc re-use the "
           "VN answer call, which is NOT included here). Prices: harness/pricing.py list prices.\n"]
    methods = [m for m in METHODS if any(m in c.cost for c in cells.values())]
    out.append("| task | " + " | ".join(f"{FEAT_OF[m]} calls / $1k" for m in methods) + " |")
    out.append("|---|" + "---|" * len(methods))
    for task in TASKS:
        cs = [c for (mo, t), c in cells.items() if t == task]
        if not cs:
            continue
        row = []
        for m in methods:
            v = [c.cost[m] for c in cs if m in c.cost]
            row.append("—" if not v else f"{np.mean([x['calls'] for x in v]):.2f} / "
                                         f"${1000 * np.mean([x['usd'] for x in v]):.3f}")
        out.append(f"| {task} | " + " | ".join(row) + " |")
    out.append("\n**Is T0 really one call?** No. In this harness verbalized_numeric, verbalized_categorical and "
               "token_logprobs are three separate answer calls with different prompts (token_logprobs asks for the "
               "bare answer with logprobs on; the two verbalized methods ask for JSON with a confidence), each "
               "producing its own answer. So the T0 tier below costs **3 calls**; `T0-1call` (the VN confidence "
               "alone, nothing fitted) is the genuinely free tier. vc / tl enter as aligned signals (their confidence "
               "if their answer agrees with the VN answer, minus it otherwise) plus an agreement flag, which makes "
               "them a cheap 2-prompt self-agreement check as well.\n")
    tl_rows = []
    for (mo, t), c in _cells_sorted(cells):
        if mo != "gpt-4.1-mini":
            continue
        v = c.feats.get("tl")
        n_nan = int(np.isnan(v[np.asarray(c.scorable)]).sum()) if v is not None else None
        tl_rows.append(f"{t}: {'missing' if v is None else f'{n_nan} units without a value'}")
    out.append("**gpt-4.1-mini token_logprobs**: OpenAI chat-completions logprobs at T = 0 on a plain-text answer "
               "(sequence probability for labels, geometric-mean token probability for code, value-span probability "
               "per field / call for SROIE / BFCL). Present in every gpt-4.1-mini cell (" + "; ".join(tl_rows) +
               "). There is no gpt-4.1-mini MBPP+ cell at all.\n")
    mism = {f"{mo}/{t}": c.notes["same_answer_mismatch"] for (mo, t), c in cells.items()
            if c.notes["same_answer_mismatch"]}
    out.append("Re-used-answer check (p_true / llm_judge / adversarial / *_bc should score the VN answer): "
               + ("all identical." if not mism else f"answer text differs from VN on {mism} items (code answers "
                                                    "re-extracted from the same reply; negligible).") + "\n")
    fb = {f"{mo}/{t}": c.notes["sc_code_fallback"] for (mo, t), c in _cells_sorted(cells) if c.notes["sc_code_fallback"]}
    out.append("Code self-consistency aligned to the VN answer needs the VN program's behaviour signature; where it "
               "is not in the exec cache (and the VN code equals no sample) the method's native confidence is used. "
               "Fallback units / units: " + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in fb.items()) + ".\n")
    bc = sorted({(mo, t, m) for (mo, t, m) in sel if m in ("p_true_bc", "verbalized_bc")})
    out.append("p_true_bc / verbalized_bc cells present at this run: "
               + (", ".join(f"{m}:{mo}/{t}" for mo, t, m in bc) if bc else "none") + ".\n")
    s1 = [(mo, t, c) for (mo, t), c in _cells_sorted(cells) if any(f in c.feats for f in S1_FEATS)]
    if s1:
        parts = []
        for mo, t, c in s1:
            ag = c.feats.get("s1_agree")
            share = pc(float(np.nanmean(ag))) if ag is not None and not np.isnan(ag).all() else "n/a"
            parts.append(f"{mo}/{t} (signals {', '.join(c.notes.get('s1_signals') or [])}; answer = VN answer on "
                         f"{share} of units)")
        out.append("**single_call** (one call: answer + token logprobs + verbalized confidence) cells: "
                   + "; ".join(parts) + ". Its TL / VN / VC confidences enter as s1_tl / s1_vn / s1_vc, aligned to "
                   "the VN answer like vc / tl (conf if its answer agrees, −conf otherwise). Tier `T0-single` = "
                   "those signals at single_call's own cost (1 call); where its answer equals the VN answer the "
                   "alignment is a no-op, so this is the genuine 1-call tier up to the disagreement share above.\n")
    else:
        out.append("**single_call**: no runs in the results tables at this run; the `T0-single` tiers are left "
                   "out (they are added automatically on re-run once single_call runs exist).\n")
    new = [t for t in TASKS if t not in D.TASKS and any(k[1] == t for k in cells)]
    out.append("Tasks: " + ", ".join(t for t in TASKS if any(k[1] == t for k in cells))
               + (f" (picked up automatically from the results tables: {', '.join(f'{t} [{kind_of(t)}]' for t in new)})"
                  if new else "") + ".\n")
    return "\n".join(out)


def section_agreement(cells: dict, b: int, flat: list[dict]) -> str:
    out = ["## 1. Cross-model agreement as a confidence\n",
           "Target model M's confidence for a unit = does another model's VN answer agree with it. (a) cheap "
           "checker = Llama-3.1-8B for every other target; for Llama-3.1-8B itself the cheapest other model "
           "(marked *; a much stronger model). (b) best single checker per target, **chosen in-sample** "
           "(optimistic). (c) vote share of all other models (0–3, or 0–2 on MBPP+). Compared with the best single "
           "method and self_consistency, all scored against the correctness of M's VN answer (sc = share of M's own "
           "5 samples that agree with it; 'SC native' = Matrix 1's self_consistency AUROC on its own majority "
           f"answer). AUROC with 95% paired cluster-bootstrap CI ({b} resamples). cov@95 = coverage at 95% "
           "precision. agree = share of units on which the cheap checker agrees, and the VN answer's accuracy on "
           "them (vs. on disagreement). **Code**: agreement is only decidable where both programs' behaviour "
           "signatures are cached (coverage column), and the (a)/(b)/(c) AUROCs are on that covered subset only. "
           "† = BFCL single-turn (few errors, being replaced by multi-turn); ‡ = fewer than "
           f"{FEW_ERRORS} wrong units.\n",
           "| task | model | units / errors | acc | (a) cheap: AUROC [CI] / cov@95 | agree share → acc (disagree acc) | "
           "(b) best checker: AUROC | (c) vote: AUROC [CI] / cov@95 | best single: AUROC / cov@95 | sc (aligned) | "
           "SC native | code coverage |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, ((model, task), cell) in enumerate(_cells_sorted(cells)):
        others = cell.notes["others"]
        xs = [f"x_{o}" for o in others if f"x_{o}" in cell.feats]
        best_x = best_of(cell, xs, min_cov=0.0)
        bsingle = best_of(cell, SINGLE)
        meths = {}
        for name in ["x_cheap", "x_vote", bsingle, "sc"]:
            if name and name in cell.feats:
                meths[name] = (cell.items, cell.conf(name), cell.correct)
        if best_x:
            meths["x_best"] = (cell.items, cell.conf(best_x), cell.correct)
        br = U.bootstrap_row(meths, b, SEED + i) if meths else {"cells": {}}
        cc = br["cells"]

        def a(n):
            c = cc.get(n)
            return ci_s(c["auroc"]["point"], c["auroc"]["lo"], c["auroc"]["hi"]) if c else "n/a"

        def cv(n):
            c = cc.get(n)
            return pc(c["cov95"]["point"]) if c else "n/a"
        bs = binary_summary(cell.conf("x_cheap"), cell.correct) if "x_cheap" in cell.feats else {}
        scv = np.asarray(cell.scorable, bool)
        cov_known = None
        if kind_of(task) == "code" and xs:
            cheap_cov = coverage(cell, f"x_{cell.notes['cheap_checker']}") if cell.notes["cheap_checker"] else None
            cov_known = (cheap_cov, float(np.mean([coverage(cell, x) for x in xs])))
        acc = float(np.mean(cell.correct))
        star = "*" if model == CHEAP_CHECKER else ""
        out.append(
            f"| {task}{cell_flag(cell)} | {model} | {int(scv.sum())} / {cell.n_errors} | {pc(acc)} | "
            f"{a('x_cheap')} / {cv('x_cheap')}{star} | {pc(bs.get('agree_share'))} → {pc(bs.get('agree_acc'))} "
            f"({pc(bs.get('disagree_acc'))}) | {a('x_best')} ({(best_x or '')[2:]}) | {a('x_vote')} / {cv('x_vote')} | "
            f"{a(bsingle)} ({bsingle}) / {cv(bsingle)} | {a('sc')} | {f3(cell.native_auroc.get('self_consistency'))} | "
            f"{'—' if cov_known is None else f'cheap {pc(cov_known[0])}, per checker {pc(cov_known[1])}'} |")
        for n in meths:
            c = cc[n]
            flat.append({"section": "agreement", "task": task, "model": model,
                         "signal": n if n != bsingle else f"best_single:{n}",
                         "checker": cell.notes["cheap_checker"] if n == "x_cheap" else best_x if n == "x_best" else "",
                         "auroc": c["auroc"]["point"], "lo": c["auroc"]["lo"], "hi": c["auroc"]["hi"],
                         "cov95": c["cov95"]["point"], "n_units": c["n_units"], "n_errors": c["n_errors"],
                         "coverage": coverage(cell, n) if n in cell.feats else coverage(cell, best_x),
                         "agree_share": bs.get("agree_share") if n == "x_cheap" else None,
                         "agree_acc": bs.get("agree_acc") if n == "x_cheap" else None,
                         "disagree_acc": bs.get("disagree_acc") if n == "x_cheap" else None})
    return "\n".join(out) + "\n"


def section_stacking(cells: dict, stacked: dict, b: int, flat: list[dict], extra: list[dict] | None = None) -> str:
    out = ["## 2. Stacking (logistic regression on per-unit signals)\n",
           "Tiers (features):\n"]
    for t, (fs, ms, ch) in TIERS.items():
        out.append(f"- **{t}**: {', '.join(fs)}" + (f" (+ {ch} cross-model checker(s))" if ch else ""))
    out.append("\nFeatures that a cell lacks (e.g. *_bc where it was not run, sc on the 54 gpt-4.1-mini HumanEval+ "
               "problems without samples, code agreement without cached signatures) are imputed at the neutral rank "
               "0.5. Reference per cell: **best expensive** = the better of sc (aligned) and adversarial in that "
               "cell; **best single** = the best of all single methods in that cell — both picked in-sample, "
               "i.e. optimistic baselines. Differences = stacked − reference, paired cluster bootstrap 95% CI; "
               "DeLong p, Holm-adjusted across the cells of each (scheme, tier, reference).\n")
    rows = []
    refs = {k: (best_of(c, EXPENSIVE), best_of(c, SINGLE)) for k, c in cells.items()}
    ci_i = 0
    for scheme in SCHEMES:
        for tier in TIERS:
            for (model, task), cell in _cells_sorted(cells):
                conf = stacked.get((scheme, tier, model, task))
                if conf is None:
                    continue
                be, bs = refs[(model, task)]
                tc = tier_cost(cells, cell, tier)
                r = {"scheme": scheme, "tier": tier, "task": task, "model": model, "n_errors": cell.n_errors,
                     "flag": cell_flag(cell), "cost_usd_per_1k": 1000 * tc["usd"], "calls_per_item": tc["calls"]}
                pm = U.point_metrics(conf, cell.correct)
                r["auroc"], r["cov95"] = pm["auroc"], pm["cov95"]
                for ref_name, ref in (("expensive", be), ("single", bs), ("sc", "sc" if "sc" in cell.feats else None)):
                    if ref is None:
                        continue
                    ci_i += 1
                    d = paired_diff(cell, conf, cell.conf(ref), b, SEED + ci_i)
                    r[f"ref_{ref_name}"] = ref
                    r[f"ref_{ref_name}_auroc"] = d["auroc_b"]
                    r[f"ref_{ref_name}_cov95"] = d["cov95_b"]
                    r[f"d_{ref_name}"] = d["d_auroc"]
                    r[f"d_{ref_name}_lo"], r[f"d_{ref_name}_hi"] = d["lo"], d["hi"]
                    r[f"d_{ref_name}_cov95"] = d["d_cov95"]
                    r[f"p_{ref_name}"] = d["p"]
                    if ref_name != "sc":
                        rc = method_cost(cell, LABEL[ref])
                        r[f"ref_{ref_name}_cost_usd_per_1k"] = None if rc is None else 1000 * rc["usd"]
                rows.append(r)
    for scheme in SCHEMES:
        for tier in TIERS:
            for ref in ("expensive", "single", "sc"):
                grp = [r for r in rows if r["scheme"] == scheme and r["tier"] == tier and r.get(f"p_{ref}") is not None]
                for r, p in zip(grp, U.holm([r[f"p_{ref}"] for r in grp])):
                    r[f"p_{ref}_holm"] = p
    out.append("### Summary over cells\n")
    out.append(f"Mean over the {len(cells)} cells (4 models × 8 tasks minus gpt-4.1-mini MBPP+). "
               "'≥' = stacked AUROC at least the reference's point estimate; win / tie / loss = Holm-adjusted DeLong "
               "p < 0.05 in favour / not significant / against. Cost = mean $ per 1,000 items over cells.\n")
    out.append("| scheme | tier | $/1k items | calls/item | mean AUROC | mean cov@95 | vs best expensive: mean ΔAUROC, "
               "≥, win/tie/loss, mean Δcov@95 | vs best single: mean ΔAUROC, ≥, win/tie/loss | "
               "vs sc: mean ΔAUROC, win/tie/loss |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for scheme in SCHEMES:
        for tier in TIERS:
            g = [r for r in rows if r["scheme"] == scheme and r["tier"] == tier]
            if not g:
                continue

            def wtl(ref):
                w = t_ = l_ = 0
                for r in g:
                    p, d = r.get(f"p_{ref}_holm"), r.get(f"d_{ref}")
                    if p is None or d is None:
                        continue
                    if p < 0.05 and d > 0:
                        w += 1
                    elif p < 0.05 and d < 0:
                        l_ += 1
                    else:
                        t_ += 1
                return w, t_, l_

            def mean(k):
                v = [r[k] for r in g if r.get(k) is not None]
                return float(np.mean(v)) if v else None

            def ge(ref):
                v = [r for r in g if r.get(f"d_{ref}") is not None]
                return f"{sum(r[f'd_{ref}'] >= 0 for r in v)}/{len(v)}"
            we, ws, wsc = wtl("expensive"), wtl("single"), wtl("sc")
            ncell = f" (n={len(g)})" if len(g) != len(cells) else ""
            out.append(f"| {scheme} | {tier}{ncell} | ${mean('cost_usd_per_1k'):.3f} | {mean('calls_per_item'):.2f} | "
                       f"{f3(mean('auroc'))} | {pc(mean('cov95'))} | {sgn(mean('d_expensive'))}, {ge('expensive')}, "
                       f"{we[0]}/{we[1]}/{we[2]}, {sgn(mean('d_expensive_cov95'))} | {sgn(mean('d_single'))}, "
                       f"{ge('single')}, {ws[0]}/{ws[1]}/{ws[2]} | {sgn(mean('d_sc'))}, {wsc[0]}/{wsc[1]}/{wsc[2]} |")
    ex = [r for r in rows if r["scheme"] == "within" and r["tier"] == "T0"]

    def rm(k, f=f3):
        v = [r[k] for r in ex if r.get(k) is not None]
        return f(float(np.mean(v))) if v else "n/a"
    out.append(f"\nReference means over the same cells: best expensive AUROC {rm('ref_expensive_auroc')}, cov@95 "
               f"{rm('ref_expensive_cov95', pc)}, at ${rm('ref_expensive_cost_usd_per_1k')}/1k items; best single "
               f"AUROC {rm('ref_single_auroc')}, cov@95 {rm('ref_single_cov95', pc)}; sc AUROC {rm('ref_sc_auroc')}.\n")
    present = [t for t in TIERS if any(r["tier"] == t for r in rows)]
    pairs = [(t, f"{t}+kNN") for t in ("T0-1call", "T0", "T1-xmodel", "T1-ptrue", "T0-single")
             if t in present and f"{t}+kNN" in present]
    if pairs:
        out.append("### Does adding the kNN history signals help? (tier+kNN − tier, same cells)\n")
        out.append("Paired cluster bootstrap / DeLong per cell, Holm across cells per (scheme, pair); "
                   "per-task columns = mean ΔAUROC over models.\n")
        out.append("| scheme | pair | n | mean ΔAUROC | mean Δcov@95 | ≥ | win/tie/loss | " + " | ".join(TASKS) + " |")
        out.append("|---|---|---|---|---|---|---|" + "---|" * len(TASKS))
        for scheme in SCHEMES:
            for base, plus in pairs:
                ds = []
                for (model, task), cell in _cells_sorted(cells):
                    a, b0 = stacked.get((scheme, plus, model, task)), stacked.get((scheme, base, model, task))
                    if a is None or b0 is None:
                        continue
                    ci_i += 1
                    d = paired_diff(cell, a, b0, b, SEED + ci_i)
                    if d["d_auroc"] is not None:
                        ds.append({"task": task, "model": model, **d})
                if not ds:
                    continue
                for d, p in zip([d for d in ds if d["p"] is not None],
                                U.holm([d["p"] for d in ds if d["p"] is not None])):
                    d["p_holm"] = p
                w = sum(1 for d in ds if (d.get("p_holm") or 1) < 0.05 and d["d_auroc"] > 0)
                l_ = sum(1 for d in ds if (d.get("p_holm") or 1) < 0.05 and d["d_auroc"] < 0)
                pt = []
                for task in TASKS:
                    v = [d["d_auroc"] for d in ds if d["task"] == task]
                    pt.append(sgn(float(np.mean(v))) if v else "—")
                out.append(f"| {scheme} | {plus} − {base} | {len(ds)} | {sgn(float(np.mean([d['d_auroc'] for d in ds])))}"
                           f" | {sgn(float(np.mean([d['d_cov95'] for d in ds])))} | "
                           f"{sum(d['d_auroc'] >= 0 for d in ds)}/{len(ds)} | {w}/{len(ds) - w - l_}/{l_} | "
                           + " | ".join(pt) + " |")
                for d in ds:
                    (extra if extra is not None else []).append({"section": "knn_increment", "scheme": scheme, "pair": f"{plus} - {base}",
                                 "task": d["task"], "model": d["model"], "d_auroc": d["d_auroc"], "lo": d["lo"],
                                 "hi": d["hi"], "d_cov95": d["d_cov95"], "p_holm": d.get("p_holm")})
        out.append("")
    xpairs = [(a_, b_) for a_, b_ in (("T1-xjudge", "T0"), ("T1-xjudge", "T1-xmodel"), ("T1-xmodel", "T0"))
              if a_ in present and b_ in present]
    if xpairs:
        out.append("### Does the cross-model judge help? (T1-xjudge = T0 + llm_judge_x; tier − tier, same cells)\n")
        out.append("Only cells with a llm_judge_x run. Paired cluster bootstrap / DeLong per cell, Holm across cells per "
                   "(scheme, pair); win / tie / loss = Holm-adjusted p < 0.05 in favour / not significant / against. "
                   "T1-xmodel − T0 is shown on the same cells for scale.\n")
        out.append("| scheme | pair | n | mean ΔAUROC | mean Δcov@95 | ≥ | win/tie/loss | " + " | ".join(TASKS) + " |")
        out.append("|---|---|---|---|---|---|---|" + "---|" * len(TASKS))
        have_xj = {k for k, c in cells.items() if "xj" in c.feats}
        for scheme in SCHEMES:
            for plus, base in xpairs:
                ds = []
                for (model, task), cell in _cells_sorted(cells):
                    if (model, task) not in have_xj:
                        continue
                    a, b0 = stacked.get((scheme, plus, model, task)), stacked.get((scheme, base, model, task))
                    if a is None or b0 is None:
                        continue
                    ci_i += 1
                    d = paired_diff(cell, a, b0, b, SEED + ci_i)
                    if d["d_auroc"] is not None:
                        ds.append({"task": task, "model": model, **d})
                if not ds:
                    continue
                for d, p in zip([d for d in ds if d["p"] is not None], U.holm([d["p"] for d in ds if d["p"] is not None])):
                    d["p_holm"] = p
                w = sum(1 for d in ds if (d.get("p_holm") or 1) < 0.05 and d["d_auroc"] > 0)
                l_ = sum(1 for d in ds if (d.get("p_holm") or 1) < 0.05 and d["d_auroc"] < 0)
                pt = []
                for task in TASKS:
                    v = [d["d_auroc"] for d in ds if d["task"] == task]
                    pt.append(sgn(float(np.mean(v))) if v else "—")
                out.append(f"| {scheme} | {plus} − {base} | {len(ds)} | {sgn(float(np.mean([d['d_auroc'] for d in ds])))}"
                           f" | {sgn(float(np.mean([d['d_cov95'] for d in ds])))} | "
                           f"{sum(d['d_auroc'] >= 0 for d in ds)}/{len(ds)} | {w}/{len(ds) - w - l_}/{l_} | "
                           + " | ".join(pt) + " |")
                for d in ds:
                    (extra if extra is not None else []).append({"section": "xjudge_increment", "scheme": scheme,
                                 "pair": f"{plus} - {base}", "task": d["task"], "model": d["model"],
                                 "d_auroc": d["d_auroc"], "lo": d["lo"], "hi": d["hi"], "d_cov95": d["d_cov95"],
                                 "p_holm": d.get("p_holm")})
        out.append("")
    out.append("### Per task (mean over models): ΔAUROC stacked − best expensive\n")
    out.append("| scheme | tier | " + " | ".join(TASKS) + " |")
    out.append("|---|---|" + "---|" * len(TASKS))
    for scheme in SCHEMES:
        for tier in present:
            cellsv = []
            for task in TASKS:
                v = [r["d_expensive"] for r in rows if r["scheme"] == scheme and r["tier"] == tier
                     and r["task"] == task and r.get("d_expensive") is not None]
                cellsv.append(sgn(float(np.mean(v))) if v else "—")
            out.append(f"| {scheme} | {tier} | " + " | ".join(cellsv) + " |")
    models = [m for m in MODELS.values() if any(k[0] == m for k in cells)]
    out.append("\n### Per target model (mean over tasks): ΔAUROC / Δcov@95, stacked − best expensive\n")
    out.append("For Llama-3.1-8B the 'cheap' checker of T1-xmodel / T2 is the cheapest *other* model "
               f"({', '.join(sorted({c.notes['cheap_checker'] for (m, _), c in cells.items() if m == CHEAP_CHECKER}))}"
               "), i.e. a much stronger model; for every other target it is the weak Llama-3.1-8B.\n")
    out.append("| scheme | tier | " + " | ".join(models) + " | mean without Llama-3.1-8B |")
    out.append("|---|---|" + "---|" * (len(models) + 1))
    for scheme in SCHEMES:
        for tier in present:
            cellsv = []
            for mo in models + [None]:
                g = [r for r in rows if r["scheme"] == scheme and r["tier"] == tier and r.get("d_expensive") is not None
                     and (r["model"] == mo if mo else r["model"] != CHEAP_CHECKER)]
                cellsv.append(f"{sgn(float(np.mean([r['d_expensive'] for r in g])))} / "
                              f"{sgn(float(np.mean([r['d_expensive_cov95'] for r in g])))}" if g else "—")
            out.append(f"| {scheme} | {tier} | " + " | ".join(cellsv) + " |")
    for scheme in SCHEMES:
        out.append(f"\n### Per cell, {SCHEME_LABEL[scheme]}\n")
        out.append("AUROC / cov@95 per tier; then the in-sample best expensive single method and the "
                   "stacked − best-expensive AUROC difference [95% CI] (Holm-adjusted DeLong p).\n")
        dcols = [t for t in ("T1-xmodel", "T1-ptrue", "T3", "T0-1call+kNN", "T0+kNN") if t in present]
        out.append("| task | model | err | " + " | ".join(present) + " | best expensive | "
                   + " | ".join(f"{t} − exp." for t in dcols) + " |")
        out.append("|---|---|---|" + "---|" * len(present) + "---|" + "---|" * len(dcols))
        for (model, task), cell in _cells_sorted(cells):
            rs = {r["tier"]: r for r in rows if r["scheme"] == scheme and r["model"] == model and r["task"] == task}

            def dd(r):
                return (sgn(r.get("d_expensive"), r.get("d_expensive_lo"), r.get("d_expensive_hi"))
                        + (f" (p={r['p_expensive_holm']:.3f})" if r.get("p_expensive_holm") is not None else ""))
            r1 = rs.get("T1-xmodel") or next(iter(rs.values()), {})
            out.append(f"| {task}{cell_flag(cell)} | {model} | {cell.n_errors} | "
                       + " | ".join(f"{f3(rs[t]['auroc'])} / {pc(rs[t]['cov95'])}" if t in rs else "—"
                                    for t in present)
                       + f" | {r1.get('ref_expensive', 'n/a')} {f3(r1.get('ref_expensive_auroc'))} / "
                         f"{pc(r1.get('ref_expensive_cov95'))} | "
                       + " | ".join(dd(rs[t]) if t in rs else "—" for t in dcols) + " |")
    flat += rows
    return "\n".join(out) + "\n"


def single_native_units(cell: Cell, rr: dict[str, dict]) -> tuple[list[str], list[bool], dict[str, list]]:
    """single_call scored on its OWN answer: (items, correct, {tl/vn/vc: conf})
    per unit of its answer (missed BFCL / extraction units dropped)."""
    kind = kind_of(cell.task)
    tobj = task_obj_of(cell.task) if kind != "label" and kind != "code" else None
    items, corr, conf = [], [], {s: [] for s in S1_SIGNALS}
    for it in sorted(rr):
        rec = rr[it]
        sig = single_call_signals(rec)
        if kind in ("label", "code"):
            units = [(None, bool(rec.get("correct")))]
        else:
            try:
                units = [(u["key"], bool(u["correct"])) for u in tobj.grade_units(rec.get("answer"), rec["gold"])
                         if u["key"] is not None]
            except Exception:
                units = []
        for key, ok in units:
            items.append(it)
            corr.append(ok)
            for s in S1_SIGNALS:
                ic, uc = sig.get(s, (None, {}))
                conf[s].append(ic if key is None else uc.get(str(key)))
    return items, corr, conf


def section_single_native(cells: dict, sel: dict, preds: dict, flat: list[dict]) -> str:
    """T0-single on single_call's own answer (the clean 1-call question)."""
    rows = []
    for (model, task), cell in _cells_sorted(cells):
        r = sel.get((model, task, "single_call"))
        if not r:
            continue
        rr = {str(x["item_id"]): x for x in preds.get(r["run_id"]) or []}
        items, corr, conf = single_native_units(cell, rr)
        if not items or all(corr) or not any(corr):
            continue
        y = np.asarray(corr, float)
        cols = []
        for s in S1_SIGNALS:
            v = np.array([np.nan if c is None else float(c) for c in conf[s]])
            if np.isnan(v).all():
                continue
            col = pct_rank(v)
            col[np.isnan(col)] = 0.5
            cols.append(col)
        X = np.column_stack(cols)
        fold = item_folds(items, K_FOLDS, SEED)
        fa = np.array([fold[i] for i in items])
        p = np.zeros(len(y))
        for k in range(K_FOLDS):
            te = fa == k
            if te.any():
                p[te] = predict_logreg(fit_logreg(X[~te], y[~te]), X[te])
        row = {"section": "single_native", "task": task, "model": model, "n_units": len(y),
               "n_errors": int((1 - y).sum()), "acc": float(y.mean()),
               "auroc_T0-single_native": U.point_metrics(list(p), corr)["auroc"]}
        for s in S1_SIGNALS:
            row[f"auroc_{s}"] = U.point_metrics(conf[s], corr)["auroc"]
        rows.append(row)
    flat += rows
    if not rows:
        return ""
    out = ["## 6. single_call on its own answer (the clean 1-call test)\n",
           "Tier `T0-single` in section 2 is scored against the VN answer's correctness (aligned signals), so where "
           "single_call's answer differs from the VN answer it borrows the VN call. Here single_call is scored on "
           "its OWN answer (units of its own answer; within-cell 5-fold CV logistic stack of its TL / VN / VC, as "
           "T0-single). Compare with T0 (3 calls, VN answer) in section 2.\n",
           "| task | model | units / err | acc | TL | VN | VC | T0-single (native, CV) |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['task']} | {r['model']} | {r['n_units']} / {r['n_errors']} | {pc(r['acc'])} | "
                   f"{f3(r['auroc_tl'])} | {f3(r['auroc_vn'])} | {f3(r['auroc_vc'])} | "
                   f"{f3(r['auroc_T0-single_native'])} |")

    def m(k, g):
        v = [r[k] for r in g if r.get(k) is not None]
        return f3(float(np.mean(v))) if v else "n/a"
    out.append(f"| **mean** | {len(rows)} cells | | | {m('auroc_tl', rows)} | {m('auroc_vn', rows)} | "
               f"{m('auroc_vc', rows)} | {m('auroc_T0-single_native', rows)} |")
    return "\n".join(out) + "\n"


KNN_SHOW = ["knn_in", "knn_ia", "trust_in", "trust_ia", "knnans_in", "knnx_in", "knnx_ia", "hist_prior"]
LC_SIZES = (25, 50, 100, 150, 200, 300)
LC_REPS = 20
LC_TEST_ITEMS = 50
LC_SIGNALS = ["knn_in", "knn_ia", "trust_in", "trust_ia"]
LC_STYLE = {"knn_in": ("#1f7a5c", "-"), "knn_ia": ("#5bb592", "--"), "trust_in": ("#7c3aed", "-"),
            "trust_ia": ("#b794f4", "--")}


def section_knn(cells: dict, b: int, flat: list[dict], info: dict | None = None) -> str:
    """Standalone nearest-neighbour ("history") confidence per cell."""
    out = ["## 4. Nearest-neighbour history confidence (kNN / trust score)\n",
           "A team that logs past items with known correctness can score a new item by how often the model was "
           "right on the most similar past items (Jiang et al. 2018's trust score, adapted: \"classes\" = the "
           "model's answer was right / wrong). Embeddings are local (`analysis/knn.py`: "
           f"{(info or {}).get('model', 'a small CPU sentence-embedding model')}, cosine similarity); no LLM call "
           "beyond the VN answer. **History = the cell's other item folds** (same task, same model, 5-fold CV "
           "grouped by item, the same folds as stacking; ~160 labelled items, MBPP+ ~300); SROIE neighbours only "
           "among units of the same field; a unit never sees its own item. Signals: **knn** = share of the k nearest "
           "history units that were correct (optionally distance-weighted, shrunk to the base rate by one "
           "pseudo-unit); **trust** = log(mean distance to the m nearest wrong / m nearest right units); "
           "**knnans** = knn among history units with the same answer (label / verdict / called function); "
           "**knnx** = history = the OTHER models' labelled units on the same task (minus the fold's items), "
           "k chosen on that pool, i.e. zero labels of the target model. k ∈ {3, 5, 10, 20, 40} × "
           "{uniform, weighted} / m ∈ {1, 3, 5, 10} chosen by inner CV on the history. _in = embed the item input "
           "(RewardBench: prompt + both responses; SROIE: the receipt; BFCL: the request); _ia = input + this "
           "unit's answer (label, preferred response, code, field = value, call JSON). AUROC [95% paired "
           f"cluster-bootstrap CI, {b} resamples]; Δ = kNN − reference [CI] with Holm-adjusted DeLong p across "
           "cells. Best single = best LLM confidence method in the cell, chosen in-sample.\n"]
    if info:
        out.append(f"Runtime: embedding {info.get('embed_s', 0):.0f}s ({info.get('n_embedded') or 0} new texts "
                   f"embedded, model time {info.get('model_s') or 0:.0f}s; cached texts are free), kNN scoring "
                   f"{info.get('score_s', 0):.0f}s, on CPU.\n")
    have = [n for n in KNN_SHOW if any(n in c.feats for c in cells.values())]
    out.append("| task | model | units / err | acc | " + " | ".join(have) + " | tl | sc | best single | "
               "knn_in − tl | knn_ia − tl | knn_in − sc | knn_ia − best single | k (in / ia) |")
    out.append("|---|---|---|---|" + "---|" * len(have) + "---|---|---|---|---|---|---|---|")
    rows = []
    for i, ((model, task), cell) in enumerate(_cells_sorted(cells)):
        if "knn_in" not in cell.feats:
            continue
        bsingle = best_of(cell, SINGLE)
        meths = {n: (cell.items, cell.conf(n), cell.correct) for n in have + ["tl", "sc", "vn"] if n in cell.feats}
        if bsingle and bsingle not in meths:
            meths[bsingle] = (cell.items, cell.conf(bsingle), cell.correct)
        br = U.bootstrap_row(meths, b, SEED + 500 + i)
        cc = br["cells"]

        def a(n, cc=cc):
            c = cc.get(n)
            return ci_s(c["auroc"]["point"], c["auroc"]["lo"], c["auroc"]["hi"]) if c else "—"
        r = {"section": "knn", "task": task, "model": model, "n_errors": cell.n_errors,
             "n_units": int(np.sum(cell.scorable)), "best_single": bsingle}
        for n in meths:
            r[f"auroc_{n}"] = cc[n]["auroc"]["point"]
            r[f"lo_{n}"], r[f"hi_{n}"] = cc[n]["auroc"]["lo"], cc[n]["auroc"]["hi"]
            r[f"cov95_{n}"] = cc[n]["cov95"]["point"]
        r["auroc_best_single"] = cc[bsingle]["auroc"]["point"] if bsingle else None
        diffs = []
        for j, (kn, ref) in enumerate((("knn_in", "tl"), ("knn_ia", "tl"), ("knn_in", "sc"), ("knn_ia", bsingle))):
            if kn not in cell.feats or ref is None or ref not in cell.feats:
                diffs.append("—")
                continue
            d = paired_diff(cell, cell.conf(kn), cell.conf(ref), b, SEED + 900 + 7 * i + j)
            tag = f"{kn}__{'best' if j == 3 else ref}"
            r[f"d_{tag}"], r[f"d_{tag}_lo"], r[f"d_{tag}_hi"], r[f"p_{tag}"] = d["d_auroc"], d["lo"], d["hi"], d["p"]
            diffs.append(tag)
        rows.append((cell, r, diffs, a, bsingle))
    tags = sorted({t for _, _, ds, _, _ in rows for t in ds if t != "—"})
    for t in tags:
        grp = [r for _, r, _, _, _ in rows if r.get(f"p_{t}") is not None]
        for r, p in zip(grp, U.holm([r[f"p_{t}"] for r in grp])):
            r[f"p_{t}_holm"] = p
    for cell, r, diffs, a, bsingle in rows:
        def dcell(t):
            if t == "—":
                return "—"
            p = r.get(f"p_{t}_holm")
            return sgn(r[f"d_{t}"], r[f"d_{t}_lo"], r[f"d_{t}_hi"]) + (f" (p={p:.3f})" if p is not None else "")
        kp = cell.notes.get("knn_params", {})
        ks = " / ".join(f"{kp[n][0]}{'w' if kp[n][1] else ''}" if n in kp else "—" for n in ("knn_in", "knn_ia"))
        out.append(f"| {cell.task}{cell_flag(cell)} | {cell.model} | {r['n_units']} / {cell.n_errors} | "
                   f"{pc(float(np.mean(cell.correct)))} | " + " | ".join(a(n) for n in have)
                   + f" | {a('tl')} | {a('sc')} | {a(bsingle) if bsingle else '—'} ({bsingle}) | "
                   + " | ".join(dcell(t) for t in diffs) + f" | {ks} |")
        flat.append(r)
    # summary
    out.append("\n### Summary over cells\n")
    out.append("Mean AUROC over the cells that have the signal; win / tie / loss = Holm-adjusted DeLong p < 0.05 "
               "for / n.s. / against kNN; '≥' = kNN point estimate at least the reference's.\n")
    out.append("| signal | n cells | mean AUROC | mean cov@95 |")
    out.append("|---|---|---|---|")
    for n in have + ["vn", "tl", "sc", "best_single"]:
        v = [r[f"auroc_{n}"] for _, r, _, _, _ in rows if r.get(f"auroc_{n}") is not None]
        cv = [r[f"cov95_{n}"] for _, r, _, _, _ in rows if r.get(f"cov95_{n}") is not None]
        lab = LABEL.get(n, "best single LLM method (in-sample)")
        out.append(f"| {n} ({lab}) | {len(v)} | {f3(float(np.mean(v))) if v else 'n/a'} | "
                   f"{pc(float(np.mean(cv))) if cv else 'n/a'} |")
    out.append("\n| comparison | n | mean ΔAUROC | ≥ | win / tie / loss |")
    out.append("|---|---|---|---|---|")
    for t in tags:
        g = [r for _, r, _, _, _ in rows if r.get(f"d_{t}") is not None]
        w = sum(1 for r in g if (r.get(f"p_{t}_holm") or 1) < 0.05 and r[f"d_{t}"] > 0)
        l_ = sum(1 for r in g if (r.get(f"p_{t}_holm") or 1) < 0.05 and r[f"d_{t}"] < 0)
        kn, ref = t.split("__")
        out.append(f"| {kn} − {'best single' if ref == 'best' else ref} | {len(g)} | "
                   f"{sgn(float(np.mean([r[f'd_{t}'] for r in g])))} | {sum(r[f'd_{t}'] >= 0 for r in g)}/{len(g)} | "
                   f"{w} / {len(g) - w - l_} / {l_} |")
    out.append("\n### Per task (mean AUROC over models)\n")
    cols = have + ["vn", "tl", "sc", "best_single"]
    out.append("| task | " + " | ".join(cols) + " |")
    out.append("|---|" + "---|" * len(cols))
    for task in TASKS:
        g = [r for _, r, _, _, _ in rows if r["task"] == task]
        if not g:
            continue
        vals = []
        for n in cols:
            v = [r[f"auroc_{n}"] for r in g if r.get(f"auroc_{n}") is not None]
            vals.append(f3(float(np.mean(v))) if v else "—")
        out.append(f"| {task} | " + " | ".join(vals) + " |")
    ks = Counter(f"{c.notes['knn_params'][n][0]}{'w' if c.notes['knn_params'][n][1] else ''}"
                 for c in cells.values() for n in ("knn_in", "knn_ia") if n in c.notes.get("knn_params", {}))
    out.append("\nk chosen by inner CV on the full cell (w = distance-weighted), over cells × {in, ia}: "
               + ", ".join(f"{k}: {v}" for k, v in sorted(ks.items(), key=lambda kv: -kv[1])) + ".\n")
    return "\n".join(out) + "\n"


def learning_curves(cells: dict, sizes: Sequence[int] = LC_SIZES, reps: int = LC_REPS,
                    test_items: int = LC_TEST_ITEMS) -> list[dict]:
    from analysis import knn as K
    rows = []
    for (model, task), cell in _cells_sorted(cells):
        if not cell.knn_units:
            continue
        sc = _sc_index(cell)
        refs = {n: cell.feats[n][sc] for n in ("tl", "vn", "sc") if n in cell.feats}
        for name in LC_SIGNALS:
            kind, mode = KNN_FEATS[name]
            for r in K.learning_curve(cell.knn_units[mode], sizes, reps, test_items, kind, SEED, refs):
                rows.append({"section": "learning_curve", "task": task, "model": model, "mode": name, **r})
    return rows


def section_learning(cells: dict, flat: list[dict]) -> str:
    lc = learning_curves(cells)
    flat += lc
    out = ["## 5. How much labelled history does kNN need? (learning curve)\n",
           f"Per cell and repetition ({LC_REPS} reps): a random set of {LC_TEST_ITEMS} test items (HumanEval+: 40), "
           "history = h other random items of the same task and model (nested in h), k chosen by inner CV on the "
           "history only (k / m by inner CV). Mean AUROC over reps on the test units; the token_logprobs / VN / sc "
           "columns are the same test units scored by those methods (no history needed). Mean over models per "
           "task; 'all' = mean over all cells, only for h that at least 75% of the cells reach (HumanEval+ stops "
           "at h = 100, only MBPP+ reaches 200 / 300). Figure: `figures/knn_learning_curve.png`.\n"]
    hs = sorted({r["h"] for r in lc})
    ncells = len({(r["task"], r["model"]) for r in lc})
    h_all = {h for h in hs if len({(r["task"], r["model"]) for r in lc if r["h"] == h}) >= 0.75 * ncells}
    out.append("| task | signal | " + " | ".join(f"h={h}" for h in hs) + " | tl (same tests) | vn | sc |")
    out.append("|---|---|" + "---|" * len(hs) + "---|---|---|")
    agg: dict[tuple[str, str], dict] = {}
    for task in TASKS + ["all"]:
        for mode in LC_SIGNALS:
            g = [r for r in lc if r["mode"] == mode and (task == "all" or r["task"] == task)]
            if not g:
                continue
            vals, d = [], {}
            for h in hs:
                v = [r["auroc"] for r in g if r["h"] == h and not math.isnan(r["auroc"])
                     and (task != "all" or h in h_all)]
                d[h] = float(np.mean(v)) if v else math.nan
                vals.append(f3(d[h]) if v else "—")

            def ref(k):
                v = [r.get(f"ref_{k}") for r in g if r.get(f"ref_{k}") is not None and not math.isnan(r[f"ref_{k}"])]
                return float(np.mean(v)) if v else math.nan
            agg[(task, mode)] = {"curve": d, "tl": ref("tl"), "vn": ref("vn"), "sc": ref("sc")}
            out.append(f"| {task} | {mode} | " + " | ".join(vals) + f" | {f3(ref('tl'))} | {f3(ref('vn'))} | "
                                                                     f"{f3(ref('sc'))} |")
    plot_learning(agg, hs)
    return "\n".join(out) + "\n"


def plot_learning(agg: dict, hs: list[int]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analysis.compare import INK, INK_2, _style
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [t for t in TASKS + ["all"] if (t, LC_SIGNALS[0]) in agg]
    if not tasks:
        return
    ncol = 4
    nrow = (len(tasks) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(16, 3.8 * nrow), dpi=150, squeeze=False)
    for ax, task in zip(axes.flat, tasks):
        _style(ax)
        for mode in LC_SIGNALS:
            color, ls = LC_STYLE[mode]
            a = agg.get((task, mode))
            if not a:
                continue
            xs = [h for h in hs if not math.isnan(a["curve"].get(h, math.nan))]
            ax.plot(xs, [a["curve"][h] for h in xs], ls, marker="o", ms=4, color=color, lw=1.6, label=LABEL[mode])
        a = agg[(task, LC_SIGNALS[0])]
        for k, c, ls in (("tl", "#c2410c", ":"), ("sc", "#4338ca", "-.")):
            if not math.isnan(a[k]):
                ax.axhline(a[k], color=c, ls=ls, lw=1.2, label={"tl": "token_logprobs (same tests)",
                                                                  "sc": "self_consistency (same tests)"}[k])
        ax.axhline(0.5, color=INK_2, lw=0.6, alpha=0.5)
        ax.set_title(task if task != "all" else "all cells (mean)", fontsize=10, color=INK, loc="left")
        ax.set_xlabel("labelled past items (same task & model)", fontsize=8, color=INK)
        ax.set_ylabel("mean AUROC", fontsize=8, color=INK)
    for ax in list(axes.flat)[len(tasks):]:
        ax.axis("off")
    h, lab = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle("kNN history confidence: AUROC vs number of labelled past items (mean over models)",
                 fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(FIG_DIR / "knn_learning_curve.png")
    plt.close(fig)


def frontier(cells: dict, stacked: dict, flat: list[dict]) -> str:
    out = ["## 3. Cost–AUROC frontier per task (pooled = mean over models)\n",
           "x = $ per 1,000 items (mean over the task's models; per item = per message / receipt / request / "
           "problem / pair), also calls per item; y = mean AUROC for the VN answer's correctness (a constant score "
           "counts as 0.5). Single methods include the VN answer call they are aligned to (sc = VN + 5 samples). "
           "Cross-model (a)/(c) = VN + the checker answer call(s). Stacked tiers: within-cell CV and "
           "leave-one-task-out. **Dominated** = some other point is no more expensive and at least as good, "
           "compared on the models both points have (p_true_bc / verbalized_bc exist for fewer models). "
           f"Signals with values on < {MIN_COVERAGE:.0%} of units (code cross-model agreement) are left out. "
           "n = models averaged.\n",
           "Figure: `figures/stacking_frontier.png`.\n"]
    allpts = {}
    for task in TASKS:
        cs = {mo: c for (mo, t), c in cells.items() if t == task}
        if not cs:
            continue
        pts = []

        def add(name, kind, getter):
            vals, per = [], {}
            for mo, c in cs.items():
                got = getter(c)
                if got is not None:
                    got = (0.5 if got[0] is None else got[0],) + tuple(got[1:])  # constant score ranks nothing
                    vals.append(got)
                    per[mo] = got
            if vals:
                pts.append({"name": name, "kind": kind, "n": len(vals), "models": sorted(per), "_per": per,
                            "auroc": float(np.mean([v[0] for v in vals])),
                            "cov95": float(np.mean([v[1] for v in vals])),
                            "usd": float(np.mean([v[2] for v in vals])) * 1000,
                            "calls": float(np.mean([v[3] for v in vals]))})

        for f in SINGLE:
            def g(c, f=f):
                if f not in c.feats or coverage(c, f) < MIN_COVERAGE:
                    return None
                pm = U.point_metrics(c.conf(f), c.correct)
                mc = method_cost(c, LABEL[f])
                return None if mc is None else (pm["auroc"], pm["cov95"], mc["usd"], mc["calls"])
            add(LABEL[f], "single", g)
        for f, which in (("x_cheap", "cheap"), ("x_vote", "all")):
            def g(c, f=f, which=which):
                if f not in c.feats or coverage(c, f) < MIN_COVERAGE:
                    return None
                pm = U.point_metrics(c.conf(f), c.correct)
                xc = xmodel_cost(cells, c, which)
                return pm["auroc"], pm["cov95"], xc["usd"], xc["calls"]
            add(LABEL[f], "xmodel", g)
        for f in ("knn_in", "knn_ia", "knnx_in"):  # history signals: the VN answer call + a local embedding
            def g(c, f=f):
                if f not in c.feats or coverage(c, f) < MIN_COVERAGE:
                    return None
                pm = U.point_metrics(c.conf(f), c.correct)
                mc = method_cost(c, "verbalized_numeric")
                return None if mc is None else (pm["auroc"], pm["cov95"], mc["usd"], mc["calls"])
            add(LABEL[f], "history", g)
        for scheme in ("within", "loto"):
            for tier in TIERS:
                if tier == "T0-1call" and scheme == "loto":
                    continue  # identical to within (one feature, nothing fitted)
                def g(c, scheme=scheme, tier=tier):
                    if (scheme, tier, c.model, c.task) not in stacked:
                        return None
                    pm = U.point_metrics(stacked[(scheme, tier, c.model, c.task)], c.correct)
                    tc = tier_cost(cells, c, tier)
                    return pm["auroc"], pm["cov95"], tc["usd"], tc["calls"]
                add(f"stack {tier} ({scheme})", f"stack-{scheme}", g)
        dom = dominated(pts)
        for p in pts:
            p["dominated"] = p["name"] in dom
            flat.append({"section": "frontier", "task": task, **{k: v for k, v in p.items() if k != "_per"}})
        allpts[task] = pts
        out.append(f"\n### {task}\n")
        out.append("| point | n | $/1k items | calls/item | mean AUROC | mean cov@95 | dominated |")
        out.append("|---|---|---|---|---|---|---|")
        for p in sorted(pts, key=lambda p: p["usd"]):
            out.append(f"| {p['name']} | {p['n']} | ${p['usd']:.3f} | {p['calls']:.2f} | {f3(p['auroc'])} | "
                       f"{pc(p['cov95'])} | {'yes' if p['dominated'] else '**frontier**'} |")
    names = sorted({p["name"] for pts in allpts.values() for p in pts if p["kind"] in ("single", "xmodel", "history")})
    out.append("\n### How often each single / cross-model signal is dominated (over tasks)\n")
    out.append("| signal | dominated in | tasks where dominated |")
    out.append("|---|---|---|")
    for n in names:
        ts = [t for t, pts in allpts.items() for p in pts if p["name"] == n]
        dts = [t for t, pts in allpts.items() for p in pts if p["name"] == n and p["dominated"]]
        out.append(f"| {n} | {len(dts)}/{len(ts)} | {', '.join(dts)} |")
    plot_frontier(allpts)
    return "\n".join(out) + "\n"


def plot_frontier(allpts: dict[str, list[dict]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from analysis.compare import INK, INK_2, METHOD_COLOR, _style
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [t for t in TASKS if t in allpts]
    ncol = 4
    nrow = (len(tasks) + ncol - 1) // ncol
    fig, axes = plt.subplots(nrow, ncol, figsize=(16, 4.2 * nrow), dpi=150, squeeze=False)
    xcolor = "#52514e"
    for ax, task in zip(axes.flat, tasks):
        _style(ax)
        pts = allpts[task]
        front = sorted([p for p in pts if not p["dominated"]], key=lambda p: p["usd"])
        ax.step([p["usd"] for p in front], [p["auroc"] for p in front], where="post", color=INK_2, lw=1, ls=":",
                zorder=1)
        for p in pts:
            if p["kind"] == "single":
                c = METHOD_COLOR.get(p["name"], "#9a9893")
                ax.plot(p["usd"], p["auroc"], "o", ms=8, color=c, mec="white", mew=1.5, zorder=3, label=p["name"])
            elif p["kind"] == "xmodel":
                vote = "vote" in p["name"]
                ax.plot(p["usd"], p["auroc"], "D", ms=8, color=xcolor, mfc="white" if vote else xcolor, mew=1.5,
                        zorder=3, label=p["name"])
            elif p["kind"] == "history":
                hc = {"kNN (input)": "#1f7a5c", "kNN (input+answer)": "#5bb592"}.get(p["name"], "#a3d4bf")
                ax.plot(p["usd"], p["auroc"], "^", ms=8, color=hc, mec="white", mew=1.0, zorder=3, label=p["name"])
            else:
                within = p["kind"] == "stack-within"
                ax.plot(p["usd"], p["auroc"], "s", ms=7, color=INK, mfc=INK if within else "white", mew=1.5,
                        zorder=4, label="stacked tier (within-cell CV)" if within else
                        "stacked tier (leave-one-task-out)")
                if within:
                    ax.annotate(p["name"].split()[1], (p["usd"], p["auroc"]), xytext=(4, -9),
                                textcoords="offset points", fontsize=6, color=INK_2)
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:g}"))
        ax.set_title(task, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("$ per 1,000 items (mean over models, log)", fontsize=8, color=INK)
        ax.set_ylabel("mean AUROC (VN answer correct)", fontsize=8, color=INK)
    for ax in list(axes.flat)[len(tasks):]:
        ax.axis("off")
    h, lab = [], []
    for ax in axes.flat:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in lab:
                h.append(hh)
                lab.append(ll)
    fig.legend(h, lab, loc="lower center", ncol=6, fontsize=8, frameon=False)
    fig.suptitle("Cost vs AUROC per task: single methods (circles), cross-model agreement (diamonds; hollow = vote "
                 "share), stacked tiers (squares; filled = within-cell CV, labelled; hollow = leave-one-task-out); "
                 "dotted = frontier", fontsize=10, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(FIG_DIR / "stacking_frontier.png")
    plt.close(fig)


def write_csv(path: Path, rows: list[dict]) -> None:
    cols: list[str] = []
    for r in rows:
        cols += [c for c in r if c not in cols]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else json.dumps(r[c]) if isinstance(r.get(c), (list, tuple, dict))
                            else r[c]) for c in cols})


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--b", type=int, default=U.B_DEFAULT, help="bootstrap resamples")
    ap.add_argument("--embed-model", default=None, help="local sentence-embedding model for the kNN signals "
                                                         "(default: analysis.knn.DEFAULT_MODEL)")
    ap.add_argument("--no-knn", action="store_true", help="skip the nearest-neighbour history signals")
    args = ap.parse_args(argv)
    t0 = time.time()
    sel, preds = load()
    cells = build_cells(sel, preds)
    print(f"{len(cells)} cells built ({time.time() - t0:.0f}s); tasks: {', '.join(TASKS)}")
    knn_info = None
    if not args.no_knn:
        from analysis import knn as K
        emb = K.CachedEmbedder(args.embed_model or K.DEFAULT_MODEL)
        knn_info = {"model": emb.model_name, **attach_knn(cells, emb)}
        print(f"kNN signals attached ({time.time() - t0:.0f}s): {knn_info}")
    stacked = run_stacking(cells)
    print(f"stacking done ({time.time() - t0:.0f}s)")
    agree_rows: list[dict] = []
    stack_rows: list[dict] = []
    front_rows: list[dict] = []
    knn_rows: list[dict] = []
    knn_md = []
    if knn_info:
        knn_md = [section_knn(cells, args.b, knn_rows, knn_info), section_learning(cells, knn_rows)]
        print(f"kNN sections done ({time.time() - t0:.0f}s)")
    md = ["# Cheap vs expensive confidence: cross-model agreement and stacking\n",
          "Generated by `python -m analysis.stacking` from `results/` and the code exec caches (no API calls, "
          "no code executed). See the module docstring for definitions.\n",
          section_setup(cells, sel), section_agreement(cells, args.b, agree_rows),
          section_stacking(cells, stacked, args.b, stack_rows, knn_rows), frontier(cells, stacked, front_rows), *knn_md,
          section_single_native(cells, sel, preds, knn_rows),
          "## Caveats\n\n"
          "- † BFCL single-turn has only a handful of wrong calls per model (see the err column); its AUROCs and "
          "differences are very noisy and the row is being replaced by multi-turn BFCL.\n"
          f"- ‡ cells with < {FEW_ERRORS} wrong units: CIs are wide; coverage@95 can jump on a single error.\n"
          "- 'Best expensive' / 'best single' / 'best checker' are chosen in-sample per cell (optimistic for the "
          "baselines); the stacked numbers are out-of-sample.\n"
          "- Within-cell CV has few errors to learn from in high-accuracy cells; leave-one-task-out trains on ~6 "
          "other tasks and is often better there.\n"
          "- p_true here is the saturating verbalized 0–100 check; p_true_bc / verbalized_bc enter "
          "automatically where they exist.\n"
          "- Code agreement only where behaviour signatures are cached (see coverage); unknown = neutral 0.5 in "
          "stacking.\n"]
    PAPER_DIR.mkdir(exist_ok=True)
    (PAPER_DIR / "stacking.md").write_text("\n".join(md), encoding="utf-8")
    write_csv(PAPER_DIR / "stacking.csv", stack_rows)
    write_csv(PAPER_DIR / "stacking_agreement.csv", agree_rows)
    write_csv(PAPER_DIR / "stacking_frontier.csv", front_rows)
    if knn_rows:
        write_csv(PAPER_DIR / "stacking_knn.csv", knn_rows)
    print(f"wrote reports/stacking.md, stacking.csv, stacking_agreement.csv, stacking_frontier.csv"
          f"{', stacking_knn.csv, figures/knn_learning_curve.png' if knn_rows else ''}, "
          f"figures/stacking_frontier.png ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

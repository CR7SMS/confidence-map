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

Writes paper/stacking.md, paper/stacking.csv (stacking cells),
paper/stacking_agreement.csv, paper/stacking_frontier.csv and
paper/figures/stacking_frontier.png. Methods that appear later in the
results (e.g. p_true_bc / verbalized_bc on more tasks) are picked up
automatically on re-run.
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
PAPER_DIR = ROOT / "paper"
FIG_DIR = PAPER_DIR / "figures"

TASKS = D.TASKS
MODELS = D.MODELS  # full name -> short
FULL_OF = {v: k for k, v in MODELS.items()}
FAMILY = {"rewardbench-flip": "rewardbench"}
N_CAP = {"mbppplus": 376}  # every other task: largest run with n <= 200 (Matrix 1)
EXEC_CACHES = {"humanevalplus": ROOT / "cache" / "humanevalplus__exec.jsonl",
               "mbppplus": ROOT / "cache" / "mbppplus_exec" / "exec.jsonl"}
CHEAP_CHECKER = "Llama-3.1-8B"
METHODS = D.METHODS + ["p_true_bc", "verbalized_bc"]
FEAT_OF = {"verbalized_numeric": "vn", "verbalized_categorical": "vc", "token_logprobs": "tl", "p_true": "pt",
           "llm_judge": "lj", "adversarial": "adv", "self_consistency": "sc", "p_true_bc": "ptbc",
           "verbalized_bc": "vbc"}
SAME_ANSWER = {"p_true", "llm_judge", "adversarial", "p_true_bc", "verbalized_bc"}
OWN_ANSWER = {"verbalized_categorical", "token_logprobs"}
SINGLE = ["vn", "vc", "tl", "pt", "lj", "adv", "sc", "ptbc", "vbc"]
EXPENSIVE = ["sc", "adv"]
LABEL = {"vn": "verbalized_numeric", "vc": "verbalized_categorical", "tl": "token_logprobs", "pt": "p_true",
         "lj": "llm_judge", "adv": "adversarial", "sc": "self_consistency", "ptbc": "p_true_bc",
         "vbc": "verbalized_bc", "x_cheap": "xmodel (a) cheap checker", "x_best": "xmodel (b) best checker",
         "x_vote": "xmodel (c) vote share"}
BINARY = {"vc_agree", "tl_agree", "x_cheap"}  # + every x_<model> except x_vote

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
            "sc_native", "adv", "x_vote"], METHODS, "all"),
}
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
    sel = select_runs(rows)
    preds = D._retry(store.load_predictions)
    return sel, preds


def kind_of(task: str) -> str:
    return {"sroie": "fields", "bfcl": "calls", "humanevalplus": "code", "mbppplus": "code"}.get(task, "label")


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

    def __init__(self, kind: str, rec: dict, sigs: dict[str, str]):
        self.kind, self.rec = kind, rec
        self.answer = rec.get("answer")
        ex = rec.get("extra") or {}
        self.uc = ex.get("unit_confidence") or {}
        self.conf = rec.get("confidence")
        if kind == "fields":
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
        if self.kind in ("fields", "calls"):
            return None if key is None else self.uc.get(key)
        return self.conf

    def agrees(self, kind: str, unit_value: Any, field: str | None, other_code: str | None = None,
               other_sig: str | None = None) -> bool | None:
        """Does THIS answer agree with a unit of the primary answer?"""
        if kind == "label":
            return self.answer is not None and unit_value is not None and self.answer == unit_value
        if kind == "fields":
            return self.fields is not None and unit_value is not None and self.fields[field] == unit_value
        if kind == "calls":
            return unit_value in set(self.calls)
        return agree_code(other_code, other_sig, self.answer, self.sig)

    def own_conf_for(self, kind: str, unit_value: Any, field: str | None, agree: bool | None) -> float | None:
        if kind == "fields":
            return self.uc.get(field)
        if kind == "calls":
            if agree:
                return self.call_conf.get(unit_value)
            return max(self.call_conf.values()) if self.call_conf else None
        return self.conf


def sc_share(kind: str, rec: dict, unit_value: Any, field: str | None, vn_code: str | None,
             vn_sig: str | None, sigs: dict[str, str]) -> tuple[float, bool]:
    """Share of the self-consistency samples that agree with a primary-answer
    unit; (value, used_fallback). Code without the primary answer's signature
    falls back to the method's own (native) confidence."""
    ex = rec.get("extra") or {}
    n = int(ex.get("n_samples") or 5)
    samples = ex.get("samples") or []
    if kind == "label":
        return sum(s is not None and s == unit_value for s in samples) / n, False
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
        task_obj = D._task(task) if kind in ("fields", "calls") else None
        runs = {m: sel.get((model, task, m)) for m in METHODS}
        recs = {m: {str(x["item_id"]): x for x in preds.get(r["run_id"]) or []} for m, r in runs.items() if r}
        others = [o for o in MODELS.values() if o != model and (o, task) in vn_recs]
        items = sorted(vn)
        cell.n_items = len(items)
        F: dict[str, list[float]] = {k: [] for k in
                                     ["vn", "len", "vc", "vc_agree", "tl", "tl_agree", "pt", "lj", "adv", "ptbc",
                                      "vbc", "sc", "sc_native"] + [f"x_{o}" for o in others]}
        mismatch = Counter()
        sc_fallback = [0, 0]
        for it in items:
            rec = vn[it]
            v = View(kind, rec, sigs)
            # units of the primary answer: (unit name, key, value, length, correct, field)
            units = []
            if kind in ("label", "code"):
                units.append(("", "", rec.get("answer"), len(rec.get("answer") or ""), bool(rec["correct"]), None))
            elif kind == "fields":
                a = _json(rec.get("answer")) or {}
                for u in task_obj.grade_units(rec.get("answer"), rec["gold"]):
                    f = u["key"]
                    units.append((u["unit"], f, None if v.fields is None else v.fields[f],
                                  len(str(a.get(f) or "")), bool(u["correct"]), f))
            else:
                calls = _json(rec.get("answer")) or []
                for u in task_obj.grade_units(rec.get("answer"), rec["gold"]):
                    k = u["key"]
                    if k is None:
                        units.append((u["unit"], None, None, 0, False, None))
                    else:
                        units.append((u["unit"], k, v.calls[int(k)], len(json.dumps(calls[int(k)])),
                                      bool(u["correct"]), None))
            mviews = {m: View(kind, recs[m][it], sigs) for m in recs if it in recs[m] and m != "verbalized_numeric"}
            xviews = {o: View(kind, vn_recs[(o, task)][it], sigs) for o in others if it in vn_recs[(o, task)]}
            for m in SAME_ANSWER:
                if m in mviews and mviews[m].answer != rec.get("answer"):
                    mismatch[m] += 1
            for uname, key, value, length, corr, field in units:
                cell.items.append(it)
                cell.unit.append(uname)
                cell.correct.append(corr)
                miss = kind == "calls" and key is None
                cell.scorable.append(not miss)
                if miss:
                    for k in F:
                        F[k].append(math.nan)
                    continue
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
                                     getattr(v, "sig", None), sigs)
                    sc_fallback[0] += fb
                    sc_fallback[1] += 1
                    F["sc"].append(s)
                    if kind == "calls":
                        nc = scv.call_conf.get(value, max(scv.call_conf.values()) if scv.call_conf else None)
                    else:
                        nc = scv.unit_conf(field if kind == "fields" else key)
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
                      "sc_code_fallback": sc_fallback if kind == "code" else None}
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
        if m in cell.cost and (m == "verbalized_numeric" or FEAT_OF[m] in cell.feats):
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

def design(cell: Cell, feats: list[str]) -> np.ndarray:
    """Scorable units x tier features: percentile ranks within the cell
    (binary agreement flags kept as 0/1), missing -> 0.5."""
    sc = np.asarray(cell.scorable, bool)
    cols = []
    for f in feats:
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
    p = np.zeros(len(y))
    for k in range(K_FOLDS):
        te = fa == k
        if not te.any():
            continue
        w = fit_logreg(X[~te], y[~te])
        p[te] = predict_logreg(w, X[te])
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
    p = np.zeros(len(titems))
    for k in range(K_FOLDS):
        te = fa == k
        if not te.any():
            continue
        keep = np.array([fold.get(i, -1) != k for i in I])
        w = fit_logreg(X[keep], y[keep])
        p[te] = predict_logreg(w, Xt[te])
    return _full(test, p)


def run_stacking(cells: dict) -> dict[tuple[str, str, str, str], list[float | None]]:
    """(scheme, tier, model, task) -> stacked confidence per unit."""
    out = {}
    for (model, task), cell in cells.items():
        for tier, (feats, _, _) in TIERS.items():
            out[("within", tier, model, task)] = stack_within(cell, feats)
            fam = FAMILY.get(task, task)
            tr = [c for (m2, t2), c in cells.items() if m2 == model and FAMILY.get(t2, t2) != fam]
            out[("loto", tier, model, task)] = stack_transfer(tr, cell, feats)
            tr = [c for (m2, t2), c in cells.items() if t2 == task and m2 != model]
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


def section_stacking(cells: dict, stacked: dict, b: int, flat: list[dict]) -> str:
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
                conf = stacked[(scheme, tier, model, task)]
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
            out.append(f"| {scheme} | {tier} | ${mean('cost_usd_per_1k'):.3f} | {mean('calls_per_item'):.2f} | "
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
    out.append("### Per task (mean over models): ΔAUROC stacked − best expensive\n")
    out.append("| scheme | tier | " + " | ".join(TASKS) + " |")
    out.append("|---|---|" + "---|" * len(TASKS))
    for scheme in SCHEMES:
        for tier in TIERS:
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
        for tier in TIERS:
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
        out.append("| task | model | err | " + " | ".join(TIERS) + " | best expensive | T1-xmodel − exp. | "
                   "T1-ptrue − exp. | T3 − exp. |")
        out.append("|---|---|---|" + "---|" * len(TIERS) + "---|---|---|---|")
        for (model, task), cell in _cells_sorted(cells):
            rs = {r["tier"]: r for r in rows if r["scheme"] == scheme and r["model"] == model and r["task"] == task}

            def dd(r):
                return (sgn(r.get("d_expensive"), r.get("d_expensive_lo"), r.get("d_expensive_hi"))
                        + (f" (p={r['p_expensive_holm']:.3f})" if r.get("p_expensive_holm") is not None else ""))
            r1 = rs["T1-xmodel"]
            out.append(f"| {task}{cell_flag(cell)} | {model} | {cell.n_errors} | "
                       + " | ".join(f"{f3(rs[t]['auroc'])} / {pc(rs[t]['cov95'])}" for t in TIERS)
                       + f" | {r1.get('ref_expensive', 'n/a')} {f3(r1.get('ref_expensive_auroc'))} / "
                         f"{pc(r1.get('ref_expensive_cov95'))} | {dd(r1)} | {dd(rs['T1-ptrue'])} | {dd(rs['T3'])} |")
    flat += rows
    return "\n".join(out) + "\n"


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
        for scheme in ("within", "loto"):
            for tier in TIERS:
                if tier == "T0-1call" and scheme == "loto":
                    continue  # identical to within (one feature, nothing fitted)
                def g(c, scheme=scheme, tier=tier):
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
    names = sorted({p["name"] for pts in allpts.values() for p in pts if p["kind"] in ("single", "xmodel")})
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
    args = ap.parse_args(argv)
    t0 = time.time()
    sel, preds = load()
    cells = build_cells(sel, preds)
    print(f"{len(cells)} cells built ({time.time() - t0:.0f}s)")
    stacked = run_stacking(cells)
    print(f"stacking done ({time.time() - t0:.0f}s)")
    agree_rows: list[dict] = []
    stack_rows: list[dict] = []
    front_rows: list[dict] = []
    md = ["# Cheap vs expensive confidence: cross-model agreement and stacking\n",
          "Generated by `python -m analysis.stacking` from `results/` and the code exec caches (no API calls, "
          "no code executed). See the module docstring for definitions.\n",
          section_setup(cells, sel), section_agreement(cells, args.b, agree_rows),
          section_stacking(cells, stacked, args.b, stack_rows), frontier(cells, stacked, front_rows),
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
    print(f"wrote paper/stacking.md, stacking.csv, stacking_agreement.csv, stacking_frontier.csv, "
          f"figures/stacking_frontier.png ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

"""ROUND 2 of the open-ended exploratory analysis: PEER-CONSTRAINED cross-model confidence combinations.

    python -m analysis.explore_round2                    # -> reports/explore_round2.md
    python -m analysis.explore_round2 --cache DIR        # pickle the per-unit evaluations in DIR (re-render quickly)

No API calls; read-only on results/ (predictions.parquet). Does not touch the frozen pre-registration
(preregistration/preregistration_heldout.md, analysis/heldout_prereg.py) or the paper text. Builds on analysis/explore_all.py.

Why round 2. Round 1's headline ("agreement of the strongest OTHER model beats everything") mostly compared a model
with a much STRONGER one; a deployment that can call a stronger model would just let it answer. Round 2 therefore
imposes a PEER CONSTRAINT on every cross-model signal: the second model B may be at most 2 points MORE accurate than
the answerer A, gap = 100 (acc_B - acc_A) <= +2, measured on the CALIBRATION half of each cross-fitting split (20 random
2-fold item splits, both folds, as in analysis/heldout_prereg.py). Results are reported separately for the
PEER zone (|gap| < 2) and the WEAKER zone (B weaker by 2-10 points, -10 <= gap <= -2).

Signals (all re-expressed as confidence in A's verbalized_numeric (VN) answer; labels = A's VN correctness):
  a.X  = A's own signal X in {VN, TL, S1, PT, SJ, ADV, MRG, TOPK, SC, RS} (whatever A has on the dataset)
  b.X  = B's own signal X about B's OWN VN answer, converted to A's answer: x_B->A = x_B if ans_B == ans_A else 1 - x_B
  b.PJ = B judging A's answer (llm_judge_x / llm_judge_by_*), where B is that judge.
Pair units (A, B, dataset): every single signal, every 2- and 3-subset of {a.*} U {b.*} combined by simple mean
(avg), mean within-unit percentile rank (rnk) and an L2 logistic stack on logits (lr), plus lr:SELF (all of A's
signals), lr:ALL, lr:SELF+b.VN, lr:SELF+b.SJ and the 4-way a.VN+a.SJ+b.VN+b.SJ. Learned stacks are fit on the
calibration half and scored on the evaluation half. Baselines, chosen on the calibration half only:
  BS   = A's best single self signal;  SS = A's best SELF-ONLY candidate (any single / avg / rnk / lr of A's signals,
  incl. lr:SELF) = "the best self-only stack";  SELC = best cross-model candidate (>= 1 b.* member);
  SELX = best of everything. A cross-model combination only "wins" if it beats SS.
Multi-peer units (A, dataset): jurors = all other models with calibration-half gap <= +2; per-juror converted VN and SJ;
means, strongest-juror, learned stacks.

Inference. Unit-zone records (the evaluation-half AUROCs averaged over the halves whose calibration gap falls in the
zone; records need >= MIN_HALVES of 40 halves). Pooled means over records; 95% CIs from a two-way cluster bootstrap over
datasets x answering models; p from the bootstrap normal approximation; BH over EVERY test in the ledger. Per-unit
paired item bootstrap on split 0 / fold 0. Discovery = sst2, dynasent_r2, mnli, anli, boolq, winogrande; validation =
paws, strategyqa, fever (VN, TL, SJ only).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import combo_explore as C
from analysis import explore_all as E
from analysis import paper_tables as P
from analysis import review_checks as R
from analysis import v3_results as V

DISC, VAL, ALL9 = E.DISC, E.VAL, E.ALL9
SHORT, MODELS, VN = E.SHORT, E.MODELS, E.VN
GPT, SONNET, OPUS = "gpt-4.1", "claude-sonnet-5-5", "claude-opus-5-5"
Q235, Q30 = "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507", "deepinfra/Qwen/Qwen3-30B-A3B"
LLAMA, DSK = "deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo", "deepinfra/deepseek-ai/DeepSeek-V3.2"
FRONTIER = {OPUS, SONNET, GPT, DSK, Q235}
SIG_ORDER = ["VN", "TL", "S1", "PT", "SJ", "ADV", "MRG", "TOPK", "SC", "RS"]
JUDGE_OF = {"llm_judge_x": DSK, "llm_judge_by_gpt41": GPT, "llm_judge_by_opus55": OPUS, "llm_judge_by_sonnet55": SONNET}
PEER_MAX = 2.0          # B may be at most this many points MORE accurate than A (calibration half)
WEAK_LO = -10.0         # weaker zone: -10 <= gap <= -2
GAP_PRUNE = (-15.0, 6.0)  # full-sample gap window of pair units worth evaluating (zones are assigned per half)
MAX_MISSING = 0.15      # drop a signal from a unit if missing on more than this share of items
N_SPLITS = 20
NB = 2000
SEED = 0
MIN_HALVES = 10         # a (unit, zone) record needs >= 10 of the 40 halves in that zone
MIN_REC = 8             # leaderboard eligibility: >= 8 discovery records ...
MIN_DS = 3              # ... from >= 3 datasets ...
MIN_ANS = 3             # ... and >= 3 answering models (else e.g. TOPK, which only GPT-4.1 has, tops the board)
MIN_VAL_REC = 3
ZONES = ["peer", "weaker"]
ZONE_LABEL = {"peer": "peer zone |gap|<2", "weaker": "B weaker by 2-10"}
SUBSETS = {"all": "all answerers", "noL": "Llama-3.1-8B excluded (as A and as B/juror)",
           "front": "frontier answerers only (Opus, Sonnet, GPT-4.1, DeepSeek, Q235)"}
NAMED = {"dual self-judge": ["a.SJ", "b.SJ"], "Peer Check": ["a.VN", "b.VN"], "A.SJ + B.VN": ["a.SJ", "b.VN"],
         "A.VN + B.SJ": ["a.VN", "b.SJ"], "A.SJ+A.VN+B.SJ+B.VN": ["a.VN", "a.SJ", "b.VN", "b.SJ"]}
KEEP = ["a.VN", "a.SJ", "b.VN", "b.SJ", "avg:a.VN+b.VN", "avg:a.SJ+b.SJ", "lr:a.VN+b.VN", "lr:a.SJ+b.SJ",
        "avg:a.VN+a.SJ+b.VN+b.SJ", "lr:a.VN+a.SJ+b.VN+b.SJ", "lr:SELF"]
ROOT = P.ROOT
OUT_MD = ROOT / "reports" / "explore_round2.md"


# ============================================================================ small helpers (tested)

def convert(x_b, ans_b, ans_a) -> np.ndarray:
    """B's confidence in B's own answer -> confidence in A's answer: x if the answers agree, 1 - x if not; NaN if
    either answer is missing (binary tasks)."""
    out = R.on_answer(x_b, ans_b, ans_a)
    return np.where(pd.notna(np.asarray(ans_a, object)), out, np.nan)


def zone_of(gap: float) -> str:
    """gap = 100 (acc_B - acc_A) on the calibration half."""
    g = round(float(gap), 6)
    if g > PEER_MAX:
        return "stronger"
    if -PEER_MAX < g < PEER_MAX:
        return "peer"
    if WEAK_LO <= g <= -PEER_MAX:
        return "weaker"
    if g < WEAK_LO:
        return "much weaker"
    return "edge"  # gap == +2 exactly: allowed by the constraint but in neither reporting zone


def auc_cols(S, y) -> np.ndarray:
    """Column-wise rank AUROC with average ties (= explore_all.auc_matrix), vectorised; S has no NaN."""
    S = np.asarray(S, float)
    y = np.asarray(y, bool)
    n, K = S.shape
    p = int(y.sum())
    q = n - p
    if p == 0 or q == 0:
        return np.full(K, np.nan)
    order = np.argsort(S, axis=0, kind="stable")
    Ss = np.take_along_axis(S, order, 0)
    ys = y[order]
    neg = (~ys).astype(float)
    cn = np.cumsum(neg, 0)
    diff = Ss[1:] != Ss[:-1]
    start = np.ones((n, K), bool)
    start[1:] = diff
    end = np.ones((n, K), bool)
    end[:-1] = diff
    ar = np.arange(n)[:, None]
    si = np.maximum.accumulate(np.where(start, ar, 0), axis=0)
    ei = np.minimum.accumulate(np.where(end, ar, n - 1)[::-1], axis=0)[::-1]
    before = np.take_along_axis(cn, si, 0) - np.take_along_axis(neg, si, 0)
    ingrp = np.take_along_axis(cn, ei, 0) - before
    return np.where(ys, before + 0.5 * ingrp, 0.0).sum(0) / (p * q)


def fit_lr_batch(X, y, l2: float = 1.0, iters: int = 100, tol: float = 1e-8):
    """K independent L2 logistic regressions at once (same model as combo_explore.fit_logistic: standardised
    columns, unpenalised intercept, Newton-Raphson). X: (K, n, d). Returns (beta (K, d+1), mu (K, d), sd (K, d))."""
    X = np.asarray(X, float)
    K, n, d = X.shape
    mu = X.mean(1)
    sd = X.std(1)
    sd = np.where(sd > 0, sd, 1.0)
    Z = np.concatenate([np.ones((K, n, 1)), (X - mu[:, None, :]) / sd[:, None, :]], 2)
    yv = np.asarray(y, float)
    beta = np.zeros((K, d + 1))
    pen = np.full(d + 1, float(l2))
    pen[0] = 0.0
    reg = np.diag(pen) + 1e-9 * np.eye(d + 1)
    ZT = Z.transpose(0, 2, 1)
    for _ in range(iters):
        eta = np.matmul(Z, beta[:, :, None])[..., 0]
        pr = 1 / (1 + np.exp(-np.clip(eta, -35, 35)))
        g = np.matmul(ZT, (yv - pr)[:, :, None])[..., 0] - pen * beta
        H = np.matmul(ZT * (pr * (1 - pr))[:, None, :], Z) + reg
        step = np.linalg.solve(H, g[..., None])[..., 0]
        beta = beta + step
        if np.abs(step).max() < tol:
            break
    return beta, mu, sd


def eta_lr(beta, mu, sd, X) -> np.ndarray:
    """Linear predictor (K, n) of fit_lr_batch models on X (K, n, d)."""
    Z = (np.asarray(X, float) - mu[:, None, :]) / sd[:, None, :]
    return beta[:, :1] + np.matmul(Z, beta[:, 1:, None])[..., 0]


def norm_p(est: float, se: float) -> float:
    if not np.isfinite(est) or not np.isfinite(se):
        return np.nan
    if se <= 0:
        return 0.0 if est != 0 else 1.0
    return float(math.erfc(abs(est / se) / math.sqrt(2)))


def boot_many(X, W) -> pd.DataFrame:
    """Column-wise pooled mean of X (rows = records, NaN = absent) with weighted-bootstrap CIs. W: (nb, rows)
    cluster weights. p from the bootstrap normal approximation (finer than the percentile p for BH)."""
    X = np.asarray(X, float)
    M = ~np.isnan(X)
    Xf = np.where(M, X, 0.0)
    num = W @ Xf
    den = W @ M.astype(float)
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        D = np.where(den > 0, num / den, np.nan)
        est = np.where(M.sum(0) > 0, Xf.sum(0) / np.maximum(M.sum(0), 1), np.nan)
        lo = np.nanpercentile(D, 2.5, axis=0) if D.size else np.array([])
        hi = np.nanpercentile(D, 97.5, axis=0) if D.size else np.array([])
        se = np.nanstd(D, axis=0)
    p = np.array([norm_p(e, s) for e, s in zip(est, se)])
    return pd.DataFrame({"est": est, "lo": lo, "hi": hi, "se": se, "p": p, "n": M.sum(0)})


def verdict2(d: dict, v: dict | None, q: float) -> str:
    """robust = discovery q < .05 with CI excluding 0 AND validation same sign with CI excluding 0;
    suggestive = discovery q < .05 and validation same sign (CI may include 0) or not testable;
    not replicated = discovery q < .05 but validation opposite sign; null = discovery q >= .05."""
    if d is None or np.isnan(d.get("est", np.nan)) or not (q < 0.05):
        return "null"
    dex = d["lo"] > 0 if d["est"] > 0 else d["hi"] < 0
    if v is None or np.isnan(v.get("est", np.nan)):
        return "suggestive (no validation)"
    same = np.sign(v["est"]) == np.sign(d["est"])
    vex = (v["lo"] > 0) if d["est"] > 0 else (v["hi"] < 0)
    if same and vex and dex:
        return "robust"
    if same:
        return "suggestive"
    return "not replicated"


def members_of(name: str) -> list[str]:
    """'avg:a.VN+b.SJ' -> ['a.VN', 'b.SJ']; single keys -> [key]."""
    body = name.split(":", 1)[1] if ":" in name else name
    return body.split("+")


def is_cross(name: str) -> bool:
    return any(m.startswith("b.") for m in members_of(name)) or name.startswith("lr:ALL") or "+b." in name


CHEAP = ("VN", "TL", "SJ")   # the signals that exist on the validation datasets


def val_evaluable(name: str) -> bool:
    """Strict: every member is a VN / TL / SJ signal (lr:SELF / lr:ALL recipes excluded: on discovery they contain
    signals that do not exist on validation)."""
    if name in ("BS", "SS", "SSv", "SELC", "SELCv", "SELX"):
        return True
    if name.startswith("lr:SELF") or name.startswith("lr:ALL"):
        return False
    return all(m.split(".", 1)[-1] in CHEAP for m in members_of(name))


# ============================================================================ data

def own_signals(fr: dict, m: str, t: str) -> pd.DataFrame | None:
    """Model m's signals on dataset t, each as confidence in m's OWN VN answer; columns ans, y, VN, TL, ..."""
    base = fr.get((m, VN, t))
    if base is None:
        return None
    base = base[base["confidence"].notna()]
    ids = base.index
    ans = base["answer"].astype(object).to_numpy()
    df = pd.DataFrame(index=ids)
    df["ans"] = ans
    df["y"] = base["correct"].astype(bool).to_numpy()
    df["VN"] = base["confidence"].to_numpy(float)
    for k, me in E.SELF_METHODS.items():
        g = fr.get((m, me, t))
        if g is not None:
            g = g.reindex(ids)
            df[k] = R.on_answer(g["confidence"].to_numpy(float), g["answer"].astype(object).to_numpy(), ans)
    g = fr.get((m, "self_consistency", t))
    if g is not None:
        ex = g.reindex(ids)["extra"].map(lambda s: json.loads(s) if isinstance(s, str) and s else {})
        df["SC"] = np.array([V.share_on(e.get("samples"), a) for e, a in zip(ex, ans)], float)
    return df[["ans", "y"] + [k for k in SIG_ORDER if k in df.columns]]


def judge_signals(fr: dict, A: str, t: str, own_a: pd.DataFrame) -> dict:
    """{judge model B: B's judgement of A's VN answer, on A's answer}."""
    out = {}
    for me, J in JUDGE_OF.items():
        g = fr.get((A, me, t))
        if g is not None and J != A:
            g = g.reindex(own_a.index)
            out[J] = R.on_answer(g["confidence"].to_numpy(float), g["answer"].astype(object).to_numpy(),
                                 own_a["ans"].to_numpy(object))
    return out


def _keep_cols(sig: dict, n: int) -> dict:
    return {k: v for k, v in sig.items() if np.isnan(v).mean() <= MAX_MISSING}


def build_pair(own: dict, jud: dict, t: str, A: str, B: str) -> dict | None:
    a, b = own.get((A, t)), own.get((B, t))
    if a is None or b is None:
        return None
    b = b.reindex(a.index)
    ans_a = a["ans"].to_numpy(object)
    ans_b = b["ans"].to_numpy(object)
    sig = {}
    for k in SIG_ORDER:
        if k in a.columns:
            sig["a." + k] = a[k].to_numpy(float)
    for k in SIG_ORDER:
        if k in b.columns:
            sig["b." + k] = convert(b[k].to_numpy(float), ans_b, ans_a)
    if B in jud.get((A, t), {}):
        sig["b.PJ"] = jud[(A, t)][B]
    sig = _keep_cols(sig, len(a))
    if "a.VN" not in sig or "b.VN" not in sig:
        return None
    ok = pd.notna(ans_b) & b["y"].notna().to_numpy()
    for v in sig.values():
        ok &= ~np.isnan(v)
    y = a["y"].to_numpy(bool)[ok]
    yb = b["y"].to_numpy()[ok].astype(bool)
    return {"kind": "pair", "t": t, "A": A, "B": B, "set": "disc" if t in DISC else "val", "ids": a.index[ok].to_numpy(),
            "n_all": len(a), "y": y, "yb": yb, "sig": {k: v[ok] for k, v in sig.items()},
            "gap_full": 100 * (yb.mean() - y.mean())}


def build_mp(own: dict, t: str, A: str, exclude=()) -> dict | None:
    a = own.get((A, t))
    if a is None:
        return None
    ans_a = a["ans"].to_numpy(object)
    sig = {"a." + k: a[k].to_numpy(float) for k in SIG_ORDER if k in a.columns}
    sig = _keep_cols(sig, len(a))
    jur, yb = {}, {}
    ok = np.ones(len(a), bool)
    for B in MODELS:
        if B == A or B in exclude or (B, t) not in own or own[(B, t)] is None:
            continue
        b = own[(B, t)].reindex(a.index)
        ans_b = b["ans"].to_numpy(object)
        d = {"VN": convert(b["VN"].to_numpy(float), ans_b, ans_a)}
        if "SJ" in b.columns and b["SJ"].isna().mean() <= MAX_MISSING:
            d["SJ"] = convert(b["SJ"].to_numpy(float), ans_b, ans_a)
        jur[B] = d
        yb[B] = b["y"]
        ok &= pd.notna(ans_b) & b["y"].notna().to_numpy()
        for v in d.values():
            ok &= ~np.isnan(v)
    for v in sig.values():
        ok &= ~np.isnan(v)
    return {"kind": "mp", "t": t, "A": A, "B": "MP" + ("-noL" if exclude else ""), "excl": tuple(exclude),
            "set": "disc" if t in DISC else "val", "n_all": len(a), "y": a["y"].to_numpy(bool)[ok],
            "sig": {k: v[ok] for k, v in sig.items()},
            "jur": {B: {k: v[ok] for k, v in d.items()} for B, d in jur.items()},
            "yb": {B: v.to_numpy()[ok].astype(bool) for B, v in yb.items()}}


# ============================================================================ candidates

def cand_specs(keys: list[str], max_size: int = 3) -> tuple[list[tuple], list[tuple]]:
    """(non-learned specs, learned specs); spec = (name, kind, member index tuple). Non-learned: singles, avg and rnk of
    every 2..max_size subset; learned: lr of every 2..max_size subset + lr:SELF, lr:ALL, lr:SELF+b.VN, lr:SELF+b.SJ and
    the 4-way a.VN+a.SJ+b.VN+b.SJ (avg / rnk / lr)."""
    ix = {k: i for i, k in enumerate(keys)}
    nl, ln = [], []
    for k in keys:
        nl.append((k, "single", (ix[k],)))
    for r in range(2, max_size + 1):
        for c in itertools.combinations(keys, r):
            nm = "+".join(c)
            idx = tuple(ix[k] for k in c)
            nl.append(("avg:" + nm, "avg", idx))
            nl.append(("rnk:" + nm, "rnk", idx))
            ln.append(("lr:" + nm, "lr", idx))
    quad = ["a.VN", "a.SJ", "b.VN", "b.SJ"]
    if all(k in ix for k in quad):
        nm = "+".join(quad)
        idx = tuple(ix[k] for k in quad)
        nl += [("avg:" + nm, "avg", idx), ("rnk:" + nm, "rnk", idx)]
        ln.append(("lr:" + nm, "lr", idx))
    sa = [k for k in keys if k.startswith("a.")]
    sb = [k for k in keys if k.startswith("b.")]
    have = {s[0] for s in ln}
    extra = {"lr:SELF": sa, "lr:ALL": sa + sb, "lr:SELF+b.VN": sa + ["b.VN"], "lr:SELF+b.SJ": sa + ["b.SJ"]}
    for nm, mem in extra.items():
        if len(mem) < 2 or not all(k in ix for k in mem):
            continue
        if nm == "lr:SELF" and not sa:
            continue
        if nm != "lr:SELF" and not any(k.startswith("b.") for k in mem):
            continue
        idx = tuple(ix[k] for k in mem)
        if "lr:" + "+".join(mem) in have:   # identical member set already enumerated -> alias only
            ln.append((nm, "lr", idx))
            continue
        ln.append((nm, "lr", idx))
    return nl, ln


def spec_is_self(keys: list[str], idx: tuple) -> bool:
    return all(keys[i].startswith("a.") for i in idx)


def prepare(sig: dict, max_size: int = 3) -> dict:
    keys = list(sig)
    Vm = np.column_stack([sig[k] for k in keys])
    Rm = np.column_stack([E.rank_pct(Vm[:, j]) for j in range(Vm.shape[1])])
    F = C.logit(Vm)
    nl, ln = cand_specs(keys, max_size)
    cols = []
    for nm, kind, idx in nl:
        if kind == "single":
            cols.append(Vm[:, idx[0]])
        elif kind == "avg":
            cols.append(Vm[:, list(idx)].mean(1))
        else:
            cols.append(Rm[:, list(idx)].mean(1))
    S = np.column_stack(cols)
    groups = {}
    for j, (nm, kind, idx) in enumerate(ln):
        groups.setdefault(len(idx), []).append(j)
    names = [s[0] for s in nl] + [s[0] for s in ln]
    selfm = np.array([spec_is_self(keys, s[2]) for s in nl + ln])
    cheap = np.array([all(keys[i].split(".", 1)[1] in CHEAP for i in s[2]) for s in nl + ln])
    single = np.array([s[1] == "single" for s in nl] + [False] * len(ln))
    return {"keys": keys, "S": S, "F": F, "nl": nl, "ln": ln, "names": names, "self": selfm, "cheap": cheap,
            "bs_mask": single & selfm, "groups": {d: (np.array(js), np.array([ln[j][2] for j in js]))
                                                    for d, js in groups.items()}}


def half_eval(prep: dict, y, cal, ev, keep=()) -> dict:
    """Evaluation-half AUROC of every candidate (learned ones fit on cal) + cal-selected baselines BS / SS / SELC / SELX.
    keep: names whose evaluation-half scores are returned (probabilities for lr)."""
    S, F = prep["S"], prep["F"]
    nnl = S.shape[1]
    K = len(prep["names"])
    a_cal, a_ev = np.full(K, np.nan), np.full(K, np.nan)
    a_cal[:nnl] = auc_cols(S[cal], y[cal])
    a_ev[:nnl] = auc_cols(S[ev], y[ev])
    keep = set(keep)
    scores = {}
    lr_fit = {}
    for d, (js, idx) in prep["groups"].items():
        Xc = F[cal][:, idx].transpose(1, 0, 2)
        Xe = F[ev][:, idx].transpose(1, 0, 2)
        beta, mu, sd = fit_lr_batch(Xc, y[cal])
        ec, ee = eta_lr(beta, mu, sd, Xc), eta_lr(beta, mu, sd, Xe)
        a_cal[nnl + js] = auc_cols(ec.T, y[cal])
        a_ev[nnl + js] = auc_cols(ee.T, y[ev])
        for r, j in enumerate(js):
            nm = prep["ln"][j][0]
            if nm in keep:
                scores[nm] = 1 / (1 + np.exp(-np.clip(ee[r], -35, 35)))
            lr_fit[nnl + j] = (d, r, ee)
    for j, (nm, kind, idx) in enumerate(prep["nl"]):
        if nm in keep:
            scores[nm] = S[ev, j]

    def pick(mask):
        if not mask.any():
            return None
        c = np.where(mask, a_cal, -np.inf)
        c = np.where(np.isnan(c), -np.inf, c)
        return int(np.argmax(c))

    cross = ~prep["self"]
    out = {"auc": a_ev}
    for tag, mask in (("BS", prep["bs_mask"]), ("SS", prep["self"]), ("SELC", cross), ("SELX", np.ones(K, bool)),
                      ("SSv", prep["self"] & prep["cheap"]), ("SELCv", cross & prep["cheap"])):
        j = pick(mask)
        out[tag] = np.nan if j is None else a_ev[j]
        out[tag + "_pick"] = None if j is None else prep["names"][j]
        if tag in keep and j is not None:
            if j < nnl:
                scores[tag] = S[ev, j]
            else:
                d, r, ee = lr_fit[j]
                scores[tag] = 1 / (1 + np.exp(-np.clip(ee[r], -35, 35)))
    out["scores"] = scores
    return out


def sel_metrics(score, y) -> dict:
    sc = np.asarray(score, float)
    return {"aurc": R.aurc(sc, y), "acc90": R.selective_accuracy(sc, y, 0.9), "ece": R.ece(np.clip(sc, 0, 1), y),
            "auc": R.auroc(sc, y)}


BASES = ("BS", "SS", "SELC", "SELX", "SSv", "SELCv")
SENS = [("SELC", "SS"), ("SELCv", "SSv"), ("lr:SELF+b.VN", "SS"), ("lr:a.VN+a.SJ+b.VN+b.SJ", "SSv"),
        ("avg:a.SJ+b.SJ", "SS"), ("avg:a.SJ+b.SJ", "SSv"), ("avg:a.VN+b.VN", "SS")]


def _halves(n, n_splits):
    for sd, (f1, f2) in enumerate(R.crossfit_splits(n, range(n_splits))):
        for fold, (cal, ev) in enumerate(((f1, f2), (f2, f1))):
            yield sd, fold, cal, ev


def eval_pair(unit: dict, n_splits: int = N_SPLITS) -> dict:
    prep = prepare(unit["sig"])
    y, yb = unit["y"], unit["yb"]
    K = len(prep["names"])
    zs = {}
    for sd, fold, cal, ev in _halves(len(y), n_splits):
        if y[cal].all() or (~y[cal]).all() or y[ev].all() or (~y[ev]).all():
            continue
        z = zone_of(100 * (yb[cal].mean() - y[cal].mean()))
        h = half_eval(prep, y, cal, ev, keep=KEEP)
        a = zs.setdefault(z, {"sum": np.zeros(K), "cnt": np.zeros(K), "base": {k: [] for k in BASES},
                              "picks": {k: [] for k in BASES}, "sel": {}, "nh": 0})
        ok = ~np.isnan(h["auc"])
        a["sum"][ok] += h["auc"][ok]
        a["cnt"][ok] += 1
        a["nh"] += 1
        for k in a["base"]:
            a["base"][k].append(h[k])
            a["picks"][k].append(h[k + "_pick"])
        for k, s in h["scores"].items():
            a["sel"].setdefault(k, []).append(sel_metrics(s, y[ev]))
    out = {"meta": {k: unit[k] for k in ("kind", "t", "A", "B", "set", "n_all", "gap_full")}, "n": len(y),
           "names": prep["names"], "zones": {}}
    for z, a in zs.items():
        with np.errstate(invalid="ignore"):
            auc = np.where(a["cnt"] > 0, a["sum"] / np.maximum(a["cnt"], 1), np.nan)
        out["zones"][z] = {"nh": a["nh"], "auc": auc.astype(np.float32),
                           "base": {k: float(np.nanmean(v)) for k, v in a["base"].items()},
                           "picks": {k: pd.Series(v).value_counts(normalize=True).to_dict() for k, v in a["picks"].items()},
                           "sel": {k: {m: float(np.nanmean([d[m] for d in v])) for m in v[0]} for k, v in a["sel"].items()}}
    return out


# ---------------------------------------------------------------------------- multi-peer

def mp_candidates(unit: dict, J: list, cal) -> dict:
    """Candidate score vectors (all items) for juror list J (sorted strongest first by calibration accuracy)."""
    sig, jur, y = unit["sig"], unit["jur"], unit["y"]
    out = {}
    vn = [jur[B]["VN"] for B in J]
    sj = [jur[B]["SJ"] for B in J if "SJ" in jur[B]]
    out["mp:VN"] = np.mean(vn, 0)
    out["mp1:VN"] = vn[0]
    if len(J) >= 2:
        out["mp2:VN"] = np.mean(vn[:2], 0)
    if sj:
        out["mp:SJ"] = np.mean(sj, 0)
        out["mp1:SJ"] = sj[0]
        out["mp:VN+SJ"] = np.mean(vn + sj, 0)
    aV, aS = sig.get("a.VN"), sig.get("a.SJ")
    out["avg:a.VN+mp:VN"] = (aV + out["mp:VN"]) / 2
    if aS is not None and sj:
        out["avg:a.SJ+mp:SJ"] = (aS + out["mp:SJ"]) / 2
        out["avg:a.VN+a.SJ+mp:VN+mp:SJ"] = (aV + aS + out["mp:VN"] + out["mp:SJ"]) / 4
    feats = {"lr:jurVN": vn, "lr:a.VN+jurVN": [aV] + vn}
    if aS is not None and sj:
        feats["lr:a.SJ+jurSJ"] = [aS] + sj
        feats["lr:a.VN+a.SJ+jurVN+jurSJ"] = [aV, aS] + vn + sj
    selfs = [v for k, v in sig.items()]
    feats["lr:SELF+jurVN+jurSJ"] = selfs + vn + sj
    for nm, fs in feats.items():
        if len(fs) < 2:
            if nm == "lr:jurVN":
                out[nm] = fs[0]
            continue
        Xm = np.column_stack([C.logit(f) for f in fs])
        mdl = C.fit_logistic(Xm[cal], y[cal])
        out[nm] = C.predict_logistic(mdl, Xm)
    return out


MP_KEEP = ["mp:VN", "mp:SJ", "avg:a.VN+mp:VN", "avg:a.SJ+mp:SJ", "lr:a.VN+a.SJ+jurVN+jurSJ"]


def eval_mp(unit: dict, n_splits: int = N_SPLITS) -> dict:
    prep = prepare(unit["sig"])
    y = unit["y"]
    Bs = list(unit["jur"])
    zs = {}
    for sd, fold, cal, ev in _halves(len(y), n_splits):
        if y[cal].all() or (~y[cal]).all() or y[ev].all() or (~y[ev]).all():
            continue
        acc_a = y[cal].mean()
        gaps = {B: 100 * (unit["yb"][B][cal].mean() - acc_a) for B in Bs}
        J = [B for B in Bs if round(gaps[B], 6) <= PEER_MAX]
        if not J:
            continue
        J.sort(key=lambda B: (-unit["yb"][B][cal].mean(), MODELS.index(B)))
        mx = max(gaps[B] for B in J)
        z = "peer" if mx > -PEER_MAX else ("weaker" if mx >= WEAK_LO else "much weaker")
        h = half_eval(prep, y, cal, ev, keep=["a.VN", "a.SJ"])
        cands = mp_candidates(unit, J, cal)
        a = zs.setdefault(z, {"auc": {}, "nh": 0, "nj": [], "sel": {}})
        a["nh"] += 1
        a["nj"].append(len(J))
        vals = {k: R.auroc(v[ev], y[ev]) for k, v in cands.items()}
        for k in ("BS", "SS", "SSv"):
            vals[k] = h[k]
        for k in ("a.VN", "a.SJ"):
            if k in prep["names"]:
                vals[k] = h["auc"][prep["names"].index(k)]
        for k, v in vals.items():
            a["auc"].setdefault(k, []).append(v)
        for k in MP_KEEP:
            if k in cands:
                a["sel"].setdefault(k, []).append(sel_metrics(cands[k][ev], y[ev]))
    out = {"meta": {"kind": "mp", "t": unit["t"], "A": unit["A"], "B": unit["B"], "set": unit["set"],
                    "n_all": unit["n_all"], "gap_full": np.nan}, "n": len(y), "zones": {}}
    for z, a in zs.items():
        out["zones"][z] = {"nh": a["nh"], "nj": float(np.mean(a["nj"])),
                           "auc": {k: float(np.nanmean(v)) for k, v in a["auc"].items()},
                           "sel": {k: {m: float(np.nanmean([d[m] for d in v])) for m in v[0]} for k, v in a["sel"].items()}}
    return out


def eval_unit(unit: dict, n_splits: int = N_SPLITS) -> dict:
    return eval_pair(unit, n_splits) if unit["kind"] == "pair" else eval_mp(unit, n_splits)


def seed0_boot(unit: dict, names: list[str], nb: int = NB, seed: int = SEED) -> list[dict]:
    """Per-unit paired item bootstrap on split 0 / fold 0: AUROC(cand) - AUROC(SS) on the evaluation half."""
    prep = prepare(unit["sig"])
    y = unit["y"]
    f1, f2 = R.crossfit_splits(len(y), [0])[0]
    cal, ev = f1, f2
    if y[cal].all() or (~y[cal]).all() or y[ev].all() or (~y[ev]).all():
        return []
    z = zone_of(100 * (unit["yb"][cal].mean() - y[cal].mean()))
    if z not in ZONES:
        return []
    nm = [k for k in names if k in prep["names"] or k in ("SELC", "BS", "SELCv", "SSv")]
    h = half_eval(prep, y, cal, ev, keep=nm + ["SS"])
    W = np.random.default_rng(seed + hash((unit["t"], unit["A"], unit["B"])) % 100000) \
        .multinomial(len(ev), np.full(len(ev), 1 / len(ev)), size=nb).astype(float)
    ye = y[ev]
    base = P.auroc_weighted(h["scores"]["SS"], ye, W)
    out = []
    for k in nm:
        if k not in h["scores"]:
            continue
        d = P.auroc_weighted(h["scores"][k], ye, W) - base
        est = R.auroc(h["scores"][k], ye) - R.auroc(h["scores"]["SS"], ye)
        se = float(np.nanstd(d))
        out.append({"t": unit["t"], "A": unit["A"], "B": unit["B"], "set": unit["set"], "zone": z, "cand": k,
                    "est": est, "lo": float(np.nanpercentile(d, 2.5)), "hi": float(np.nanpercentile(d, 97.5)),
                    "p": norm_p(est, se)})
    return out


# ============================================================================ compute

def build_units(fr: dict) -> tuple[list, dict]:
    own = {(m, t): own_signals(fr, m, t) for m in MODELS for t in ALL9}
    own = {k: v for k, v in own.items() if v is not None}
    jud = {(A, t): judge_signals(fr, A, t, own[(A, t)]) for (A, t) in own}
    units = []
    for t in ALL9:
        for A in MODELS:
            for B in MODELS:
                if A == B:
                    continue
                u = build_pair(own, jud, t, A, B)
                if u is not None and GAP_PRUNE[0] <= u["gap_full"] <= GAP_PRUNE[1]:
                    units.append(u)
            for excl in ((), (LLAMA,)):
                if A in excl:
                    continue
                u = build_mp(own, t, A, excl)
                if u is not None:
                    units.append(u)
    return units, own


def _worker(args):
    unit, n_splits = args
    return eval_unit(unit, n_splits)


def _worker_boot(args):
    unit, names = args
    return seed0_boot(unit, names)


def run_parallel(fn, jobs, workers):
    if workers <= 1:
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, jobs, chunksize=1))


def compute(cache: Path | None, n_splits: int, workers: int, verbose=True):
    sel = E.load()
    fr = E.frames(sel)
    units, own = build_units(fr)
    pk = None if cache is None else Path(cache) / f"explore_round2_v2_s{n_splits}.pkl"
    if pk is not None and pk.exists():
        res = pickle.loads(pk.read_bytes())
    else:
        t0 = time.time()
        # biggest units first for load balance
        order = sorted(range(len(units)), key=lambda i: -len(units[i]["sig"]) * (units[i]["kind"] == "pair"))
        out = run_parallel(_worker, [(units[i], n_splits) for i in order], workers)
        res = [None] * len(units)
        for i, r in zip(order, out):
            res[i] = r
        if verbose:
            print(f"evaluated {len(units)} units in {time.time() - t0:.0f}s", flush=True)
        if pk is not None:
            pk.parent.mkdir(parents=True, exist_ok=True)
            pk.write_bytes(pickle.dumps(res))
    return sel, fr, own, units, res


# ============================================================================ aggregation

def pair_records(res: list[dict]) -> pd.DataFrame:
    """One row per (pair unit, zone) with >= MIN_HALVES halves; columns = meta + candidate AUROCs + baselines."""
    rows, blocks = [], []
    allnames = {}
    for r in res:
        if r["meta"]["kind"] != "pair":
            continue
        for nm in r["names"]:
            allnames.setdefault(nm, len(allnames))
    names = list(allnames)
    for r in res:
        if r["meta"]["kind"] != "pair":
            continue
        pos = np.array([allnames[nm] for nm in r["names"]])
        for z, zz in r["zones"].items():
            if z not in ZONES or zz["nh"] < MIN_HALVES:
                continue
            m = r["meta"]
            rows.append({"t": m["t"], "A": SHORT[m["A"]], "B": SHORT[m["B"]], "set": m["set"], "zone": z, "nh": zz["nh"],
                         "n": r["n"], "gap_full": m["gap_full"], "Afull": m["A"], "Bfull": m["B"],
                         **{k: v for k, v in zz["base"].items()},
                         "SS_pick": max(zz["picks"]["SS"], key=zz["picks"]["SS"].get),
                         "SELC_pick": max(zz["picks"]["SELC"], key=zz["picks"]["SELC"].get)})
            v = np.full(len(names), np.nan, np.float32)
            v[pos] = zz["auc"]
            blocks.append(v)
    meta = pd.DataFrame(rows)
    X = pd.DataFrame(np.vstack(blocks) if blocks else np.zeros((0, len(names))), columns=names)
    T = pd.concat([meta, X], axis=1)
    T["noL"] = (T["Afull"] != LLAMA) & (T["Bfull"] != LLAMA)
    T["front"] = T["Afull"].isin(FRONTIER)
    T["all"] = True
    return T


def mp_records(res: list[dict]) -> pd.DataFrame:
    rows = []
    for r in res:
        if r["meta"]["kind"] != "mp":
            continue
        m = r["meta"]
        for z, zz in r["zones"].items():
            if z not in ZONES or zz["nh"] < MIN_HALVES:
                continue
            rows.append({"t": m["t"], "A": SHORT[m["A"]], "Afull": m["A"], "variant": m["B"], "set": m["set"],
                         "zone": z, "nh": zz["nh"], "nj": zz["nj"], **zz["auc"]})
    T = pd.DataFrame(rows)
    if len(T):
        T["noL"] = (T["variant"] == "MP-noL") & (T["Afull"] != LLAMA)
        T["all"] = T["variant"] == "MP"
        T["front"] = (T["variant"] == "MP") & T["Afull"].isin(FRONTIER)
    return T


class Ledger:
    def __init__(self):
        self.rows = []

    def add(self, family, name, d, v=None, extra=None):
        self.rows.append({"family": family, "name": name, "d": d, "v": v, **(extra or {})})

    def finalize(self) -> pd.DataFrame:
        p = np.array([r["d"]["p"] if r["d"] is not None else np.nan for r in self.rows], float)
        q = R.bh_adjust(p)
        out = []
        for r, qq in zip(self.rows, q):
            d, v = r["d"], r["v"]
            row = {k: r[k] for k in r if k not in ("d", "v")}
            row.update({"d_est": d["est"], "d_lo": d["lo"], "d_hi": d["hi"], "d_p": d["p"], "d_n": d.get("n"), "q": qq,
                        "v_est": np.nan if v is None else v["est"], "v_lo": np.nan if v is None else v["lo"],
                        "v_hi": np.nan if v is None else v["hi"], "v_n": np.nan if v is None else v.get("n"),
                        "verdict": verdict2(d, v, qq)})
            if r["family"].startswith("per-unit"):
                row["verdict"] = ("q<.05, Δ>0" if d["est"] > 0 else "q<.05, Δ<0") if qq < 0.05 else "ns"
            out.append(row)
        return pd.DataFrame(out)


def cluster_W(T: pd.DataFrame, nb: int = NB) -> np.ndarray:
    return E.cluster_weights(T["t"].to_numpy(), T["A"].to_numpy(), nb, SEED)


def contrast_block(T: pd.DataFrame, cands: list[str], base: str, nb: int = NB) -> pd.DataFrame:
    """Pooled Δ = cand - base for many candidates on one record set (two-way cluster bootstrap)."""
    if len(T) == 0:
        return pd.DataFrame(columns=["cand", "est", "lo", "hi", "se", "p", "n"])
    W = cluster_W(T, nb)
    X = T[cands].to_numpy(float) - T[base].to_numpy(float)[:, None]
    out = boot_many(X, W)
    out.insert(0, "cand", cands)
    out["n_ds"] = [T.loc[T[c].notna(), "t"].nunique() for c in cands]
    out["n_A"] = [T.loc[T[c].notna(), "A"].nunique() for c in cands]
    return out


def _d(row) -> dict | None:
    if row is None or (isinstance(row, float) and np.isnan(row)):
        return None
    return {"est": row["est"], "lo": row["lo"], "hi": row["hi"], "p": row["p"], "n": row["n"]}


def analyse(units, res, nb: int = NB) -> dict:
    T = pair_records(res)
    M = mp_records(res)
    meta_cols = {"t", "A", "B", "set", "zone", "nh", "n", "gap_full", "Afull", "Bfull", "BS", "SS", "SELC", "SELX",
                 "SS_pick", "SELC_pick", "noL", "front", "all", "SSv", "SELCv"}
    cands = [c for c in T.columns if c not in meta_cols]
    cross = [c for c in cands if is_cross(c)]
    allc = cands + ["SELC", "SELX", "BS", "SS", "SSv", "SELCv"]
    cheapc = [c for c in cands if val_evaluable(c)] + ["SELCv", "SS", "BS"]
    L = Ledger()
    blocks = {}
    for z in ZONES:
        for sub in SUBSETS:
            for st in ("disc", "val"):
                Tz = T[(T["zone"] == z) & (T["set"] == st) & T[sub]].reset_index(drop=True)
                for base in ("SS", "BS", "SSv"):
                    cc = [c for c in (cheapc if base == "SSv" else allc) if c != base]
                    cb = contrast_block(Tz, cc, base, nb)
                    cb["auc"] = [Tz[c].mean() for c in cc] if len(Tz) else np.nan
                    blocks[(z, sub, st, base)] = cb.set_index("cand")
            for base in ("SS", "BS", "SSv"):
                D, Vb = blocks[(z, sub, "disc", base)], blocks[(z, sub, "val", base)]
                for c in D.index:
                    if D.loc[c, "n"] == 0:
                        continue
                    v = Vb.loc[c] if c in Vb.index and Vb.loc[c, "n"] >= MIN_VAL_REC else None
                    L.add(f"pair vs {base}", c, _d(D.loc[c]), _d(v) if v is not None else None,
                          {"zone": z, "subset": sub, "base": base})
    # ---------------- multi-peer
    mp_names = ["mp:VN", "mp1:VN", "mp2:VN", "mp:SJ", "mp1:SJ", "mp:VN+SJ", "avg:a.VN+mp:VN", "avg:a.SJ+mp:SJ",
                "avg:a.VN+a.SJ+mp:VN+mp:SJ", "lr:jurVN", "lr:a.VN+jurVN", "lr:a.SJ+jurSJ", "lr:a.VN+a.SJ+jurVN+jurSJ",
                "lr:SELF+jurVN+jurSJ", "a.VN", "a.SJ", "BS", "SS", "SSv"]
    mp_names = [c for c in mp_names if c in M.columns]
    mpb = {}
    for z in ZONES:
        for sub in SUBSETS:
            for st in ("disc", "val"):
                Mz = M[(M["zone"] == z) & (M["set"] == st) & M[sub]].reset_index(drop=True)
                for base in ("SS", "BS", "SSv"):
                    cc = [c for c in mp_names if c != base and not (base == "SSv" and c.startswith("lr:SELF"))]
                    cb = contrast_block(Mz, cc, base, nb)
                    cb["auc"] = [Mz[c].mean() for c in cc] if len(Mz) else np.nan
                    mpb[(z, sub, st, base)] = cb.set_index("cand")
            for base in ("SS", "BS", "SSv"):
                D, Vb = mpb[(z, sub, "disc", base)], mpb[(z, sub, "val", base)]
                for c in D.index:
                    if D.loc[c, "n"] == 0:
                        continue
                    v = Vb.loc[c] if c in Vb.index and Vb.loc[c, "n"] >= MIN_VAL_REC else None
                    L.add(f"multi-peer vs {base}", c, _d(D.loc[c]), _d(v) if v is not None else None,
                          {"zone": z, "subset": sub, "base": base})
    # ---------------- sensitivity: the top model (Opus) never serves as B
    sens = []
    T2 = T[T["Bfull"] != OPUS].reset_index(drop=True)
    for c, b in SENS:
        for z in ZONES:
            d = _pair_contrast(T2, c, b, (T2["set"] == "disc") & (T2["zone"] == z), nb)
            v = _pair_contrast(T2, c, b, (T2["set"] == "val") & (T2["zone"] == z), nb)
            if d is None:
                continue
            L.add("sensitivity: B != Opus", f"{c} - {b}", d, v if v and v["n"] >= MIN_VAL_REC else None,
                  {"zone": z, "subset": "B!=Opus", "base": b})
            sens.append((c, b, z))
    # ---------------- round-1 re-checks
    rechecks = recheck_round1(units, res, T, M, L, nb)
    return {"T": T, "M": M, "blocks": blocks, "mpb": mpb, "L": L, "cands": cands, "cross": cross,
            "rechecks": rechecks}


def _pair_contrast(T, a, b, mask=None, nb=NB):
    sub = T if mask is None else T[mask]
    sub = sub[sub[a].notna() & sub[b].notna()].reset_index(drop=True)
    if len(sub) == 0:
        return None
    W = cluster_W(sub, nb)
    r = boot_many((sub[a] - sub[b]).to_numpy(float)[:, None], W).iloc[0]
    return {"est": r["est"], "lo": r["lo"], "hi": r["hi"], "p": r["p"], "n": int(r["n"])}


def recheck_round1(units, res, T, M, L, nb) -> list[dict]:
    """Round-1 findings 2-5 under the peer constraint. Each entry: finding, name, zone, d, v."""
    out = []

    def add(finding, name, Td, a, b, zone, sub="all"):
        for z in ([zone] if zone else ZONES):
            md = (Td["set"] == "disc") & (Td["zone"] == z) & Td[sub]
            mv = (Td["set"] == "val") & (Td["zone"] == z) & Td[sub]
            if a not in Td.columns or b not in Td.columns:
                continue
            d = _pair_contrast(Td, a, b, md, nb)
            v = _pair_contrast(Td, a, b, mv, nb)
            if d is None:
                continue
            L.add("round-1 recheck", f"{finding}: {name}", d, v if v and v["n"] >= MIN_VAL_REC else None,
                  {"zone": z, "subset": sub, "base": b})
            out.append({"finding": finding, "name": name, "zone": z, "subset": sub, "d": d, "v": v})

    # F2 jury dilution (multi-peer units)
    if len(M):
        Mj = M[M["nj"] >= 2].copy() if "nj" in M.columns else M
        add("F2 jury dilution", "mean of all peer jurors (VN) - strongest juror", Mj, "mp:VN", "mp1:VN", None)
        add("F2 jury dilution", "strongest-2 jury - strongest juror", Mj, "mp2:VN", "mp1:VN", None)
        add("F2 jury dilution", "learned juror weights - fixed mean", Mj, "lr:jurVN", "mp:VN", None)
        add("F2 jury dilution", "SJ jury mean - strongest-juror SJ", Mj, "mp:SJ", "mp1:SJ", None)
        add("F2 jury dilution", "peer jury (VN) - self-only stack", M, "mp:VN", "SS", None)
    # F3 shared errors (pair units, non-learned, full items, modal zone)
    sh = shared_error_table(units, res)
    out_sh = []
    if len(sh):
        S = sh.copy()
        for sig in ["a.VN", "a.SJ", "b.VN", "b.SJ", "avg:a.VN+b.VN", "avg:a.SJ+b.SJ"]:
            Ss = S[S["sig"] == sig].reset_index(drop=True)
            Ss["all"] = True
            add("F3 shared errors", f"{sig}: AUROC vs errors B shares - vs errors B does not share", Ss,
                "auc_shared", "auc_unshared", None)
        out_sh = sh
    # F4 averaging fixes ranking not calibration (pair units, evaluation halves)
    cal = calib_table(res)
    if len(cal):
        for metric in ("ece", "aurc"):
            Cm = cal[cal["metric"] == metric].pivot_table(index=["t", "A", "B", "set", "zone", "noL", "front"],
                                                          columns="cand", values="value").reset_index()
            Cm["all"] = True
            for a in ["avg:a.VN+b.VN", "lr:a.VN+b.VN", "avg:a.SJ+b.SJ", "lr:a.SJ+b.SJ", "avg:a.VN+a.SJ+b.VN+b.SJ",
                      "lr:a.VN+a.SJ+b.VN+b.SJ", "lr:SELF"]:
                add("F4 calibration", f"{metric.upper()} {a} - a.VN", Cm, a, "a.VN", None)
    # F5 VN coarseness / tie-breaking (pair units, full items, modal zone)
    tb = tiebreak_table(units, res)
    if len(tb):
        tb["all"] = True
        add("F5 tie-breaking", "a.VN tie-broken by b.VN - a.VN", tb, "tb_bVN", "a.VN", None)
        add("F5 tie-breaking", "avg:a.VN+b.VN - a.VN tie-broken by b.VN", tb, "avg_bVN", "tb_bVN", None)
        add("F5 tie-breaking", "a.VN tie-broken by a.SJ - a.VN", tb, "tb_aSJ", "a.VN", None)
    return {"list": out, "shared": out_sh, "calib": cal, "ties": tb}


def modal_zone(r) -> str | None:
    zz = {z: v["nh"] for z, v in r["zones"].items()}
    if not zz:
        return None
    return max(zz, key=zz.get)


def shared_error_table(units, res) -> pd.DataFrame:
    rows = []
    for u, r in zip(units, res):
        if u["kind"] != "pair":
            continue
        z = modal_zone(r)
        if z not in ZONES:
            continue
        y, yb = u["y"], u["yb"]
        sh = ~y & ~yb
        un = ~y & yb
        if sh.sum() < 3 or un.sum() < 3:
            continue
        s = dict(u["sig"])
        if "b.VN" in s:
            s["avg:a.VN+b.VN"] = (s["a.VN"] + s["b.VN"]) / 2
        if "a.SJ" in s and "b.SJ" in s:
            s["avg:a.SJ+b.SJ"] = (s["a.SJ"] + s["b.SJ"]) / 2
        for k in ["a.VN", "a.SJ", "b.VN", "b.SJ", "avg:a.VN+b.VN", "avg:a.SJ+b.SJ"]:
            if k not in s:
                continue
            rows.append({"t": u["t"], "A": SHORT[u["A"]], "B": SHORT[u["B"]], "set": u["set"], "zone": z, "sig": k,
                         "n_shared": int(sh.sum()), "n_unshared": int(un.sum()), "share_shared": float(sh.sum() / (~y).sum()),
                         "auc_shared": R.auroc(s[k][y | sh], y[y | sh]), "auc_unshared": R.auroc(s[k][y | un], y[y | un]),
                         "noL": LLAMA not in (u["A"], u["B"]), "front": u["A"] in FRONTIER})
    return pd.DataFrame(rows)


def calib_table(res) -> pd.DataFrame:
    rows = []
    for r in res:
        if r["meta"]["kind"] != "pair":
            continue
        m = r["meta"]
        for z, zz in r["zones"].items():
            if z not in ZONES or zz["nh"] < MIN_HALVES:
                continue
            for cand, d in zz["sel"].items():
                for metric, val in d.items():
                    rows.append({"t": m["t"], "A": SHORT[m["A"]], "B": SHORT[m["B"]], "set": m["set"], "zone": z,
                                 "cand": cand, "metric": metric, "value": val,
                                 "noL": LLAMA not in (m["A"], m["B"]), "front": m["A"] in FRONTIER})
    return pd.DataFrame(rows)


def tiebreak_table(units, res) -> pd.DataFrame:
    rows = []
    for u, r in zip(units, res):
        if u["kind"] != "pair":
            continue
        z = modal_zone(r)
        if z not in ZONES:
            continue
        y, s = u["y"], u["sig"]
        row = {"t": u["t"], "A": SHORT[u["A"]], "B": SHORT[u["B"]], "set": u["set"], "zone": z,
               "a.VN": R.auroc(s["a.VN"], y), "tie_aVN": E.tie_share(s["a.VN"], y),
               "tb_bVN": R.auroc(s["a.VN"] + 1e-6 * E.rank_pct(s["b.VN"]), y),
               "avg_bVN": R.auroc((s["a.VN"] + s["b.VN"]) / 2, y),
               "noL": LLAMA not in (u["A"], u["B"]), "front": u["A"] in FRONTIER}
        if "a.SJ" in s:
            row["tb_aSJ"] = R.auroc(s["a.VN"] + 1e-6 * E.rank_pct(s["a.SJ"]), y)
        rows.append(row)
    return pd.DataFrame(rows)


def per_cell_tests(units, res, names, workers, L) -> pd.DataFrame:
    jobs = []
    for u, r in zip(units, res):
        if u["kind"] != "pair":
            continue
        if not any(z in ZONES and v["nh"] >= MIN_HALVES for z, v in r["zones"].items()):
            continue
        jobs.append((u, names))
    out = run_parallel(_worker_boot, jobs, workers)
    rows = [x for o in out for x in o]
    D = pd.DataFrame(rows)
    for _, x in D.iterrows():
        L.add("per-unit item bootstrap vs SS", x["cand"], {"est": x["est"], "lo": x["lo"], "hi": x["hi"], "p": x["p"],
                                                           "n": 1},
              None, {"zone": x["zone"], "subset": "unit", "base": "SS", "unit": f"{x['t']}|{SHORT[x['A']]}|{SHORT[x['B']]}"})
    return D


# ============================================================================ rendering

def f3(x, nd=3, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def ci(e, lo, hi, nd=3):
    if e is None or np.isnan(e):
        return ""
    return f"{e:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


def tbl(df: pd.DataFrame) -> str:
    if df is None or len(df) == 0:
        return "_(no rows)_\n"
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else (f"{v:.3f}" if abs(v) < 100 else f"{v:.0f}"))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def nice(c: str) -> str:
    for k, v in NAMED.items():
        mem = "+".join(v)
        if c.endswith(":" + mem):
            return f"{c} ({k})"
    return c

# ---------------------------------------------------------------------------- tables

def coverage_table(own: dict) -> pd.DataFrame:
    rows = []
    for (m, t), df in own.items():
        for k in SIG_ORDER:
            if k in df.columns:
                rows.append({"model": SHORT[m], "signal": k, "t": t, "n": int(df[k].notna().sum())})
    C_ = pd.DataFrame(rows).pivot_table(index=["model", "signal"], columns="t", values="n").reindex(columns=ALL9)
    C_ = C_.reset_index()
    C_["model"] = pd.Categorical(C_["model"], [SHORT[m] for m in MODELS])
    C_["signal"] = pd.Categorical(C_["signal"], SIG_ORDER)
    return C_.sort_values(["model", "signal"]).reset_index(drop=True)


def record_counts(T: pd.DataFrame, M: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for z in ZONES:
        for st in ("disc", "val"):
            for sub in SUBSETS:
                Tz = T[(T["zone"] == z) & (T["set"] == st) & T[sub]]
                Mz = M[(M["zone"] == z) & (M["set"] == st) & M[sub]] if len(M) else M
                rows.append({"zone": ZONE_LABEL[z], "set": st, "subset": sub, "pair records": len(Tz),
                             "datasets": Tz["t"].nunique(), "answerers": Tz["A"].nunique(),
                             "pairs (A>B)": ", ".join(sorted({f"{a}>{b}" for a, b in zip(Tz["A"], Tz["B"])}))
                             if sub == "all" else "", "multi-peer records": len(Mz)})
    return pd.DataFrame(rows)


def leader(out: dict, z: str, sub: str, k: int = 15, only_val: bool = False) -> pd.DataFrame:
    """Top-k cross candidates by discovery Δ vs the base (SS; SSv for the validation-evaluable board)."""
    base = "SSv" if only_val else "SS"
    D = out["blocks"][(z, sub, "disc", base)]
    Db = out["blocks"][(z, sub, "disc", "BS")]
    Vv = out["blocks"][(z, sub, "val", base)]
    Lg = out["Lg"]
    Lz = Lg[(Lg["family"] == f"pair vs {base}") & (Lg["zone"] == z) & (Lg["subset"] == sub)].set_index("name")
    elig = [c for c in D.index if c in out["cross"] and D.loc[c, "n"] >= MIN_REC and D.loc[c, "n_ds"] >= MIN_DS
            and D.loc[c, "n_A"] >= MIN_ANS and (not only_val or val_evaluable(c))]
    top = D.loc[elig].sort_values("est", ascending=False).head(k).index.tolist()
    rows = []
    for c in top + (["SELCv", "SS", "BS", "a.VN"] if only_val else ["SELC", "SELCv", "SSv", "BS", "a.VN"]):
        if c not in D.index:
            continue
        rows.append({"cand": nice(c), "disc n": int(D.loc[c, "n"]), "answerers": int(D.loc[c, "n_A"]),
                     "disc AUROC": D.loc[c, "auc"],
                     f"disc Δ vs {base}": ci(D.loc[c, "est"], D.loc[c, "lo"], D.loc[c, "hi"]),
                     "q": Lz.loc[c, "q"] if c in Lz.index else np.nan,
                     "disc Δ vs BS": f3(Db.loc[c, "est"], sign=True) if c in Db.index else "",
                     "val n": int(Vv.loc[c, "n"]) if c in Vv.index else 0,
                     f"val Δ vs {base}": ci(Vv.loc[c, "est"], Vv.loc[c, "lo"], Vv.loc[c, "hi"])
                     if c in Vv.index and Vv.loc[c, "n"] else "",
                     "verdict": Lz.loc[c, "verdict"] if c in Lz.index else ""})
    T = out["T"]
    m = (T["zone"] == z) & T[sub]
    rows.append({"cand": f"{base} itself (reference)", "disc n": int((m & (T["set"] == "disc")).sum()),
                 "disc AUROC": T.loc[m & (T["set"] == "disc"), base].mean(), f"disc Δ vs {base}": "0",
                 "val n": int((m & (T["set"] == "val")).sum()),
                 f"val Δ vs {base}": f"(val AUROC {f3(T.loc[m & (T['set'] == 'val'), base].mean())})"})
    return pd.DataFrame(rows)


def named_rows() -> list[str]:
    out = []
    for nm, mem in NAMED.items():
        for kind in ("avg", "rnk", "lr"):
            out.append(f"{kind}:" + "+".join(mem))
    return out + ["lr:SELF+b.VN", "lr:SELF+b.SJ", "lr:ALL", "SELC", "SELCv", "b.SJ", "b.VN"]


def _cell(B, c, key="est"):
    if c not in B.index or not B.loc[c, "n"]:
        return ""
    return ci(B.loc[c, "est"], B.loc[c, "lo"], B.loc[c, "hi"])


def named_table(out: dict, z: str) -> pd.DataFrame:
    Lg = out["Lg"]
    rows = []
    for c in named_rows():
        for sub in SUBSETS:
            D = out["blocks"][(z, sub, "disc", "SS")]
            if c not in D.index or D.loc[c, "n"] == 0:
                continue
            r = {"cand": nice(c), "subset": sub, "disc n": int(D.loc[c, "n"]), "disc AUROC": D.loc[c, "auc"],
                 "val n": int(out["blocks"][(z, sub, "val", "SS")].loc[c, "n"])
                 if c in out["blocks"][(z, sub, "val", "SS")].index else 0}
            for base in ("SS", "SSv", "BS"):
                l = Lg[(Lg["family"] == f"pair vs {base}") & (Lg["zone"] == z) & (Lg["subset"] == sub) &
                       (Lg["name"] == c)]
                r[f"Δ vs {base}: disc"] = _cell(out["blocks"][(z, sub, "disc", base)], c)
                r[f"q ({base})"] = l["q"].iloc[0] if len(l) else np.nan
                r[f"Δ vs {base}: val"] = _cell(out["blocks"][(z, sub, "val", base)], c)
                r[f"verdict vs {base}"] = l["verdict"].iloc[0] if len(l) else ""
            rows.append(r)
    return pd.DataFrame(rows)

def mp_table(out: dict, z: str) -> pd.DataFrame:
    Lg = out["Lg"]
    rows = []
    for sub in SUBSETS:
        D = out["mpb"][(z, sub, "disc", "SS")]
        Vv = out["mpb"][(z, sub, "val", "SS")]
        for c in D.index:
            if D.loc[c, "n"] == 0:
                continue
            l = Lg[(Lg["family"] == "multi-peer vs SS") & (Lg["zone"] == z) & (Lg["subset"] == sub) & (Lg["name"] == c)]
            rows.append({"cand": c, "subset": sub, "disc n": int(D.loc[c, "n"]), "disc AUROC": D.loc[c, "auc"],
                         "disc Δ vs SS": ci(D.loc[c, "est"], D.loc[c, "lo"], D.loc[c, "hi"]),
                         "q": l["q"].iloc[0] if len(l) else np.nan,
                         "val n": int(Vv.loc[c, "n"]) if c in Vv.index else 0,
                         "val AUROC": Vv.loc[c, "auc"] if c in Vv.index else np.nan,
                         "val Δ vs SS": ci(Vv.loc[c, "est"], Vv.loc[c, "lo"], Vv.loc[c, "hi"]) if c in Vv.index and Vv.loc[c, "n"] else "",
                         "verdict": l["verdict"].iloc[0] if len(l) else "",
                         "Δ vs SSv: disc / val": (f3(out["mpb"][(z, sub, "disc", "SSv")].loc[c, "est"], sign=True) + " / " +
                                                  f3(out["mpb"][(z, sub, "val", "SSv")].loc[c, "est"], sign=True))
                         if c in out["mpb"][(z, sub, "disc", "SSv")].index else ""})
    return pd.DataFrame(rows)


GROUP_CANDS = ["SS", "SSv", "BS", "a.VN", "avg:a.VN+b.VN", "avg:a.SJ+b.SJ", "lr:a.SJ+b.SJ", "lr:a.VN+a.SJ+b.VN+b.SJ", "SELC"]


def group_table(T: pd.DataFrame, by: str) -> pd.DataFrame:
    rows = []
    for z in ZONES:
        for st in ("disc", "val"):
            Tz = T[(T["zone"] == z) & (T["set"] == st)]
            for g, G in Tz.groupby(by):
                r = {"zone": z, "set": st, by: g, "records": len(G)}
                for c in GROUP_CANDS:
                    r[c] = G[c].mean() if c in G.columns else np.nan
                r["SELC-SS"] = (G["SELC"] - G["SS"]).mean()
                r["share SELC>SS"] = float((G["SELC"] > G["SS"]).mean())
                rows.append(r)
    return pd.DataFrame(rows)


def percell_summary(D: pd.DataFrame, Lg: pd.DataFrame) -> pd.DataFrame:
    if len(D) == 0:
        return D
    l = Lg[Lg["family"] == "per-unit item bootstrap vs SS"].reset_index(drop=True)
    D = D.reset_index(drop=True).copy()
    D["q"] = l["q"].to_numpy()
    rows = []
    show = set(named_rows()) | {"BS", "a.VN"}
    for (c, z, st), G in D.groupby(["cand", "zone", "set"]):
        if c not in show:
            continue
        rows.append({"cand": nice(c), "zone": z, "set": st, "units": len(G), "mean Δ": G["est"].mean(),
                     "CI>0 (unadj.)": int((G["lo"] > 0).sum()), "CI<0 (unadj.)": int((G["hi"] < 0).sum()),
                     "BH q<.05 & Δ>0": int(((G["q"] < 0.05) & (G["est"] > 0)).sum()),
                     "BH q<.05 & Δ<0": int(((G["q"] < 0.05) & (G["est"] < 0)).sum())})
    return pd.DataFrame(rows)


def recheck_table(out: dict) -> pd.DataFrame:
    Lg = out["Lg"]
    l = Lg[Lg["family"] == "round-1 recheck"]
    rows = []
    for _, r in l.iterrows():
        rows.append({"check": r["name"], "zone": r["zone"], "disc (n)": f"{ci(r['d_est'], r['d_lo'], r['d_hi'])} ({int(r['d_n'])})",
                     "q": r["q"], "val (n)": (f"{ci(r['v_est'], r['v_lo'], r['v_hi'])} ({int(r['v_n'])})"
                                              if not np.isnan(r["v_est"]) else ""), "verdict": r["verdict"]})
    return pd.DataFrame(rows)


def lrow(Lg, family, name, zone, subset="all"):
    l = Lg[(Lg["family"] == family) & (Lg["name"] == name) & (Lg["zone"] == zone) & (Lg["subset"] == subset)]
    return None if len(l) == 0 else l.iloc[0]


def fmt_l(r) -> tuple[str, str, str]:
    if r is None:
        return "", "", ""
    d = ci(r["d_est"], r["d_lo"], r["d_hi"])
    v = ci(r["v_est"], r["v_lo"], r["v_hi"]) if not np.isnan(r["v_est"]) else "n/a"
    return f"{r['d_est']:+.3f} / " + (f"{r['v_est']:+.3f}" if not np.isnan(r["v_est"]) else "n/a"), \
        f"disc {d} (q={r['q']:.2g}); val {v}", r["verdict"]


# ---------------------------------------------------------------------------- report

FSPEC = [  # key, finding, ledger family, candidate, zone, subset
    ("selc_peer", "Best cross-model candidate (SELC, chosen on the calibration half) vs self-only stack SS - peer zone",
     "pair vs SS", "SELC", "peer", "all"),
    ("selc_peer_front", "  same, frontier answerers only", "pair vs SS", "SELC", "peer", "front"),
    ("selc_noopus", "  same, Opus never used as B", "sensitivity: B != Opus", "SELC - SS", "peer", "B!=Opus"),
    ("selcv_peer", "Like-for-like (VN/TL/SJ only): SELCv vs SSv - peer zone", "pair vs SSv", "SELCv", "peer", "all"),
    ("selfb_peer", "A's full self stack + B.VN->A (lr:SELF+b.VN) vs SS - peer zone", "pair vs SS", "lr:SELF+b.VN",
     "peer", "all"),
    ("selc_weak", "SELC vs SS - B weaker by 2-10", "pair vs SS", "SELC", "weaker", "all"),
    ("bvn_weak", "B.VN->A alone vs SS - B weaker by 2-10", "pair vs SS", "b.VN", "weaker", "all"),
    ("dual_ss", "DUAL SELF-JUDGE mean (A.SJ + B.SJ->A) vs SS - peer zone", "pair vs SS", "avg:a.SJ+b.SJ", "peer", "all"),
    ("dual_lr_ss", "DUAL SELF-JUDGE logistic stack vs SS - peer zone", "pair vs SS", "lr:a.SJ+b.SJ", "peer", "all"),
    ("dual_ssv", "DUAL SELF-JUDGE mean vs SSv (VN/TL/SJ self stack) - peer zone", "pair vs SSv", "avg:a.SJ+b.SJ", "peer",
     "all"),
    ("dual_bs", "DUAL SELF-JUDGE mean vs A's best single self signal BS - peer zone", "pair vs BS", "avg:a.SJ+b.SJ",
     "peer", "all"),
    ("dual_weak", "DUAL SELF-JUDGE mean vs SS - B weaker by 2-10", "pair vs SS", "avg:a.SJ+b.SJ", "weaker", "all"),
    ("pc_ss", "Peer Check mean (A.VN + B.VN->A) vs SS - peer zone", "pair vs SS", "avg:a.VN+b.VN", "peer", "all"),
    ("pc_ssv", "Peer Check mean vs SSv - peer zone", "pair vs SSv", "avg:a.VN+b.VN", "peer", "all"),
    ("pc_weak", "Peer Check mean vs SS - B weaker by 2-10", "pair vs SS", "avg:a.VN+b.VN", "weaker", "all"),
    ("sjvn_ss", "A.SJ + B.VN->A logistic stack vs SS - peer zone", "pair vs SS", "lr:a.SJ+b.VN", "peer", "all"),
    ("vnsj_ss", "A.VN + B.SJ->A mean vs SS - peer zone", "pair vs SS", "avg:a.VN+b.SJ", "peer", "all"),
    ("quad_ss", "A.SJ+A.VN+B.SJ+B.VN logistic stack vs SS - peer zone", "pair vs SS", "lr:a.VN+a.SJ+b.VN+b.SJ", "peer",
     "all"),
    ("quad_ssv", "A.SJ+A.VN+B.SJ+B.VN logistic stack vs SSv - peer zone", "pair vs SSv", "lr:a.VN+a.SJ+b.VN+b.SJ",
     "peer", "all"),
    ("ss_bs", "Self-only stack SS vs best single self signal BS (peer-zone records)", "pair vs BS", "SS", "peer", "all"),
    ("mp_peer", "Multi-peer stack (A.VN, A.SJ + every admitted juror's VN, SJ) vs SS - strongest juror in peer zone",
     "multi-peer vs SS", "lr:a.VN+a.SJ+jurVN+jurSJ", "peer", "all"),
    ("mp_self_peer", "Multi-peer: all of A's signals + jurors' VN, SJ vs SS - peer zone", "multi-peer vs SS",
     "lr:SELF+jurVN+jurSJ", "peer", "all"),
    ("mp_jury_weak", "Mean jury of admitted (all weaker) jurors vs SS - weaker zone", "multi-peer vs SS", "mp:VN",
     "weaker", "all"),
    ("r1_f2", "[R1-F2 jury dilution] mean of all admitted jurors (VN) - strongest admitted juror, peer zone",
     "round-1 recheck", "F2 jury dilution: mean of all peer jurors (VN) - strongest juror", "peer", "all"),
    ("r1_f2b", "[R1-F2] learned juror weights - fixed mean, peer zone", "round-1 recheck",
     "F2 jury dilution: learned juror weights - fixed mean", "peer", "all"),
    ("r1_f3", "[R1-F3 shared errors] Peer Check: AUROC vs errors B shares - vs errors B does not share, peer zone",
     "round-1 recheck", "F3 shared errors: avg:a.VN+b.VN: AUROC vs errors B shares - vs errors B does not share",
     "peer", "all"),
    ("r1_f3b", "[R1-F3] same for A's own SJ (self signals are also weaker on shared errors), peer zone",
     "round-1 recheck", "F3 shared errors: a.SJ: AUROC vs errors B shares - vs errors B does not share", "peer", "all"),
    ("r1_f4a", "[R1-F4 calibration] ECE of Peer Check mean - ECE of A.VN, peer zone", "round-1 recheck",
     "F4 calibration: ECE avg:a.VN+b.VN - a.VN", "peer", "all"),
    ("r1_f4b", "[R1-F4] ECE of Peer Check logistic stack - ECE of A.VN, peer zone", "round-1 recheck",
     "F4 calibration: ECE lr:a.VN+b.VN - a.VN", "peer", "all"),
    ("r1_f5", "[R1-F5 ties] A.VN tie-broken by B.VN->A - A.VN, peer zone", "round-1 recheck",
     "F5 tie-breaking: a.VN tie-broken by b.VN - a.VN", "peer", "all"),
    ("r1_f5b", "[R1-F5] Peer Check mean - (A.VN tie-broken by B.VN), peer zone", "round-1 recheck",
     "F5 tie-breaking: avg:a.VN+b.VN - a.VN tie-broken by b.VN", "peer", "all"),
]


def findings(out: dict, practical: dict | None = None) -> pd.DataFrame:
    """The FINDINGS LIST: finding | effect (disc / val) | CI | verdict | practical meaning."""
    Lg = out["Lg"]
    practical = practical or {}
    rows = []
    for key, text, fam, name, z, sub in FSPEC:
        r = lrow(Lg, fam, name, z, sub)
        eff, cis, ver = fmt_l(r)
        rows.append({"finding": text, "effect (disc / val)": eff, "CI": cis, "verdict": ver,
                     "practical meaning": practical.get(key, "")})
    return pd.DataFrame(rows)

def render(out: dict, own: dict, D: pd.DataFrame, narrative: dict) -> str:
    T, M, Lg = out["T"], out["M"], out["Lg"]
    L = []
    a = L.append
    a("# Round 2: peer-constrained cross-model confidence combinations\n")
    a("> **EXPLORATORY, post hoc.** Code: `analysis/explore_round2.py`; tests: `tests/test_explore_round2.py`. No API "
      "calls. Discovery = sst2, dynasent_r2, mnli, anli, boolq, winogrande; validation = paws, strategyqa, fever "
      "(VN, TL, SJ only).\n")
    a("**What changed from round 1.** Round 1's lead story (agreement of the strongest OTHER model beats everything) "
      "mostly paired an answerer with a much stronger model; a deployment that can call a stronger model would let it "
      "answer. Here every cross-model signal obeys a **peer constraint**: the second model B is at most 2 points MORE "
      "accurate than the answerer A, gap = 100 (acc_B - acc_A) <= +2, measured on the calibration half of each "
      "cross-fitting split (20 random splits x 2 folds). Zones: **peer** |gap| < 2; **weaker** B weaker by 2-10 "
      "points (-10 <= gap <= -2). Pairs with gap > +2 never enter.\n")
    a("**Signals.** `a.X` = A's own signal; `b.X` = B's own signal about B's OWN VN answer converted to A's answer "
      "(x_B->A = x_B if B's answer equals A's, else 1 - x_B); `b.PJ` = B judging A's answer (llm_judge_x / "
      "llm_judge_by_*) when B is that judge. X in {VN verbalized, TL token logprob, S1 single-call, PT p_true, SJ "
      "self-judge, ADV adversarial, MRG merged adversarial, TOPK top-k verbal, SC self-consistency share, RS VN "
      "resample}. Combiners: `avg:` mean, `rnk:` mean within-unit percentile rank, `lr:` L2 logistic stack on logits "
      "(fit on the calibration half). Every 1-, 2-, 3-subset of {a.*} U {b.*} plus lr:SELF (all A signals), lr:ALL, "
      "lr:SELF+b.VN, lr:SELF+b.SJ and the 4-way a.VN+a.SJ+b.VN+b.SJ.\n")
    a("**Baselines (both cross-fitted: chosen / fit on the calibration half, scored on the evaluation half).** "
      "**BS** = A's best single self signal; **SS** = A's best self-only candidate (any single, avg, rnk or lr of A's "
      "own signals incl. lr:SELF) = *the self-only stack*. **SELC** = the best cross-model candidate chosen the same "
      "way (the honest, winner's-curse-free answer to 'does any cross combination help'); SELX = best of everything. "
      "A cross-model combination only *wins* if it beats SS. Because discovery SS may use signals that do not exist on "
      "validation (ADV, SC, RS, ...), we add the like-for-like pair **SSv** / **SELCv** = the same selections "
      "restricted to VN, TL and SJ members; SSv = SS on validation by construction.\n")
    a(f"**Records and inference.** A record = (A, B, dataset, zone): evaluation-half AUROC averaged over the halves "
      f"whose calibration gap lies in the zone (>= {MIN_HALVES} of 40 halves). Multi-peer records = (A, dataset, "
      f"zone of the strongest admitted juror), jurors = every other model with calibration gap <= +2. Pooled means "
      f"over records; 95% CIs from a two-way cluster bootstrap over datasets x answering models ({NB} draws); p from "
      f"the bootstrap normal approximation; BH over ALL {len(Lg)} tests in the ledger (Section 8). Per-unit: paired "
      f"item bootstrap on split 0 / fold 0. Verdicts: **robust** = discovery q < .05 with CI excluding 0 AND "
      f"validation same sign with CI excluding 0; **suggestive** = discovery q < .05, validation same sign or not "
      f"testable; **not replicated** = validation opposite sign; **null** = discovery q >= .05. Leaderboard "
      f"eligibility: >= {MIN_REC} discovery records from >= {MIN_DS} datasets. Records within a dataset share items and "
      f"models, so even the cluster CIs are optimistic.\n")
    a("\n## 1. Coverage\n")
    a("Items with a confidence, per model, own signal and dataset (b.* signals use the same coverage; judges: "
      "DeepSeek judges GPT-4.1/Q235/Q30/Llama8 (llm_judge_x), Sonnet judges GPT-4.1, GPT-4.1 judges Sonnet, Opus "
      "judges Sonnet on anli/boolq/winogrande; discovery only). A signal is dropped from a unit if missing on > 15% "
      "of its items; otherwise items missing any signal are dropped.\n")
    cov = coverage_table(own)
    a(tbl(cov))
    acc = pd.DataFrame({SHORT[m]: {t: own[(m, t)]["y"].mean() * 100 for t in ALL9 if (m, t) in own} for m in MODELS}).T
    a("\nVN accuracy (%), full samples:\n")
    a(tbl(acc.reset_index().rename(columns={"index": "model"})))
    a("\nRecords per zone / set / subset (pair records list the A>B pairs that occur):\n")
    a(tbl(record_counts(T, M)))
    a(narrative.get("coverage", ""))
    a("\n## 2. Leaderboards: top 15 cross-model candidates vs the self-only stack\n")
    a("Ranked by the discovery mean of AUROC(candidate) - AUROC(SS) on the same records. `q` = BH q of the discovery "
      f"test (all tests). Eligible: >= {MIN_REC} discovery records, >= {MIN_DS} datasets, >= {MIN_ANS} answering models. "
      "Reference rows: SELC / SELCv (cal-selected best cross candidate), SSv, BS, a.VN, and the base itself. The top of "
      "a ranking over thousands of candidates is winner's-curse inflated: read SELC and the validation column, not "
      "rank 1.\n")
    for z in ZONES:
        for sub in SUBSETS:
            a(f"\n### 2.{ZONES.index(z) + 1}{'abc'[list(SUBSETS).index(sub)]} {ZONE_LABEL[z]} - {SUBSETS[sub]}\n")
            a(tbl(leader(out, z, sub)))
    a("\n### 2.3 Like-for-like: validation-evaluable candidates only (members in {VN, TL, SJ}) vs SSv, all answerers\n")
    for z in ZONES:
        a(f"\n**{ZONE_LABEL[z]}**\n\n")
        a(tbl(leader(out, z, "all", only_val=True)))
    a(narrative.get("leader", ""))
    a("\n## 3. The named combinations\n")
    a("`b.SJ` = B's self-judge of B's own answer converted to A's answer (agreement-weighted). Dual self-judge = "
      "A.SJ + B.SJ->A; Peer Check = A.VN + B.VN->A. Each with mean / rank-mean / logistic stack. Opus has no SJ on "
      "discovery, so SJ rows exclude Opus as A (discovery) or as B.\n")
    for z in ZONES:
        a(f"\n### 3.{ZONES.index(z) + 1} {ZONE_LABEL[z]}\n\n")
        a(tbl(named_table(out, z)))
    a(narrative.get("named", ""))
    a("\n## 4. Multi-peer juries (jurors = every model within the peer constraint)\n")
    a("mp:VN / mp:SJ = mean of the admitted jurors' converted VN / SJ; mp1 = strongest admitted juror (calibration "
      "accuracy); mp2 = strongest two; lr:jurVN = learned weights on the jurors' VN; lr:a.VN+a.SJ+jurVN+jurSJ = A's VN "
      "and SJ plus every juror's VN and SJ; lr:SELF+jurVN+jurSJ = all of A's signals plus the jurors'. Zone = zone of "
      "the strongest admitted juror. Subset noL removes Llama from the juror pool as well.\n")
    for z in ZONES:
        a(f"\n### 4.{ZONES.index(z) + 1} {ZONE_LABEL[z]}\n\n")
        a(tbl(mp_table(out, z)))
    a(narrative.get("mp", ""))
    a("\n## 5. Per-subset results\n")
    a("Mean AUROC per group (records of that group; SELC-SS = mean gain of the cal-selected cross candidate over the "
      "self-only stack; share = share of records where it is positive).\n")
    for by, lab in (("A", "answering model"), ("t", "dataset"), ("B", "second model B")):
        a(f"\n### 5.{['A', 't', 'B'].index(by) + 1} by {lab}\n\n")
        a(tbl(group_table(T, by)))
    a("\n### 5.4 Sensitivity: Opus never serves as B\n\n")
    a("In the peer zone the largest gains come from B = Opus (Section 5.3), i.e. from the top model acting as a "
      "within-2-points 'peer' on easy datasets. Same contrasts with every B = Opus record removed (in the ledger, "
      "BH-adjusted):\n\n")
    ls = Lg[Lg["family"] == "sensitivity: B != Opus"]
    a(tbl(pd.DataFrame([{"contrast": r["name"], "zone": r["zone"],
                         "disc (n)": f"{ci(r['d_est'], r['d_lo'], r['d_hi'])} ({int(r['d_n'])})", "q": r["q"],
                         "val (n)": (f"{ci(r['v_est'], r['v_lo'], r['v_hi'])} ({int(r['v_n'])})"
                                     if not np.isnan(r["v_est"]) else ""), "verdict": r["verdict"]}
                        for _, r in ls.iterrows()])))
    a("\n### 5.5 Per-unit paired item bootstrap (split 0 / fold 0) vs SS\n\n")
    a("Counts of units where the candidate beats / loses to SS; `BH` columns use the global BH over all tests.\n\n")
    a(tbl(percell_summary(D, Lg)))
    a(narrative.get("subsets", ""))
    a("\n## 6. Round-1 findings 2-5 re-checked under the peer constraint\n")
    a("F2 jury dilution: multi-peer records with >= 2 admitted jurors. F3 shared errors: for each pair unit (modal "
      "zone), AUROC of correct items vs A's errors that B shares minus vs errors B does not share. F4 calibration: "
      "ECE / AURC on evaluation halves, candidate minus A's VN. F5 ties: A's VN with B's VN used only to break ties.\n")
    a(tbl(recheck_table(out)))
    if len(out["rechecks"]["ties"]):
        tb = out["rechecks"]["ties"]
        a(f"\nShare of (correct, incorrect) pairs tied on A's VN (mean over pair units): "
          f"disc {tb[tb['set'] == 'disc']['tie_aVN'].mean():.2f}, val {tb[tb['set'] == 'val']['tie_aVN'].mean():.2f}.\n")
    a(narrative.get("rechecks", ""))
    a("\n## 7. FINDINGS LIST\n\n")
    a("Verdict per the rules above (q = global BH over all tests). Effects are AUROC differences unless the row says "
      "ECE.\n\n")
    a(tbl(findings(out, narrative.get("practical"))))
    a(narrative.get("paper", ""))
    a("\n## 8. Test ledger\n\n")
    a(f"**{len(Lg)} hypothesis tests** (BH over all of them), from {len(out['cands'])} distinct candidate names "
      f"screened over {len(T)} pair records and {len(M)} multi-peer records. By family and verdict:\n\n")
    g = Lg.groupby(["family", "verdict"]).size().unstack(fill_value=0).reset_index()
    a(tbl(g))
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--nb", type=int, default=NB)
    ap.add_argument("--splits", type=int, default=N_SPLITS)
    ap.add_argument("--workers", type=int, default=max(1, min(12, (os.cpu_count() or 2) - 2)))
    a = ap.parse_args(argv)
    sel, fr, own, units, res = compute(a.cache, a.splits, a.workers)
    out = analyse(units, res, a.nb)
    top = set()
    for z in ZONES:
        lb = leader(out | {"Lg": out["L"].finalize()}, z, "all")
        top |= {c.split(" (")[0] for c in lb["cand"] if not c.startswith("SS")}
    names = sorted(set(named_rows()) | top | {"SELC", "BS"})
    D = per_cell_tests(units, res, names, a.workers, out["L"])
    out["Lg"] = out["L"].finalize()
    OUT_MD.write_text(render(out, own, D, NARRATIVE(out)), encoding="utf-8")
    print("wrote", OUT_MD)
    return 0


def NARRATIVE(out: dict) -> dict:
    """Interpretation written after inspecting the 2026-11-30 run (numbers in the tables are generated; the prose
    below cites them and must be re-checked if the inputs change)."""
    practical = {
        "selc_peer": "With a true peer, SOME cross-model stack beats A's best self-only stack by ~0.03 (disc) / 0.05 "
                     "(val) AUROC. Mostly logistic stacks (83% of picks). Needs labelled items to fit/select.",
        "selc_peer_front": "Same direction for frontier answerers, weaker evidence (disc q = .06).",
        "selc_noopus": "Smaller without Opus as B (CIs > 0 on both sets, disc q = .066); lr:SELF+b.VN stays robust "
                       "(+0.021 / +0.028, Section 5.4). Part of the gain is the top model acting as 'peer'.",
        "selcv_peer": "Holds like-for-like with only VN/TL/SJ: the gain is not an artefact of discovery-only self "
                      "signals.",
        "selfb_peer": "Simplest robust recipe: logistic stack of all of A's own signals + B's converted VN.",
        "selc_weak": "Once B is 2-10 points weaker, no cross-model combination beats A's own stack.",
        "bvn_weak": "A weaker model's agreement on its own is far worse than A's own stack: never use it as THE "
                    "confidence.",
        "dual_ss": "Dual self-judge does not beat the self-only stack.",
        "dual_lr_ss": "Learning the weights does not change that.",
        "dual_ssv": "Even against a cheap VN/TL/SJ self stack: +0.02 on both sets but CIs include 0. Not established.",
        "dual_bs": "It beats A's best SINGLE signal only on validation; a stack baseline removes the gain.",
        "dual_weak": "With a weaker B it hurts in direction (n.s. after BH).",
        "pc_ss": "Peer Check (mean) does not beat the self-only stack.",
        "pc_ssv": "Gain over a cheap self stack on discovery does not replicate (val -0.019).",
        "pc_weak": "With a weaker B, Peer Check is worse than A's own stack in direction (CIs < 0, q > .05).",
        "sjvn_ss": "Positive in direction, not significant after BH.",
        "vnsj_ss": "No effect.",
        "quad_ss": "Positive on both sets, CIs exclude 0, but discovery q = .067 after BH over all tests.",
        "quad_ssv": "Best validated NAMED recipe vs a like-for-like self stack (4 calls: VN + SJ from A and from B).",
        "ss_bs": "Stacking A's own signals adds little over its best single signal.",
        "mp_peer": "Adding every admitted juror: same size as one peer, not significant after BH.",
        "mp_self_peer": "Robust but no larger than the single-peer lr:SELF+b.VN (+0.028 / +0.031): more peers add "
                        "nothing measurable.",
        "mp_jury_weak": "A jury of weaker models is much worse than A's own stack.",
        "r1_f2": "Round-1 'jury dilution' is NOT established among peers (disc n.s.; val -0.08).",
        "r1_f2b": "Learned > fixed weights in direction only (n.s. after BH).",
        "r1_f3": "HOLDS: agreement cannot flag errors the peer shares.",
        "r1_f3b": "Self signals also lose on shared errors, by less: shared errors are partly hard / mislabelled items.",
        "r1_f4a": "HOLDS: averaging does not improve calibration.",
        "r1_f4b": "HOLDS: a logistic stack fixes calibration, but lr:SELF alone does the same (ECE -0.036 / -0.092): "
                  "the fix is the stacking, not the peer.",
        "r1_f5": "HOLDS: using B only to break A's VN ties gains ~0.04.",
        "r1_f5b": "Peer Check's remaining gain beyond tie-breaking (~0.03) is n.s. after BH: about half of its gain "
                  "over A.VN is tie-breaking.",
    }
    coverage = (
        "\nNotes. (i) Each unordered peer pair appears in both directions (A>B and B>A); both are legitimate "
        "deployments. (ii) Opus has only VN on discovery, so its SS = its VN and no SJ-based combination exists for "
        "Opus-as-A (or as B) there. (iii) Validation is small: 16 peer-zone pair records from 3 datasets; its CIs are "
        "wide. (iv) Llama-3.1-8B rarely has a peer (only Q30 / DeepSeek on a few datasets), so 'no Llama' barely "
        "changes anything.\n")
    leader = (
        "\nReading the leaderboards. The individually top-ranked combinations in the peer zone stack A's cheap "
        "signals with B's merged-adversarial (MRG) or self-consistency score; they exist only where B is Sonnet / "
        "GPT-4.1 (13 records) and cannot be validated, and none survives BH. The deployable, selection-honest answer "
        "is SELC: a cross candidate chosen on the calibration half beats A's self-only stack by +0.027 (disc) / +0.050 "
        "(val), robust; like-for-like SELCv vs SSv +0.042 / +0.050, robust. In the weaker zone no candidate is "
        "significant and SELC is -0.007 / +0.010.\n")
    named = (
        "\n**Dual self-judge.** A.SJ + B.SJ->A (B judges its OWN answer; agreement-weighted onto A's answer) never "
        "beats A's self-only stack in the peer zone: mean -0.000 (disc) / +0.022 (val), logistic +0.001 / +0.027, "
        "rank-mean -0.006 / +0.017, all with CIs spanning 0; against the cheaper VN/TL/SJ stack (SSv) +0.021 / "
        "+0.022, still CIs spanning 0. It beats A's best SINGLE signal only on validation (+0.046). With a weaker B "
        "it goes negative (-0.040 / -0.018). Of the named combinations, only the 4-signal A.VN+A.SJ+B.VN+B.SJ "
        "logistic stack is robust, and only against SSv (+0.043 / +0.038); against the full SS it is +0.021 / +0.038 "
        "with discovery q = .067. Peer Check (A.VN + B.VN) is +0.014 / -0.019 vs SS: no win.\n")
    mp = (
        "\nMulti-peer: averaging admitted jurors (mp:VN, mp:SJ) is never better than the self-only stack and is "
        "much worse when all jurors are weaker. Only learned stacks that keep A's own signals help in the peer zone "
        "(lr:SELF+jurVN+jurSJ +0.031 / +0.028, robust), and no more than one peer does.\n")
    rechecks = (
        "\n**Do round-1 findings 2-5 survive the peer constraint?** F2 (jury dilution / pick the strongest juror): "
        "NOT established among peers (discovery n.s.; validation in the same direction); what does hold is that a "
        "jury of weaker models is far worse than the answerer's own stack. F3 (shared errors invisible to "
        "agreement): HOLDS, robustly, for every agreement-based signal and in both zones; A's own SJ/VN also lose "
        "AUROC on shared errors, but about half as much. F4 (averaging fixes ranking, not calibration): HOLDS for "
        "calibration (mean combos leave ECE unchanged; logistic stacks cut it by 0.04 / 0.09), but the AURC gains "
        "of averaging are no longer significant after BH, and the calibration fix comes from stacking itself "
        "(lr:SELF does the same without B). F5 (VN coarseness / tie-breaking): HOLDS: 17% (disc) / 25% (val) of "
        "(correct, incorrect) pairs are tied on A's VN; breaking ties with B's VN gains +0.041 / +0.038, about half "
        "of Peer Check's gain over A's VN; the remainder is n.s. after BH.\n")
    paper = (
        "\n## What the data supports as a paper\n\n"
        "Under a strict peer constraint the cross-model story is small and conditional, not a headline. What "
        "replicates: (1) when a second model of the SAME accuracy (+-2 points) is available, a cross-fitted logistic "
        "stack that adds that peer's converted verbalized confidence to the answerer's own signals improves "
        "error-detection AUROC by about 0.03 over the answerer's best self-only stack (0.04-0.05 like-for-like on the "
        "cheap signals; about 0.02 on discovery when the top model is never used as the peer), on 6 discovery and 3 "
        "held-out datasets; (2) this gain disappears as soon as the second "
        "model is 2-10 points weaker, and a weaker model's agreement alone is much worse than self-assessment; (3) "
        "fixed averages, including the Peer Check mean and the dual self-judge, do not beat a self-only stack; (4) "
        "structural limits: agreement signals cannot see shared errors, about half of any averaging gain over VN is "
        "tie-breaking of coarse verbalized scores, and calibration improves only through a learned stack, which works "
        "equally without the peer. An honest paper is therefore an evaluation / negative-results paper: 'a peer "
        "helps a little, only if it is a true peer and only through a learned stack; simple multi-model agreement "
        "recipes do not beat a properly stacked self-assessment', with the methodological contribution being the "
        "baselines that make this visible (accuracy-matched pairs, cross-fitted self-only stacks, tie analysis). "
        "Caveats: 7 models, binary tasks only, 16 peer-zone validation records from 3 datasets, peers defined with "
        "labels on a calibration half, and records that share items and models (so CIs are optimistic). Peer-zone "
        "effects need a pre-registered test on new datasets before any claim stronger than 'suggests'.\n")
    subsets = (
        "\nBy answerer, the peer-zone gain of SELC over SS is positive for every model except Opus (-0.001 disc / "
        "-0.005 val): the strongest model gains nothing even from a peer. By B, the gain is largest when B = Opus "
        "(+0.062 disc; Opus within 2 points of Sonnet / GPT-4.1 / Q235 / DeepSeek on easy datasets), so Section 5.4 "
        "repeats the key contrasts without Opus as B. By dataset the peer-zone gain is positive on all 9. Per-unit "
        "item-bootstrap tests are underpowered (one evaluation half of ~500 items): few individual units are "
        "significant after the global BH, in either direction.\n")
    return {"practical": practical, "coverage": coverage, "leader": leader, "named": named, "mp": mp,
            "rechecks": rechecks, "paper": paper, "subsets": subsets}


if __name__ == "__main__":
    raise SystemExit(main())

"""OPEN-ENDED EXPLORATORY ANALYSIS of every collected confidence signal on the 9 binary datasets.

    python -m analysis.explore_all                    # -> reports/explore_all.md + reports/figures/explore/*.png
    python -m analysis.explore_all --cache DIR        # pickle the per-cell evaluation in DIR (re-render quickly)

No API calls; read-only on results/ (predictions.parquet). Does not touch the frozen pre-registration
(preregistration/preregistration_heldout.md, analysis/heldout_prereg.py) or the paper text.

Unit of analysis = CELL = (answering model A, dataset). Labels y = correctness of A's verbalized_numeric (VN)
answer; every signal is re-expressed as a confidence in A's VN answer (review_checks.on_answer), so all AUROCs in a
cell share labels. Items: A's VN items with a confidence where every signal present in the cell is non-missing.

Discipline: DISCOVERY = sst2, dynasent_r2, mnli, anli, boolq, winogrande; VALIDATION = paws, strategyqa, fever
(only VN, TL, SJ + cross-model signals exist there). Patterns are mined on DISCOVERY and only called candidate
findings if they replicate on VALIDATION. Learned components (logistic stacks, best-of selections) are cross-fitted
(20 random 2-fold splits; fit / select on one half, score the other; mean over the 40 evaluation halves).
Peer selection ("strongest peer") uses NO labels from the cell: peers are ranked by mean VN accuracy on the other
discovery datasets (discovery cells, leave-one-dataset-out) or on all discovery datasets (validation cells).
Pooled CIs: two-way cluster bootstrap over datasets x answering models (pigeonhole weights). BH across every
reported test (the test ledger is printed in the report).
"""

from __future__ import annotations

import argparse
import itertools
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import combo_explore as C
from analysis import paper_tables as P
from analysis import review_checks as R
from analysis import v3_results as V

DISC = ["sst2", "dynasent_r2", "mnli", "anli", "boolq", "winogrande"]
VAL = ["paws", "strategyqa", "fever"]
ALL9 = DISC + VAL
TTYPE = {"sst2": "sentiment", "dynasent_r2": "sentiment", "mnli": "NLI", "anli": "NLI", "boolq": "passage QA",
         "winogrande": "coreference", "paws": "paraphrase", "strategyqa": "multi-step reasoning",
         "fever": "fact verification"}
SHORT = dict(P.MODELS)
MODELS = list(SHORT)
FAMILY = {"gpt-4.1": "OpenAI", "claude-sonnet-5-5": "Anthropic", "claude-opus-5-5": "Anthropic",
          "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507": "Qwen", "deepinfra/Qwen/Qwen3-30B-A3B": "Qwen",
          "deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo": "Meta", "deepinfra/deepseek-ai/DeepSeek-V3.2": "DeepSeek"}
WEAK = {"deepinfra/Qwen/Qwen3-30B-A3B", "deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"}
VN = "verbalized_numeric"
# self signals (A's own calls) and cross-model judge signals; all on A's VN answer
SELF_METHODS = {"TL": "token_logprobs", "S1": "single_call", "PT": "p_true_bc", "SJ": "llm_judge",
                "ADV": "adversarial", "MRG": "adv_merged", "TOPK": "topk_verbal", "RS": "vn_resample"}
JUDGE_METHODS = {"XJ": "llm_judge_x",  # judged by DeepSeek-V3.2
                 "JBY": ("llm_judge_by_sonnet55", "llm_judge_by_gpt41")}  # GPT-4.1 by Sonnet; Sonnet by GPT-4.1
SELF_KEYS = ["VN", "TL", "S1", "PT", "SJ", "ADV", "MRG", "TOPK", "SC", "RS"]
CROSS_KEYS = ["XJ", "JBY"]
POOL = SELF_KEYS + CROSS_KEYS + ["P1", "J6"]          # base signals that enter 2-/3-way combinations
VAL_POOL = ["VN", "TL", "SJ", "P1", "J6"]             # the part of the pool that exists on validation
N_SPLITS = 20
NB = 2000
SEED = 0
RATES = (0.10, 0.20)
SC_RUN_RE = V.SC_RUN_RE
ROOT = P.ROOT
OUT_MD = ROOT / "reports" / "explore_all.md"
FIG = ROOT / "reports" / "figures" / "explore"
BLUE, ORANGE, GREY, INK, SURF = "#2a78d6", "#eb6834", "#8a8984", "#0b0b0b", "#fcfcfb"


# ============================================================================ small helpers (tested)

def cluster_weights(ds, models, nb: int = NB, seed: int = SEED) -> np.ndarray:
    """Two-way (dataset x answering model) pigeonhole cluster-bootstrap weights, shape (nb, n_rows):
    datasets and models are resampled independently with replacement; a row's weight = count(ds) * count(model)."""
    ds, models = np.asarray(ds, object), np.asarray(models, object)
    dk, mk = sorted(set(ds)), sorted(set(models))
    rng = np.random.default_rng(seed)
    cd = rng.multinomial(len(dk), np.full(len(dk), 1 / len(dk)), size=nb).astype(float)
    cm = rng.multinomial(len(mk), np.full(len(mk), 1 / len(mk)), size=nb).astype(float)
    return cd[:, [dk.index(x) for x in ds]] * cm[:, [mk.index(x) for x in models]]


def boot_summary(x, W) -> dict:
    """Point mean of x, 95% percentile CI over the weighted bootstrap means, two-sided bootstrap p (sign flips)."""
    x = np.asarray(x, float)
    ok = ~np.isnan(x)
    if ok.sum() == 0:
        return {"est": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan, "n": 0}
    d = C.wmean_draws(x, W)
    d = d[~np.isnan(d)]
    est = float(x[ok].mean())
    p = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))) if len(d) else np.nan
    p = max(p, 1.0 / max(len(d), 1)) if not np.isnan(p) else p
    return {"est": est, "lo": float(np.percentile(d, 2.5)), "hi": float(np.percentile(d, 97.5)), "p": p,
            "n": int(ok.sum())}


def rank_pct(x) -> np.ndarray:
    """Within-vector percentile ranks in (0, 1] with average ties; NaN stays NaN."""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    ok = ~np.isnan(x)
    if ok.any():
        out[ok] = R._rank(x[ok]) / ok.sum()
    return out


def auc_matrix(S: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Column-wise rank AUROC (average ties) of score matrix S (n x K, no NaN) against boolean y."""
    y = np.asarray(y, bool)
    p, n = int(y.sum()), int((~y).sum())
    if p == 0 or n == 0:
        return np.full(S.shape[1], np.nan)
    r = pd.DataFrame(S).rank(axis=0, method="average").to_numpy()
    return (r[y].sum(0) - p * (p + 1) / 2) / (p * n)


def tie_share(s, y) -> float:
    """Share of (correct, incorrect) item pairs whose scores tie exactly (these pairs get half credit in AUROC)."""
    s, y = np.asarray(s, float), np.asarray(y, bool)
    pos, neg = s[y], s[~y]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    vals, cp = np.unique(pos, return_counts=True)
    cn = pd.Series(neg).value_counts()
    return float(sum(c * cn.get(v, 0) for v, c in zip(vals, cp)) / (len(pos) * len(neg)))


def jury(peers: dict, members) -> np.ndarray:
    """Mean agreement p over the listed peer models (NaN if any member is missing for the item)."""
    return np.mean(np.column_stack([peers[m] for m in members]), axis=1)


def error_type(n_other_wrong: int, n_other: int) -> str:
    """Classify one of A's errors by how many OTHER models also got the item wrong."""
    if n_other_wrong == n_other:
        return "shared by all"
    if n_other_wrong * 2 > n_other:
        return "shared by majority"
    if n_other_wrong == 0:
        return "unique to A"
    return "shared by minority"


def verdict(d: dict, v: dict | None, q: float) -> str:
    """Robustness label. d / v: discovery / validation boot_summary dicts; q: BH q-value of the discovery test.
    robust     = discovery q < .05, validation same sign with CI excluding 0 and size within [0.5x, 2x];
    suggestive = discovery q < .05 and validation same sign (CI may include 0 / size off), or not testable;
    noise      = otherwise."""
    if np.isnan(d["est"]) or not (q < 0.05):
        return "noise"
    if v is None or np.isnan(v.get("est", np.nan)):
        return "suggestive (no validation)"
    same = np.sign(v["est"]) == np.sign(d["est"])
    excl = (v["lo"] > 0) if d["est"] > 0 else (v["hi"] < 0)
    ratio = v["est"] / d["est"] if d["est"] != 0 else np.nan
    if same and excl and 0.5 <= ratio <= 2.0:
        return "robust"
    if same:
        return "suggestive"
    return "not replicated"


def strength_rank(acc: pd.DataFrame, t: str) -> list[str]:
    """Models ranked by mean VN accuracy, using no labels of dataset t: other discovery datasets for a discovery t,
    all discovery datasets for a validation t. acc: index model, columns datasets."""
    cols = [d for d in DISC if d != t]
    return list(acc[cols].mean(axis=1).sort_values(ascending=False).index)


def is_top(acc: pd.DataFrame, t: str, A: str) -> bool:
    """A is the strongest of all models by the label-free (for dataset t) strength ranking."""
    return strength_rank(acc, t)[0] == A


# ============================================================================ data

def load(tasks=ALL9) -> pd.DataFrame:
    cols = ["run_id", "task", "method", "model", "timestamp", "item_id", "answer", "gold", "confidence", "correct",
            "extra", "input"]
    raw = pd.read_parquet(P.PRED, columns=cols)
    raw = raw[raw["task"].isin(tasks) & raw["run_id"].str.contains(P.RUN_RE, regex=True)]
    raw = raw[(raw["method"] != "self_consistency") | raw["run_id"].str.contains(SC_RUN_RE, regex=True)]
    sel = P.select_runs(raw)
    sel["item_id"] = sel["item_id"].astype(str)
    sel["model"] = sel["model"].astype(str)
    return sel.drop_duplicates(["task", "method", "model", "item_id"]).reset_index(drop=True)


def coverage(sel: pd.DataFrame) -> pd.DataFrame:
    g = sel[sel["confidence"].notna()].groupby(["model", "method", "task"])["item_id"].nunique()
    t = g.unstack("task").reindex(columns=ALL9)
    t.index = pd.MultiIndex.from_tuples([(SHORT.get(m, m), P.METHODS.get(me, me)) for m, me in t.index])
    return t


def frames(sel: pd.DataFrame) -> dict:
    return {k: g.set_index("item_id") for k, g in sel.groupby(["model", "method", "task"])}


def build_cells(fr: dict, acc: pd.DataFrame, tasks=ALL9) -> list[dict]:
    cells = []
    for t in tasks:
        for A in MODELS:
            if (A, VN, t) not in fr:
                continue
            base = fr[(A, VN, t)]
            base = base[base["confidence"].notna()]
            ids = base.index
            ans = base["answer"].astype(object).to_numpy()
            sig = {"VN": base["confidence"].to_numpy(float)}
            for k, me in SELF_METHODS.items():
                g = fr.get((A, me, t))
                if g is not None:
                    g = g.reindex(ids)
                    sig[k] = R.on_answer(g["confidence"].to_numpy(float), g["answer"].astype(object).to_numpy(), ans)
            g = fr.get((A, "self_consistency", t))
            if g is not None:
                ex = g.reindex(ids)["extra"].map(lambda s: json.loads(s) if isinstance(s, str) and s else {})
                sig["SC"] = np.array([V.share_on(e.get("samples"), a) for e, a in zip(ex, ans)], float)
            g = fr.get((A, JUDGE_METHODS["XJ"], t))
            if g is not None:
                g = g.reindex(ids)
                sig["XJ"] = R.on_answer(g["confidence"].to_numpy(float), g["answer"].astype(object).to_numpy(), ans)
            for me in JUDGE_METHODS["JBY"]:
                g = fr.get((A, me, t))
                if g is not None:
                    g = g.reindex(ids)
                    sig["JBY"] = R.on_answer(g["confidence"].to_numpy(float), g["answer"].astype(object).to_numpy(), ans)
            peers, ypeer = {}, {}
            for B in MODELS:
                if B == A or (B, VN, t) not in fr:
                    continue
                g = fr[(B, VN, t)].reindex(ids)
                b_ans = g["answer"].astype(object).to_numpy()
                p = R.peer_p(ans, b_ans, g["confidence"].to_numpy(float))
                p = np.where(pd.notna(b_ans) & pd.notna(g["confidence"].to_numpy(float)), p, np.nan)
                peers[B] = p
                ypeer[B] = g["correct"].astype(float).where(g["confidence"].notna()).to_numpy(float)
            ok = np.ones(len(ids), bool)
            for v in list(sig.values()) + list(peers.values()):
                ok &= ~np.isnan(v)
            rank = [m for m in strength_rank(acc, t) if m in peers]
            cells.append({"t": t, "A": A, "set": "disc" if t in DISC else "val", "ids": np.asarray(ids)[ok],
                          "n_all": len(ids), "ans": ans[ok], "y": base["correct"].astype(bool).to_numpy()[ok],
                          "sig": {k: v[ok] for k, v in sig.items()}, "peers": {k: v[ok] for k, v in peers.items()},
                          "ypeer": {k: v[ok] for k, v in ypeer.items()}, "rank": rank,
                          "gold": base["gold"].astype(object).to_numpy()[ok]})
    return cells


def vn_accuracy(fr: dict) -> pd.DataFrame:
    rows = {}
    for (m, me, t), g in fr.items():
        if me == VN:
            rows.setdefault(m, {})[t] = float(g.loc[g["confidence"].notna(), "correct"].astype(bool).mean())
    return pd.DataFrame(rows).T.reindex(index=MODELS, columns=ALL9)


# ============================================================================ per-cell evaluation

def cell_signals(cell: dict) -> tuple[dict, dict]:
    """(non-learned candidate scores, learned feature specs). Includes singles, juries and avg / rank-avg combos."""
    s = dict(cell["sig"])
    peers, rank, A = cell["peers"], cell["rank"], cell["A"]
    s["P1"] = peers[rank[0]]
    for k in range(2, len(rank) + 1):
        s[f"Js{k}"] = jury(peers, rank[:k])
    s["J6"] = jury(peers, rank)
    xf = [m for m in rank if FAMILY[m] != FAMILY[A]]
    s["Jx"] = jury(peers, xf)
    fr = [m for m in rank if m not in WEAK]
    s["Jf"] = jury(peers, fr)
    tier = [m for m in rank if (m in WEAK) == (A in WEAK)]
    if tier:
        s["Jt"] = jury(peers, tier)
    s["Pweak"] = jury(peers, [m for m in rank if m in WEAK]) if any(m in WEAK for m in rank) else None
    if s["Pweak"] is None:
        del s["Pweak"]
    pool = [k for k in POOL if k in s]
    R_ = {k: rank_pct(s[k]) for k in pool}
    learned = {}
    for r in (2, 3):
        for combo in itertools.combinations(pool, r):
            nm = "+".join(combo)
            s["avg:" + nm] = np.mean([s[k] for k in combo], axis=0)
            s["rnk:" + nm] = np.mean([R_[k] for k in combo], axis=0)
            learned["lr:" + nm] = list(combo)
    for extra in (["SJ", "Jx"], ["SJ", "Jf"], ["VN", "SJ", "Jf"], ["SJ", "P1", "J6"]):
        if all(k in s for k in extra) and "avg:" + "+".join(extra) not in s:
            s["avg:" + "+".join(extra)] = np.mean([s[k] for k in extra], axis=0)
    selfs = [k for k in SELF_KEYS if k in s]
    learned["lr:SELF"] = selfs
    learned["lr:PEERS"] = ["peer:" + m for m in rank]
    learned["lr:SELF+PEERS"] = selfs + ["peer:" + m for m in rank]
    learned["lr:ALL"] = selfs + [k for k in CROSS_KEYS if k in s] + ["peer:" + m for m in rank]
    if "SJ" in s:
        learned["lr:SJ+PEERS"] = ["SJ"] + ["peer:" + m for m in rank]
    for m in rank:
        s["peer:" + m] = peers[m]
    return s, learned


SELECTIVE_SINGLE = SELF_KEYS + CROSS_KEYS + ["P1", "J6", "Jx", "Jf", "Jt"]


def evaluate_cell(cell: dict, n_splits: int = N_SPLITS) -> dict:
    s, learned = cell_signals(cell)
    y = cell["y"]
    n = len(y)
    names = [k for k in s if not k.startswith("peer:")]
    S = np.column_stack([s[k] for k in names])
    full = dict(zip(names, auc_matrix(S, y)))
    for m in cell["rank"]:
        full["peer:" + SHORT[m]] = R.auroc(s["peer:" + m], y)
    # random-k juries: exact expectation over all subsets of size k
    rank = cell["rank"]
    for k in range(1, len(rank) + 1):
        full[f"Jr{k}"] = float(np.mean([R.auroc(jury(cell["peers"], sub), y)
                                        for sub in itertools.combinations(rank, k)]))
    # cross-fitted: learned stacks, best-self (BS), best-of-everything selection (SEL)
    X = {k: C.logit(v) for k, v in s.items()}
    lr_auc = {k: [] for k in learned}
    lr_sel = {k: [] for k in ("lr:SELF", "lr:ALL", "lr:SELF+PEERS", "lr:SJ+PEERS", "lr:SJ+J6", "lr:VN+SJ+J6",
                              "lr:VN+J6", "lr:TL+SJ+J6") if k in learned}
    bs_auc, sel_auc, sel_pick, bs_pick = [], [], [], []
    selfs = [k for k in SELF_KEYS if k in s]
    selfidx = [names.index(k) for k in selfs]
    for sd, (f1, f2) in enumerate(R.crossfit_splits(n, range(n_splits))):
        for cal, ev in ((f1, f2), (f2, f1)):
            if y[cal].all() or (~y[cal]).all() or y[ev].all() or (~y[ev]).all():
                continue
            a_cal, a_ev = auc_matrix(S[cal], y[cal]), auc_matrix(S[ev], y[ev])
            j = selfidx[int(np.nanargmax(a_cal[selfidx]))]
            bs_auc.append(a_ev[j]); bs_pick.append(names[j])
            jj = int(np.nanargmax(a_cal))
            sel_auc.append(a_ev[jj]); sel_pick.append(names[jj])
            for k, feats in learned.items():
                Xm = np.column_stack([X[f] for f in feats])
                mdl = C.fit_logistic(Xm[cal], y[cal])
                pr = C.predict_logistic(mdl, Xm[ev])
                lr_auc[k].append(R.auroc(pr, y[ev]))
                if k in lr_sel:
                    lr_sel[k].append(sel_metrics(pr, y[ev]))
    for k, v in lr_auc.items():
        full[k] = float(np.nanmean(v)) if v else np.nan
    full["BS"] = float(np.mean(bs_auc)) if bs_auc else np.nan
    full["SEL"] = float(np.mean(sel_auc)) if sel_auc else np.nan
    sel = {k: sel_metrics(s[k], y) for k in SELECTIVE_SINGLE + ["avg:SJ+J6", "avg:VN+SJ+J6", "avg:VN+J6",
                                                                  "avg:SJ+P1", "avg:VN+SJ", "avg:VN+TL"] if k in s}
    for k, v in lr_sel.items():
        sel[k] = {m: float(np.nanmean([d[m] for d in v])) for m in v[0]} if v else {}
    ties = {k: tie_share(s[k], y) for k in ["VN", "SJ", "TL", "J6", "P1"] if k in s}
    vn_tb = {f"VN>{k}": R.auroc(s["VN"] + 1e-6 * rank_pct(s[k]), y) for k in ["SJ", "J6", "TL", "P1"] if k in s}
    return {"t": cell["t"], "A": cell["A"], "set": cell["set"], "n": n, "n_all": cell["n_all"],
            "acc": float(y.mean()), "nerr": int((~y).sum()), "auc": full, "sel": sel, "ties": ties, "vn_tb": vn_tb,
            "bs_pick": pd.Series(bs_pick).value_counts(normalize=True).to_dict(),
            "sel_pick": pd.Series(sel_pick).value_counts(normalize=True).to_dict(),
            "peer_acc": {SHORT[m]: float(np.nanmean(cell["ypeer"][m])) for m in rank},
            "p1": SHORT[rank[0]]}


def sel_metrics(score, y) -> dict:
    sc = np.asarray(score, float)
    return {"aurc": R.aurc(sc, y), "acc80": R.selective_accuracy(sc, y, 0.8),
            "acc90": R.selective_accuracy(sc, y, 0.9), "ece": R.ece(np.clip(sc, 0, 1), y)}


# ============================================================================ aggregation

def auc_table(res: list[dict]) -> pd.DataFrame:
    rows = []
    for r in res:
        d = {"t": r["t"], "A": SHORT[r["A"]], "set": r["set"], "n": r["n"], "acc": r["acc"], "nerr": r["nerr"],
             "weak": r["A"] in WEAK}
        d.update(r["auc"])
        rows.append(d)
    return pd.DataFrame(rows)


META = ["t", "A", "set", "n", "acc", "nerr", "weak"]


def cand_cols(T: pd.DataFrame) -> list[str]:
    return [c for c in T.columns if c not in META and not c.startswith("peer:")]


class Ledger:
    """Every hypothesis test run in this file (for BH and the comparison count)."""

    def __init__(self):
        self.rows = []

    def add(self, family: str, name: str, d: dict, v: dict | None = None) -> int:
        self.rows.append({"family": family, "name": name, "d": d, "v": v})
        return len(self.rows) - 1

    def finalize(self) -> pd.DataFrame:
        p = np.array([r["d"]["p"] for r in self.rows], float)
        q = R.bh_adjust(p)
        out = []
        for r, qq in zip(self.rows, q):
            out.append({"family": r["family"], "name": r["name"], "d_est": r["d"]["est"], "d_lo": r["d"]["lo"],
                        "d_hi": r["d"]["hi"], "d_p": r["d"]["p"], "q": qq,
                        "v_est": np.nan if r["v"] is None else r["v"]["est"],
                        "v_lo": np.nan if r["v"] is None else r["v"]["lo"],
                        "v_hi": np.nan if r["v"] is None else r["v"]["hi"],
                        "verdict": verdict(r["d"], r["v"], qq)})
        return pd.DataFrame(out)


def contrast(T: pd.DataFrame, a: str, b: str, mask=None, nb: int = NB) -> dict:
    """Pooled mean over cells of AUROC(a) - AUROC(b) with two-way cluster CI, on cells where both exist."""
    m = T[a].notna() & T[b].notna()
    if mask is not None:
        m &= mask
    sub = T[m]
    if len(sub) == 0:
        return {"est": np.nan, "lo": np.nan, "hi": np.nan, "p": np.nan, "n": 0}
    W = cluster_weights(sub["t"].to_numpy(), sub["A"].to_numpy(), nb)
    return boot_summary((sub[a] - sub[b]).to_numpy(float), W)


def leaderboard(T: pd.DataFrame, cands: list[str], ref: str = "VN") -> pd.DataFrame:
    rows = []
    for k in cands:
        d = {"cand": k}
        for st in ("disc", "val"):
            for weak_ok in (True, False):
                sub = T[(T["set"] == st) & T[k].notna() & (weak_ok | ~T["weak"])]
                tag = st + ("" if weak_ok else "_nw")
                d[tag + "_n"] = len(sub)
                d[tag + "_auc"] = sub[k].mean() if len(sub) else np.nan
                d[tag + "_dVN"] = (sub[k] - sub[ref]).mean() if len(sub) else np.nan
        sub = T[T[k].notna()]
        d["pool_auc"] = sub[k].mean()
        d["pool_dVN"] = (sub[k] - sub[ref]).mean()
        rows.append(d)
    return pd.DataFrame(rows)


def common_board(T: pd.DataFrame, fam: list[str]) -> pd.DataFrame:
    """Head-to-head leaderboard on COMMON cells: cells where A has SJ (all 21 validation cells, 36 discovery cells);
    candidates = validation-evaluable ones without TL that exist in every such cell. Ranked by discovery AUROC."""
    G = T[T["SJ"].notna()]
    cands = [k for k in fam if "TL" not in k.split(":")[-1].split("+") and G[k].notna().all()]
    rows = []
    for k in cands:
        r = {"cand": k}
        for st in ("disc", "val"):
            for nw in (False, True):
                H = G[(G["set"] == st) & (~G["weak"] if nw else True)]
                r[st + ("_nw" if nw else "")] = H[k].mean()
        r["pooled"] = G[k].mean()
        rows.append(r)
    out = pd.DataFrame(rows).sort_values("disc", ascending=False).reset_index(drop=True)
    for c in ("disc", "val", "disc_nw", "val_nw"):
        out[c + "_rank"] = out[c].rank(ascending=False, method="min").astype(int)
    return out


def near_best(T: pd.DataFrame, cands: list[str], tol: float = 0.01) -> pd.DataFrame:
    """Per candidate: share of cells (where it exists) within tol of the best candidate in that cell, and wins."""
    X = T[cands]
    best = X.max(axis=1)
    win = X.idxmax(axis=1)
    out = []
    for k in cands:
        m = X[k].notna()
        out.append({"cand": k, "near": float((X[k][m] >= best[m] - tol).mean()) if m.any() else np.nan,
                    "wins": int((win == k).sum()), "cells": int(m.sum())})
    return pd.DataFrame(out)


# ============================================================================ error analysis

def item_matrix(fr: dict, t: str) -> pd.DataFrame:
    """items x models: VN correctness (NaN if missing)."""
    cols = {}
    for m in MODELS:
        g = fr.get((m, VN, t))
        if g is not None:
            cols[SHORT[m]] = g["correct"].astype(float).where(g["confidence"].notna())
    return pd.DataFrame(cols)


def error_analysis(cells: list[dict], fr: dict) -> dict:
    out = {"dist": [], "recall": [], "ceiling": [], "detect": [], "examples": []}
    for t in ALL9:
        M = item_matrix(fr, t).dropna()
        nw = (1 - M).sum(axis=1)
        row = {"t": t, "n": len(M)}
        for k in range(8):
            row[str(k)] = float((nw == k).mean())
        fm = [SHORT[m] for m in MODELS if m not in WEAK]
        row["frontier all wrong"] = float(((1 - M[fm]).sum(axis=1) == len(fm)).mean())
        out["dist"].append(row)
    for cell in cells:
        s, _ = cell_signals(cell)
        y = cell["y"]
        others = cell["rank"]
        Yp = np.column_stack([cell["ypeer"][m] for m in others])
        now = (1 - Yp).sum(1)
        etype = np.array([error_type(int(k), len(others)) if not yy else "correct" for k, yy in zip(now, y)])
        sigs = [k for k in ["VN", "TL", "SJ", "ADV", "SC", "RS", "XJ", "JBY", "P1", "J6", "avg:SJ+J6",
                            "avg:VN+SJ+J6", "avg:VN+J6"] if k in s]
        for rate in RATES:
            for k in sigs:
                f = C.flag_lowest(s[k], rate)
                rec = {"t": cell["t"], "A": SHORT[cell["A"]], "set": cell["set"], "rate": rate, "sig": k,
                       "n_err": int((~y).sum())}
                for et in ["unique to A", "shared by minority", "shared by majority", "shared by all"]:
                    m = etype == et
                    rec[et] = float(f[m].mean()) if m.any() else np.nan
                    rec["n " + et] = int(m.sum())
                rec["all errors"] = float(f[~y].mean()) if (~y).any() else np.nan
                out["recall"].append(rec)
        # AUROC with vs without the 'shared by all' items, and can a signal separate shared-by-all errors?
        shared = etype == "shared by all"
        uniq = np.isin(etype, ["unique to A", "shared by minority"])
        for k in sigs:
            r = {"t": cell["t"], "A": SHORT[cell["A"]], "set": cell["set"], "sig": k, "auc": R.auroc(s[k], y),
                 "auc_noshared": R.auroc(s[k][~shared], y[~shared]),
                 "share_shared": float(shared[~y].mean()) if (~y).any() else np.nan,
                 # AUROC of separating correct items from shared-by-all errors / from 'easy-for-peers' errors
                 "auc_vs_shared": R.auroc(s[k][y | shared], y[y | shared]) if shared.any() else np.nan,
                 "auc_vs_uniq": R.auroc(s[k][y | uniq], y[y | uniq]) if uniq.any() else np.nan}
            out["detect"].append(r)
        # complementarity examples: SJ vs strongest peer at 10% flags
        if "SJ" in s:
            fs, fp = C.flag_lowest(s["SJ"], 0.1), C.flag_lowest(s["P1"], 0.1)
            e = ~y
            out["ceiling"].append({"t": cell["t"], "A": SHORT[cell["A"]], "set": cell["set"],
                                   "n_err": int(e.sum()), "SJ_only": int((fs & ~fp & e).sum()),
                                   "P1_only": int((fp & ~fs & e).sum()), "both": int((fs & fp & e).sum()),
                                   "SJ_only_shared": int((fs & ~fp & e & shared).sum()),
                                   "P1_only_shared": int((fp & ~fs & e & shared).sum()),
                                   "SJ_only_frac_shared_err": float((fs & ~fp & e).sum() and
                                                                    ((fs & ~fp & e & shared).sum() /
                                                                     (fs & ~fp & e).sum())),
                                   "P1_only_frac_shared_err": float((fp & ~fs & e).sum() and
                                                                    ((fp & ~fs & e & shared).sum() /
                                                                     (fp & ~fs & e).sum()))})
            if cell["A"] in ("gpt-4.1", "claude-sonnet-5-5"):
                for tag, msk in (("SJ catches, peer misses", fs & ~fp & e), ("peer catches, SJ misses", fp & ~fs & e)):
                    idx = np.flatnonzero(msk)
                    rng = np.random.default_rng(0)
                    for i in rng.permutation(idx)[:2]:
                        out["examples"].append({"t": cell["t"], "A": SHORT[cell["A"]], "type": tag,
                                                "item_id": cell["ids"][i], "gold": cell["gold"][i],
                                                "A answer": cell["ans"][i], "VN": s["VN"][i], "SJ": s["SJ"][i],
                                                "P1": f"{SHORT[cell['rank'][0]]} {s['P1'][i]:.2f}",
                                                "others wrong": f"{int(now[i])}/{len(others)}"})
    return {k: pd.DataFrame(v) for k, v in out.items()}


def gold_noise_items() -> pd.DataFrame:
    """Parse the annotated shared-error sample in reports/gold_noise_check.md (dataset, item_id, verdict)."""
    rows = []
    path = ROOT / "reports" / "gold_noise_check.md"
    if not path.exists():
        return pd.DataFrame(columns=["t", "item_id", "verdict"])
    for line in path.read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) >= 7 and parts[0] in ALL9 and parts[5] in ("GOLD WRONG", "AMBIGUOUS", "MODELS WRONG"):
            rows.append({"t": parts[0], "item_id": parts[1], "verdict": parts[5]})
    return pd.DataFrame(rows)


# ============================================================================ misc descriptives

def granularity(fr: dict) -> pd.DataFrame:
    rows = []
    for (m, me, t), g in fr.items():
        if me not in (VN, "llm_judge", "token_logprobs", "adversarial", "adv_merged", "vn_resample", "llm_judge_x",
                      "p_true_bc", "single_call", "topk_verbal") or t not in ALL9:
            continue
        c = g["confidence"].dropna().astype(float)
        if len(c) == 0:
            continue
        rows.append({"model": SHORT[m], "method": P.METHODS.get(me, me), "t": t, "set": "disc" if t in DISC else "val",
                     "distinct": c.round(6).nunique(), "top_share": float((c >= c.max() - 1e-9).mean()),
                     "ge99": float((c >= 0.99).mean()), "mode_share": float(c.round(6).value_counts(normalize=True).iloc[0])})
    return pd.DataFrame(rows)


def adversarial_behaviour(fr: dict) -> pd.DataFrame:
    rows = []
    for (m, me, t), g in fr.items():
        if me not in ("adversarial", "adv_merged") or (m, VN, t) not in fr:
            continue
        v = fr[(m, VN, t)].reindex(g.index)
        ok = g["confidence"].notna() & v["confidence"].notna()
        d = (g["confidence"] - v["confidence"])[ok].astype(float)
        corr = v["correct"][ok].astype(bool)
        rows.append({"model": SHORT[m], "method": P.METHODS[me], "t": t, "mean_shift": d.mean(),
                     "share_down": float((d < -1e-9).mean()), "share_up": float((d > 1e-9).mean()),
                     "down_if_wrong": float((d[~corr] < -1e-9).mean()) if (~corr).any() else np.nan,
                     "down_if_right": float((d[corr] < -1e-9).mean())})
    return pd.DataFrame(rows)


# ============================================================================ main analysis

def compute(cache: Path | None = None, n_splits: int = N_SPLITS, verbose: bool = True):
    sel = load()
    fr = frames(sel)
    acc = vn_accuracy(fr)
    cells = build_cells(fr, acc)
    pk = None if cache is None else Path(cache) / "explore_all_cells.pkl"
    if pk is not None and pk.exists():
        res = pickle.loads(pk.read_bytes())
    else:
        res, t0 = [], time.time()
        for i, c in enumerate(cells):
            res.append(evaluate_cell(c, n_splits))
            if verbose:
                print(f"cell {i + 1}/{len(cells)} {c['t']} {SHORT[c['A']]} {time.time() - t0:.0f}s", flush=True)
        if pk is not None:
            pk.parent.mkdir(parents=True, exist_ok=True)
            pk.write_bytes(pickle.dumps(res))
    return sel, fr, acc, cells, res


def analyse(sel, fr, acc, cells, res, nb: int = NB) -> dict:
    T = auc_table(res)
    cands = cand_cols(T)
    L = Ledger()
    out = {"T": T, "acc": acc, "cov": coverage(sel), "res": res}
    LB = leaderboard(T, cands)
    out["LB"] = LB
    disc, val = T["set"] == "disc", T["set"] == "val"
    # --- leaderboard tests: each candidate vs VN and vs the cross-fitted best self (BS) and vs SJ
    tests = []
    top_disc = LB[LB["disc_n"] >= 6].sort_values("disc_dVN", ascending=False)
    for k in cands:
        for ref in ("VN", "BS"):
            if k == ref:
                continue
            d = contrast(T, k, ref, disc, nb)
            if d["n"] < 6:
                continue
            v = contrast(T, k, ref, val, nb)
            v = v if v["n"] >= 6 else None
            L.add(f"cand vs {ref}", k, d, v)
    # --- jury questions
    J = {}
    for fam in ("Js", "Jr"):
        for k in range(1, 7):
            nm = f"{fam}{k}" if not (fam == "Js" and k == 1) else "P1"
            for st in ("disc", "val"):
                for nw in (False, True):
                    m = (T["set"] == st) & (~T["weak"] if nw else True)
                    J[(nm, st, nw)] = T.loc[m, nm].mean() if nm in T else np.nan
    out["J"] = J
    jury_tests = [("J6", "P1"), ("J6", "Js3"), ("Js3", "P1"), ("Jx", "J6"), ("Jf", "J6"), ("Jt", "J6"), ("J6", "SJ"),
                  ("J6", "BS"), ("avg:SJ+J6", "J6"), ("avg:SJ+J6", "avg:SJ+P1"), ("lr:PEERS", "J6"),
                  ("lr:SJ+PEERS", "avg:SJ+J6"), ("avg:VN+SJ+J6", "avg:SJ+J6"), ("lr:ALL", "avg:SJ+J6"),
                  ("lr:ALL", "lr:SELF"), ("SEL", "avg:SJ+J6"), ("lr:SELF+PEERS", "lr:SELF"),
                  ("lr:SELF+PEERS", "lr:PEERS"), ("lr:PEERS", "P1"), ("lr:SJ+P1", "P1"), ("lr:TL+P1", "P1"),
                  ("lr:VN+P1", "P1"), ("P1", "BS"), ("lr:ALL", "BS"), ("SEL", "lr:ALL"), ("POL", "lr:ALL"),
                  ("POL", "P1")]
    # label-free policy: if A is the strongest model (ranked on OTHER datasets) use its learned self stack, else P1
    T["is_top"] = [is_top(out["acc"], r["t"], r["A"]) for r in res]
    T["POL"] = np.where(T["is_top"], T["lr:SELF"], T["P1"])
    JT = []
    for a, b in jury_tests:
        for nw in (False, True):
            if a not in T or b not in T:
                continue
            md = disc & (~T["weak"] if nw else True)
            mv = val & (~T["weak"] if nw else True)
            d, v = contrast(T, a, b, md, nb), contrast(T, a, b, mv, nb)
            v = v if v["n"] >= 6 else None
            i = L.add("jury/stack" + (" (no weak A)" if nw else ""), f"{a} - {b}", d, v)
            JT.append(i)
    # --- subsets: winners per task type / accuracy tier / weak, among the validation-evaluable family
    VALFAM = [k for k in cands if all(p in VAL_POOL for p in k.split(":")[-1].split("+")) or
              k in ("Jx", "Jf", "Jt", "Js2", "Js3", "Js4", "Js5", "lr:PEERS", "lr:SJ+PEERS", "BS", "SEL",
                    "avg:SJ+Jx", "avg:SJ+Jf", "avg:VN+SJ+Jf", "avg:SJ+P1+J6")]
    VALFAM = [k for k in VALFAM if k in T and T.loc[val, k].notna().any()]
    out["VALFAM"] = VALFAM
    out["CB"] = common_board(T, VALFAM)
    T["ttype"] = T["t"].map(TTYPE)
    T["tier"] = pd.cut(100 * T["acc"], [0, 85, 92, 101], labels=["<85", "85-92", ">92"], right=False)
    T["gapP1"] = [100 * (r["acc"] - r["peer_acc"][r["p1"]]) for r in res]
    T["gapbin"] = pd.cut(T["gapP1"], [-100, -2, 2, 10, 100], labels=["P1 better >2", "|gap|<2", "A better 2-10",
                                                                      "A better >10"])
    T["errbin"] = pd.cut(T["nerr"], [0, 40, 100, 200, 2000], labels=["<40", "40-100", "100-200", ">=200"], right=False)
    sub = []
    for col in ("t", "ttype", "tier", "gapbin", "errbin", "A"):
        for st in ("disc", "val"):
            for g, G in T[T["set"] == st].groupby(col, observed=True):
                fam = [k for k in VALFAM if G[k].notna().all()]
                if not fam:
                    continue
                mean = G[fam].mean()
                best = mean.idxmax()
                srt = mean.sort_values(ascending=False)
                sub.append({"by": col, "set": st, "group": g, "cells": len(G), "winner": best,
                            "auc": srt.iloc[0], "runner-up": srt.index[1] if len(srt) > 1 else "",
                            "margin": srt.iloc[0] - srt.iloc[1] if len(srt) > 1 else np.nan,
                            "VN": mean.get("VN", np.nan), "SJ": mean.get("SJ", np.nan), "J6": mean.get("J6", np.nan),
                            "avg:SJ+J6": mean.get("avg:SJ+J6", np.nan), "BS": mean.get("BS", np.nan)})
    out["SUB"] = pd.DataFrame(sub)
    # subset interaction tests (discovery -> validation): does avg:SJ+J6 - BS depend on answerer accuracy / gap?
    for a, b in (("avg:SJ+J6", "BS"), ("J6", "VN"), ("avg:SJ+J6", "SJ"), ("P1", "BS"), ("lr:ALL", "BS")):
        if a not in T or b not in T:
            continue
        for lbl, m in (("A acc <85", T["acc"] < 0.85), ("A acc >=92", T["acc"] >= 0.92),
                       ("P1 at least as accurate (gap<=0)", T["gapP1"] <= 0), ("A more accurate than P1", T["gapP1"] > 0),
                       ("A ranked strongest (label-free)", T["is_top"])):
            d, v = contrast(T, a, b, disc & m, nb), contrast(T, a, b, val & m, nb)
            v = v if v["n"] >= 3 else None
            if d["n"] >= 4:
                L.add("subset", f"{a} - {b} | {lbl}", d, v)
    # --- difficulty slope: per-cell regression of (avg:SJ+J6 - BS) on A's accuracy, discovery vs validation
    reg = {}
    for st in ("disc", "val"):
        G = T[(T["set"] == st) & T["avg:SJ+J6"].notna() & T["BS"].notna()]
        x, yv = 100 * G["acc"].to_numpy(), (G["avg:SJ+J6"] - G["BS"]).to_numpy()
        W = cluster_weights(G["t"].to_numpy(), G["A"].to_numpy(), nb)
        slopes = []
        for w in W:
            if w.sum() == 0 or np.var(x[w > 0]) == 0:
                continue
            xm, ym = np.average(x, weights=w), np.average(yv, weights=w)
            slopes.append(np.sum(w * (x - xm) * (yv - ym)) / np.sum(w * (x - xm) ** 2))
        b = np.polyfit(x, yv, 1)[0]
        slopes = np.array(slopes)
        reg[st] = {"est": float(b), "lo": float(np.percentile(slopes, 2.5)), "hi": float(np.percentile(slopes, 97.5)),
                   "p": float(min(1, 2 * min((slopes <= 0).mean(), (slopes >= 0).mean()))), "n": len(G)}
    L.add("difficulty slope", "d(avg:SJ+J6 - BS)/d(A acc pt)", reg["disc"], reg["val"])
    out["reg"] = reg
    # --- selective prediction / calibration
    selrows = []
    for r in res:
        for k, m in r["sel"].items():
            if m:
                selrows.append({"t": r["t"], "A": SHORT[r["A"]], "set": r["set"], "weak": r["A"] in WEAK, "cand": k,
                                "auc": r["auc"].get(k, np.nan), **m})
    SL = pd.DataFrame(selrows)
    out["SL"] = SL
    for metric in ("aurc", "acc90", "ece"):
        Pv = SL.pivot_table(index=["t", "A", "set"], columns="cand", values=metric).reset_index()
        for a in ("avg:SJ+J6", "J6", "lr:ALL", "SJ"):
            if a not in Pv:
                continue
            d = contrast(Pv.assign(weak=False), a, "VN", Pv["set"] == "disc", nb)
            v = contrast(Pv.assign(weak=False), a, "VN", Pv["set"] == "val", nb)
            L.add(f"selective {metric}", f"{a} - VN", d, v if v["n"] >= 6 else None)
    # --- ties
    tie = pd.DataFrame([{"t": r["t"], "A": SHORT[r["A"]], "set": r["set"], **{"tie_" + k: v for k, v in r["ties"].items()},
                         **r["vn_tb"], "VN": r["auc"]["VN"], "SJ": r["auc"].get("SJ", np.nan),
                         "J6": r["auc"]["J6"], "avg:VN+SJ": r["auc"].get("avg:VN+SJ", np.nan),
                         "avg:VN+J6": r["auc"].get("avg:VN+J6", np.nan)} for r in res])
    out["tie"] = tie
    for k in ("SJ", "J6"):
        TT = tie.assign(weak=False)
        TT["tb_gain"] = TT[f"VN>{k}"] - TT["VN"]
        TT["avg_gain"] = TT[f"avg:VN+{k}"] - TT["VN"]
        TT["share"] = TT["tb_gain"] / TT["avg_gain"]
        out[f"tie_{k}"] = TT
        d = contrast(TT, f"VN>{k}", "VN", TT["set"] == "disc", nb)
        v = contrast(TT, f"VN>{k}", "VN", TT["set"] == "val", nb)
        L.add("tie-breaking", f"VN tie-broken by {k} - VN", d, v if v["n"] >= 6 else None)
    # --- error analysis
    EA = error_analysis(cells, fr)
    out["EA"] = EA
    D = EA["detect"]
    for k in ("SJ", "J6", "VN", "avg:SJ+J6"):
        X = D[D["sig"] == k].copy()
        X["d"] = X["auc_vs_shared"] - X["auc_vs_uniq"]
        X["weak"] = False
        X["zero"] = 0.0
        d = contrast(X.assign(a=X["auc_vs_shared"], b=X["auc_vs_uniq"]), "a", "b", X["set"] == "disc", nb)
        v = contrast(X.assign(a=X["auc_vs_shared"], b=X["auc_vs_uniq"]), "a", "b", X["set"] == "val", nb)
        L.add("error type", f"{k}: AUROC(correct vs shared-by-all errors) - AUROC(vs unique/minority errors)", d,
              v if v["n"] >= 6 else None)
    # SJ minus J6 on shared-by-all errors (does the self-judge see what the jury cannot?)
    Xs = D[D["sig"] == "SJ"].set_index(["t", "A", "set"])[["auc_vs_shared"]].rename(columns={"auc_vs_shared": "SJ"})
    Xj = D[D["sig"] == "J6"].set_index(["t", "A", "set"])[["auc_vs_shared"]].rename(columns={"auc_vs_shared": "J6"})
    X = Xs.join(Xj, how="inner").reset_index().assign(weak=False)
    d, v = contrast(X, "SJ", "J6", X["set"] == "disc", nb), contrast(X, "SJ", "J6", X["set"] == "val", nb)
    L.add("error type", "AUROC(correct vs shared-by-all errors): SJ - J6", d, v if v["n"] >= 6 else None)
    out["gold"] = gold_noise_items()
    out["gran"] = granularity(fr)
    out["adv"] = adversarial_behaviour(fr)
    # --- cheap-feature predictability of the winner (cross-fitted): does cal-half VN AUROC predict J6 vs SJ?
    out["L"] = L.finalize()
    return out


# ============================================================================ rendering

def f3(x, nd=3, sign=False) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def tbl(df: pd.DataFrame, floatfmt: int = 3) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else f"{v:.{floatfmt}f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def ci(d_est, lo, hi, nd=3) -> str:
    if d_est is None or np.isnan(d_est):
        return "n/a"
    return f"{d_est:+.{nd}f} [{lo:+.{nd}f}, {hi:+.{nd}f}]"


def figures(out: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GREY, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": SURF, "axes.facecolor": SURF})
    paths = []
    T = out["T"]
    # 1. leaderboard: discovery vs validation gain over VN for the validation-evaluable family
    CB = out["CB"].set_index("cand")
    keep = list(CB.index[:14]) + [k for k in ("J6", "BS", "SJ", "VN") if k in CB.index and k not in CB.index[:14]]
    top = keep[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    yy = np.arange(len(top))
    ax.scatter(CB.loc[top, "disc"], yy + 0.12, s=36, color=BLUE, label="discovery (36 cells)", zorder=3)
    ax.scatter(CB.loc[top, "val"], yy - 0.12, s=36, color=ORANGE, marker="s", label="validation (21 cells)", zorder=3)
    for i, k in enumerate(top):
        ax.plot([CB.loc[k, "disc"], CB.loc[k, "val"]], [i + 0.12, i - 0.12], color=GREY, lw=1, zorder=1)
    ax.set_yticks(yy, top)
    ax.set_xlabel("mean AUROC (cells where the answerer has a self-judge)")
    ax.set_title("Top 14 by discovery AUROC, plus reference signals", loc="left", fontsize=10)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.04), ncol=2)
    ax.grid(axis="x", color="#e6e5e0", lw=0.8)
    fig.tight_layout()
    p = FIG / "leaderboard.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(p)
    # 2. jury size curves
    J = out["J"]
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.2), sharey=True)
    ks = np.arange(1, 7)
    for ax, st, title in ((axs[0], "disc", "discovery"), (axs[1], "val", "validation")):
        s_ = [J[("P1" if k == 1 else f"Js{k}", st, False)] for k in ks]
        r_ = [J[(f"Jr{k}", st, False)] for k in ks]
        ax.plot(ks, s_, color=BLUE, lw=2, marker="o", ms=6, label="strongest-k peers")
        ax.plot(ks, r_, color=ORANGE, lw=2, marker="s", ms=6, label="random-k peers (expected)")
        vn = T.loc[T["set"] == st, "VN"].mean()
        sj = T.loc[(T["set"] == st) & T["SJ"].notna(), "SJ"].mean()
        ax.axhline(vn, color=GREY, lw=1, ls="--")
        ax.text(6, vn, " VN", va="center", fontsize=8, color=INK)
        ax.axhline(sj, color=GREY, lw=1, ls=":")
        ax.text(6, sj, " SJ", va="center", fontsize=8, color=INK)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_xlabel("jury size k (other models)")
        ax.grid(axis="y", color="#e6e5e0", lw=0.8)
    axs[0].set_ylabel("mean AUROC (all answerers)")
    axs[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    p = FIG / "jury_size.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(p)
    # 3. error recall by error type (10% flags, discovery + validation pooled)
    Rr = out["EA"]["recall"]
    Rr = Rr[(Rr["rate"] == 0.1) & Rr["sig"].isin(["VN", "SJ", "J6", "avg:SJ+J6"])]
    types = ["unique to A", "shared by minority", "shared by majority", "shared by all"]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    w = 0.2
    cols = {"VN": GREY, "SJ": BLUE, "J6": ORANGE, "avg:SJ+J6": "#1baf7a"}
    for i, sname in enumerate(["VN", "SJ", "J6", "avg:SJ+J6"]):
        G = Rr[Rr["sig"] == sname]
        vals = [G[t_].mean() for t_ in types]
        ax.bar(np.arange(4) + (i - 1.5) * w, vals, width=w - 0.02, color=cols[sname], label=sname)
    ax.set_xticks(np.arange(4), types)
    ax.set_ylabel("share of A's errors flagged\n(lowest 10% of scores)")
    ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper right")
    ax.grid(axis="y", color="#e6e5e0", lw=0.8)
    ax.set_title("Which errors each signal can see (mean over cells, disc + val)", loc="left", fontsize=10)
    fig.tight_layout()
    p = FIG / "error_recall.png"
    fig.savefig(p, dpi=160)
    plt.close(fig)
    paths.append(p)
    return paths


def render(out: dict, fig_paths) -> str:
    T, LB, Lg = out["T"], out["LB"].copy(), out["L"]
    md = []
    a = md.append
    a("# Open-ended exploratory analysis: every confidence signal, every combination\n")
    a("> **EXPLORATORY, post hoc.** Mined on the 6 DISCOVERY datasets, then checked on the 3 VALIDATION datasets "
      "(paws, strategyqa, fever), where only VN, TL (4 models), SJ (7 models) and cross-model signals exist. "
      "Code: `analysis/explore_all.py`; tests: `tests/test_explore_all.py`. No API calls.\n")
    a("**Unit** = cell = (answering model A, dataset), 63 cells (42 discovery, 21 validation). Labels = A's VN "
      "correctness; every signal is re-expressed as confidence in A's VN answer. Items with any missing signal in the "
      "cell are dropped (median drop " + f"{np.median([1 - r['n'] / r['n_all'] for r in out['res']]) * 100:.1f}%, max "
      f"{max(1 - r['n'] / r['n_all'] for r in out['res']) * 100:.1f}%).\n")
    a("**Signal key.** Self: VN verbalized, TL token logprob, S1 single-call, PT p_true, SJ self-judge, ADV adversarial, "
      "MRG merged adversarial, TOPK top-k verbal, SC self-consistency vote share on the VN answer, RS VN resample. "
      "Cross: XJ = DeepSeek-V3.2 judging A; JBY = other frontier judge (Sonnet judges GPT-4.1, GPT-4.1 judges Sonnet); "
      "peer:B = p_B (B's VN confidence if B agrees with A else 1 - it); P1 = p of the strongest other model (ranked by "
      "accuracy on OTHER datasets, no labels from the cell); Js_k = mean p over the k strongest others; J6 = all 6 "
      "others; Jr_k = expected AUROC of a random k-jury (exact mean over all subsets); Jx = cross-family others only; "
      "Jf = frontier others only (no Q30/Llama8); Jt = same-tier others only. Combinations of 2-3 base signals from "
      "{" + ", ".join(POOL) + "}: `avg:` mean of probabilities, `rnk:` mean of within-cell percentile ranks, `lr:` "
      "cross-fitted L2 logistic stack on logits. lr:SELF / lr:PEERS / lr:SELF+PEERS / lr:SJ+PEERS / lr:ALL = logistic "
      "stacks on all self signals / the 6 peer p's / both / SJ + peers / everything. BS = best single SELF signal "
      "chosen on the calibration half; SEL = best of ALL non-learned candidates chosen on the calibration half "
      "(both cross-fitted, 20 splits x 2 folds).\n")
    a("**Inference.** Pooled means over cells; 95% CIs from a two-way cluster bootstrap over datasets x answering models "
      f"({NB} draws). Cells share items and peer models, so even these CIs are optimistic. BH across ALL "
      f"{len(Lg)} ledger tests. Verdicts: robust = discovery BH q<.05 AND validation same sign, CI excluding 0, size "
      "within 0.5-2x; suggestive = discovery q<.05 and validation same sign (or not testable); else noise / not "
      f"replicated. Candidates screened per cell: {len(cand_cols(T))} (singles, juries, "
      f"{sum(c.startswith('avg:') for c in cand_cols(T))} avg, {sum(c.startswith('rnk:') for c in cand_cols(T))} "
      f"rank-avg and {sum(c.startswith('lr:') for c in cand_cols(T))} logistic combinations).\n")

    # 1 coverage
    a("## 1. Coverage (items with a confidence)\n")
    cov = out["cov"].copy()
    cov = cov.fillna(0).astype(int).replace(0, "")
    cov.insert(0, "method", [i[1] for i in cov.index])
    cov.insert(0, "model", [i[0] for i in cov.index])
    a(tbl(cov.reset_index(drop=True)) + "\n")
    acc = (100 * out["acc"]).round(1)
    acc.index = [SHORT[m] for m in acc.index]
    a("VN accuracy (%):\n")
    a(tbl(acc.reset_index().rename(columns={"index": "model"}), 1) + "\n")

    # 2 leaderboard
    a("## 2. Leaderboard (mean AUROC over cells; dVN = mean gain over A's VN on the same cells)\n")
    CB = out["CB"]
    a(f"### 2a. Head-to-head on common cells (main leaderboard; top 20 of {len(CB)})\n")
    a("Cells where A has SJ (36 discovery = all but Opus; all 21 validation); candidates = validation-evaluable "
      "signals/combos without TL that exist in every such cell. Mean AUROC; `_nw` = without weak answerers "
      "(Q30, Llama8); ranks within this family.\n")
    a(tbl(CB.head(20)[["cand", "disc", "val", "disc_rank", "val_rank", "disc_nw", "val_nw", "disc_nw_rank",
                       "val_nw_rank", "pooled"]]) + "\n")
    sp = V.spearman(CB["disc"], CB["val"])
    a(f"Rank agreement discovery vs validation over the {len(CB)} candidates: Spearman {sp:.2f}. Reference rows: " +
      ", ".join(f"{k} {CB.set_index('cand').loc[k, 'disc']:.3f}/{CB.set_index('cand').loc[k, 'val']:.3f} "
                f"(#{CB.set_index('cand').loc[k, 'disc_rank']}/#{CB.set_index('cand').loc[k, 'val_rank']})"
                for k in ("VN", "SJ", "BS", "J6", "P1", "avg:SJ+J6") if k in set(CB["cand"])) +
      " (disc/val AUROC, ranks).\n")
    a("![leaderboard](figures/explore/leaderboard.png)\n")
    a("### 2a'. Validation-evaluable signals on all cells where they exist (ranked by discovery dVN; top 25)\n")
    a("Caution: TL exists only for GPT-4.1, Q235, Q30, Llama8 (mostly weaker answerers with low VN AUROC), so "
      "TL-containing stacks top this dVN ranking partly through cell composition; use 2a for head-to-head.\n")
    fam = [k for k in out["VALFAM"]]
    X = LB[LB["cand"].isin(fam)].sort_values("disc_dVN", ascending=False).head(25)
    cols = ["cand", "disc_n", "disc_auc", "disc_dVN", "val_n", "val_auc", "val_dVN", "disc_nw_dVN", "val_nw_dVN",
            "pool_auc", "pool_dVN"]
    a(tbl(X[cols]) + "\n")
    a("`_nw` = without the weak answerers (Q30, Llama8). Validation rank of the discovery top 10: " +
      ", ".join(f"{k} #{int(LB[LB['cand'].isin(fam)].sort_values('val_dVN', ascending=False).reset_index(drop=True).query('cand == @k').index[0]) + 1}"
                for k in X["cand"].head(10)) + f" (of {len(fam)}).\n")
    a("### 2b. All candidates on discovery (top 25 by dVN, at least 6 cells)\n")
    Y = LB[LB["disc_n"] >= 6].sort_values("disc_dVN", ascending=False).head(25)
    a(tbl(Y[["cand", "disc_n", "disc_auc", "disc_dVN", "disc_nw_dVN", "val_n", "val_dVN"]]) + "\n")
    a("### 2c. Singles\n")
    sing = SELF_KEYS + CROSS_KEYS + ["P1", "Js2", "Js3", "J6", "Jx", "Jf", "Jt", "BS", "SEL", "lr:SELF", "lr:PEERS",
                                     "lr:SELF+PEERS", "lr:SJ+PEERS", "lr:ALL"]
    Z = LB[LB["cand"].isin(sing)].set_index("cand").reindex(sing).reset_index()
    a(tbl(Z[["cand", "disc_n", "disc_auc", "disc_dVN", "val_n", "val_auc", "val_dVN", "disc_nw_dVN"]]) + "\n")
    # near-best
    a("### 2d. Is anything winning across the board? (share of cells within 0.01 AUROC of the best in that cell)\n")
    for st in ("disc", "val"):
        G = T[T["set"] == st]
        famc = [k for k in fam if G[k].notna().all()]
        NBt = near_best(G, famc).sort_values("near", ascending=False).head(8)
        a(f"**{st}** (family = validation-evaluable candidates present in every {st} cell, {len(famc)} candidates):\n")
        a(tbl(NBt, 2) + "\n")
    # combiner comparison
    a("### 2e. Combiner type: avg vs rank-avg vs logistic (same members; mean over the member sets and cells)\n")
    rows = []
    for st in ("disc", "val"):
        G = T[T["set"] == st]
        for r_ in (2, 3):
            sets_ = [c[4:] for c in cand_cols(T) if c.startswith("avg:") and c.count("+") == r_ - 1
                     and "lr:" + c[4:] in G and "rnk:" + c[4:] in G]
            vals = {k: [] for k in ("avg", "rnk", "lr")}
            for s_ in sets_:
                m = G["avg:" + s_].notna() & G["lr:" + s_].notna()
                for k in vals:
                    vals[k].extend(G.loc[m, k + ":" + s_].tolist())
            rows.append({"set": st, "size": r_, "member sets": len(sets_), "avg": np.mean(vals["avg"]),
                         "rnk": np.mean(vals["rnk"]), "lr": np.mean(vals["lr"])})
    a(tbl(pd.DataFrame(rows)) + "\n")

    # 3 juries + subsets
    a("## 3. Multi-peer juries and subsets\n")
    J = out["J"]
    jr = []
    for k in range(1, 7):
        nm = "P1" if k == 1 else f"Js{k}"
        jr.append({"k": str(k),"disc strongest-k": J[(nm, "disc", False)], "disc random-k": J[(f"Jr{k}", "disc", False)],
                   "val strongest-k": J[(nm, "val", False)], "val random-k": J[(f"Jr{k}", "val", False)],
                   "disc strongest-k (no weak A)": J[(nm, "disc", True)], "val strongest-k (no weak A)": J[(nm, "val", True)]})
    a(tbl(pd.DataFrame(jr)) + "\n")
    a("![jury size](figures/explore/jury_size.png)\n")
    a("**Jury / stack contrasts** (discovery estimate [cluster CI]; validation estimate [CI]):\n")
    JL = Lg[Lg["family"].str.startswith("jury/stack")]
    a(tbl(pd.DataFrame({"contrast": JL["name"] + np.where(JL["family"].str.contains("no weak"), " (no weak A)", ""),
                        "discovery": [ci(r.d_est, r.d_lo, r.d_hi) for r in JL.itertuples()],
                        "q": JL["q"].map(lambda x: f"{x:.3g}"),
                        "validation": [ci(r.v_est, r.v_lo, r.v_hi) for r in JL.itertuples()],
                        "verdict": JL["verdict"]})) + "\n")
    a("### 3b. Per-subset winners (validation-evaluable family; mean AUROC in the group)\n")
    S = out["SUB"]
    for by in ("ttype", "tier", "gapbin", "errbin", "A", "t"):
        G = S[S["by"] == by]
        a(f"**by {by}**\n")
        a(tbl(G.drop(columns=["by"])) + "\n")
    SL = Lg[Lg["family"].isin(["subset", "difficulty slope"])]
    a("**Subset contrasts** (discovery -> validation):\n")
    a(tbl(pd.DataFrame({"contrast": SL["name"], "discovery": [ci(r.d_est, r.d_lo, r.d_hi, 4) for r in SL.itertuples()],
                        "q": SL["q"].map(lambda x: f"{x:.3g}"),
                        "validation": [ci(r.v_est, r.v_lo, r.v_hi, 4) for r in SL.itertuples()],
                        "verdict": SL["verdict"]})) + "\n")

    # 4 error analysis
    EA = out["EA"]
    a("## 4. Item-level error analysis\n")
    a("### 4a. How many of the 7 models miss each item (share of items)\n")
    a(tbl(EA["dist"], 3) + "\n")
    Rr = EA["recall"]
    a("### 4b. Recall of A's errors at a fixed flag rate, by error type (mean over cells)\n")
    a("Error type = how many of the 6 OTHER models also miss the item (in a binary task a shared error is the same "
      "wrong answer, so every peer then agrees with A and p_B is high).\n")
    types = ["unique to A", "shared by minority", "shared by majority", "shared by all"]
    rr = Rr.groupby(["set", "rate", "sig"])[["all errors"] + types].mean().reset_index()
    nn = Rr[(Rr["rate"] == 0.1) & (Rr["sig"] == "VN")].groupby("set")[["n_err"] + ["n " + t_ for t_ in types]].sum()
    a(tbl(rr[rr["sig"].isin(["VN", "TL", "SJ", "ADV", "SC", "XJ", "JBY", "P1", "J6", "avg:SJ+J6", "avg:VN+SJ+J6"])]) + "\n")
    a("Error counts (sum over cells): " + "; ".join(f"{st}: " + ", ".join(f"{c} {int(v)}" for c, v in r_.items())
                                                    for st, r_ in nn.iterrows()) + "\n")
    a("![error recall](figures/explore/error_recall.png)\n")
    D = EA["detect"]
    a("### 4c. AUROC ceiling from shared errors\n")
    dd = D.groupby(["set", "sig"])[["auc", "auc_noshared", "share_shared", "auc_vs_shared", "auc_vs_uniq"]].mean().reset_index()
    a("`auc_noshared` = AUROC after removing items every other model also misses; `auc_vs_shared` = AUROC of correct "
      "items vs shared-by-all errors only; `auc_vs_uniq` = vs errors that at most a minority of peers share.\n")
    a(tbl(dd[dd["sig"].isin(["VN", "TL", "SJ", "XJ", "P1", "J6", "avg:SJ+J6", "avg:VN+SJ+J6"])]) + "\n")
    EL = Lg[Lg["family"] == "error type"]
    a(tbl(pd.DataFrame({"contrast": EL["name"], "discovery": [ci(r.d_est, r.d_lo, r.d_hi) for r in EL.itertuples()],
                        "q": EL["q"].map(lambda x: f"{x:.3g}"),
                        "validation": [ci(r.v_est, r.v_lo, r.v_hi) for r in EL.itertuples()],
                        "verdict": EL["verdict"]})) + "\n")
    CE = EA["ceiling"]
    a("### 4d. SJ vs strongest peer (P1): which errors each catches at a 10% flag rate (sum over cells with SJ)\n")
    cs = CE.groupby("set")[["n_err", "both", "SJ_only", "P1_only", "SJ_only_shared", "P1_only_shared"]].sum().reset_index()
    a(tbl(cs, 0) + "\n")
    a("`*_shared` = of those, errors that all 6 other models share.\n")
    # gold noise
    gn = out["gold"]
    if len(gn):
        a("### 4e. Annotated shared errors (reports/gold_noise_check.md, 53 items, single annotator)\n")
        a(out.get("gold_txt", "") + "\n")
    a("### 4f. Examples (A = GPT-4.1 or Sonnet; 10% flag rate; input truncated)\n")
    a(out.get("examples_md", "") + "\n")

    # 5 selective
    a("## 5. Selective prediction and calibration\n")
    SLt = out["SL"]
    agg = SLt.groupby(["set", "cand"])[["auc", "aurc", "acc80", "acc90", "ece"]].mean().reset_index()
    agg = agg.sort_values(["set", "aurc"])
    a("Mean over cells (AURC lower is better; acc80/acc90 = accuracy on the 80%/90% most confident items; ECE 15 "
      "bins; learned stacks scored on evaluation halves). Rank agreement AUROC vs AURC over candidates: " +
      ", ".join(f"{st} Spearman {V.spearman(agg[agg['set'] == st]['auc'], -agg[agg['set'] == st]['aurc']):.2f}"
                for st in ("disc", "val")) + ".\n")
    a(tbl(agg) + "\n")
    SS = Lg[Lg["family"].str.startswith("selective")]
    a(tbl(pd.DataFrame({"metric": SS["family"].str.replace("selective ", ""), "contrast": SS["name"],
                        "discovery": [ci(r.d_est, r.d_lo, r.d_hi, 4) for r in SS.itertuples()],
                        "q": SS["q"].map(lambda x: f"{x:.3g}"),
                        "validation": [ci(r.v_est, r.v_lo, r.v_hi, 4) for r in SS.itertuples()],
                        "verdict": SS["verdict"]})) + "\n")

    # 6 other
    a("## 6. Other patterns\n")
    a(out.get("other_md", "") + "\n")

    # 7 stories
    a("## 7. Candidate stories (max 5)\n")
    a(out.get("stories_md", "") + "\n")
    a("## 8. What we are NOT finding\n")
    a(out.get("nulls_md", "") + "\n")
    a("## 9. Test ledger\n")
    a(f"{len(Lg)} hypothesis tests (BH over all), plus {len(cand_cols(T))} candidates x 63 cells screened "
      "descriptively. Verdict counts: " + ", ".join(f"{k} {v}" for k, v in Lg["verdict"].value_counts().items()) + ".\n")
    a("Non-leaderboard tests are listed in Sections 3-5; leaderboard tests (each candidate vs VN and vs BS on "
      "discovery, validation where defined) are summarised here:\n")
    LL = Lg[Lg["family"].str.startswith("cand vs")]
    a(tbl(LL.groupby(["family", "verdict"]).size().rename("tests").reset_index(), 0) + "\n")
    return "\n".join(md)


def _row(Lg: pd.DataFrame, name: str, fam: str | None = None):
    m = Lg["name"] == name
    if fam is not None:
        m &= Lg["family"] == fam
    return Lg[m].iloc[0]


def _dv(r, nd=3) -> str:
    """'disc est [lo, hi] (q) / val est [lo, hi]' for a ledger row."""
    return (f"discovery {ci(r.d_est, r.d_lo, r.d_hi, nd)} (q={r.q:.2g}); validation {ci(r.v_est, r.v_lo, r.v_hi, nd)}"
            f" -> **{r.verdict}**")


def _clean(s, n=230) -> str:
    s = " ".join(str(s).split()).replace("|", "/")
    return s if len(s) <= n else s[:n] + "..."


def narrative(out: dict, sel: pd.DataFrame) -> None:
    """Fill the prose sections (examples, label-noise check, other patterns, stories, nulls) from computed numbers."""
    Lg, T, EA = out["L"], out["T"], out["EA"]
    vn = sel[sel["method"] == VN].set_index(["task", "model", "item_id"])
    # ---- examples
    ex = EA["examples"].copy()
    rows = []
    for t in ALL9:
        G = ex[ex["t"] == t]
        for _, r in G.groupby("type").head(1).iterrows():
            A = P.SHORT_TO_MODEL[r["A"]]
            inp = vn.loc[(t, A, r["item_id"]), "input"] if (t, A, r["item_id"]) in vn.index else ""
            rows.append({"dataset": t, "A": r["A"], "case": r["type"], "input": _clean(inp), "gold": r["gold"],
                         "A said": r["A answer"], "VN": f"{r['VN']:.2f}", "SJ": f"{r['SJ']:.2f}", "P1 p": r["P1"],
                         "others wrong": r["others wrong"]})
    out["examples_md"] = tbl(pd.DataFrame(rows))
    # ---- annotated shared errors
    gn = out["gold"]
    if len(gn):
        acc_rows = []
        for _, g in gn.iterrows():
            r = {"verdict": g["verdict"]}
            wrong, confs = 0, []
            for m in MODELS:
                k = (g["t"], m, str(g["item_id"]))
                if k in vn.index:
                    wrong += int(not bool(vn.loc[k, "correct"]))
                    confs.append(float(vn.loc[k, "confidence"]))
            r["models wrong /7"] = wrong
            r["mean VN conf (own answer)"] = np.mean(confs) if confs else np.nan
            acc_rows.append(r)
        G = pd.DataFrame(acc_rows)
        S = G.groupby("verdict").agg(items=("verdict", "size"), mean_wrong=("models wrong /7", "mean"),
                                     all7_wrong=("models wrong /7", lambda x: float((x == 7).mean())),
                                     mean_conf=("mean VN conf (own answer)", "mean")).reset_index()
        out["gold_txt"] = ("These 53 items are errors shared by GPT-4.1, Sonnet and Opus (annotated earlier: 17 gold "
                           "wrong, 34 ambiguous, 2 models wrong). Across all 7 models:\n\n" + tbl(S) +
                           "\n\nThe models are confidently 'wrong' on items whose gold label is wrong or debatable; "
                           "agreement-based signals cannot flag these by construction, and arguably should not.")
    # ---- other patterns
    gran = out["gran"]
    gv = gran[gran["method"] == "VN"].groupby("model")[["distinct", "top_share", "mode_share"]].median()
    TS = out["tie_SJ"]
    TJ = out["tie_J6"]
    o = []
    o.append("### 6a. Stated-confidence granularity and ties\n")
    o.append("VN per model (median over datasets): distinct values, share of items at the model's maximum value, "
             "share at the modal value.\n\n" + tbl(gv.reset_index(), 2) + "\n")
    tie = out["tie"]
    o.append(f"Share of (correct, incorrect) pairs tied on VN: {tie.loc[tie['set'] == 'disc', 'tie_VN'].mean():.2f} "
             f"(discovery), {tie.loc[tie['set'] == 'val', 'tie_VN'].mean():.2f} (validation); tied pairs score 0.5 in "
             "AUROC. Using a second signal ONLY to break VN's ties (lexicographic VN, then the other signal):\n")
    rr = []
    for k, TT in (("SJ", TS), ("J6", TJ)):
        for st in ("disc", "val"):
            G = TT[(TT["set"] == st) & TT[f"VN>{k}"].notna() & TT[f"avg:VN+{k}"].notna()]
            rr.append({"second signal": k, "set": st, "cells": len(G), "VN": G["VN"].mean(),
                       "VN tie-broken": G[f"VN>{k}"].mean(), f"avg(VN, k)": G[f"avg:VN+{k}"].mean(),
                       "share of avg gain from tie-breaking": (G["tb_gain"].sum() / G["avg_gain"].sum())})
    o.append(tbl(pd.DataFrame(rr)) + "\n")
    o.append("Tie-breaking contrasts: " + "; ".join(f"{r.name}: {_dv(r)}" for r in
                                                    Lg[Lg["family"] == "tie-breaking"].itertuples()) + "\n")
    o.append("### 6b. Adversarial / devil's-advocate behaviour (confidence after critique minus VN)\n")
    adv = out["adv"].groupby(["model", "method"])[["mean_shift", "share_down", "share_up", "down_if_wrong",
                                                   "down_if_right"]].mean().reset_index()
    o.append(tbl(adv) + "\n")
    o.append("Llama8 lowers its confidence on ~100% of items after critique (no selectivity); the others lower it "
             "more often when wrong (down_if_wrong > down_if_right), which is where ADV's AUROC gain comes from.\n")
    o.append("### 6c. Which candidate the calibration half picks (cross-fitted SEL / BS, share of evaluation halves)\n")
    pk = {}
    for r in out["res"]:
        for k, v in r["sel_pick"].items():
            pk[k] = pk.get(k, 0) + v
    pk = pd.Series(pk).sort_values(ascending=False) / len(out["res"])
    o.append("SEL top picks: " + ", ".join(f"{k} {v:.2f}" for k, v in pk.head(8).items()) + ".\n")
    bp = {}
    for r in out["res"]:
        for k, v in r["bs_pick"].items():
            bp[k] = bp.get(k, 0) + v
    bp = pd.Series(bp).sort_values(ascending=False) / len(out["res"])
    o.append("BS picks: " + ", ".join(f"{k} {v:.2f}" for k, v in bp.items()) + ".\n")
    o.append("### 6d. Label-free policy POL (use A's self stack if A is the strongest model on the OTHER datasets, "
             "else the strongest peer P1)\n")
    o.append("\n".join(f"- {r.name}{' (no weak A)' if 'no weak' in r.family else ''}: {_dv(r)}" for r in
                       Lg[Lg["name"].isin(["POL - lr:ALL", "POL - P1", "SEL - lr:ALL"])].itertuples()) + "\n")
    o.append("A rule that needs NO labels from the target dataset ties the best cross-fitted stack of every signal.\n")
    out["other_md"] = "\n".join(o)

    # ---- stories
    j6p1 = _row(Lg, "J6 - P1", "jury/stack")
    jf = _row(Lg, "Jf - J6", "jury/stack")
    lrsp = _row(Lg, "lr:SJ+PEERS - avg:SJ+J6", "jury/stack")
    spp = _row(Lg, "lr:SELF+PEERS - lr:PEERS", "jury/stack")
    lsj = _row(Lg, "lr:SJ+P1 - P1", "jury/stack")
    ltl = _row(Lg, "lr:TL+P1 - P1", "jury/stack")
    ece = _row(Lg, "lr:ALL - VN", "selective ece")
    ece2 = _row(Lg, "avg:SJ+J6 - VN", "selective ece")
    au = _row(Lg, "avg:SJ+J6 - VN", "selective aurc")
    tbj = _row(Lg, "VN tie-broken by J6 - VN", "tie-breaking")
    tbs = _row(Lg, "VN tie-broken by SJ - VN", "tie-breaking")
    ej = _row(Lg, "J6: AUROC(correct vs shared-by-all errors) - AUROC(vs unique/minority errors)", "error type")
    es = _row(Lg, "SJ: AUROC(correct vs shared-by-all errors) - AUROC(vs unique/minority errors)", "error type")
    slope = _row(Lg, "d(avg:SJ+J6 - BS)/d(A acc pt)", "difficulty slope")
    p1bs_top = Lg[Lg["name"] == "P1 - BS | A ranked strongest (label-free)"]
    lrbs_top = Lg[Lg["name"] == "lr:ALL - BS | A ranked strongest (label-free)"]
    p1bs = Lg[Lg["name"] == "P1 - BS | P1 at least as accurate (gap<=0)"]
    D = EA["detect"].groupby(["set", "sig"])[["auc", "auc_noshared", "auc_vs_shared", "auc_vs_uniq"]].mean()
    Rr = EA["recall"]
    rec = Rr[Rr["rate"] == 0.1].groupby(["set", "sig"])["shared by all"].mean()
    nn = Rr[(Rr["rate"] == 0.1) & (Rr["sig"] == "VN")].groupby("set")[["n_err", "n shared by all"]].sum()
    sh = (nn["n shared by all"] / nn["n_err"])
    st = []
    st.append("Verdict rule: robust = BH q<.05 on discovery AND validation same sign, CI excluding 0, size 0.5-2x "
              "the discovery size. 'Suggestive' below is mostly 'replicates in direction, but larger on validation'.\n")
    pol = _row(Lg, "POL - lr:ALL", "jury/stack")
    st.append("**S1. Below the top model, the strongest other model's agreement is the whole story.** For every "
              "answerer that is not itself the strongest model, P1 (agreement with the strongest OTHER model, ranked "
              "without labels from the dataset) beats every self signal by a wide margin, and NOTHING we can build "
              "beats P1 alone: not juries, not SJ, not a cross-fitted stack of all 20+ signals. For the strongest "
              "model the sign flips and self signals win.\n"
              + (f"- P1 - best self (cross-fitted), cells where P1 is at least as accurate as A: {_dv(p1bs.iloc[0])}\n"
                 if len(p1bs) else "")
              + (f"- P1 - best self, A = the label-free strongest model: {_dv(p1bs_top.iloc[0])}\n" if len(p1bs_top) else "")
              + f"- adding all self signals to a learned peer stack, lr:SELF+PEERS - lr:PEERS: {_dv(spp)}\n"
              f"- lr:SJ+P1 - P1: {_dv(lsj)}; lr:TL+P1 - P1: {_dv(ltl)}\n"
              f"- label-free policy POL (self stack if A is the strongest model, else P1) - lr:ALL: {_dv(pol)}\n"
              + (f"- lr:ALL - best self for the top model: {_dv(lrbs_top.iloc[0])} (a full stack costs the top "
                 "model at most ~0.01)\n" if len(lrbs_top) else "")
              + "- Verdict: **robust** (both directional parts replicate; the 'nothing beats P1' part is a null with "
              "CIs inside about +-0.02).\n"
              "- Practical: confidence for a weaker model's answer = how strongly the best available model agrees. "
              "No labels or stacking needed. Caveat: if you can call that model you may also want its answer; this "
              "is a confidence result, not an accuracy result (see the peer-zone analysis).\n"
              "- Confirm: pre-register P1 - best self > 0 for non-top answerers, < 0 for the top answerer, and "
              "|lr:ALL - POL| < 0.01 on 2-3 new datasets with the same 7 models.\n")
    st.append("**S2. Juries dilute: choose jurors by strength, never average a panel.** Strongest-k AUROC falls "
              "with k while random-k AUROC rises with k but never reaches the single strongest peer; dropping weak "
              "jurors helps; learned weights recover P1 (fixed averages cannot).\n"
              f"- J6 - P1: {_dv(j6p1)} (replicates in direction, larger on validation)\n"
              f"- frontier-only jury - all-6 jury: {_dv(jf)}\n"
              f"- lr:SJ+PEERS - avg:SJ+J6 (learned vs fixed weights, same inputs): {_dv(lrsp)}\n"
              "- Practical: a 'wisdom of crowds' confidence is worse than asking the best single other model; if a "
              "panel is used, its weights must be learned or set by model strength.\n"
              "- Confirm: pre-register J6 - P1 < 0 and Js_k monotone decreasing in k on new datasets.\n")
    st.append("**S3. Shared errors are a structural blind spot for agreement signals, and they are mostly label "
              "noise.** Errors that all 6 other models share (" + ", ".join(f"{s_} {v:.0%}" for s_, v in sh.items())
              + " of A's errors) are almost invisible to a jury; self signals are less blind.\n"
              f"- J6: AUROC(correct vs shared-by-all errors) - AUROC(vs unique/minority errors): {_dv(ej)}\n"
              f"- SJ, same contrast: {_dv(es)}\n"
              f"- J6 flags {rec.get(('disc', 'J6'), np.nan):.0%} / {rec.get(('val', 'J6'), np.nan):.0%} of shared-by-all "
              f"errors at a 10% flag rate vs VN {rec.get(('disc', 'VN'), np.nan):.0%} / {rec.get(('val', 'VN'), np.nan):.0%}"
              f" and SJ {rec.get(('disc', 'SJ'), np.nan):.0%} / {rec.get(('val', 'SJ'), np.nan):.0%} (disc / val).\n"
              f"- Removing shared-by-all items raises J6 AUROC {D.loc[('disc', 'J6'), 'auc']:.3f} -> "
              f"{D.loc[('disc', 'J6'), 'auc_noshared']:.3f} (disc), {D.loc[('val', 'J6'), 'auc']:.3f} -> "
              f"{D.loc[('val', 'J6'), 'auc_noshared']:.3f} (val).\n"
              "- In the earlier annotation, 51/53 shared errors were gold-wrong or ambiguous: much of the remaining "
              "AUROC 'ceiling' is label noise, not a failure of the signal.\n"
              "- Confirm: re-annotate a random sample of shared-by-all vs unique errors (blind to signals) and test "
              "that the gold-wrong/ambiguous rate is higher in the shared group; report AUROC on cleaned labels.\n")
    st.append("**S4. Averaging fixes ranking, not calibration; learned stacks fix both.**\n"
              f"- AURC, avg:SJ+J6 - VN: {_dv(au, 4)}\n- ECE, avg:SJ+J6 - VN: {_dv(ece2, 4)}\n"
              f"- ECE, lr:ALL - VN: {_dv(ece, 4)}\n"
              "- AUROC and AURC rank the candidates almost identically (Section 5), so the selective-prediction view "
              "does not change any conclusion; calibration is the one place the combiner type matters.\n"
              "- Confirm: pre-register ECE(lr stack) < ECE(VN) and ECE(avg) ~ ECE(VN) on new datasets.\n")
    st.append("**S5. Verbalized confidence is coarse, and much of every combo's gain is tie-breaking.** GPT-4.1, Q235, "
              "Q30 and Llama8 use ~7 distinct VN values; about a quarter of (correct, incorrect) pairs are tied.\n"
              f"- VN tie-broken by SJ - VN: {_dv(tbs)}\n- VN tie-broken by J6 - VN: {_dv(tbj)}\n"
              "- Practical: report tie rates; any second signal used only as a tie-breaker is a cheap, honest baseline "
              "for 'combination' papers.\n"
              "- Confirm: pre-register the tie-break share of the avg gain on new models / prompts with finer "
              "(0-100) scales.\n")
    st.append(f"Also replicated (known from the peer-zone work, not new): the gain of jury+SJ over the best self "
              f"signal shrinks with the answerer's accuracy, slope per accuracy point {_dv(slope, 4)}.\n")
    out["stories_md"] = "\n".join(st)

    # ---- nulls
    nl = []
    for nm, fam in (("Jx - J6", "jury/stack"), ("avg:VN+SJ+J6 - avg:SJ+J6", "jury/stack"), ("avg:SJ+J6 - J6", "jury/stack"),
                    ("Js3 - P1", "jury/stack"), ("avg:SJ+J6 - BS | A acc >=92", "subset"),
                    ("AUROC(correct vs shared-by-all errors): SJ - J6", "error type")):
        m = Lg[(Lg["name"] == nm) & (Lg["family"] == fam)]
        if len(m):
            nl.append(f"- {nm}: {_dv(m.iloc[0])}")
    LB = out["LB"].set_index("cand")
    nl.insert(0, "- **No universal winner.** For the strongest answerer (Opus; Sonnet on some validation sets) the "
                 "best self signal or a self-dominated stack wins; for everyone else a P1-based stack wins. Task type "
                 "does not change the winner (Section 3b): the same P1-based stacks top sentiment, NLI, QA, coreference, "
                 "paraphrase, reasoning and fact verification.")
    nl.append(f"- Cross-family juries are not better than mixed juries; adding VN to SJ + jury adds nothing; "
              f"self-consistency vote share is the weakest signal (mean AUROC {LB.loc['SC', 'disc_auc']:.3f} vs VN "
              f"{LB.loc['VN', 'disc_auc']:.3f} on its cells; k = 3-5 samples saturate). No self signal (TL, S1, PT, "
              "ADV, MRG, TOPK, SC, RS) or cross-judge (XJ, JBY) adds measurably to P1 in a learned stack: the top-25 "
              "discovery stacks (Section 2b) are all 'P1 + anything', within 0.004 AUROC of each other.")
    nl.append("- The heavy self-signal machinery (adversarial critique, resampling, self-consistency, p_true) never "
              "beats the self-judge by much: the cross-fitted best self picks SJ most often (Section 6c), and the "
              "learned self stack lr:SELF is only " +
              f"{LB.loc['lr:SELF', 'disc_auc'] - LB.loc['BS', 'disc_auc']:+.3f} / "
              f"{LB.loc['lr:SELF', 'val_auc'] - LB.loc['BS', 'val_auc']:+.3f} AUROC above the best single self signal "
              "(disc / val).")
    nl.append("- Shared-by-all errors cannot be found by any signal we have: the best (P1's own confidence) separates "
              "them from correct items at AUROC ~0.72-0.75; VN, SJ, TL, XJ and the juries sit at 0.46-0.67 (Section 4c).")
    nl.append("- Rank-averaging is never better than probability averaging, and logistic stacking beats both "
              "(Section 2e): no evidence that scale mismatch between signals matters.")
    out["nulls_md"] = "\n".join(nl)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, default=None)
    ap.add_argument("--nb", type=int, default=NB)
    ap.add_argument("--splits", type=int, default=N_SPLITS)
    a = ap.parse_args(argv)
    sel, fr, acc, cells, res = compute(a.cache, a.splits)
    out = analyse(sel, fr, acc, cells, res, a.nb)
    narrative(out, sel)
    paths = figures(out)
    OUT_MD.write_text(render(out, paths), encoding="utf-8")
    print("wrote", OUT_MD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

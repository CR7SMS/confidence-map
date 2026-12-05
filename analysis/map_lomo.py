"""Leave-one-model-out check of the working decision map (no API calls).

Map: (1) TL available and not saturated (share of TL confidences >= 0.9999 below theta) -> TL;
(2) else a second model B at least about as capable as the answerer (accuracy gap B-A >= t points) -> agreement with B;
(3) else VN (low budget) or MRG (GPT-4.1) / ADV (other models that have it) (higher budget).
For each held-out model, theta (saturation) and t (capability margin) are fitted on the OTHER models only,
B = the strongest other (training) model on mean VN accuracy over the 4 datasets every model has
(first one that has VN on the dataset). Reports the AUROC of the picked method vs the best method in hindsight
and vs always-VN / always-SJ.

    python -m analysis.map_lomo
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from analysis import paper_tables as P

THETAS = [0.0] + [round(x, 2) for x in np.arange(0.05, 1.0001, 0.05)] + [1.01]
TS = [-10, -5, -3, -2, -1, 0, 1, 2, 3, 5, 1e9]   # 1e9 = never use step 2
COMMON4 = ["sst2", "dynasent_r2", "mnli", "anli"]
SELF_ORACLE = ["TL", "S1", "VN", "PT-BC", "SJ", "ADV", "XJ", "MRG", "TOPK"]


class Data:
    """AUROC / accuracy / saturation lookups built once from the cells."""

    def __init__(self, c):
        self.auc: dict[tuple[str, str, str], float] = {}
        self.acc: dict[tuple[str, str], float] = {}
        self.sat: dict[tuple[str, str], float] = {}
        self.agree: dict[tuple[str, str, str], float] = {}   # (A, B, ds) -> AUROC of agreeB on A's answers
        for (m, me, t), g in c.items():
            if m not in P.MODELS or me not in P.METHODS:
                continue
            ms = P.MODELS[m]
            self.auc[(ms, P.METHODS[me], t)] = P.auroc(g["confidence"], g["correct"])
            if me == "verbalized_numeric":
                self.acc[(ms, t)] = float(g["correct"].mean())
            if me == "token_logprobs":
                self.sat[(ms, t)] = float((g["confidence"] >= 0.9999).mean())
        vn = {(m, t): g for (m, me, t), g in c.items() if me == "verbalized_numeric"}
        for (A, t), a in vn.items():
            for (B, t2), b in vn.items():
                if t2 == t and A != B:
                    ag = P.agree_score(a, b)
                    ag = ag[ag["score"].notna()]
                    self.agree[(P.MODELS[A], P.MODELS[B], t)] = P.auroc(ag["score"], ag["correct"])
                    self.acc[(P.MODELS[A], P.MODELS[B], t)] = float(ag["correct_b"].mean())  # B's acc on common items
        self.models = [m for m in P.MODELS.values() if any(k[0] == m for k in self.acc if len(k) == 2)]
        self.datasets = {m: [t for t in P.BINARY if (m, t) in self.acc] for m in self.models}

    def get(self, m, me, t):
        return self.auc.get((m, me, t), np.nan)

    def strength_order(self, T):
        sc = {m: np.mean([self.acc[(m, t)] for t in COMMON4]) for m in T}
        return sorted(T, key=lambda m: -sc[m])

    def B_for(self, A, T, t):
        for b in self.strength_order([x for x in T if x != A]):
            if (A, b, t) in self.agree:
                return b
        return None

    def step3(self, m, t, budget):
        vn = self.get(m, "VN", t)
        if budget == "high":
            for me in ("MRG", "ADV"):
                v = self.get(m, me, t)
                if not np.isnan(v):
                    return me, v
        return "VN", vn

    def gap(self, A, B, t):
        return 100 * (self.acc[(B, t)] - self.acc[(A, t)])


def fallback(D: Data, m, t, T, tcap, budget="low"):
    """Steps 2-3 for model m on dataset t with B chosen from T and margin tcap (pts)."""
    B = D.B_for(m, T, t)
    if B is not None and D.gap(m, B, t) >= tcap:
        return f"agree({B})", D.agree[(m, B, t)]
    return D.step3(m, t, budget)


def fit_cap(D: Data, T):
    best = None
    for tc in TS:
        vals = []
        for A in T:
            for t in D.datasets[A]:
                vals.append(fallback(D, A, t, T, tc)[1])
        v = np.nanmean(vals)
        if best is None or v >= best[1] - 1e-12:
            if best is None or v > best[1] + 1e-12 or tc > best[0]:
                best = (tc, v)
    return best[0]


def fit_theta(D: Data, T, tcap):
    tl_models = [m for m in T if any((m, "TL", t) in D.auc for t in D.datasets[m])]
    res = {}
    for th in THETAS:
        vals = []
        for A in tl_models:
            for t in D.datasets[A]:
                if (A, "TL", t) not in D.auc:
                    continue
                if D.sat[(A, t)] < th:
                    vals.append(D.get(A, "TL", t))
                else:
                    vals.append(fallback(D, A, t, T, tcap)[1])
        res[th] = np.nanmean(vals) if vals else np.nan
    if not tl_models:
        return 1.01, res
    mx = np.nanmax(list(res.values()))
    best = [th for th, v in res.items() if v >= mx - 1e-12]
    return float(np.median(best)), res


def pick(D: Data, m, t, T, theta, tcap, budget, use_cap=True):
    if (m, "TL", t) in D.auc and D.sat[(m, t)] < theta:
        return "TL", D.get(m, "TL", t)
    return fallback(D, m, t, T, tcap if use_cap else -1e9, budget)


def oracle(D: Data, m, t):
    cand = {me: D.get(m, me, t) for me in SELF_ORACLE if (m, me, t) in D.auc}
    self_best = max(cand.items(), key=lambda kv: kv[1])
    allc = dict(cand)
    for me in ("JBY-Son", "JBY-G41", "JBY-Opus"):
        if (m, me, t) in D.auc:
            allc[me] = D.get(m, me, t)
    for B in D.models:
        if (m, B, t) in D.agree:
            allc[f"agree({B})"] = D.agree[(m, B, t)]
    all_best = max(allc.items(), key=lambda kv: kv[1])
    return all_best, self_best


def run(D: Data, single: bool = False):
    """single=True: no second model is available (step 2 disabled), TL models only, regret vs the self-only oracle."""
    rows, params = [], []
    for m in D.models:
        if single and not any((m, "TL", t) in D.auc for t in D.datasets[m]):
            continue
        T = [x for x in D.models if x != m]
        tcap = 1e9 if single else fit_cap(D, T)
        theta, _ = fit_theta(D, T, tcap)
        Bs = D.strength_order(T)
        params.append({"held-out": m, "theta (sat)": theta, "t (cap margin, pts)": tcap if tcap < 1e8 else "never",
                       "B ranking (training only)": " > ".join(Bs[:3])})
        for t in D.datasets[m]:
            pl, al = pick(D, m, t, T, theta, tcap, "low")
            ph, ah = pick(D, m, t, T, theta, tcap, "high")
            pn, an = pick(D, m, t, T, theta, tcap, "low", use_cap=False)
            (oa, ova), (os_, ovs) = oracle(D, m, t)
            if single:
                oa, ova = os_, ovs
            sj = D.get(m, "SJ", t)
            rows.append({"held-out": m, "dataset": t, "sat": D.sat.get((m, t), np.nan),
                         "pick (low)": pl, "AUROC low": al, "pick (high)": ph, "AUROC high": ah,
                         "pick (low, no cap check)": pn, "AUROC nocap": an,
                         "oracle (any)": oa, "AUROC oracle": ova, "oracle (self-only)": os_, "AUROC oracle self": ovs,
                         "VN": D.get(m, "VN", t), "SJ": sj,
                         "regret low": ova - al, "regret high": ova - ah, "regret nocap": ova - an,
                         "regret VN": ova - D.get(m, "VN", t), "regret SJ": ova - sj if not np.isnan(sj) else np.nan,
                         "regret low vs self-oracle": ovs - al})
    return pd.DataFrame(rows), pd.DataFrame(params)


def summary(df: pd.DataFrame) -> str:
    def block(d, title):
        pol = {"map, low budget": "regret low", "map, high budget": "regret high", "map, low, no capability check": "regret nocap",
               "always VN": "regret VN", "always SJ": "regret SJ"}
        out = [f"### {title}\n"]
        rows = []
        for name, col in pol.items():
            x = d[col]
            rows.append({"policy": name, "cells": int(x.notna().sum()), "mean regret vs oracle": x.mean(),
                         "median": x.median(), "max regret": x.max()})
        out.append(P.md(pd.DataFrame(rows)) + "\n")
        return "\n".join(out)
    parts = [block(df, "All held-out cells (SJ regret is over the cells where SJ exists, so its mean covers fewer cells)")]
    both = df.dropna(subset=["regret SJ"])
    parts.append(block(both, "Only cells where SJ exists (same cells for every policy)"))
    tl = df[df["pick (low)"] == "TL"]
    parts.append(f"The map picks TL in {len(tl)} of {len(df)} cells (held-out models with TL: "
                 f"{', '.join(sorted(set(df[df['sat'].notna()]['held-out'])))}).\n")
    byA = df.groupby("held-out")[["regret low", "regret high", "regret nocap", "regret VN", "regret SJ"]].mean().reset_index()
    parts.append("### Mean regret by held-out model\n")
    parts.append(P.md(byA) + "\n")
    wl = (df["AUROC low"] - df["VN"])
    parts.append(f"Map (low) minus always-VN AUROC: mean {wl.mean():+.3f}; map better in {int((wl > 1e-9).sum())}, equal in "
                 f"{int((wl.abs() <= 1e-9).sum())}, worse in {int((wl < -1e-9).sum())} of {len(wl)} cells.\n")
    ws = (df["AUROC low"] - df["SJ"]).dropna()
    parts.append(f"Map (low) minus always-SJ AUROC: mean {ws.mean():+.3f}; better {int((ws > 1e-9).sum())}, worse "
                 f"{int((ws < -1e-9).sum())} of {len(ws)} cells.\n")
    return "\n".join(parts)


def main(sel=None, c=None):
    sel = P.load() if sel is None else sel
    c = P.cells(sel) if c is None else c
    D = Data(c)
    df, params = run(D)
    df1, params1 = run(D, single=True)
    P.OUT.mkdir(parents=True, exist_ok=True)
    cols = ["held-out", "dataset", "pick (low)", "AUROC low", "pick (high)", "AUROC high", "oracle (any)", "AUROC oracle",
            "regret low", "regret high", "VN", "SJ", "regret VN", "regret SJ"]
    txt = ("# Leave-one-model-out check of the decision map\n\n"
           "## Scenario 1: a second model is available (full map)\n\n"
           "### Fitted on the other models only (per held-out model)\n\n" + P.md(params) + "\n\n"
           "### Per held-out model x dataset\n\n" + P.md(df[cols]) + "\n\n### Mean regret\n\n" + summary(df) +
           "\n\n## Scenario 2: no second model (step 2 disabled; TL models only; oracle = best self-only method)\n\n"
           "### Fitted on the other TL models only\n\n" + P.md(params1) + "\n\n"
           "### Per held-out model x dataset\n\n" + P.md(df1[cols]) + "\n\n### Mean regret\n\n" + summary(df1))
    (P.OUT / "map_lomo.md").write_text(txt, encoding="utf-8")
    df.to_csv(P.OUT / "map_lomo.csv", index=False)
    df1.to_csv(P.OUT / "map_lomo_single.csv", index=False)
    print("map_lomo:", len(df), len(df1), "cells")
    return df, params


# ===================================================================================== v2 (final map)
# Final map: one extra call allowed -> averaged score (A's VN conf + pB)/2 with B = best training model by mean VN
# accuracy; no extra call -> TL if not saturated (label-free saturation, share within 1e-4 of the model's own max TL
# confidence, theta fitted on training models) else VN.   python -m analysis.map_lomo --v2

SAT_TOL = 1e-4
SELF_V2 = ["TL", "S1", "VN", "PT-BC", "SJ", "ADV", "XJ", "MRG", "TOPK", "JBY-Son", "JBY-G41", "JBY-Opus"]
N_LABEL, N_DRAWS = 100, 200


class DataV2:
    def __init__(self, c):
        self.auc, self.acc, self.sat_new, self.sat_old = {}, {}, {}, {}
        self.avg, self.agr, self.pair = {}, {}, {}   # (A,B,t) -> AUROC avg / agreement; pair -> (correct_a, correct_b)
        for (m, me, t), g in c.items():
            if m not in P.MODELS or me not in P.METHODS:
                continue
            ms = P.MODELS[m]
            self.auc[(ms, P.METHODS[me], t)] = P.auroc(g["confidence"], g["correct"])
            if me == "verbalized_numeric":
                self.acc[(ms, t)] = float(g["correct"].mean())
            if me == "token_logprobs":
                x = g["confidence"].dropna()
                self.sat_new[(ms, t)] = float((x >= x.max() - SAT_TOL).mean())
                self.sat_old[(ms, t)] = float((x >= 0.9999).mean())
        vn = {(m, t): g for (m, me, t), g in c.items() if me == "verbalized_numeric" and m in P.MODELS}
        for (A, t), a in vn.items():
            for (B, t2), b in vn.items():
                if t2 != t or A == B:
                    continue
                ag = P.agree_score(a, b)
                ag = ag[ag["score"].notna() & ag["conf_a"].notna()]
                k = (P.MODELS[A], P.MODELS[B], t)
                self.agr[k] = P.auroc(ag["score"], ag["correct"])
                self.avg[k] = P.auroc((ag["conf_a"] + ag["score"]) / 2, ag["correct"])
                self.pair[k] = (ag["correct"].to_numpy(), ag["correct_b"].to_numpy())
        self.models = sorted({k[0] for k in self.acc}, key=list(P.MODELS.values()).index)
        self.datasets = {m: [t for t in P.BINARY if (m, t) in self.acc] for m in self.models}

    def get(self, m, me, t):
        return self.auc.get((m, me, t), np.nan)

    def B_for(self, A, T, t):
        sc = {m: np.mean([self.acc[(m, d)] for d in COMMON4]) for m in T if m != A}
        for b in sorted(sc, key=lambda m: -sc[m]):
            if (A, b, t) in self.avg:
                return b
        return None

    def oracle(self, A, t):
        cand = {me: self.get(A, me, t) for me in SELF_V2 if (A, me, t) in self.auc}
        self_best = max(cand.items(), key=lambda kv: kv[1])
        allc = dict(cand)
        for B in self.models:
            if (A, B, t) in self.avg:
                allc[f"avg({B})"] = self.avg[(A, B, t)]
                allc[f"agree({B})"] = self.agr[(A, B, t)]
        return max(allc.items(), key=lambda kv: kv[1]), self_best

    def label_check(self, A, B, t, rng):
        """Expected AUROC over N_DRAWS random 100-item labelled samples: B's averaged score if B's sample accuracy
        >= A's, else A's VN."""
        ca, cb = self.pair[(A, B, t)]
        n = len(ca)
        vals = []
        for _ in range(N_DRAWS):
            i = rng.choice(n, size=min(N_LABEL, n), replace=False)
            vals.append(self.avg[(A, B, t)] if cb[i].mean() >= ca[i].mean() else self.get(A, "VN", t))
        return float(np.mean(vals)), float(np.mean([v == self.avg[(A, B, t)] for v in vals]))


def fit_theta_v2(D: DataV2, T, sat):
    """theta: TL if sat < theta else VN; maximise mean AUROC of the pick over training TL cells (ties: median of plateau)."""
    cells_ = [(A, t) for A in T for t in D.datasets[A] if (A, "TL", t) in D.auc]
    if not cells_:
        return 0.0
    res = {}
    for th in THETAS:
        res[th] = np.mean([D.get(A, "TL", t) if sat[(A, t)] < th else D.get(A, "VN", t) for A, t in cells_])
    mx = max(res.values())
    return float(np.median([th for th, v in res.items() if v >= mx - 1e-12]))


def run_v2(D: DataV2, drop=()):
    models = [m for m in D.models if m not in drop]
    rows, params = [], []
    rng = np.random.default_rng(0)
    for A in models:
        T = [x for x in models if x != A]
        th_new, th_old = fit_theta_v2(D, T, D.sat_new), fit_theta_v2(D, T, D.sat_old)
        sc = {m: np.mean([D.acc[(m, d)] for d in COMMON4]) for m in T}
        params.append({"held-out": A, "theta new sat": th_new, "theta old sat": th_old, "B (training only)": max(sc, key=sc.get)})
        for t in D.datasets[A]:
            vn, sj = D.get(A, "VN", t), D.get(A, "SJ", t)
            tl = D.get(A, "TL", t)
            (oa, ov), (osn, osv) = D.oracle(A, t)
            B = D.B_for(A, T, t)
            r = {"held-out": A, "dataset": t, "accA": D.acc[(A, t)], "oracle": oa, "AUROC oracle": ov,
                 "oracle self-only": osn, "AUROC oracle self": osv, "VN": vn, "SJ": sj, "TL": tl,
                 "sat new": D.sat_new.get((A, t), np.nan), "sat old": D.sat_old.get((A, t), np.nan), "B": B}
            if B is not None:
                r["AUROC avg"] = D.avg[(A, B, t)]
                r["AUROC agree"] = D.agr[(A, B, t)]
                r["accB"] = D.acc[(B, t)]
                r["AUROC labelcheck"], r["P(use B)"] = D.label_check(A, B, t, rng)
            # no-extra-call picks (new and old saturation definitions)
            for tag, sat, th in (("new", D.sat_new, th_new), ("old", D.sat_old, th_old)):
                use_tl = (A, "TL", t) in D.auc and sat[(A, t)] < th
                r[f"pick noextra ({tag})"] = "TL" if use_tl else "VN"
                r[f"AUROC noextra ({tag})"] = tl if use_tl else vn
            rows.append(r)
    df = pd.DataFrame(rows)
    df["regret map1"] = df["AUROC oracle"] - df["AUROC avg"]
    df["regret labelcheck"] = df["AUROC oracle"] - df["AUROC labelcheck"]
    df["regret agree"] = df["AUROC oracle"] - df["AUROC agree"]
    for k, col in (("VN", "VN"), ("SJ", "SJ"), ("TL", "TL")):
        df[f"regret {k}"] = df["AUROC oracle"] - df[col]
    df["regret noextra (new)"] = df["AUROC oracle"] - df["AUROC noextra (new)"]
    df["regret noextra (old)"] = df["AUROC oracle"] - df["AUROC noextra (old)"]
    df["regret noextra (new) vs self"] = df["AUROC oracle self"] - df["AUROC noextra (new)"]
    return df, pd.DataFrame(params)


def _means(d, cols):
    return pd.DataFrame([{"policy": n, "cells": int(d[c_].notna().sum()), "mean regret": d[c_].mean(),
                          "median": d[c_].median(), "max": d[c_].max()} for n, c_ in cols.items()])


def summary_v2(df, label):
    s1 = {"map: averaged score with B (one extra call)": "regret map1",
          "label-check variant (100 labelled items)": "regret labelcheck",
          "always VN": "regret VN", "always SJ": "regret SJ", "always TL": "regret TL",
          "always agreement-only with B": "regret agree"}
    s2 = {"map: TL if not saturated (new def) else VN": "regret noextra (new)",
          "same with OLD saturation (>= 0.9999)": "regret noextra (old)",
          "always VN": "regret VN", "always SJ": "regret SJ", "always TL": "regret TL"}
    out = [f"## {label}\n", f"### Scenario 'one extra call' ({len(df)} cells)\n", P.md(_means(df, s1)) + "\n"]
    common = df.dropna(subset=["regret SJ"])
    out += [f"Same cells for every policy except TL (cells with SJ: {len(common)}):\n", P.md(_means(common, {k: v for k, v in s1.items() if v != 'regret TL'})) + "\n"]
    out += [f"### Scenario 'no extra call' ({len(df)} cells, oracle = best of all methods)\n", P.md(_means(df, s2)) + "\n"]
    tlc = df.dropna(subset=["TL"])
    out += [f"Only cells where TL exists ({len(tlc)}; TL picked by new-def map in {int((tlc['pick noextra (new)'] == 'TL').sum())}, "
            f"by old-def map in {int((tlc['pick noextra (old)'] == 'TL').sum())}):\n", P.md(_means(tlc, s2)) + "\n"]
    out += [f"Regret of the no-extra-call map vs the best SELF-ONLY method (new def): mean {df['regret noextra (new) vs self'].mean():.3f}.\n"]
    byA = df.groupby("held-out")[["regret map1", "regret labelcheck", "regret VN", "regret agree", "regret noextra (new)", "regret noextra (old)"]].mean().reset_index()
    out += ["### Mean regret by held-out model\n", P.md(byA) + "\n"]
    return "\n".join(out)


def main_v2(sel=None, c=None):
    sel = P.load() if sel is None else sel
    c = P.cells(sel) if c is None else c
    D = DataV2(c)
    df, params = run_v2(D)
    dfn, paramsn = run_v2(D, drop=("Llama8",))
    P.OUT.mkdir(parents=True, exist_ok=True)
    cols = ["held-out", "dataset", "B", "accA", "accB", "AUROC avg", "AUROC labelcheck", "P(use B)", "pick noextra (new)",
            "AUROC noextra (new)", "pick noextra (old)", "sat new", "sat old", "oracle", "AUROC oracle", "regret map1",
            "regret labelcheck", "regret noextra (new)", "VN", "SJ", "TL", "AUROC agree"]
    op = df[df["held-out"] == "Opus"][["dataset", "B", "accA", "accB", "VN", "AUROC avg", "AUROC agree", "AUROC oracle", "oracle"]]
    op = op.assign(**{"avg minus VN": op["AUROC avg"] - op["VN"], "avg minus oracle": op["AUROC avg"] - op["AUROC oracle"]})
    txt = ("# Leave-one-model-out check of the FINAL map (v2)\n\n"
           "Analysis only. Reproduce: `python -m analysis.map_lomo --v2`. The old version is `map_lomo.md` (python -m analysis.map_lomo).\n\n"
           "## Final map and what was run\n\n"
           "Averaged score = (A's VN confidence + pB) / 2, pB = B's VN confidence if B's VN answer equals A's else 1 - it. "
           "Q1 extra call allowed? Yes: B = training model (all but the held-out A) with the highest mean VN accuracy over the 4 datasets every "
           "model has (sst2, dynasent_r2, mnli, anli), chosen without A's labels (first one that has VN on the dataset) -> averaged score with B. "
           "Label-check variant: use B only if B's accuracy on a random 100-item labelled sample >= A's accuracy on the same sample, else A's VN "
           f"(seed 0, {N_DRAWS} draws, regret averaged over draws). No: TL if A has TL and its saturation < theta, else VN. Saturation (new) = share "
           "of A's TL confidences >= (A's own max TL confidence - 1e-4); old = share >= 0.9999 (kept for comparison). theta is fitted on the TRAINING "
           "models only: among grid values 0, .05, ..., 1, 1.01 the one maximising the mean AUROC of the resulting TL/VN picks over training "
           "TL cells (i.e. the cutoff that best separates cells where TL beats VN from those where it does not; ties -> median of the plateau). "
           "Oracle = max AUROC over all methods A has on that dataset (TL, S1, VN, PT-BC, SJ, ADV, XJ, MRG, TOPK, judge-by-X) plus the averaged score "
           "and the agreement-only score with EVERY other model B. Regret = oracle - picked AUROC. 'Without Llama8' drops Llama8 both as held-out "
           "model and from the training pool (so theta is refitted).\n\n"
           + summary_v2(df, "All 7 models (40 cells; DeepSeek has 4 datasets)") + "\n"
           + summary_v2(dfn, "Without Llama8") + "\n"
           "## Fitted parameters (training models only)\n\n" + P.md(params) + "\n\nWithout Llama8:\n\n" + P.md(paramsn) + "\n\n"
           "## Special case: held-out A = Opus (strongest model; B = Sonnet is weaker)\n\n" + P.md(op) + "\n\n"
           f"Mean avg minus VN for Opus: {op['avg minus VN'].mean():+.3f}; mean avg minus oracle {op['avg minus oracle'].mean():+.3f}.\n\n"
           "## Per held-out model x dataset\n\n" + P.md(df[cols]) + "\n\n"
           "## What is circular\n\n"
           "Not circular: B (chosen from training models' accuracies only), theta (fitted on training models only), saturation itself (label-free). \n"
           "Circular or optimistic:\n"
           "- The label-check variant uses A's and B's labels on a 100-item sample, and the 100 items come from the same items used to compute the AUROCs "
           "(the AUROC is computed on all items, so the sample overlaps the evaluation set); the point is the cost of a noisy check, not an unbiased test.\n"
           "- Oracle = max over ~15 noisy AUROCs computed on the same items, so regret is overstated for every policy (selection bias for the oracle); the averaged and agreement "
           "scores with every B are in the oracle, which makes them look close to it.\n"
           "- The map's structure (averaged score recommended, saturation re-defined after the Llama8 failure of the old rule, which was seen in the first LOMO) "
           "was designed after looking at all models including the held-out one; LOMO only checks the fitted numbers (theta, B). The new saturation definition "
           "in particular was chosen because of Llama8's endpoint ceiling.\n"
           "- Seven models (4 with TL), 6 datasets, items shared by models: cells are not independent. With Opus the dominant partner for all other models, "
           "choosing B among the training models is trivial for 6 of 7 held-out models.\n"
           "- Accuracy on the common items is used for the label-check and in Task-2-style gap analyses; the 'strongest model' ranking uses accuracy on the 4 shared "
           "datasets of the training models, which includes labels of the training models but never of the held-out one.\n")
    (P.OUT.parent / "map_lomo_v2.md").write_text(txt, encoding="utf-8")
    df.to_csv(P.OUT / "map_lomo_v2.csv", index=False)
    print("map_lomo v2:", len(df), "cells")
    return df, dfn


if __name__ == "__main__":
    import sys
    main_v2() if "--v2" in sys.argv else main()



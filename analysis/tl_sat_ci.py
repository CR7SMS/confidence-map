"""CIs / tests for the TL saturation result (no API calls).

Statistics (saturation = share of TL confidences >= 0.9999, label-free; AUROC = TL AUROC):
  S1: within task, number of model pairs (among GPT-4.1, Q235, Q30 on the 6 core tasks, Q235/Q30 on banking77 and
      clinc150: 20 pairs) in which the MORE saturated model has the LOWER AUROC.
  S2: Spearman rho of task-demeaned (saturation, AUROC) over the 22 cells of the three saturating models.
Bootstrap: 2000 item resamples, seed 0. Variant "independent" resamples items separately inside every model x
dataset cell (as specified); variant "paired" resamples the shared items jointly across models within a task.
Run selection (as in reports/tl_saturation.md): per (model, task) the token_logprobs run with the largest n,
ties by latest timestamp, restricted to run ids `<task>__token_logprobs__...` (no k/subset variants).

    python -m analysis.tl_sat_ci
"""

from __future__ import annotations

import itertools
from math import comb

import numpy as np
import pandas as pd

from analysis import paper_tables as P

TASKS = ["sst2", "dynasent_r2", "mnli", "anli", "boolq", "winogrande", "banking77", "clinc150"]
MODELS3 = ["gpt-4.1", "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507", "deepinfra/Qwen/Qwen3-30B-A3B"]
THR = 0.9999


def load_tl() -> dict[tuple[str, str], pd.DataFrame]:
    d = pd.read_parquet(P.PRED, columns=["run_id", "task", "method", "model", "timestamp", "item_id", "confidence", "correct"])
    d = d[(d["method"] == "token_logprobs") & d["task"].isin(TASKS) & d["model"].isin(MODELS3)]
    d = d[d.apply(lambda r: r["run_id"].startswith(f"{r['task']}__token_logprobs__"), axis=1)]
    out = {}
    for (m, t), g in d.groupby(["model", "task"]):
        runs = g.groupby("run_id").agg(n=("item_id", "size"), ts=("timestamp", "max")).reset_index()
        rid = runs.sort_values(["n", "ts"]).iloc[-1]["run_id"]
        out[(m, t)] = g[g["run_id"] == rid].drop_duplicates("item_id").set_index("item_id")[["confidence", "correct"]]
    return out


def cell_stats(conf, corr, w):
    """(saturation, AUROC) for each row of weight matrix w."""
    conf = np.asarray(conf, float)
    corr = np.asarray(corr, bool)
    sat = (w * (conf >= THR)).sum(1) / w.sum(1)
    au = P.auroc_weighted(conf, corr, w)
    return sat, au


def statistic(sat: dict, au: dict, keys_by_task: dict) -> tuple[np.ndarray, np.ndarray]:
    """sat/au: cell -> (B,) arrays. Returns (S1 count of 'more saturated -> lower AUROC' pairs, S2 demeaned Spearman)."""
    B = len(next(iter(sat.values())))
    s1 = np.zeros(B)
    for t, ks in keys_by_task.items():
        for a, b in itertools.combinations(ks, 2):
            s1 += ((sat[a] - sat[b]) * (au[a] - au[b]) < 0)
    xs, ys = [], []
    for t, ks in keys_by_task.items():
        sx = np.stack([sat[k] for k in ks]); ay = np.stack([au[k] for k in ks])
        xs.append(sx - sx.mean(0)); ys.append(ay - ay.mean(0))
    x, y = np.concatenate(xs), np.concatenate(ys)           # (cells, B)
    rx, ry = pd.DataFrame(x).rank().to_numpy(), pd.DataFrame(y).rank().to_numpy()
    rx, ry = rx - rx.mean(0), ry - ry.mean(0)
    rho = (rx * ry).sum(0) / np.sqrt((rx ** 2).sum(0) * (ry ** 2).sum(0))
    return s1, rho


def sign_test_p(k: int, n: int) -> tuple[float, float]:
    one = sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return one, min(1.0, 2 * one)


def perm_exact(ks: list[int], k_obs: int) -> float:
    """Exact within-task permutation p: P(#discordant pairs >= k_obs) when the AUROC order inside each task is a uniformly
    random permutation (Mahonian distribution of inversions) independent of the saturation order."""
    dist = np.array([1.0])
    for k in ks:
        m = np.array([1.0])
        for i in range(1, k):  # inversion-count generating function prod (1 + q + ... + q^i)
            m = np.convolve(m, np.ones(i + 1))
        dist = np.convolve(dist, m / m.sum())
    return float(dist[k_obs:].sum())


def main(sel=None):
    cells = load_tl()
    keys_by_task = {t: [(m, t) for m in MODELS3 if (m, t) in cells] for t in TASKS}
    keys_by_task = {t: ks for t, ks in keys_by_task.items() if len(ks) >= 2}
    allk = [k for ks in keys_by_task.values() for k in ks]
    B = P.B_BOOT
    # point estimates
    ones = {k: np.ones((1, len(cells[k]))) for k in allk}
    sat0, au0 = {}, {}
    for k in allk:
        s, a = cell_stats(cells[k]["confidence"].to_numpy(), cells[k]["correct"].to_numpy(), ones[k])
        sat0[k], au0[k] = s, a
    s1_0, rho_0 = statistic(sat0, au0, keys_by_task)
    npairs = sum(len(ks) * (len(ks) - 1) // 2 for ks in keys_by_task.values())
    # bootstrap, independent per cell
    rng = np.random.default_rng(P.SEED)
    sat_i, au_i = {}, {}
    for k in allk:
        n = len(cells[k])
        w = rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(float)
        sat_i[k], au_i[k] = cell_stats(cells[k]["confidence"].to_numpy(), cells[k]["correct"].to_numpy(), w)
    s1_i, rho_i = statistic(sat_i, au_i, keys_by_task)
    # bootstrap, paired over shared items inside a task
    rng = np.random.default_rng(P.SEED + 1)
    sat_p, au_p, sat_pp, au_pp = {}, {}, {}, {}
    for t, ks in keys_by_task.items():
        common = sorted(set.intersection(*[set(cells[k].index) for k in ks]))
        n = len(common)
        w = rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(float)
        for k in ks:
            g = cells[k].loc[common]
            sat_p[k], au_p[k] = cell_stats(g["confidence"].to_numpy(), g["correct"].to_numpy(), w)
            sat_pp[k], au_pp[k] = cell_stats(g["confidence"].to_numpy(), g["correct"].to_numpy(), np.ones((1, n)))
    s1_p, rho_p = statistic(sat_p, au_p, keys_by_task)
    s1_pp, rho_pp = statistic(sat_pp, au_pp, keys_by_task)

    def row(name, s1, rho, point_s1, point_rho):
        lo1, hi1 = P.ci(s1); lo2, hi2 = P.ci(rho)
        return {"variant": name, f"pairs (of {npairs}), point": f"{point_s1:.0f}", "95% CI": f"[{lo1:.1f}, {hi1:.1f}]",
                "P(count >= 15)": float((s1 >= 15).mean()), "P(count <= 10)": float((s1 <= 10).mean()),
                "rho (demeaned, 22 cells), point": point_rho, "rho 95% CI": f"[{lo2:+.3f}, {hi2:+.3f}]",
                "P(rho < 0)": float((rho < 0).mean()), "P(rho < -0.2)": float((rho < -0.2).mean())}
    tab = pd.DataFrame([row("independent item bootstrap per cell", s1_i, rho_i, s1_0[0], rho_0[0]),
                        row("paired (shared items, common-item point)", s1_p, rho_p, s1_pp[0], rho_pp[0])])
    k_obs = int(s1_0[0])
    one, two = sign_test_p(k_obs, npairs)
    ks = [len(v) for v in keys_by_task.values()]
    pperm = perm_exact(ks, k_obs)
    # per pair-type counts
    pt = []
    for a, b in itertools.combinations(MODELS3, 2):
        cnt = n_ = 0
        for t, kk in keys_by_task.items():
            if (a, t) in kk and (b, t) in kk:
                n_ += 1
                cnt += int((sat0[(a, t)][0] - sat0[(b, t)][0]) * (au0[(a, t)][0] - au0[(b, t)][0]) < 0)
        pt.append({"pair": f"{P.MODELS[a]} vs {P.MODELS[b]}", "tasks": n_, "more saturated has lower AUROC": cnt})
    # permutation p for rho within task (MC)
    rng = np.random.default_rng(P.SEED + 2)
    sat_arr = {t: np.array([sat0[k][0] for k in ks_]) for t, ks_ in keys_by_task.items()}
    au_arr = {t: np.array([au0[k][0] for k in ks_]) for t, ks_ in keys_by_task.items()}

    def rho_of(aus):
        x = np.concatenate([sat_arr[t] - sat_arr[t].mean() for t in sat_arr])
        y = np.concatenate([aus[t] - aus[t].mean() for t in sat_arr])
        rx, ry = pd.Series(x).rank().to_numpy(), pd.Series(y).rank().to_numpy()
        return float(np.corrcoef(rx, ry)[0, 1])
    obs_rho = rho_of(au_arr)
    perm = [rho_of({t: rng.permutation(v) for t, v in au_arr.items()}) for _ in range(5000)]
    pperm_rho = float((np.array(perm) <= obs_rho + 1e-12).mean())

    cell_tab = pd.DataFrame([{"model": P.MODELS[m], "dataset": t, "n": len(cells[(m, t)]), "sat": sat0[(m, t)][0],
                              "TL AUROC": au0[(m, t)][0]} for (m, t) in allk])
    txt = ("# TL saturation: bootstrap CIs and tests\n\n" + P.md(tab) + "\n\n"
           f"Sign test (pairs treated as independent): {k_obs}/{npairs}, one-sided p = {one:.4f}, two-sided p = {two:.4f}.\n\n"
           f"Within-task permutation test (exact; AUROC order permuted within each task; accounts for the 3 pairs per task "
           f"sharing models): P(>= {k_obs} of {npairs}) = {pperm:.4f}. Permutation p for task-demeaned rho <= {obs_rho:+.3f} "
           f"(5000 permutations): {pperm_rho:.4f}.\n\n" + P.md(pd.DataFrame(pt)) + "\n\n" + P.md(cell_tab) + "\n")
    (P.OUT / "tl_sat_ci.md").write_text(txt, encoding="utf-8")
    print(txt[:3000])
    return tab


if __name__ == "__main__":
    main()

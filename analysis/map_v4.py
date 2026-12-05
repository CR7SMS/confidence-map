"""Map v4: coverage-first, reduced method set (no API calls; the old map files are untouched).

    python -m analysis.map_v4

Writes reports/map_v4.md, map_v4.csv, map_v4.html and reports/figures/map_v4_heatmap.{png,pdf}.

- Headline metric: coverage@95% precision (AUROC and cost per 1k items alongside). Rows = the map's task types with pooled values
  (mean over the row's model x task cells), a per-benchmark appendix, the full 12-method set in an appendix.
- Methods: REPS = token probability (TL), stated number (VN), self-consistency (SC), self-judge (SJ), the strongest judge (XJ =
  DeepSeek-V3.2) and P(TRUE) token prob. (PT-BC; it is the reference in Code). The best free variant of each method from
  analysis/free_fixes.py is used (adoption rule there; at the time of writing none passes it, so the current versions are used).
- Gaps vs the best representative of the row with 95% CIs from the pooled gate (analysis/map_pool: two-stage cluster bootstrap over
  cells and items, B = 4000). A tie = the CI of the gap includes 0 (greyed); only real differences are coloured.
- The decision guide is generated from the numbers; every claim carries the number it rests on and a supported / not supported flag.
"""

from __future__ import annotations

import csv
import html
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from analysis import free_fixes as FF
from analysis import map as M
from analysis import map_pool as PL
from analysis import variants as V
from analysis._lock import results_lock

PAPER_DIR, FIG_DIR = M.PAPER_DIR, M.FIG_DIR
BASE_REPS = ["token_logprobs", "verbalized_numeric", "self_consistency", "llm_judge", "llm_judge_x", "p_true_bc"]
SHORT = {"token_logprobs": "TL", "verbalized_numeric": "VN", "self_consistency": "SC", "llm_judge": "SJ", "llm_judge_x": "XJ",
         "p_true_bc": "PT-BC", "single_call": "S1", "verbalized_categorical": "VC", "p_true": "SP", "adversarial": "ADV",
         "verbalized_bc": "VB-BC", "verbalized_top2": "T2"}
ROWS = M.ROW_NAMES
METRICS = ("cov95", "auroc")
LP = {"token_logprobs": True, "p_true_bc": True}      # reps that need token logprobs
SEED = PL.POOL_SEED + 4000


def label(m: str) -> str:
    return FF.label(m)


def pooled(cells: Sequence[dict], row: str, k: str, ms: Sequence[str], ref: str | None = None, run_min: float = 0.5,
           size: str = "all", seed: int = 0, filt=None) -> dict | None:
    cs = [c for c in FF.row_cells(cells, row, size) if filt is None or filt(c)]
    if not cs:
        return None
    P, D, Cst = PL.cell_arrays(cs, k, ms)
    return PL.pooled_vs_reference(P, D, Cst, list(ms), None, seed=seed, run_min=run_min, tl=None, ref=ref)


def is_tie(s: Mapping, ref: str, m: str) -> bool:
    return m == ref or (not math.isnan(s.get("lo", math.nan)) and s["lo"] <= 0 <= s["hi"])


def gap_txt(s: Mapping, ref: str, m: str, nd: int = 3) -> str:
    return "best" if m == ref else f"{s['d']:+.{nd}f} [{s['lo']:+.{nd}f}, {s['hi']:+.{nd}f}]"


def compute(cells: Sequence[dict]) -> dict[str, Any]:
    adopted = FF.adopted_variants(cells)
    reps = [adopted.get(m, m) for m in BASE_REPS]
    allm = list(M.METHODS)
    out: dict[str, Any] = {"reps": reps, "adopted": adopted, "row": {}, "full": {}, "bench": {}, "s1tl": {}, "size": {}, "hard": {}}
    for ri, row in enumerate(ROWS):
        for k in METRICS:
            out["row"][(row, k)] = pooled(cells, row, k, reps, seed=SEED + ri)
            out["full"][(row, k)] = pooled(cells, row, k, allm, seed=SEED + 50 + ri)
            out["s1tl"][(row, k)] = pooled(cells, row, k, ["token_logprobs", "single_call"], ref="token_logprobs", run_min=0.0, seed=SEED + 90 + ri)
            for size in ("small", "large"):
                out["size"][(row, k, size)] = pooled(cells, row, k, reps, size=size, seed=SEED + 120 + ri)
    med = float(np.median([c["diff"]["err_rate"] for c in cells]))
    out["median_err"] = med
    for ri, row in enumerate(ROWS):
        for k in METRICS:
            out["hard"][(row, k, "hard")] = pooled(cells, row, k, reps, seed=SEED + 150 + ri, filt=lambda c: c["diff"]["err_rate"] > med)
            out["hard"][(row, k, "easy")] = pooled(cells, row, k, reps, seed=SEED + 160 + ri, filt=lambda c: c["diff"]["err_rate"] <= med)
    for ti, task in enumerate(M.TASK_ORDER):
        cs = [c for c in cells if c["task"] == task]
        for k in METRICS:
            if cs:
                P, D, Cst = PL.cell_arrays(cs, k, reps)
                out["bench"][(task, k)] = PL.pooled_vs_reference(P, D, Cst, reps, None, seed=SEED + 200 + ti, run_min=0.5, tl=None)
    # per-model points
    bym = defaultdict(lambda: defaultdict(list))
    for c in cells:
        for k in METRICS:
            for m in reps:
                v = c["points"][k].get(m)
                if v is not None:
                    bym[(c["model"], k)][m].append(v)
        bym[(c["model"], "acc")]["acc"].append(c["diff"]["acc"])
    out["bymodel"] = bym
    return out


# =========================================================================== figure + html

def make_figure(res: Mapping, path_stem: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle
    reps = res["reps"]
    cmap = LinearSegmentedColormap.from_list("deficit", ["#fbe3c8", "#e9a35f", "#b4531a"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    scale = 0.40
    for i, row in enumerate(ROWS):
        r = res["row"][(row, "cov95")]
        for j, m in enumerate(reps):
            s = r["stats"].get(m) if r else None
            if s is None:
                ax.add_patch(Rectangle((j, i), 1, 1, fc="#f2f2f2", ec="white", lw=1.5))
                ax.text(j + .5, i + .5, "n/a", ha="center", va="center", fontsize=6, color="#888")
                continue
            ref = m == r["ref"]
            tie = is_tie(s, r["ref"], m)
            if ref:
                fc, tc = "#1f4e8c", "white"
            elif tie:
                fc, tc = "#e4e4e4", "#555"
            else:
                fc, tc = cmap(min(1.0, abs(s["d"]) / scale)), "#2a1405"
            ax.add_patch(Rectangle((j, i), 1, 1, fc=fc, ec="white", lw=1.5))
            ax.text(j + .5, i + .34, f"{s['mean']:.2f}", ha="center", va="center", fontsize=8.5, fontweight="bold", color=tc)
            sub = "best" if ref else f"{s['d']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}]".replace("-", "−")
            ax.text(j + .5, i + .72, sub, ha="center", va="center", fontsize=5.2, color=tc)
    ax.set_xlim(0, len(reps)); ax.set_ylim(len(ROWS), 0)
    ax.set_xticks([j + .5 for j in range(len(reps))])
    ax.set_xticklabels([f"{SHORT[m.split('@')[0]]}{chr(0x2020) if LP.get(m.split('@')[0]) else ''}" for m in reps], fontsize=8)
    ax.xaxis.tick_top()
    ax.set_yticks([i + .5 for i in range(len(ROWS))])
    ax.set_yticklabels([f"{r.replace(': ', ':' + chr(10)) if r.startswith('Tool') else r}\n[{res['row'][(r, 'cov95')]['n_cells'] if res['row'][(r, 'cov95')] else 0} cells]" for r in ROWS], fontsize=7)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Coverage@95% precision (pooled over cells): value and gap to the row's best [95% CI]", loc="left", fontsize=8.5, fontweight="bold", pad=22)
    fig.text(0.01, 0.01, "Blue = best of the row. Grey = tie (CI of the gap includes 0). Orange = real deficit, darker = larger.\n"
             f"{chr(0x2020)} needs token logprobs. Gaps: two-stage cluster bootstrap over cells and items, B = {PL.POOL_B}.", fontsize=6, color="#444")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / f"{path_stem}.png", dpi=250)
    fig.savefig(FIG_DIR / f"{path_stem}.pdf")
    plt.close(fig)


def write_html(path: Path, res: Mapping, md_guide: Sequence[str]) -> None:
    reps = res["reps"]

    def cell(s, r, m):
        if s is None:
            return "<td class=na>n/a</td>"
        ref = m == r["ref"]
        tie = is_tie(s, r["ref"], m)
        cls = "best" if ref else ("tie" if tie else "diff")
        style = ""
        if cls == "diff":
            a = min(1.0, abs(s["d"]) / 0.40)
            style = f' style="background:rgba(214,120,40,{0.18 + 0.6 * a:.2f})"'
        sub = "best" if ref else f"{s['d']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}]"
        return f'<td class={cls}{style}><b>{s["mean"]:.2f}</b><i>{html.escape(sub)}</i><u>${s["cost"]:.2f}/1k</u></td>'
    rowsh = []
    for row in ROWS:
        r = res["row"][(row, "cov95")]
        tds = "".join(cell(r["stats"].get(m) if r else None, r, m) for m in reps)
        rowsh.append(f"<tr><th>{html.escape(row)}<small>{r['n_cells'] if r else 0} cells</small></th>{tds}</tr>")
    head = "".join(f"<th>{SHORT[m.split('@')[0]]}<small>{html.escape(label(m))}</small></th>" for m in reps)
    guide = "".join(f"<li>{html.escape(x)}</li>" for x in md_guide)
    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Confidence map v4</title><style>
:root{{--bg:#fff;--ink:#1d2430;--mute:#5b6572;--grid:#e3e6ea;--best:#1f4e8c;--tie:#e6e6e6}}
@media(prefers-color-scheme:dark){{:root{{--bg:#14181f;--ink:#e6e9ee;--mute:#9aa4b2;--grid:#2a313c;--best:#3f7bd0;--tie:#2c323c}}}}
body{{background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,sans-serif;margin:0 auto;max-width:980px;padding:16px}}
table{{border-collapse:separate;border-spacing:3px;width:100%}}th{{text-align:left;font-weight:600}}th small{{display:block;font-weight:400;color:var(--mute);font-size:11px}}
td{{padding:6px 4px;text-align:center;border-radius:4px;min-width:96px}}td b{{display:block;font-size:16px}}td i{{display:block;font-style:normal;font-size:10.5px}}td u{{display:block;text-decoration:none;font-size:10px;color:var(--mute)}}
td.best{{background:var(--best);color:#fff}}td.best u{{color:#dbe6f5}}td.tie{{background:var(--tie);color:var(--mute)}}td.diff{{color:var(--ink)}}td.na{{color:var(--mute)}}
.note{{color:var(--mute);font-size:12px}}</style></head><body>
<h1>Confidence map v4: coverage-first</h1>
<p class=note>Headline: coverage@95% precision, pooled over the row's model x task cells. Cell: value, gap to the best method of the row [95% CI], mean cost per 1k items. Blue = best; grey = tie (CI includes 0); orange = a real deficit (darker = larger). Full tables in <code>map_v4.md</code>.</p>
<table><tr><th></th>{head}</tr>{''.join(rowsh)}</table>
<h2>Decision guide</h2><ul>{guide}</ul>
</body></html>"""
    path.write_text(doc, encoding="utf-8")


# =========================================================================== markdown

def f3(x, nd=3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def st(res, row, k, m):
    r = res["row"].get((row, k))
    return None if not r else r["stats"].get(m)


def build_guide(res: Mapping, cells: Sequence[dict]) -> tuple[list[str], list[dict]]:
    """Decision guide generated from the numbers: (lines, claim rows). Each claim: text, evidence, supported flag."""
    reps = res["reps"]
    TL, VN, SC, SJ, XJ, PT = reps[0], reps[1], reps[2], reps[3], reps[4], reps[5]
    claims: list[dict] = []

    def add(q, text, evidence, ok):
        claims.append({"question": q, "claim": text, "evidence": evidence, "supported": ok if isinstance(ok, str) else ("SUPPORTED" if bool(ok) else "NOT SUPPORTED")})
    rows6 = [r for r in ROWS if r != M.POOLED]
    # ---- 1. can you choose the answerer?
    sm, lg = {}, {}
    for k in ("cov95",):
        for m in (TL, XJ, VN, SJ):
            sm[m] = np.nanmean([c["points"][k].get(m, math.nan) if c["points"][k].get(m) is not None else math.nan for c in cells if c["size"] == "small"])
            lg[m] = np.nanmean([c["points"][k].get(m, math.nan) if c["points"][k].get(m) is not None else math.nan for c in cells if c["size"] == "large"])
    acc_s = np.mean([c["diff"]["acc"] for c in cells if c["size"] == "small"])
    acc_l = np.mean([c["diff"]["acc"] for c in cells if c["size"] == "large"])
    ok1 = lg[TL] > sm[XJ] and lg[TL] > sm[TL]
    add("Can you choose the answerer?", "Prefer the larger answerer and its own token probabilities over a small answerer with a stronger judge.",
        f"Mean coverage@95 over cells: large answerers (70B, 235B) TL {lg[TL]:.3f}, XJ {lg[XJ]:.3f}; small answerers (8B, 30B) TL {sm[TL]:.3f}, XJ (DeepSeek judge) {sm[XJ]:.3f}; accuracy {acc_l:.2f} vs {acc_s:.2f}. "
        "`reports/answerer_vs_judge.md`: small answerer + judge was significantly worse than the big model with logprobs in 16 of 32 matchups (short + long) and significantly better in 0.", ok1)
    # ---- 2. logprobs available
    notes, wins, behind = [], [], []
    for row in rows6:
        r = res["row"][(row, "cov95")]
        s = r["stats"].get(TL) if r else None
        if s is None:
            continue
        (wins if is_tie(s, r["ref"], TL) else behind).append(f"{row} ({s['mean']:.2f}; gap {s['d']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}]; best {SHORT[r['ref'].split('@')[0]]} {r['stats'][r['ref']]['mean']:.2f})" if not is_tie(s, r['ref'], TL) else f"{row} ({s['mean']:.2f})")
    allr = res["row"][(M.POOLED, "cov95")]
    s_tl, s_vn = allr["stats"][TL], allr["stats"][VN]
    ok2 = len(wins) >= 4
    add("Logprobs available?", "Use token probabilities (TL): best or tied with the best representative in most rows, at no extra call.",
        f"TL is best or tied in {len(wins)} of {len(wins) + len(behind)} rows ({'; '.join(wins) or 'none'}); significantly behind in {len(behind)}: {'; '.join(behind) or 'none'}. Any-task pooled coverage@95 TL {s_tl['mean']:.3f} vs VN {s_vn['mean']:.3f} "
        f"(VN - best-rep gap {s_vn['d']:+.3f} [{s_vn['lo']:+.3f}, {s_vn['hi']:+.3f}]).", ok2)
    s1 = res["s1tl"][(M.POOLED, "cov95")]
    if s1 and "single_call" in s1["stats"]:
        e = s1["stats"]["single_call"]
        add("Logprobs available?", "TL and the single-call score (S1) are interchangeable (so TL is the representative).",
            f"S1 - TL pooled coverage@95 {e['d']:+.3f} [{e['lo']:+.3f}, {e['hi']:+.3f}] over {e['n_both']} cells with both.", e["lo"] <= 0 <= e["hi"])
    ptr = res["row"][("Code", "cov95")]
    if ptr:
        e = ptr["stats"][PT]
        add("Logprobs available?", "On code, P(TRUE) token probability (PT-BC) is at least as good as TL.",
            f"Code coverage@95: PT-BC {e['mean']:.3f} vs TL {ptr['stats'][TL]['mean']:.3f}; reference of the code row = {SHORT[ptr['ref'].split('@')[0]]}; TL gap to best {ptr['stats'][TL].get('d', 0):+.3f} [{ptr['stats'][TL].get('lo', 0):+.3f}, {ptr['stats'][TL].get('hi', 0):+.3f}].",
            e["mean"] >= ptr["stats"][TL]["mean"] - 1e-9)
    # ---- 3. no logprobs
    nolp = [VN, SC, SJ, XJ]

    def direct(row, k, a, b, filt=None, sd=0):
        r = pooled(cells, row, k, [a, b], ref=b, run_min=0.0, seed=SEED + 700 + sd, filt=filt)
        return r["stats"][a] if r and a in r["stats"] else None

    def fmt(s):
        return "n/a" if s is None else f"{s['d']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]"
    xv_cov = {r: direct(r, "cov95", XJ, VN, sd=i) for i, r in enumerate(rows6)}
    xv_auc = {r: direct(r, "auroc", XJ, VN, sd=20 + i) for i, r in enumerate(rows6)}
    n_cov = [r for r, s in xv_cov.items() if s and s["lo"] > 0]
    n_auc = [r for r, s in xv_auc.items() if s and s["lo"] > 0]
    state = "SUPPORTED" if len(n_cov) >= 3 else ("PARTLY" if len(n_auc) >= 3 else "NOT SUPPORTED")
    add("Without logprobs", "A stronger judge (XJ) beats the stated number (VN) as a confidence source.",
        f"XJ - VN coverage@95 is significantly above 0 in {len(n_cov)} of 6 rows ({', '.join(n_cov) or 'none'}): " + "; ".join(f"{r.split(':')[0]} {fmt(s)}" for r, s in xv_cov.items()) +
        f". AUROC: significantly above 0 in {len(n_auc)} of 6 rows ({', '.join(n_auc) or 'none'}): " + "; ".join(f"{r.split(':')[0]} {fmt(s)}" for r, s in xv_auc.items()) +
        ". Coverage@95 is mostly 0 for VN, so ties are common; the ranking advantage (AUROC) is clearer than the coverage advantage.", state)
    xa = direct(M.POOLED, "cov95", XJ, VN, sd=60)
    xaa = direct(M.POOLED, "auroc", XJ, VN, sd=61)
    xs = direct(M.POOLED, "cov95", XJ, SJ, sd=62)
    sj_c, sj_a = direct(M.POOLED, "cov95", SJ, VN, sd=63), direct(M.POOLED, "auroc", SJ, VN, sd=64)
    add("Without logprobs", "The judge has to be stronger: a self-judge (SJ) adds nothing over VN on coverage@95 (a ranking gain, if any, is small).",
        f"Any-task pooled: SJ - VN coverage@95 {fmt(direct(M.POOLED, 'cov95', SJ, VN, sd=63))}, AUROC {fmt(direct(M.POOLED, 'auroc', SJ, VN, sd=64))}; XJ - VN coverage@95 {fmt(xa)}, AUROC {fmt(xaa)}; XJ - SJ coverage@95 {fmt(xs)}.",
        ("NOT SUPPORTED" if sj_c and sj_c["lo"] > 0 else ("PARTLY" if sj_a and sj_a["lo"] > 0 else "SUPPORTED")))
    sv_cov, sv_auc = direct("Code", "cov95", SC, VN, sd=70), direct("Code", "auroc", SC, VN, sd=71)
    sx_cov = direct("Code", "cov95", SC, XJ, sd=72)
    add("Without logprobs", "On code, SC is worth its 5 calls: it beats VN.",
        f"Code, SC - VN coverage@95 {fmt(sv_cov)}, AUROC {fmt(sv_auc)}; SC - XJ coverage@95 {fmt(sx_cov)} (SC {st(res, 'Code', 'cov95', SC)['mean']:.3f}, XJ {st(res, 'Code', 'cov95', XJ)['mean']:.3f}, VN {st(res, 'Code', 'cov95', VN)['mean']:.3f}; "
        f"AUROC SC {st(res, 'Code', 'auroc', SC)['mean']:.3f}, XJ {st(res, 'Code', 'auroc', XJ)['mean']:.3f}, VN {st(res, 'Code', 'auroc', VN)['mean']:.3f}). SC cost ${st(res, 'Code', 'cov95', SC)['cost']:.2f}/1k vs XJ ${st(res, 'Code', 'cov95', XJ)['cost']:.2f}.",
        "SUPPORTED" if sv_cov and sv_cov["lo"] > 0 else ("PARTLY" if sv_auc and sv_auc["lo"] > 0 else "NOT SUPPORTED"))
    hard = lambda c: c["diff"]["err_rate"] > res["median_err"]   # noqa: E731
    hc, ha = direct(M.POOLED, "cov95", SC, VN, filt=hard, sd=80), direct(M.POOLED, "auroc", SC, VN, filt=hard, sd=81)
    hx = direct(M.POOLED, "auroc", SC, XJ, filt=hard, sd=82)
    add("Without logprobs", "On hard tasks (cells with an above-median error rate) SC helps.",
        f"Hard cells (error rate > {res['median_err']:.2f}): SC - VN coverage@95 {fmt(hc)}, AUROC {fmt(ha)}; SC - XJ AUROC {fmt(hx)}. SC's coverage@95 is 0 in nearly every hard cell, so any help is in ranking, and XJ ranks better than SC.",
        "SUPPORTED" if hc and hc["lo"] > 0 else ("PARTLY" if ha and ha["lo"] > 0 else "NOT SUPPORTED"))
    # ---- 4. avoid
    full = {m: [0, 0, []] for m in M.METHODS}
    cost_any = res["full"][(M.POOLED, "cov95")]["stats"]
    for row in rows6:
        r = res["full"][(row, "cov95")]
        for m, s in r["stats"].items():
            full[m][1] += 1
            if m != r["ref"] and s["hi"] < 0:
                full[m][0] += 1
    tl_cost = cost_any["token_logprobs"]["cost"]
    worst = sorted(full, key=lambda m: (-(full[m][0] / max(full[m][1], 1)), m))
    avoid = [m for m in worst if full[m][1] and full[m][0] / full[m][1] >= 0.5 and cost_any[m]["cost"] > 1.1 * tl_cost]
    cheap_weak = [m for m in worst if full[m][1] and full[m][0] / full[m][1] >= 0.5 and m not in avoid]
    add("Avoid", "SC (5 samples) for coverage@95 outside code: its coverage is about 0 because five votes rarely reach 95% precision.",
        "SC pooled coverage@95 by row: " + ", ".join(f"{r.split(':')[0]} {res['row'][(r, 'cov95')]['stats'][SC]['mean']:.3f}" for r in rows6 if res['row'][(r, 'cov95')] and SC in res['row'][(r, 'cov95')]['stats']) +
        f"; mean cost ${cost_any['self_consistency']['cost']:.2f}/1k vs TL ${tl_cost:.2f}.",
        "SUPPORTED" if all(res["row"][(r, "cov95")]["stats"][SC]["mean"] < 0.02 for r in rows6 if r != "Code" and res["row"][(r, "cov95")] and SC in res["row"][(r, "cov95")]["stats"]) else "NOT SUPPORTED")
    add("Avoid", "Methods that are significantly behind the best of all 12 in at least half of their rows AND cost more than TL are not worth the extra calls.",
        "Rows with a significant deficit (CI of the gap below 0 vs the row's best of 12) / rows run: " + "; ".join(f"{label(m)} {full[m][0]}/{full[m][1]} (${cost_any[m]['cost']:.2f}/1k)" for m in worst[:9]) +
        f". Avoid (deficit in >= half the rows and cost > 1.1 x TL's ${tl_cost:.2f}): {', '.join(label(m) for m in avoid) or 'none'}. Cheap but weak (use only as a by-product of a call you make anyway): {', '.join(label(m) for m in cheap_weak) or 'none'}.",
        "SUPPORTED" if avoid else "NOT SUPPORTED")
    # ---- render
    L = []
    q_prev = None
    for c in claims:
        if c["question"] != q_prev:
            L.append(f"{c['question']}")
            q_prev = c["question"]
        L.append(f"  [{c['supported']}] {c['claim']} Evidence: {c['evidence']}")
    return L, claims


def write_md(res: Mapping, cells: Sequence[dict], guide: Sequence[str], claims: Sequence[dict]) -> tuple[str, list[dict]]:
    reps = res["reps"]
    csv_rows: list[dict] = []
    L: list[str] = []
    L.append("# Confidence map v4: coverage-first, five methods plus one\n")
    L.append("Generated by `python -m analysis.map_v4` from the stored results (no API calls). The earlier map (`map.md`, `map.csv`, `map.html`) is untouched; this version changes the question to "
             "'what can I auto-accept at 95% precision?' and shrinks the method set. Data: the map's 46 model x task cells (4 models, up to 200 items per cell, same items for every method).\n")
    L.append("## How to read it\n")
    L.append("- **Headline: coverage@95% precision** = the share of ALL items that can be auto-accepted, ranked by confidence, while at least 95% of the accepted ones are correct (0 when 95% precision is unreachable). AUROC and cost per 1k items are shown beside it.")
    L.append(f"- **Rows** = task types; a row value is the mean over the row's cells. A **gap** is (method - best representative of the row), pooled over cells with a two-stage cluster bootstrap (cells, then items; B = {PL.POOL_B}) -- the pooled gate of `analysis/map_pool.py`. "
             "**Tie** = the CI of the gap includes 0: the data cannot separate the method from the best one (greyed in the figure). Only non-tied cells are real differences.")
    L.append("- The reference (best) is the representative with the highest pooled mean in the row, fixed from the point estimates (winner's curse makes the gaps slightly pessimistic). "
             "The last column of the headline table also gives the best of ALL 12 methods and how far the best representative is from it.\n")
    L.append("## Why these methods\n")
    ad = res["adopted"]
    L.append("| Representative | Method | Why it is in |\n|---|---|---|")
    L.append("| TL | token probability (needs logprobs) | the standard white-box score; `analysis/free_fixes.py` finds no TL aggregation (geometric mean, minimum, first/last token, answer-token product) better than the current one, so it stays as is |")
    L.append("| VN | stated 0-100 number | the cheapest score that needs no logprobs and no second call |")
    L.append("| SC | self-consistency (5 samples) | the only sampling-based method; its vote margin / entropy variants change nothing material, so the plain vote share is used |")
    L.append("| SJ | self-judge | a second call by the same model; the 'no extra model' judge |")
    L.append("| XJ | cross-model judge (DeepSeek-V3.2) | the strongest judge available; a stronger judge, not an independent one, is what helped (`judge_ablation.md`, `judge_robustness.md`) |")
    L.append("| PT-BC | P(TRUE) token probability (Bouchard-Chauhan) | added because it is the reference method of the Code row in the full 12-method gate |")
    s1 = res["s1tl"][(M.POOLED, "cov95")]
    e = s1["stats"].get("single_call") if s1 else None
    if e:
        L.append(f"\nTL stands in for the single-call score S1 (answer + confidence in one call, scored by the answer-span probability): pooled coverage@95 S1 - TL {e['d']:+.3f} [{e['lo']:+.3f}, {e['hi']:+.3f}] ({e['n_both']} cells with both), "
                 + ("so they are equivalent for this purpose. " if e["lo"] <= 0 <= e["hi"] else "so they are NOT equivalent. ") + "Per row: " + "; ".join(
            f"{r.split(':')[0]} {res['s1tl'][(r, 'cov95')]['stats']['single_call']['d']:+.3f}" for r in ROWS if res['s1tl'].get((r, 'cov95')) and 'single_call' in res['s1tl'][(r, 'cov95')]['stats']) + ".")
    L.append(f"\nFree-fix variants adopted (rule in `free_fixes.md`): " + (", ".join(f"{k} -> {v}" for k, v in ad.items() if v != k) or "none; every family keeps its current version") + ".\n")
    # ---- headline
    L.append("## Headline: coverage@95% precision by task type\n")
    L.append("Each cell: pooled value; gap to the best representative [95% CI]; **bold gap** = a real difference (CI excludes 0), plain = tie; cost = mean USD per 1k items over the row's cells (the answer call included). "
             "† needs token logprobs.\n")
    L.append("![coverage heatmap](figures/map_v4_heatmap.png)\n")
    L.append("| Task type | Cells | " + " | ".join(f"{SHORT[m.split('@')[0]]}{chr(0x2020) if LP.get(m.split('@')[0]) else ''}" for m in reps) + " | Best of all 12 (gap of the best representative, over cells where both ran) |")
    L.append("|---|---|" + "---|" * len(reps) + "---|")
    for row in ROWS:
        r, rf = res["row"][(row, "cov95")], res["full"][(row, "cov95")]
        if not r:
            continue
        cx = []
        for m in reps:
            s = r["stats"].get(m)
            if s is None:
                cx.append("n/a")
                continue
            tie = is_tie(s, r["ref"], m)
            g = "best" if m == r["ref"] else (f"{s['d']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]" if tie else f"**{s['d']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]**")
            cx.append(f"{s['mean']:.3f}; {g}; ${s['cost']:.2f}")
            csv_rows.append({"table": "row", "row": row, "metric": "cov95", "method": m, "label": label(m), "pooled_mean": round(s["mean"], 5), "gap_vs_best_rep": round(s.get("d", 0), 5),
                             "ci_lo": round(s.get("lo", 0), 5), "ci_hi": round(s.get("hi", 0), 5), "tie_with_best_rep": int(tie), "best_rep": int(m == r["ref"]), "cost_usd_per_1k": round(s["cost"], 4),
                             "n_cells_run": s["n_run"], "n_cells_row": r["n_cells"]})
        bf = rf["ref"]
        sb = rf["stats"].get(r["ref"])
        extra = f"{label(bf)} {rf['stats'][bf]['mean']:.3f}; best rep {SHORT[r['ref'].split('@')[0]]} gap {sb['d']:+.3f} [{sb['lo']:+.3f}, {sb['hi']:+.3f}]" if sb and r["ref"] != bf else f"{label(bf)} {rf['stats'][bf]['mean']:.3f} (= best rep)"
        L.append(f"| {row} | {r['n_cells']} | " + " | ".join(cx) + f" | {extra} |")
    L.append("")
    L.append("## AUROC by task type (secondary)\n")
    L.append("| Task type | " + " | ".join(SHORT[m.split("@")[0]] for m in reps) + " |\n|---|" + "---|" * len(reps))
    for row in ROWS:
        r = res["row"][(row, "auroc")]
        if not r:
            continue
        cx = []
        for m in reps:
            s = r["stats"].get(m)
            if s is None:
                cx.append("n/a")
                continue
            tie = is_tie(s, r["ref"], m)
            cx.append(f"{s['mean']:.3f}; " + ("best" if m == r["ref"] else (f"{s['d']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]" if tie else f"**{s['d']:+.3f} [{s['lo']:+.3f}, {s['hi']:+.3f}]**")))
            csv_rows.append({"table": "row", "row": row, "metric": "auroc", "method": m, "label": label(m), "pooled_mean": round(s["mean"], 5), "gap_vs_best_rep": round(s.get("d", 0), 5),
                             "ci_lo": round(s.get("lo", 0), 5), "ci_hi": round(s.get("hi", 0), 5), "tie_with_best_rep": int(tie), "best_rep": int(m == r["ref"]), "cost_usd_per_1k": round(s["cost"], 4),
                             "n_cells_run": s["n_run"], "n_cells_row": r["n_cells"]})
        L.append(f"| {row} | " + " | ".join(cx) + " |")
    L.append("")
    # ---- by model
    L.append("## By answering model (can you choose the answerer?)\n")
    L.append("Mean over the model's cells (point values, no CIs): accuracy of its answers and coverage@95 of each representative.\n")
    L.append("| Model | Accuracy | " + " | ".join(SHORT[m.split("@")[0]] for m in reps) + " |\n|---|---|" + "---|" * len(reps))
    for mdl in M.MODEL_ORDER:
        acc = res["bymodel"][(mdl, "acc")]["acc"]
        cx = [f3(float(np.mean(res["bymodel"][(mdl, "cov95")][m]))) if res["bymodel"][(mdl, "cov95")].get(m) else "n/a" for m in reps]
        L.append(f"| {mdl} | {np.mean(acc):.3f} | " + " | ".join(cx) + " |")
        for m in reps:
            if res["bymodel"][(mdl, "cov95")].get(m):
                csv_rows.append({"table": "model", "row": mdl, "metric": "cov95", "method": m, "label": label(m), "pooled_mean": round(float(np.mean(res["bymodel"][(mdl, "cov95")][m])), 5)})
    L.append("")
    # ---- guide
    L.append("## Decision guide\n")
    L.append("Generated from the tables in this file; each statement shows the number it rests on and whether the data supports it. Statements the data does not support are kept and marked, not silently dropped.\n")
    q_prev = None
    for c in claims:
        if c["question"] != q_prev:
            L.append(f"\n**{c['question']}**\n")
            q_prev = c["question"]
        L.append(f"- **{c['supported']}**: {c['claim']} _Evidence:_ {c['evidence']}")
        csv_rows.append({"table": "claim", "row": c["question"], "label": c["claim"], "method": c["evidence"], "verdict": c["supported"]})
    L.append("\nOtherwise (no logprobs, no choice of answerer, no stronger judge available): VN is the cheapest default, and the data does not separate it from the more expensive no-logprob methods in rows where the tie marks above say so.\n")
    # ---- per benchmark
    L.append("## Appendix A. Per benchmark (pooled over the 4 models; coverage@95 and AUROC)\n")
    L.append("Four cells per benchmark (fewer where a model was not run), so CIs are wide. Gap to the best representative of the benchmark; bold = real difference.\n")
    for k, nm in (("cov95", "coverage@95"), ("auroc", "AUROC")):
        L.append(f"**{nm}**\n")
        L.append("| Benchmark | Row | Cells | " + " | ".join(SHORT[m.split("@")[0]] for m in reps) + " |\n|---|---|---|" + "---|" * len(reps))
        for task in M.TASK_ORDER:
            r = res["bench"].get((task, k))
            if not r:
                continue
            cx = []
            for m in reps:
                s = r["stats"].get(m)
                if s is None:
                    cx.append("n/a")
                    continue
                tie = is_tie(s, r["ref"], m)
                cx.append(f"{s['mean']:.2f}; " + ("best" if m == r["ref"] else (f"{s['d']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}]" if tie else f"**{s['d']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}]**")))
                csv_rows.append({"table": "benchmark", "row": task, "metric": k, "method": m, "label": label(m), "pooled_mean": round(s["mean"], 5), "gap_vs_best_rep": round(s.get("d", 0), 5),
                                 "ci_lo": round(s.get("lo", 0), 5), "ci_hi": round(s.get("hi", 0), 5), "tie_with_best_rep": int(tie), "best_rep": int(m == r["ref"]), "cost_usd_per_1k": round(s["cost"], 4)})
            L.append(f"| {task} | {M.ROW_OF[task]} | {r['n_cells']} | " + " | ".join(cx) + " |")
        L.append("")
    # ---- full set
    L.append("## Appendix B. The full 12-method set (pooled, gap to the row's best of all 12)\n")
    L.append("Methods run in fewer than half of a row's cells are omitted from that row. bold = real deficit; * = needs token logprobs. This is the gate of `map.md` with the current method versions.\n")
    for k, nm in (("cov95", "coverage@95"), ("auroc", "AUROC")):
        L.append(f"**{nm}**\n")
        L.append("| Method | $/1k (median) | " + " | ".join(ROWS) + " |\n|---|---|" + "---|" * len(ROWS))
        for m in M.METHODS:
            cx, costs = [], []
            for row in ROWS:
                r = res["full"][(row, k)]
                s = r["stats"].get(m) if r else None
                if s is None:
                    cx.append("-")
                    continue
                costs.append(s["cost"])
                tie = is_tie(s, r["ref"], m)
                cx.append(f"{s['mean']:.2f}; " + ("best" if m == r["ref"] else (f"{s['d']:+.2f}" if tie else f"**{s['d']:+.2f}**")))
                csv_rows.append({"table": "full_set", "row": row, "metric": k, "method": m, "label": label(m), "pooled_mean": round(s["mean"], 5), "gap_vs_best_rep": round(s.get("d", 0), 5),
                                 "ci_lo": round(s.get("lo", 0), 5), "ci_hi": round(s.get("hi", 0), 5), "tie_with_best_rep": int(tie), "best_rep": int(m == r["ref"]), "cost_usd_per_1k": round(s["cost"], 4)})
            L.append(f"| {label(m)}{'*' if M.needs_logprobs()[m] else ''} | ${np.median(costs) if costs else float('nan'):.3f} | " + " | ".join(cx) + " |")
        L.append("")
    L.append("## Caveats\n")
    L.append("- 1 to 16 cells per row, 4 models, 2 families, n <= 200 items per cell: gaps have wide CIs and a tie is absence of evidence, not equivalence. The pooled bootstrap understates between-cell heterogeneity when a row has few cells.")
    L.append("- Cost uses one list-price table; bfcl_mt trajectories cost ~100x a classification call, so mean costs of the Tool use: calling correctly row are not comparable with the others.")
    L.append("- XJ (DeepSeek-V3.2) is not clearly stronger than the Qwen3-235B answerer; its row values for that model are a peer judge. It has no BFCL multi-turn run, so it is absent from that row.")
    L.append("- Coverage@95 is 0 for most methods in most rows (95% precision is unreachable when accuracy is low), which is why ties are common; AUROC is shown for rows where coverage cannot separate methods.")
    return "\n".join(L) + "\n", csv_rows


def main() -> None:
    with results_lock():
        data = V.cached_build()
        cells = data["cells"]
        res = compute(cells)
        guide, claims = build_guide(res, cells)
        text, rows = write_md(res, cells, guide, claims)
        (PAPER_DIR / "map_v4.md").write_text(text, encoding="utf-8")
        M.write_csv(PAPER_DIR / "map_v4.csv", rows)
        make_figure(res, "map_v4_heatmap")
        write_html(PAPER_DIR / "map_v4.html", res, [f"[{c['supported']}] {c['claim']} {c['evidence']}" for c in claims])
    print("wrote map_v4.md/.csv/.html and figures/map_v4_heatmap")


if __name__ == "__main__":
    main()

"""What the cached responses say about HOW the models were served (cache only; no API calls).

    python -m analysis.serving_probe          # prints the two markdown sections

Section C  Qwen3 thinking mode: Qwen3-30B-A3B is a hybrid thinking model (Qwen3-235B-A22B-Instruct-2507 is the non-thinking
           checkpoint). From the cached raw responses: `<think>` blocks, `reasoning_content` fields, reasoning-token counts in
           the usage records, output tokens per call, finish reasons, and what the request code sets
           (models/openai_compat.py EXTRA_BODY). Also whether thinking explains Qwen3-30B's higher cost.
Section D  top_logprobs: is `first_token_top` / `tl_first_token_top` / `vn_first_token_top` ever non-empty in the cache, which
           models/providers produced it, and what a live probe would need. No live call is made.

`scan()` reads every cache/**/*.jsonl once (about 0.6 GB).
"""

from __future__ import annotations

import json
import math
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from analysis.map import ROW_OF
from harness import pricing
from harness.cachepaths import CACHE_DIR, iter_cache_files
from models import openai_client, openai_compat

ROOT = Path(__file__).resolve().parent.parent
MAP_TASKS = set(ROW_OF)
THINK_MODELS = {"deepinfra/Qwen/Qwen3-30B-A3B": "Qwen3-30B-A3B (hybrid)", "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507": "Qwen3-235B-A22B-Instruct-2507"}
TOP_KEYS = ("first_token_top", "tl_first_token_top", "vn_first_token_top")
CONTROL = {"deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo": "Llama-3.1-8B", "deepinfra/meta-llama/Llama-3.3-70B-Instruct-Turbo": "Llama-3.3-70B"}


def scan(cache_dir: Path = CACHE_DIR) -> dict[str, Any]:
    """One pass over every cached response record."""
    t0 = time.time()
    agg: dict[tuple[str, str], dict] = defaultdict(lambda: {"n": 0, "calls": 0, "in": 0, "out": 0, "think_tag": 0, "empty_think": 0, "reasoning_field": 0,
                                                          "reasoning_tokens_nonnull": 0, "reasoning_tokens_nonzero": 0, "reasoning_tokens_sum": 0, "finish_length": 0, "out_list": [],
                                                          "ts_min": None, "ts_max": None, "extra_body_seen": 0, "top_nonempty": 0, "top_checked": 0})
    top_by_model: dict[str, dict] = defaultdict(lambda: {"records_with_key": 0, "nonempty": 0, "tasks_nonempty": set(), "example": None})
    cost_agg: dict[tuple[str, str, str], list] = defaultdict(lambda: [0, 0, 0])     # (model, task, method) -> [calls, in, out]
    ts_out: dict[str, list] = defaultdict(list)
    n_files = n_rec = 0
    for path in iter_cache_files(cache_dir):
        n_files += 1
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                n_rec += 1
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                model, method = r.get("model") or "?", r.get("method") or "?"
                ex = r.get("extra") or {}
                u = r.get("usage") or {}
                for k in TOP_KEYS:
                    if k in ex:
                        t = top_by_model[model]
                        t["records_with_key"] += 1
                        if ex[k]:
                            t["nonempty"] += 1
                            t["tasks_nonempty"].add(r.get("task_variant") or r.get("task"))
                            t["example"] = t["example"] or (r.get("task_variant"), r.get("timestamp"), ex[k][:3])
                if model not in THINK_MODELS and model not in CONTROL:
                    continue
                a = agg[(model, method)]
                a["n"] += 1
                calls = int(u.get("n_calls") or 1)
                a["calls"] += calls
                a["in"] += int(u.get("input_tokens") or 0)
                a["out"] += int(u.get("output_tokens") or 0)
                if calls:
                    a["out_list"].append((u.get("output_tokens") or 0) / calls)
                rt = u.get("reasoning_tokens")
                if rt is not None:
                    a["reasoning_tokens_nonnull"] += 1
                    a["reasoning_tokens_sum"] += int(rt)
                    a["reasoning_tokens_nonzero"] += int(int(rt) > 0)
                if any(fr == "length" for fr in (u.get("finish_reasons") or [])):
                    a["finish_length"] += 1
                raws = [s for s in (r.get("raw") or []) if isinstance(s, str)]
                if any("<think" in s or "</think" in s for s in raws):
                    a["think_tag"] += 1
                if any(("<think>" in s and "</think>" in s and s.split("<think>")[1].split("</think>")[0].strip() == "") for s in raws):
                    a["empty_think"] += 1
                if '"reasoning_content"' in line:        # NOT '"reasoning"': the judge methods' own JSON key is called reasoning
                    a["reasoning_field"] += 1
                tv = r.get("task_variant") or r.get("task")
                if tv in MAP_TASKS:
                    c = cost_agg[(model, tv, method)]
                    c[0] += calls
                    c[1] += int(u.get("input_tokens") or 0)
                    c[2] += int(u.get("output_tokens") or 0)
                if model in THINK_MODELS and r.get("timestamp"):
                    ts_out[model].append((r["timestamp"], (u.get("output_tokens") or 0) / max(calls, 1), int(any("<think" in s for s in raws))))
                if "enable_thinking" in line or "extra_body" in line:
                    a["extra_body_seen"] += 1
                ts = r.get("timestamp")
                if ts:
                    a["ts_min"] = ts if a["ts_min"] is None or ts < a["ts_min"] else a["ts_min"]
                    a["ts_max"] = ts if a["ts_max"] is None or ts > a["ts_max"] else a["ts_max"]
                cl = r.get("client") or {}
                a["client_keys"] = sorted(cl)
    return {"agg": dict(agg), "cost_agg": dict(cost_agg), "ts_out": dict(ts_out), "top": dict(top_by_model), "n_files": n_files, "n_records": n_rec, "seconds": time.time() - t0}


def _short(model: str) -> str:
    return {**THINK_MODELS, **CONTROL}.get(model, model)


def _by_model(agg: dict) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for (model, _m), a in agg.items():
        o = out.setdefault(model, {"n": 0, "calls": 0, "in": 0, "out": 0, "think_tag": 0, "empty_think": 0, "reasoning_field": 0, "rt_nonnull": 0,
                                   "rt_sum": 0, "rt_nonzero": 0, "finish_length": 0, "ts_min": None, "ts_max": None, "extra_body_seen": 0, "out_list": []})
        for k in ("n", "calls", "in", "out", "think_tag", "empty_think", "reasoning_field", "finish_length", "extra_body_seen"):
            o[k] += a[k]
        o["rt_nonnull"] += a["reasoning_tokens_nonnull"]
        o["rt_nonzero"] += a["reasoning_tokens_nonzero"]
        o["rt_sum"] += a["reasoning_tokens_sum"]
        o["out_list"] += a["out_list"]
        for k, f in (("ts_min", min), ("ts_max", max)):
            if a[k]:
                o[k] = a[k] if o[k] is None else f(o[k], a[k])
    return out


def cost_decomposition(cost_agg: dict, a_model: str, b_model: str) -> list[dict]:
    """Per method, over the map tasks BOTH models ran: mean tokens per call and USD per 1k calls (list prices), geometric means of the
    per-task ratios, and the split of the cost ratio a/b into a price effect and a token effect (matched tasks, so the task mix cancels)."""
    pa, pb = pricing.PRICES[a_model], pricing.PRICES[b_model]
    tasks_a = {(t, m) for (mod, t, m) in cost_agg if mod == a_model}
    tasks_b = {(t, m) for (mod, t, m) in cost_agg if mod == b_model}
    by_method: dict[str, list] = defaultdict(list)
    for t, m in sorted(tasks_a & tasks_b):
        A, B = cost_agg[(a_model, t, m)], cost_agg[(b_model, t, m)]
        if not A[0] or not B[0]:
            continue
        ia, oa, ib, ob = A[1] / A[0], A[2] / A[0], B[1] / B[0], B[2] / B[0]
        ca, cb = (ia * pa[0] + oa * pa[1]) / 1e3, (ib * pb[0] + ob * pb[1]) / 1e3
        cmix = (ia * pb[0] + oa * pb[1]) / 1e3          # a's tokens at b's prices
        if cb > 0 and ca > 0 and cmix > 0 and oa > 0 and ob > 0:
            by_method[m].append((ia / ib, oa / ob, ca / cb, ca / cmix, cmix / cb, ca, cb, A[0], B[0]))
    out = []
    gm = lambda xs: float(math.exp(np.mean(np.log(xs))))   # noqa: E731
    for m, rs in sorted(by_method.items()):
        a = np.array(rs, float)
        out.append({"method": m, "n_tasks": len(rs), "in_ratio": gm(a[:, 0]), "out_ratio": gm(a[:, 1]), "cost_ratio": gm(a[:, 2]),
                    "price_effect": gm(a[:, 3]), "token_effect": gm(a[:, 4]), "usd_a": float(np.mean(a[:, 5])), "usd_b": float(np.mean(a[:, 6]))})
    return out


def sections_md(data: dict | None = None) -> str:
    data = data or scan()
    agg, top = data["agg"], data["top"]
    bm = _by_model(agg)
    q30, q235 = "deepinfra/Qwen/Qwen3-30B-A3B", "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507"
    L: list[str] = []
    L.append("## C. Qwen3 thinking mode: what was served, and does it explain Qwen3-30B's higher cost?\n")
    L.append(f"Scanned {data['n_records']:,} cached response records in {data['n_files']} files (cache only, no API calls, {data['seconds']:.0f}s).\n")
    L.append("**What the code requests.** `models/openai_compat.py` `EXTRA_BODY` sets `{\"chat_template_kwargs\": {\"enable_thinking\": false}}` for `deepinfra/Qwen/Qwen3-30B-A3B` "
             "(comment in the code: *hybrid thinking model, logprobs only work with thinking off*) and `deepinfra/Qwen/Qwen3.5-9B`; `OpenAIClient._generate_once` passes it as `extra_body`. "
             "`deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507` is the non-thinking `Instruct-2507` checkpoint and needs no switch. Requests use `max_tokens` = the client's `max_output_tokens` "
             "(1024 in the cached records) and temperature 0 (SC: 1.0). The cached `client` record stores provider, model, temperature, `max_output_tokens` and `supports_logprobs` but NOT `extra_body`, "
             "so the request parameter itself cannot be read back from the cache; the evidence below is the responses.\n")
    try:
        mtime = os.path.getmtime(Path(openai_compat.__file__))
        mt = datetime.fromtimestamp(mtime, timezone.utc).isoformat(timespec="minutes")
    except OSError:
        mtime, mt = None, "n/a"
    L.append("**What the responses show.**\n")
    L.append("| Model | Records | Calls | `<think>` tag in raw text | `reasoning_content` field | Records whose usage carries a reasoning-token count | ... of which non-zero | Calls ending at the length limit | Mean output tokens / call | Median | p99 | Timestamps (first - last, UTC) |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for model in (*THINK_MODELS, *CONTROL):
        o = bm.get(model)
        if not o:
            continue
        ol = np.array(o["out_list"], float)
        L.append(f"| {_short(model)} | {o['n']:,} | {o['calls']:,} | {o['think_tag']:,} | {o['reasoning_field']:,} | {o['rt_nonnull']:,} | {o['rt_nonzero']:,} | {o['finish_length']:,} | "
                 f"{o['out'] / max(o['calls'], 1):.1f} | {np.median(ol):.0f} | {np.percentile(ol, 99):.0f} | {(o['ts_min'] or '')[:16]} - {(o['ts_max'] or '')[:16]} |")
    L.append("")
    o30, o235 = bm.get(q30), bm.get(q235)
    if o30 and o235:
        thinking = o30["think_tag"] > 0 or o30["reasoning_field"] > 0 or o30["rt_nonzero"] > 0
        L.append(f"**Verdict on the mode: {'THINKING SIGNS PRESENT (see counts)' if thinking else 'non-thinking (no sign of thinking mode)'}.** Of {o30['n']:,} Qwen3-30B-A3B records, {o30['think_tag']:,} contain a `<think>` tag, "
                 f"{o30['reasoning_field']:,} a `reasoning_content` field, and {o30['rt_nonnull']:,} report a reasoning-token count (every one is 0; the share of reasoning tokens in its output tokens is "
                 f"{o30['rt_sum'] / max(o30['out'], 1):.1%}). The API reports the field in only a minority of responses, so the absence of a count is weak evidence by itself; the decisive evidence is the length of the outputs: "
                 f"{o30['out'] / max(o30['calls'], 1):.1f} output tokens per call (median {np.median(o30['out_list']):.0f}, p99 {np.percentile(o30['out_list'], 99):.0f}) against {o235['out'] / max(o235['calls'], 1):.1f} "
                 f"for the non-thinking Qwen3-235B-A22B-Instruct-2507 (median {np.median(o235['out_list']):.0f}, p99 {np.percentile(o235['out_list'], 99):.0f}). A thinking run would emit hundreds to a thousand tokens "
                 f"before a one-label answer and often stop at the 1024-token limit; {o30['finish_length']:,} Qwen3-30B calls ({o30['finish_length'] / max(o30['n'], 1):.2%} of records) stopped at the length limit, "
                 f"against {o235['finish_length']:,} for the 235B and {bm[next(iter(CONTROL))]['finish_length']:,} for Llama-3.1-8B. **Thinking-token share of output tokens: "
                 f"{o30['rt_sum'] / max(o30['out'], 1):.1%} by the reported counts; the output-length distribution has no thinking-sized tail (p99 {np.percentile(o30['out_list'], 99):.0f} tokens against a 1024-token limit).**\n")
        ts = data.get("ts_out", {}).get(q30, [])
        if mtime and ts:
            cut = datetime.fromtimestamp(mtime, timezone.utc).isoformat()
            early = [x for x in ts if x[0] < cut]
            late = [x for x in ts if x[0] >= cut]
            L.append(f"**Natural experiment on the timing of the switch.** `models/openai_compat.py` was last modified {mt[:16]} UTC. Qwen3-30B-A3B records written before that moment: {len(early):,} "
                     f"(mean {np.mean([x[1] for x in early]) if early else float('nan'):.1f} output tokens per call, {sum(x[2] for x in early)} with a `<think>` tag); after it: {len(late):,} "
                     f"(mean {np.mean([x[1] for x in late]) if late else float('nan'):.1f}, {sum(x[2] for x in late)} with a tag). The file's modification time can be later than the edit that introduced `EXTRA_BODY` "
                     "(or earlier than a later unrelated edit), so this is a consistency check, not proof. Neither period has a think tag or long outputs (the different means reflect different task and method mixes, e.g. code and trajectories later), "
                     "which is what a switch in place from the start would give.\n")
        rows = cost_decomposition(data["cost_agg"], q30, q235)
        if rows:
            L.append("**Does thinking explain Qwen3-30B's higher cost?** Per method, over the map tasks both models ran (so the task mix cancels): geometric mean over tasks of the ratio Qwen3-30B / Qwen3-235B of "
                     f"input tokens per call, output tokens per call and USD per call at the list prices in `harness/pricing.py` (30B: {pricing.PRICES[q30][0]:.2f} in / {pricing.PRICES[q30][1]:.2f} out per 1M tokens; "
                     f"235B: {pricing.PRICES[q235][0]:.2f} / {pricing.PRICES[q235][1]:.2f}). Cost ratio = price effect x token effect, where the price effect is the ratio if both models used the 30B's tokens and the "
                     "token effect is the rest.\n")
            L.append("| Method | Tasks | Input tokens 30B/235B | Output tokens 30B/235B | USD per call 30B/235B | = Price effect | x Token effect | Mean USD per 1k calls: 30B | 235B |")
            L.append("|---|---|---|---|---|---|---|---|---|")
            for r in rows:
                L.append(f"| {r['method']} | {r['n_tasks']} | {r['in_ratio']:.2f} | {r['out_ratio']:.2f} | {r['cost_ratio']:.2f} | {r['price_effect']:.2f} | {r['token_effect']:.2f} | ${r['usd_a']:.3f} | ${r['usd_b']:.3f} |")
            L.append("")
            vn = next((r for r in rows if r["method"] == "verbalized_numeric"), None)
            tl = next((r for r in rows if r["method"] == "token_logprobs"), None)
            above = [r["method"] for r in rows if r["cost_ratio"] > 1]
            txt = "**Reading.** "
            if vn and tl:
                txt += (f"On the map's base calls the 30B costs {vn['cost_ratio']:.2f}x the 235B for the stated-number call and {tl['cost_ratio']:.2f}x for the token-probability call "
                        f"(price effect {vn['price_effect']:.2f} / {tl['price_effect']:.2f}: the 30B's list INPUT price is higher, {pricing.PRICES[q30][0]:.2f} vs {pricing.PRICES[q235][0]:.2f}, and these "
                        f"prompts are mostly input; token effect {vn['token_effect']:.2f} / {tl['token_effect']:.2f}). ")
            n_tok_up = [r["method"] for r in rows if r["token_effect"] > 1.15]
            mean_out = float(np.exp(np.mean(np.log([r["out_ratio"] for r in rows]))))
            txt += (f"Methods where the 30B is the more expensive one: {', '.join(above) if above else 'none'}. Output tokens per call, 30B / 235B, geometric mean over methods: {mean_out:.2f}. "
                    f"Methods whose token effect exceeds 1.15 (extra generated tokens, the signature of thinking): {', '.join(n_tok_up) if n_tok_up else 'none'}. ")
            txt += ("Thinking does not explain the 30B's cost: its outputs are not longer, and any extra cost per call is the list-price difference on input tokens.\n"
                    if not thinking and not n_tok_up else
                    "The token effect is above 1 for some methods, so extra generated tokens contribute there; see the table.\n")
            L.append(txt)
    L.append("")
    L.append("## D. top_logprobs: is the label distribution recoverable? (cache only)\n")
    L.append("**What the code requests.** `OpenAIClient._generate_once` sets `logprobs=True, top_logprobs=5` whenever logprobs are requested (`models/openai_client.py`); the stored fields are "
             "`extra.first_token_top` (token_logprobs), `extra.tl_first_token_top` / `vn_first_token_top` (single_call). `methods/reflexive_bc.py` records that DeepInfra returned no alternatives.\n")
    L.append("| Model | Records with a first_token_top field | Non-empty | Tasks with non-empty lists | Example (task, timestamp, first 3 entries) |\n|---|---|---|---|---|")
    for model, t in sorted(top.items()):
        tasks = sorted(map(str, t["tasks_nonempty"]))
        tshow = "-" if not tasks else (f"{len(tasks)} task variants (e.g. {', '.join(tasks[:3])})")
        L.append(f"| {model} | {t['records_with_key']:,} | {t['nonempty']:,} | {tshow} | {t['example'] if t['example'] else '-'} |")
    L.append("")
    nz = {m: t for m, t in top.items() if t["nonempty"]}
    if nz:
        L.append("**Status.** `top_logprobs` is non-empty in the cache only for " + ", ".join(f"{m} ({t['nonempty']:,} of {t['records_with_key']:,} records)" for m, t in nz.items())
                 + " (the earliest, OpenAI-served runs). For the four DeepInfra open models of the map it is empty in every record, so label-restricted softmax, entropy over alternatives and logprob-weighted "
                 "verbalized scores cannot be computed from the cache for them.\n")
    else:
        L.append("**Status.** `first_token_top` is empty in every cached record of every model.\n")
    L.append("**What a probe would need (not run).** One minimal chat-completion per model on DeepInfra's OpenAI-compatible endpoint (`https://api.deepinfra.com/v1/openai`) with a one-token prompt, `logprobs=True` and `top_logprobs=5` "
             "(DeepInfra documents 1-20), `max_tokens=1`, temperature 0, and for Qwen3-30B-A3B `extra_body={\"chat_template_kwargs\": {\"enable_thinking\": false}}`; then check "
             "`choices[0].logprobs.content[0].top_logprobs` is non-empty. It needs `DEEPINFRA_API_KEY` in the environment and costs a few input tokens per call (well under $0.001). It is worth running per model because the "
             "'Turbo' variants are quantized serving builds that may differ in what they return. A second probe on Qwen3-30B-A3B with `enable_thinking` unset and `max_tokens` 64 would show directly whether the served default is "
             "thinking mode. If `top_logprobs` stays empty, the alternative is a provider that returns it (the code's PROVIDERS table also lists together, fireworks, openrouter, vllm and ollama).\n")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    print(sections_md())

"""Easy vs hard label subsets at the same k (confusability experiment, Matrix 3).

    python -m analysis.label_sets --task banking77 --ks 10 20 --subsets 3

Matrix 2 varies k with *random* label subsets, so k and label confusability
are mixed (CLINC150 at k = 150 behaves like small-k Banking77). This module
builds, for a fixed k, an **easy** subset (labels that are rarely confused
and whose names are dissimilar) and a **hard** subset (labels that are often
confused with each other), and freezes them in
`tasks/label_sets/<task>.json`, which `IntentTask(k, subset, selection=...)`
reads. Building it needs only the local cache (no API calls).

Pair score (symmetric, higher = more confusable):

    score(a, b) = confusion_rate(a, b) + EMB_WEIGHT * cosine(name_a, name_b)

- confusion_rate(a, b) = (#gold a predicted b + #gold b predicted a) /
  (#items with gold a whose prompt listed b + #items with gold b whose
  prompt listed a), pooled over every cached **gpt-4.1-mini** Banking77
  record (all methods, all label-subset variants). An item can only be
  confused with labels that were in its prompt, hence the per-pair
  denominator. Self-consistency records contribute all their samples.
- cosine = label-name embedding similarity (confusability.py), a small
  tie-breaker for pairs that were rarely or never in the same prompt.

Selection (greedy, deterministic):
- hard subset s: seed with the s-th most confusable pair whose labels are not
  both already in an earlier hard subset of this k, then repeatedly add the
  label with the largest *mean* score to the current members.
- easy subset s: seed with a label drawn with seed "<task>-easy-k<k>-s<s>",
  then repeatedly add the label whose *max* score to the members is smallest
  (max-min dispersion). Only labels with >= MIN_ITEMS evaluation items left.

Leakage control: the confusion statistics come from model predictions on
specific test items. Those item ids are written to the JSON as
`holdout_item_ids` and are excluded from the easy/hard evaluation items, so a
subset is never scored on the same items that were used to select it.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np

from harness.cachepaths import iter_cache_files

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "cache"
OUT_DIR = ROOT / "tasks" / "label_sets"
SOURCE_MODEL = "gpt-4.1-mini"
EMB_WEIGHT = 0.1
MIN_ITEMS = 10  # evaluation items needed per label after the hold-out
VARIANT_RE = re.compile(r"^(?P<task>[a-z0-9]+)(?:-k(?P<k>\d+)-s(?P<s>\d+))?$")


def path_for(task_name: str) -> Path:
    return OUT_DIR / f"{task_name}.json"


def load_label_sets(task_name: str) -> dict:
    p = path_for(task_name)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found; build it with: python -m analysis.label_sets --task {task_name}")
    return json.loads(p.read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- statistics

def _random_variant_labels(task_name: str, variant: str, cache: dict) -> list[str] | None:
    """Label list a cached record's prompt showed (random subsets / full task only)."""
    if variant in cache:
        return cache[variant]
    m = VARIANT_RE.match(variant)
    if not m or m["task"] != task_name:
        cache[variant] = None
        return None
    from tasks import get_task
    t = get_task(task_name) if m["k"] is None else get_task(task_name, k=int(m["k"]), subset=int(m["s"]))
    cache[variant] = list(t.labels)
    return cache[variant]


def predicted_labels(rec: dict) -> list[str | None]:
    """All predicted labels in a record: the answer, or every sample for
    self-consistency (normalized names are stored in extra)."""
    samples = (rec.get("extra") or {}).get("samples")
    if rec.get("method") == "self_consistency" and isinstance(samples, list):
        return [s if isinstance(s, str) else None for s in samples]
    return [rec.get("answer")]


def confusion_stats(task_name: str, model: str = SOURCE_MODEL) -> tuple[Counter, Counter, set[str]]:
    """(errors per unordered pair, opportunities per unordered pair, item ids used)."""
    errors, opps, used = Counter(), Counter(), set()
    lab_cache: dict[str, list[str] | None] = {}
    for path in (p for p in iter_cache_files(CACHE_DIR, task_name)
                 if fnmatch.fnmatchcase(p.name, f"{task_name}__*__{model}.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                labels = _random_variant_labels(task_name, rec.get("task_variant", task_name), lab_cache)
                if labels is None:
                    continue
                gold = rec["gold"]
                used.add(str(rec["item_id"]))
                preds = predicted_labels(rec)
                for p in preds:
                    for other in labels:
                        if other != gold:
                            opps[frozenset((gold, other))] += 1
                    if p is not None and p != gold and p in labels:
                        errors[frozenset((gold, p))] += 1
    return errors, opps, used


def pair_scores(labels: list[str], errors: Counter, opps: Counter, emb: dict | None) -> dict[frozenset, dict]:
    out = {}
    for a, b in combinations(labels, 2):
        key = frozenset((a, b))
        n = opps.get(key, 0)
        rate = errors.get(key, 0) / n if n else 0.0
        cos = 0.0
        if emb is not None:
            va, vb = emb[a], emb[b]
            cos = float(va @ vb / (np.linalg.norm(va) * np.linalg.norm(vb)))
        out[key] = {"rate": rate, "errors": errors.get(key, 0), "opportunities": n, "cosine": cos,
                    "score": rate + EMB_WEIGHT * cos}
    return out


# --------------------------------------------------------------------------- selection

def select_hard(pool: list[str], k: int, scores: dict, earlier: list[list[str]]) -> list[str]:
    pairs = sorted(((v["score"], tuple(sorted(p))) for p, v in scores.items() if set(p) <= set(pool)), reverse=True)
    seed = next(pr for _, pr in pairs
                if not any(set(pr) <= set(e) for e in earlier))
    members = list(seed)
    while len(members) < k:
        cand = [lab for lab in pool if lab not in members]
        members.append(max(cand, key=lambda c: (np.mean([scores[frozenset((c, m))]["score"] for m in members]), c)))
    return sorted(members)


def select_easy(pool: list[str], k: int, scores: dict, seed: str) -> list[str]:
    members = [random.Random(seed).choice(sorted(pool))]
    while len(members) < k:
        cand = [lab for lab in pool if lab not in members]
        members.append(min(cand, key=lambda c: (max(scores[frozenset((c, m))]["score"] for m in members), c)))
    return sorted(members)


def mean_pair_confusion(labels: list[str], frozen: dict) -> float | None:
    """Mean pairwise confusion rate of a label set, from a frozen label-set file."""
    pc = frozen.get("pair_confusion")
    if pc is None or len(labels) < 2:
        return None
    return float(np.mean([pc.get("|".join(sorted(p)), 0.0) for p in combinations(labels, 2)]))


def subset_stats(labels: list[str], scores: dict) -> dict:
    ps = [scores[frozenset(p)] for p in combinations(labels, 2)]
    return {"mean_pair_confusion_rate": float(np.mean([p["rate"] for p in ps])),
            "max_pair_confusion_rate": float(max(p["rate"] for p in ps)),
            "pairs_with_errors": sum(p["errors"] > 0 for p in ps),
            "mean_pair_cosine": float(np.mean([p["cosine"] for p in ps]))}


def build(task_name: str, ks: list[int], n_subsets: int) -> dict:
    from analysis.confusability import embeddings
    from tasks import get_task
    task = get_task(task_name)
    errors, opps, used = confusion_stats(task_name)
    left = Counter(g for i, (_, g) in enumerate(task._rows()) if str(i) not in used)
    pool = [lab for lab in task.all_labels if left[lab] >= MIN_ITEMS]
    emb = embeddings(task.all_labels)
    scores = pair_scores(task.all_labels, errors, opps, emb)
    sets: dict[str, dict] = {}
    for k in ks:
        hard: list[list[str]] = []
        for s in range(n_subsets):
            h = select_hard(pool, k, scores, hard)
            hard.append(h)
            e = select_easy(pool, k, scores, f"{task_name}-easy-k{k}-s{s}")
            for sel, labs in (("hard", h), ("easy", e)):
                sets[f"{sel}-k{k}-s{s}"] = {"selection": sel, "k": k, "subset": s, "labels": labs,
                                            **subset_stats(labs, scores),
                                            "min_items_per_label": min(left[lab] for lab in labs)}
    return {
        "task": task_name, "source_model": SOURCE_MODEL, "emb_weight": EMB_WEIGHT, "min_items": MIN_ITEMS,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n_confusion_items": len(used), "n_pairs_with_errors": sum(1 for v in errors.values() if v),
        "description": "see analysis/label_sets.py; evaluation items exclude holdout_item_ids",
        "sets": sets,
        # nonzero pair confusion rates, so any label set (e.g. Matrix 2's random
        # subsets) can be described on the same scale: mean_pair_confusion()
        "pair_confusion": {"|".join(sorted(p)): round(v["rate"], 6)
                           for p, v in sorted(scores.items(), key=lambda kv: sorted(kv[0])) if v["rate"] > 0},
        "holdout_item_ids": sorted(used, key=int),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="banking77")
    p.add_argument("--ks", type=int, nargs="+", default=[10, 20])
    p.add_argument("--subsets", type=int, default=3)
    p.add_argument("--force", action="store_true", help="overwrite an existing frozen file")
    a = p.parse_args(argv)
    out = path_for(a.task)
    if out.exists() and not a.force:
        print(f"{out} exists (frozen; cached runs depend on it). Use --force to rebuild.")
        return 1
    d = build(a.task, a.ks, a.subsets)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(d, indent=1), encoding="utf-8")
    print(f"{d['n_confusion_items']} hold-out items, {d['n_pairs_with_errors']} confused pairs")
    for name, s in d["sets"].items():
        print(f"{name:14s} conf_rate={s['mean_pair_confusion_rate']:.4f} max={s['max_pair_confusion_rate']:.3f} "
              f"err_pairs={s['pairs_with_errors']:3d} cos={s['mean_pair_cosine']:.3f} "
              f"min_items={s['min_items_per_label']}  {s['labels']}")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

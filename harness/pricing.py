"""API spend tracking from the cache (no network).

PRICES are USD per 1M tokens (input, output), standard (non-batch) list
prices. Verify against the provider's pricing page before relying on them;
they are only used for the budget guard in run.py and the spend summary.
Gemini runs here use the free tier (cost 0); if your key is on a paid
Gemini tier, set a price for it.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PRICES: dict[str, tuple[float, float]] = {
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gemini-flash-lite-latest": (0.0, 0.0),  # free tier
}


def price_for(model: str) -> tuple[float, float] | None:
    if model in PRICES:
        return PRICES[model]
    # dated snapshots, e.g. gpt-4.1-mini-2025-04-14
    for name in sorted(PRICES, key=len, reverse=True):
        if model.startswith(name + "-"):
            return PRICES[name]
    return None


def usage_cost(model: str, usage: dict[str, Any]) -> float | None:
    p = price_for(model)
    if p is None:
        return None
    return ((usage.get("input_tokens") or 0) * p[0] + (usage.get("output_tokens") or 0) * p[1]) / 1e6


def cache_spend(cache_dir: Path) -> dict[str, dict[str, Any]]:
    """Spend per model over every cached record (all tasks/methods).
    Unknown-price models get cost None."""
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(cache_dir).glob("*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if "usage" not in rec or "model" not in rec:
                    continue
                m = rec["model"]
                d = out.setdefault(m, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0})
                u = rec["usage"]
                d["calls"] += u.get("n_calls") or 0
                d["input_tokens"] += u.get("input_tokens") or 0
                d["output_tokens"] += u.get("output_tokens") or 0
                c = usage_cost(m, u)
                d["usd"] = None if (c is None or d["usd"] is None) else d["usd"] + c
    return out


def total_paid_spend(cache_dir: Path) -> float:
    return sum((d["usd"] or 0.0) for d in cache_spend(cache_dir).values())

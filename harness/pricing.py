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

from harness.cachepaths import iter_cache_files

PRICES: dict[str, tuple[float, float]] = {
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "gpt-4.1": (2.00, 8.00),
    "gpt-4o-mini": (0.15, 0.60),
    "gemini-flash-lite-latest": (0.0, 0.0),  # free tier
    # Open-weight models, DeepInfra list prices checked 2026-10-24.
    # "Turbo" variants are quantized; say so when reporting results.
    "deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo": (0.02, 0.04),
    "deepinfra/meta-llama/Llama-3.3-70B-Instruct-Turbo": (0.10, 0.32),
    "deepinfra/Qwen/Qwen3-32B": (0.08, 0.28),
    "deepinfra/google/gemma-3-27b-it": (0.08, 0.16),
    "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507": (0.09, 0.55),
    "deepinfra/deepseek-ai/DeepSeek-V3": (0.32, 0.89),
    # checked 2026-10-25 (DeepInfra /models metadata); one of Bouchard & Chauhan's (arXiv 2608.11552) models
    "deepinfra/Qwen/Qwen3.5-9B": (0.10, 0.15),
    # checked 2026-10-27 (DeepInfra /models/list); model-size scaling pair added to the 3 main open models
    "deepinfra/Qwen/Qwen3-30B-A3B": (0.12, 0.50),
    "deepinfra/mistralai/Mistral-Small-3.2-24B-Instruct-2506": (0.075, 0.20),
    # cross-model judge (methods/llm_judge.py LLMJudgeX), DeepInfra list price as given 2026-11-02
    "deepinfra/deepseek-ai/DeepSeek-V3.2": (0.26, 0.38),
    "deepseek-ai/DeepSeek-V3.2": (0.26, 0.38),  # same model, bare id (what client.model holds)
    # Anthropic list prices, platform.claude.com pricing page checked 2026-11-28 (Batch API = 50%: $1/$5)
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-opus-5-5": (4.00, 20.00),  # same page/date (Batch $2/$10)
}


BATCH_DISCOUNT = 0.5  # OpenAI Batch API: 50% of list (gpt-4.1 batch $1.00/$4.00 vs $2.00/$8.00, checked 2026-11-18)


def _is_local(model: str) -> bool:
    return model.startswith(("ollama/", "vllm/"))


def price_for(model: str) -> tuple[float, float] | None:
    if model in PRICES:
        return PRICES[model]
    if _is_local(model):
        return (0.0, 0.0)  # your own hardware
    # dated snapshots, e.g. gpt-4.1-mini-2025-04-14
    for name in sorted(PRICES, key=len, reverse=True):
        if model.startswith(name + "-"):
            return PRICES[name]
    return None


def _split(model: str, usage: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """usage per model: usage["by_model"] if a method used several models
    (llm_judge with a different judge), else everything on `model`."""
    return usage.get("by_model") or {model: usage}


def usage_cost(model: str, usage: dict[str, Any]) -> float | None:
    total = 0.0
    for m, u in _split(model, usage).items():
        p = price_for(m)
        if p is None:
            return None
        total += ((u.get("input_tokens") or 0) * p[0] + (u.get("output_tokens") or 0) * p[1]) / 1e6
    return total


def cache_spend(cache_dir: Path) -> dict[str, dict[str, Any]]:
    """Spend per model over every cached record (all tasks/methods).
    Unknown-price models get cost None."""
    out: dict[str, dict[str, Any]] = {}
    for path in iter_cache_files(Path(cache_dir)):
        with path.open(encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if "usage" not in rec or "model" not in rec:
                    continue
                for m, u in _split(rec["model"], rec["usage"]).items():
                    d = out.setdefault(m, {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0})
                    d["calls"] += u.get("n_calls") or 0
                    d["input_tokens"] += u.get("input_tokens") or 0
                    d["output_tokens"] += u.get("output_tokens") or 0
                    c = usage_cost(m, u)
                    d["usd"] = None if (c is None or d["usd"] is None) else d["usd"] + c
    return out


def total_paid_spend(cache_dir: Path) -> float:
    return sum((d["usd"] or 0.0) for d in cache_spend(cache_dir).values())

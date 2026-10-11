"""Method registry. Add a new method by importing it and adding it to METHODS.

Planned (see README "Roadmap"): verbalized_categorical, token_logprobs,
self_consistency, p_true, llm_judge, adversarial_loop, posthoc_calibration.
"""

from __future__ import annotations

from .base import ConfidenceMethod, MethodResult
from .verbalized_numeric import VerbalizedNumeric

METHODS: dict[str, type[ConfidenceMethod]] = {
    VerbalizedNumeric.name: VerbalizedNumeric,
}


def get_method(name: str) -> ConfidenceMethod:
    try:
        return METHODS[name]()
    except KeyError:
        raise ValueError(f"Unknown method {name!r}. Available: {sorted(METHODS)}") from None


__all__ = ["METHODS", "get_method", "ConfidenceMethod", "MethodResult"]

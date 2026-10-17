"""Method registry. Add a new method by importing it and adding it to METHODS.

Planned (see README "Roadmap"): llm_judge, adversarial_loop. Post-hoc
calibration is not a method (no API calls): it is applied at metrics time to
every run (metrics.calibrated_metrics).
"""

from __future__ import annotations

from .base import ConfidenceMethod, MethodResult
from .p_true import PTrue
from .self_consistency import SelfConsistency
from .token_logprobs import TokenLogprobs
from .verbalized_categorical import VerbalizedCategorical
from .verbalized_numeric import VerbalizedNumeric

METHODS: dict[str, type[ConfidenceMethod]] = {
    m.name: m for m in (VerbalizedNumeric, VerbalizedCategorical, SelfConsistency, PTrue, TokenLogprobs)
}


def get_method(name: str, **opts) -> ConfidenceMethod:
    """opts: method options (only self_consistency has any: n_samples, temperature)."""
    try:
        cls = METHODS[name]
    except KeyError:
        raise ValueError(f"Unknown method {name!r}. Available: {sorted(METHODS)}") from None
    return cls(**opts)


__all__ = ["METHODS", "get_method", "ConfidenceMethod", "MethodResult"]

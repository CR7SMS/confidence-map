"""Method registry. Add a new method by importing it and adding it to METHODS.

Post-hoc calibration is not a method (no API calls): it is applied at
metrics time to every run (metrics.calibrated_metrics).
"""

from __future__ import annotations

from .adversarial import Adversarial
from .base import ConfidenceMethod, MethodResult
from .llm_judge import LLMJudge
from .p_true import PTrue
from .reflexive_bc import PTrueBC, VerbalizedBC
from .self_consistency import SelfConsistency
from .token_logprobs import TokenLogprobs
from .verbalized_categorical import VerbalizedCategorical
from .verbalized_numeric import VerbalizedNumeric

METHODS: dict[str, type[ConfidenceMethod]] = {
    m.name: m for m in (VerbalizedNumeric, VerbalizedCategorical, SelfConsistency, PTrue, TokenLogprobs,
                        LLMJudge, Adversarial,
                        # Bouchard & Chauhan (arXiv 2608.11552) reflexive prompts, trajectory-level
                        PTrueBC, VerbalizedBC)
}


def get_method(name: str, **opts) -> ConfidenceMethod:
    """opts: method options (self_consistency: n_samples, temperature; llm_judge: judge_model)."""
    try:
        cls = METHODS[name]
    except KeyError:
        raise ValueError(f"Unknown method {name!r}. Available: {sorted(METHODS)}") from None
    return cls(**opts)


__all__ = ["METHODS", "get_method", "ConfidenceMethod", "MethodResult"]

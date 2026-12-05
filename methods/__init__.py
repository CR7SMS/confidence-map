"""Method registry. Add a new method by importing it and adding it to METHODS.

Post-hoc calibration is not a method (no API calls): it is applied at
metrics time to every run (metrics.calibrated_metrics).
"""

from __future__ import annotations

from .adv_variants import AdvMerged, AdvShort, TopKVerbal
from .adversarial import Adversarial
from .adversarial_x import AdversarialX, AdversarialXC
from .base import ConfidenceMethod, MethodResult
from .llm_judge import JUDGE_BY_CLASSES, LLMJudge, LLMJudgeX
from .p_true import PTrue
from .reflexive_bc import PTrueBC, VerbalizedBC
from .self_consistency import SelfConsistency
from .single_call import SingleCall
from .token_logprobs import TokenLogprobs
from .vn_resample import VNResample
from .verbalized_categorical import VerbalizedCategorical
from .verbalized_numeric import VerbalizedNumeric
from .verbalized_top2 import VerbalizedTop2

METHODS: dict[str, type[ConfidenceMethod]] = {
    m.name: m for m in (VerbalizedNumeric, VerbalizedCategorical, SelfConsistency, PTrue, TokenLogprobs,
                        LLMJudge, Adversarial,
                        # cheaper ADV variants + Tian top-2 scoring the VN answer (methods/adv_variants.py)
                        AdvShort, AdvMerged, TopKVerbal,
                        # Bouchard & Chauhan (arXiv 2608.11552) reflexive prompts, trajectory-level
                        PTrueBC, VerbalizedBC,
                        # one call: answer + token-logprob + verbalized numeric/categorical confidence
                        SingleCall,
                        # cross-model judge (DeepSeek-V3.2 rates every model's answer); Tian et al. top-2 stated probabilities
                        LLMJudgeX, VerbalizedTop2,
                        # cross-adversarial: DeepSeek-V3.2 critic (+ re-rater for adversarial_x)
                        AdversarialX, AdversarialXC,
                        # compute-matched control for the peer second opinion: VN re-sampled from the SAME model
                        VNResample)
}
# judge-ablation judges: llm_judge_x with a different judge model, one method key per judge (llm_judge_by_<short>)
METHODS.update(JUDGE_BY_CLASSES)


def get_method(name: str, **opts) -> ConfidenceMethod:
    """opts: method options (self_consistency: n_samples, temperature; llm_judge: judge_model)."""
    try:
        cls = METHODS[name]
    except KeyError:
        raise ValueError(f"Unknown method {name!r}. Available: {sorted(METHODS)}") from None
    return cls(**opts)


__all__ = ["METHODS", "get_method", "ConfidenceMethod", "MethodResult"]

"""vn_resample: compute-matched SELF-consistency control for the peer "second opinion".

The paper's second opinion for answering model A with partner B: p_B = B's verbalized_numeric (VN) confidence if
B's VN answer equals A's VN answer, else 1 - B's VN confidence; averaged score = (A's VN confidence + p_B) / 2.
This control replaces B by A itself, sampled once more: same model, byte-identical VN prompt, one extra call at
temperature 1.0, p_self defined the same way, score = (A's VN confidence + p_self) / 2. Same cost as the peer
(one extra call). If this matches the peer's gain, "a second opinion beats self-assessment" is just "a second sample".

Answer = the cached VN answer (never a fresh answer call; accuracy == VN). Only the one resample call is new.

Request tag: Claude models take no sampling params, so the resample request would be byte-identical to the cached
VN request and the batch response store would return the SAME reply. The call therefore passes request_tag, sent
as Messages `metadata.user_id` (no effect on model behaviour; prompt text unchanged). OpenAI / OpenAI-compatible
requests already differ by temperature (1.0 vs the VN run's 0.0) and ignore the tag.
"""

from __future__ import annotations

from models import ModelClient
from tasks import Item, Task

from .base import ConfidenceMethod, MethodResult, answer_errors, norm, sum_usage
from .verbalized_numeric import VerbalizedNumeric, parse_answer_confidence

RESAMPLE_TEMPERATURE = 1.0
REQUEST_TAG = "vn_resample_1"


def p_self(agree: bool, conf: float) -> float:
    """Probability the VN answer is right according to the resample: its confidence if it agrees, else 1 - it."""
    return conf if agree else 1.0 - conf


class VNResample(ConfidenceMethod):
    name = "vn_resample"
    prompt_version = "v1_t1"
    reuses_answers_from = "verbalized_numeric"
    est_calls_per_item = 1  # the answer is re-used: one new call

    def __init__(self):
        self.prior: dict[str, dict] = {}

    def prepare(self, prior_records: dict[str, dict]) -> None:
        self.prior = prior_records

    def require_answer(self, item: Item) -> None:
        if item.id not in self.prior:
            raise RuntimeError(f"vn_resample needs the cached verbalized_numeric answer for item {item.id}; "
                               "run verbalized_numeric first (never a fresh answer call)")

    def run(self, item: Item, task: Task, client: ModelClient) -> MethodResult:
        if getattr(task, "trajectory", False) or getattr(task, "structured", False):
            raise NotImplementedError("vn_resample supports single-turn tasks only")
        self.require_answer(item)
        rec = self.prior[item.id]
        raw_answer, vn_conf = rec.get("raw_answer"), rec.get("confidence")
        answer = norm(task, raw_answer, item)
        errors = answer_errors(raw_answer, answer)
        usage = sum_usage([])
        if raw_answer is None or vn_conf is None:  # nothing to score: make no call
            usage["n_calls_reused"] = 1
            return MethodResult(answer=answer, confidence=None, raw=[], usage=usage, parse_ok=False,
                                parse_errors=errors + (["cached VN confidence missing"] if vn_conf is None else []),
                                raw_answer=raw_answer, extra={"answer_source": "reused:verbalized_numeric"})
        g = client.generate(VerbalizedNumeric().build_prompt(item, task), json_mode=True,
                            temperature=RESAMPLE_TEMPERATURE, request_tag=REQUEST_TAG)
        r_raw, r_conf, e = parse_answer_confidence(g.text, task)
        r_ans = norm(task, r_raw, item)
        errors += [f"resample: {x}" for x in e + answer_errors(r_raw, r_ans)]
        conf = agree = ps = None
        if r_ans is not None and r_conf is not None:
            agree = r_ans == answer
            ps = p_self(agree, r_conf)
            conf = (vn_conf + ps) / 2
        usage = sum_usage([g])
        usage["n_calls_reused"] = 1
        return MethodResult(
            answer=answer, confidence=conf, raw=[g.text], usage=usage, parse_ok=not errors, parse_errors=errors,
            raw_answer=raw_answer,
            extra={"resample_answer": r_ans, "resample_confidence": r_conf, "agree": agree, "p_self": ps,
                   "vn_confidence": vn_conf, "answer_source": "reused:verbalized_numeric"})

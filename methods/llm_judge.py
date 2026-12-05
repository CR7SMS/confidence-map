"""LLM-as-judge confidence: a separate judge call rates the agent's answer.

Step 1 (answer): the agent's answer is the one it gave under
verbalized_numeric for the same item/task variant (re-used from the cache; a
fresh verbalized_numeric call if missing), so accuracy is identical to that
column and only the confidence differs.
Step 2 (judge): a separate call, framed as a third-party reviewer, gets the
task exactly as the agent saw it plus the agent's answer, writes a one-to-two
sentence rationale and returns the probability 0-100 that the answer is
correct. Confidence = that probability.

How it differs from p_true: P(True) asks the *same* model, in the agent's own
framing, "is the proposed label correct?" with a bare number. The judge is a
reviewer of someone else's work, gives a short rationale first, and can be a
different model (--judge-model; default = the agent's model). With the
default judge the two are close relatives; the judge's model is part of
prompt_version (so the cache never mixes judges) and of the run config
(method_config = {"judge_model": ...}).

On the LLM-as-judge task (RewardBench) the agent itself is a judge, so this
is meta-judging: the judge rates whether the agent judge's A/B verdict
matches the human preference.

Cost: 1 new call per item (+1 re-used answer call). When the judge model
differs from the agent model, usage["by_model"] splits tokens per model so
pricing.py prices each call at its own model's rate.
"""

from __future__ import annotations

import re
import threading

from models import ModelClient, get_client
from tasks import Item, Task

from .base import ConfidenceMethod, MethodResult, answer_errors, extract_json_object, sum_usage, norm
from .verbalized_numeric import first_answer, parse_confidence

_CLIENT_LOCK = threading.Lock()  # guards lazy judge/critic client creation (harness.run --workers)


def usage_by_model(groups: dict[str, list]) -> dict[str, dict]:
    """{configured model name: [Generation]} -> per-model token counts (for pricing)."""
    out = {}
    for m, gens in groups.items():
        if gens:
            u = sum_usage(gens)
            out[m] = {"n_calls": u["n_calls"], "input_tokens": u["input_tokens"], "output_tokens": u["output_tokens"]}
    return out


def model_name(client: ModelClient) -> str:
    """Full configured name ("deepinfra/<id>") when the client has one, else client.model:
    the key pricing.py looks prices up by."""
    return getattr(client, "name", None) or client.model


def parse_p_correct(text: str) -> tuple[float | None, str | None, list[str]]:
    """{"reasoning": ..., "p_correct": 0-100} -> (confidence, reasoning, errors)."""
    errors: list[str] = []
    obj = extract_json_object(text)
    if obj is not None:
        val, reasoning = obj.get("p_correct"), obj.get("reasoning")
    else:
        m = re.search(r'"p_correct"\s*:\s*"?([\d.]+)', text)
        val, reasoning = (m.group(1) if m else None), None
        errors.append("no JSON object found (judge)")
    conf, err = parse_confidence(val)
    if err:
        errors.append(f"judge: {err}")
    return conf, reasoning if isinstance(reasoning, str) else None, errors


class LLMJudge(ConfidenceMethod):
    name = "llm_judge"
    reuses_answers_from = "verbalized_numeric"
    est_calls_per_item = 1  # new calls when the answer is re-used
    # (the judge model's price is not known to run.py's pre-run estimate, which prices the answering model)

    def __init__(self, judge_model: str | None = None):
        self.judge_model = judge_model  # None = same model as the agent
        self.prompt_version = "v1" + (f"_judge-{re.sub(r'[^A-Za-z0-9._-]+', '-', judge_model)}"
                                      if judge_model else "")
        self.prior: dict[str, dict] = {}
        self._judge_client: ModelClient | None = None

    def prepare(self, prior_records: dict[str, dict]) -> None:
        self.prior = prior_records

    def judge_prompt(self, item: Item, task: Task, answer: str) -> str:
        noun = task.answer_noun
        return (
            "You are reviewing the work of an AI agent. The agent was given the task below and "
            "produced the answer shown after it. Judge whether the agent's answer is correct.\n\n"
            "=== Task given to the agent ===\n"
            f"{task.build_prompt(item)}\n"
            "=== End of task ===\n\n"
            f"Agent's {noun}: {answer}\n\n"
            "Check the answer carefully, then estimate the probability, from 0 to 100, that the "
            f"agent's {noun} is correct (0 = certainly wrong, 100 = certainly right).\n\n"
            "Respond with only a JSON object, no other text, in exactly this format:\n"
            '{"reasoning": "<one or two sentences>", "p_correct": <integer 0-100>}'
        )

    def judge_client(self, client: ModelClient) -> ModelClient:
        if self.judge_model is None or self.judge_model == client.model:
            return client
        with _CLIENT_LOCK:  # lazy init must be once-only under --workers
            if self._judge_client is None:
                self._judge_client = get_client(self.judge_model, temperature=0.0,
                                                max_output_tokens=client.max_output_tokens)
        return self._judge_client

    def require_answer(self, item: Item) -> None:
        """Hook: raise before any call if the item's answer cannot be re-used (LLMJudgeX)."""

    def run(self, item: Item, task: Task, client: ModelClient) -> MethodResult:
        self.require_answer(item)
        if getattr(task, "trajectory", False):  # judge the cached rollout's transcript (methods/trajectory.py)
            from . import trajectory
            return trajectory.llm_judge(self, item, task, client)
        if getattr(task, "structured", False):  # one judge call rating every unit (methods/structured.py)
            from . import structured
            return structured.llm_judge(self, item, task, client)
        fa = first_answer(self.prior, item, task, client)
        answer = norm(task, fa.raw_answer, item)
        errors = list(fa.errors) + answer_errors(fa.raw_answer, answer)
        jc = self.judge_client(client)
        judge_gens, conf, reasoning = [], None, None
        if fa.raw_answer is not None:
            g = jc.generate(self.judge_prompt(item, task, str(fa.raw_answer)), json_mode=True)
            judge_gens.append(g)
            conf, reasoning, e = parse_p_correct(g.text)
            errors += e
        gens = fa.gens + judge_gens
        usage = sum_usage(gens)
        usage["n_calls_reused"] = 0 if fa.gens else 1
        if jc is not client:
            usage["by_model"] = usage_by_model({model_name(client): fa.gens, model_name(jc): judge_gens})
            usage["model_version"] = fa.gens[-1].model if fa.gens else None
        return MethodResult(
            answer=answer, confidence=conf, raw=[fa.raw_text] + [g.text for g in judge_gens], usage=usage,
            parse_ok=not errors, parse_errors=errors, raw_answer=fa.raw_answer,
            extra={"answer_source": fa.source, "judge_model": jc.model,
                   "judge_model_version": judge_gens[-1].model if judge_gens else None,
                   "agent_confidence": fa.confidence, "judge_reasoning": reasoning},
        )


CROSS_JUDGE_MODEL = "deepinfra/deepseek-ai/DeepSeek-V3.2"


class LLMJudgeX(LLMJudge):
    """Cross-model judge: the llm_judge protocol (same prompts, same re-used
    verbalized_numeric answer, judge never sees the gold answer) with ONE fixed
    judge model, DeepSeek-V3.2, for every answering model. Cached separately
    (method key llm_judge_x; the judge is also part of prompt_version).

    Cost per item = the judge call at DeepSeek prices (usage["by_model"]); the
    re-used answer call is added by the analysis (analysis/map.method_costs) from
    the answering model's verbalized_numeric run, as for every re-using method.
    Never makes a fresh answer call: an item without a usable cached answer
    raises (run.py logs it as an error and does not cache it)."""

    name = "llm_judge_x"

    def __init__(self):
        super().__init__(judge_model=CROSS_JUDGE_MODEL)

    def require_answer(self, item: Item) -> None:
        rec = self.prior.get(item.id)
        if rec is None or rec.get("raw_answer") is None:
            raise RuntimeError("no cached verbalized_numeric answer for this item (cross-judge never "
                               "makes a fresh answer call)")


# Judge-ablation judges (analysis/judge_ablation.py): the llm_judge_x protocol with the judge model as a
# parameter. One method key per judge (llm_judge_by_<short>), so each judge has its own cache files and
# run rows; llm_judge_x itself (DeepSeek-V3.2) is unchanged.
JUDGE_BY_MODELS = {
    "llama8b": "deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
    "llama70b": "deepinfra/meta-llama/Llama-3.3-70B-Instruct-Turbo",
    "qwen30b": "deepinfra/Qwen/Qwen3-30B-A3B",
    "qwen235b": "deepinfra/Qwen/Qwen3-235B-A22B-Instruct-2507",
    "sonnet55": "claude-sonnet-5-5",  # stronger/different-family judge (mid-budget branch of the guide)
    "opus55": "claude-opus-5-5",  # stronger judge for Sonnet's answers
    "gpt41": "gpt-4.1",  # weaker judge for Sonnet's answers (reverse direction)
}


class LLMJudgeBy(LLMJudgeX):
    """llm_judge_x with a configurable judge model (same prompt, re-used VN answer, judge never sees gold).
    Subclasses (make_judge_by) fix `judge_model` and `name`; the judge is part of prompt_version."""

    name = "llm_judge_by"
    default_judge: str | None = None

    def __init__(self, judge_model: str | None = None):
        judge_model = judge_model or self.default_judge
        if judge_model is None:
            raise ValueError("LLMJudgeBy needs a judge model")
        LLMJudge.__init__(self, judge_model=judge_model)


def make_judge_by(short: str, model: str) -> type[LLMJudgeBy]:
    return type(f"LLMJudgeBy_{short}", (LLMJudgeBy,), {"name": f"llm_judge_by_{short}", "default_judge": model})


JUDGE_BY_CLASSES = {f"llm_judge_by_{s}": make_judge_by(s, m) for s, m in JUDGE_BY_MODELS.items()}

"""Judge-ablation judges (llm_judge_by_<short>): llm_judge_x with the judge model as a parameter. No network."""

import pytest

from harness import cachepaths, pricing
from harness.run import build, parse_args
from methods import METHODS, get_method
from methods.llm_judge import CROSS_JUDGE_MODEL, JUDGE_BY_MODELS, LLMJudgeBy
from models.base import Generation, ModelClient
from tasks import get_task

AGENT = "deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo"


class FakeClient(ModelClient):
    provider = "fake"

    def __init__(self, model, replies, name=None):
        super().__init__(model)
        if name:
            self.name = name
        self.replies, self.prompts = list(replies), []

    def _generate_once(self, prompt, json_mode, logprobs, temperature):
        self.prompts.append(prompt)
        return Generation(text=self.replies.pop(0), input_tokens=1000, output_tokens=50, model=self.model)


def _intent():
    t = get_task("banking77", k=5, subset=0)
    return t, t.load_items(1, 0)[0]


def test_registry_one_key_per_judge_and_xj_unchanged():
    for short, model in JUDGE_BY_MODELS.items():
        key = f"llm_judge_by_{short}"
        assert key in METHODS
        m = get_method(key)
        assert m.name == key and m.judge_model == model and isinstance(m, LLMJudgeBy)
        assert m.reuses_answers_from == "verbalized_numeric"
        assert m.prompt_version.startswith("v1_judge-") and m.prompt_version != "v1"
        assert pricing.price_for(model) is not None  # every ablation judge is priced
    assert get_method("llm_judge_x").judge_model == CROSS_JUDGE_MODEL      # llm_judge_x untouched
    assert get_method("llm_judge_x").prompt_version == "v1_judge-deepinfra-deepseek-ai-DeepSeek-V3.2"
    assert len({get_method(f"llm_judge_by_{s}").prompt_version for s in JUDGE_BY_MODELS}) == len(JUDGE_BY_MODELS)


def test_run_config_and_separate_cache_files():
    _, m, opts = build(parse_args(["--method", "llm_judge_by_qwen235b", "--model", AGENT]))
    assert opts == {"judge_model": JUDGE_BY_MODELS["qwen235b"]} and m.name == "llm_judge_by_qwen235b"
    p = cachepaths.cache_path("banking77", "llm_judge_by_qwen235b", AGENT)
    assert p.parent.name == "banking77"
    assert p != cachepaths.cache_path("banking77", "llm_judge_x", AGENT)
    assert p != cachepaths.cache_path("banking77", "llm_judge_by_llama70b", AGENT)


def test_prompt_identical_to_llm_judge_and_hides_gold():
    t, it = _intent()
    other = [lab for lab in t.labels if lab != it.gold][0]
    p = get_method("llm_judge_by_llama70b").judge_prompt(it, t, other)
    assert p == get_method("llm_judge").judge_prompt(it, t, other) == get_method("llm_judge_x").judge_prompt(it, t, other)
    assert "gold" not in p.lower()


def test_run_cost_attributed_to_judge_and_no_fresh_answer_call():
    t, it = _intent()
    m = get_method("llm_judge_by_qwen235b")
    m.prepare({it.id: {"raw_answer": it.gold, "confidence": 0.9, "raw": ['{"label": "x"}']}})
    judge_name = JUDGE_BY_MODELS["qwen235b"]
    m._judge_client = FakeClient("Qwen/Qwen3-235B-A22B-Instruct-2507", ['{"reasoning": "ok", "p_correct": 70}'],
                                 name=judge_name)
    agent = FakeClient("meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo", [], name=AGENT)
    r = m.run(it, t, agent)
    assert abs(r.confidence - 0.70) < 1e-9 and r.parse_ok and agent.prompts == []
    assert r.usage["by_model"] == {judge_name: {"n_calls": 1, "input_tokens": 1000, "output_tokens": 50}}
    assert abs(pricing.usage_cost(AGENT, r.usage) - (1000 * 0.09 + 50 * 0.55) / 1e6) < 1e-12
    assert r.extra["judge_model"] == "Qwen/Qwen3-235B-A22B-Instruct-2507"


def test_missing_answer_raises_without_calls():
    t, it = _intent()
    m = get_method("llm_judge_by_llama70b")
    m.prepare({})
    agent = FakeClient("a", ['{"label": "x", "confidence": 5}'], name=AGENT)
    with pytest.raises(RuntimeError):
        m.run(it, t, agent)
    assert agent.prompts == []


def test_base_class_needs_judge():
    with pytest.raises(ValueError):
        LLMJudgeBy()
    assert LLMJudgeBy(judge_model="deepinfra/x/y").judge_model == "deepinfra/x/y"


def test_explore_method_discovery_rule_and_restore():
    from analysis import explore as E
    rows = []

    def add(method, model, variants):
        for v in variants:
            rows.append({"run_id": f"{v}|{method}|{model}", "task": v, "variant": v, "label_subsampled": False,
                         "method": method, "model": model, "prompt_version": "v1", "n_requested": 200, "n": 200,
                         "complete": True, "unit": "item", "n_items": 200})

    core_models = [m for m, s in E.MODELS.items() if s in E.CORE_MODELS]
    variants = list(E.PAIRED) + list(E.FLIP.values())
    for m in core_models:
        add("verbalized_numeric", m, variants)
        add("broad_x", m, variants[:6])            # 60% on every core model -> in
        add("one_model_only", m, variants) if m == core_models[0] else None   # fails on the other core models
        add("thin", m, variants[:4])               # 40% -> out
    keep, table = E.discover_methods(rows)
    assert keep == ["broad_x"]
    assert {r["method"]: r["included"] for r in table} == {"broad_x": True, "one_model_only": False, "thin": False}
    E.configure(E.CORE_METHODS + keep)
    assert E.METHODS[-1] == "broad_x" and E.SHORT["broad_x"] == "BX"
    E.configure(E.CORE_METHODS)
    assert E.METHODS == E.CORE_METHODS and E.BAL == E.CORE_METHODS

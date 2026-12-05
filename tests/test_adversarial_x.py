"""Cross-adversarial methods (adversarial_x, adversarial_xc). No network."""

import pytest

from harness import cachepaths, pricing
from harness.run import build, parse_args
from methods import METHODS, get_method
from methods.llm_judge import CROSS_JUDGE_MODEL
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


def _setup(key):
    t, it = _intent()
    other = [lab for lab in t.labels if lab != it.gold][0]
    m = get_method(key)
    m.prepare({it.id: {"raw_answer": it.gold, "confidence": 0.9, "raw": ['{"label": "x"}']}})
    m._critic_client = FakeClient(
        "deepseek-ai/DeepSeek-V3.2",
        ['{"alternative": "%s", "argument": "because"}' % other, '{"confidence": 35, "would_switch": true}'],
        name=CROSS_JUDGE_MODEL)
    return t, it, other, m


def test_registry_and_no_cache_collision_with_adversarial():
    for k in ("adversarial_x", "adversarial_xc"):
        assert k in METHODS and get_method(k).reuses_answers_from == "verbalized_numeric"
    assert get_method("adversarial").prompt_version == "v1"           # existing method untouched
    pvs = {get_method(k).prompt_version for k in ("adversarial", "adversarial_x", "adversarial_xc")}
    assert len(pvs) == 3
    ps = {cachepaths.cache_path("banking77", k, AGENT) for k in ("adversarial", "adversarial_x", "adversarial_xc")}
    assert len(ps) == 3


def test_run_config():
    _, m, opts = build(parse_args(["--method", "adversarial_x", "--model", AGENT]))
    assert opts == {"critic_model": CROSS_JUDGE_MODEL, "rerater_model": CROSS_JUDGE_MODEL}
    _, m, opts = build(parse_args(["--method", "adversarial_xc", "--model", AGENT]))
    assert opts == {"critic_model": CROSS_JUDGE_MODEL, "rerater_model": AGENT}


def test_adversarial_x_judge_perspective_and_cost_split():
    t, it, other, m = _setup("adversarial_x")
    agent = FakeClient("meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo", [], name=AGENT)
    r = m.run(it, t, agent)
    assert agent.prompts == []                                    # answerer never called
    assert abs(r.confidence - 0.35) < 1e-9 and r.answer == it.gold and r.parse_ok
    assert r.extra["would_switch"] is True and r.extra["initial_confidence"] == 0.9
    p = m._critic_client.prompts[1]                               # re-rate prompt, judge perspective
    assert "The agent answered" in p and "stated confidence: 90/100" in p and "You answered" not in p
    assert "ORIGINAL" in p and other in p
    assert r.usage["by_model"] == {CROSS_JUDGE_MODEL: {"n_calls": 2, "input_tokens": 2000, "output_tokens": 100}}
    assert abs(pricing.usage_cost(AGENT, r.usage) - (2000 * 0.26 + 100 * 0.38) / 1e6) < 1e-12


def test_adversarial_xc_answerer_rerates():
    t, it, other, m = _setup("adversarial_xc")
    m._critic_client.replies.pop()                                # DeepSeek only does the attack
    agent = FakeClient("meta-llama/Meta-Llama-3.1-8B-Instruct-Turbo",
                       ['{"confidence": 60, "would_switch": false}'], name=AGENT)
    r = m.run(it, t, agent)
    assert abs(r.confidence - 0.60) < 1e-9 and len(m._critic_client.prompts) == 1
    assert "You answered" in agent.prompts[0] and other in agent.prompts[0]
    assert set(r.usage["by_model"]) == {CROSS_JUDGE_MODEL, AGENT}
    assert r.usage["by_model"][AGENT]["n_calls"] == 1


def test_attack_prompt_same_as_adversarial():
    t, it = _intent()
    a, x = get_method("adversarial"), get_method("adversarial_x")
    assert a.attack_prompt(it, t, it.gold) == x.attack_prompt(it, t, it.gold)


def test_missing_answer_raises_without_calls():
    t, it = _intent()
    m = get_method("adversarial_x")
    m.prepare({})
    agent = FakeClient("a", ["x"], name=AGENT)
    with pytest.raises(RuntimeError):
        m.run(it, t, agent)
    assert agent.prompts == []

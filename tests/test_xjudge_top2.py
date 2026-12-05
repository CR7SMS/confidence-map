"""Cross-model judge (llm_judge_x) and top-2 stated probabilities (verbalized_top2). No network."""

import pytest

from harness import pricing
from harness.run import build, parse_args
from methods import METHODS, get_method
from methods.llm_judge import CROSS_JUDGE_MODEL
from methods.verbalized_top2 import parse_probability, parse_top2
from models.base import Generation, ModelClient
from tasks import get_task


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


AGENT = "deepinfra/Qwen/Qwen3-30B-A3B"
JUDGE = FakeClient("deepseek-ai/DeepSeek-V3.2", ['{"reasoning": "plausible", "p_correct": 85}'],
                   name=CROSS_JUDGE_MODEL)


# ------------------------------------------------------------------ pricing

def test_deepseek_v32_priced():
    assert pricing.price_for("deepinfra/deepseek-ai/DeepSeek-V3.2") == (0.26, 0.38)
    assert pricing.price_for("deepseek-ai/DeepSeek-V3.2") == (0.26, 0.38)


# ------------------------------------------------------------------ llm_judge_x

def test_registry_and_run_config():
    assert "llm_judge_x" in METHODS and "verbalized_top2" in METHODS
    _, m, opts = build(parse_args(["--method", "llm_judge_x", "--model", AGENT]))
    assert opts == {"judge_model": CROSS_JUDGE_MODEL} and m.name == "llm_judge_x"
    assert m.reuses_answers_from == "verbalized_numeric"
    assert "DeepSeek-V3.2" in m.prompt_version and m.prompt_version != "v1"  # never shares llm_judge's cache keys
    _, m2, _ = build(parse_args(["--method", "llm_judge", "--model", AGENT]))
    assert m2.prompt_version == "v1"


def test_judge_prompt_is_llm_judge_prompt_and_hides_gold():
    t, it = _intent()
    mx, mj = get_method("llm_judge_x"), get_method("llm_judge")
    other = [lab for lab in t.labels if lab != it.gold][0]
    assert mx.judge_prompt(it, t, other) == mj.judge_prompt(it, t, other)
    # the judge prompt contains the agent's answer and the task, not the gold label (when it differs)
    p = mx.judge_prompt(it, t, other)
    assert f"Agent's label: {other}" in p and "p_correct" in p
    assert "gold" not in p.lower()


def test_cross_judge_run_confidence_and_cost_attribution():
    t, it = _intent()
    m = get_method("llm_judge_x")
    m.prepare({it.id: {"raw_answer": it.gold, "confidence": 0.9, "raw": ['{"label": "x"}']}})
    judge = FakeClient("deepseek-ai/DeepSeek-V3.2", ['{"reasoning": "plausible", "p_correct": 85}'], name=CROSS_JUDGE_MODEL)
    m._judge_client = judge
    agent = FakeClient("Qwen/Qwen3-30B-A3B", [], name=AGENT)
    r = m.run(it, t, agent)
    assert r.answer == it.gold and abs(r.confidence - 0.85) < 1e-9 and r.parse_ok
    assert agent.prompts == [] and len(judge.prompts) == 1          # no new answer call, one judge call
    assert r.usage["n_calls_reused"] == 1 and r.usage["n_calls"] == 1
    assert r.usage["by_model"] == {CROSS_JUDGE_MODEL: {"n_calls": 1, "input_tokens": 1000, "output_tokens": 50}}
    # priced at DeepSeek rates although the cell's model is the answering model
    assert abs(pricing.usage_cost(AGENT, r.usage) - (1000 * 0.26 + 50 * 0.38) / 1e6) < 1e-12
    assert r.extra["judge_model"] == "deepseek-ai/DeepSeek-V3.2" and r.extra["agent_confidence"] == 0.9


def test_cross_judge_malformed_output_and_missing_answer():
    t, it = _intent()
    m = get_method("llm_judge_x")
    m.prepare({it.id: {"raw_answer": it.gold, "confidence": 0.9, "raw": ["{}"]}})
    m._judge_client = FakeClient("deepseek-ai/DeepSeek-V3.2", ["I think it is right."], name=CROSS_JUDGE_MODEL)
    r = m.run(it, t, FakeClient("a", [], name=AGENT))
    assert r.confidence is None and not r.parse_ok
    m2 = get_method("llm_judge_x")
    m2.prepare({})
    agent = FakeClient("a", ['{"label": "x", "confidence": 5}'], name=AGENT)
    with pytest.raises(RuntimeError):
        m2.run(it, t, agent)
    assert agent.prompts == []  # no fresh answer call is ever made


# ------------------------------------------------------------------ top-2

def test_parse_probability():
    assert parse_probability(0.8) == (0.8, None)
    assert parse_probability("0.35") == (0.35, None)
    assert parse_probability(1) == (1.0, None)
    p, e = parse_probability(80)
    assert p == 0.8 and e
    p, e = parse_probability("70%")
    assert p == 0.7 and e
    p, e = parse_probability(250)
    assert p == 1.0 and e
    assert parse_probability(None)[0] is None and parse_probability("high")[0] is None
    assert parse_probability(True)[0] is None


def test_top2_prompt_and_run():
    t, it = _intent()
    m = get_method("verbalized_top2")
    p = m.build_prompt(it, t)
    assert p.startswith("Provide your 2 best guesses and the probability that each is correct (0.0 to 1.0)")
    assert "no other words or explanation" in p and t.build_prompt(it) in p
    assert '"guesses"' in p and '"label"' in p and "probability" in p
    other = [lab for lab in t.labels if lab != it.gold][0]
    reply = ('{"guesses": [{"label": "%s", "probability": 0.7}, {"label": "%s", "probability": 0.2}]}'
             % (it.gold, other))
    c = FakeClient("m", [reply])
    r = m.run(it, t, c)
    assert r.answer == it.gold and r.confidence == 0.7 and r.parse_ok and r.raw_answer == it.gold
    assert r.extra["guess2"] == other and r.extra["p2"] == 0.2 and r.extra["guess2_valid"]
    assert not r.extra["guess2_same_as_1"] and abs(r.extra["p_sum"] - 0.9) < 1e-9
    assert r.usage["n_calls"] == 1 and c.prompts[0] == p


def test_top2_guess2_wrong_is_not_the_answer_and_dupe_flagged():
    t, it = _intent()
    other = [lab for lab in t.labels if lab != it.gold][0]
    m = get_method("verbalized_top2")
    r = m.run(it, t, FakeClient("m", [
        '{"guesses": [{"label": "%s", "probability": 0.6}, {"label": "%s", "probability": 0.3}]}' % (other, it.gold)]))
    assert r.answer == other and r.confidence == 0.6 and r.extra["guess2_correct"] is True
    r = m.run(it, t, FakeClient("m", [
        '{"guesses": [{"label": "%s", "probability": 0.6}, {"label": "%s", "probability": 0.3}]}' % (it.gold, it.gold)]))
    assert r.extra["guess2_same_as_1"] is True


def test_top2_malformed_outputs():
    t, it = _intent()
    m = get_method("verbalized_top2")
    # fenced JSON with a percentage and one guess only
    r = m.run(it, t, FakeClient("m", ['```json\n{"guesses": [{"label": "%s", "probability": 90}]}\n```' % it.gold]))
    assert r.answer == it.gold and r.confidence == 0.9 and not r.parse_ok
    assert any("second guess missing" in e for e in r.parse_errors)
    # not JSON at all
    r = m.run(it, t, FakeClient("m", ["G1: foo P1: 0.9"]))
    assert r.answer is None and r.confidence is None and not r.parse_ok
    # broken JSON, regex fallback recovers guess 1 and 2
    broken = '{"guesses": [{"label": "%s", "probability": 0.8}, {"label": "x", "probability": 0.1}' % it.gold
    r = m.run(it, t, FakeClient("m", [broken]))
    assert r.answer == it.gold and r.confidence == 0.8 and r.extra["p2"] == 0.1 and not r.parse_ok
    # invalid label
    r = m.run(it, t, FakeClient("m", ['{"guesses": [{"label": "nope", "probability": 0.5}, {"label": "no", "probability": 0.2}]}']))
    assert r.answer is None and r.confidence == 0.5 and any("not a valid option" in e for e in r.parse_errors)


def test_top2_pairwise_task_format_and_refusal():
    t = get_task("rewardbench")
    it = t.load_items(1, 0)[0]
    m = get_method("verbalized_top2")
    assert '"verdict"' in m.build_prompt(it, t)
    r = m.run(it, t, FakeClient("m", ['{"guesses": [{"verdict": "A", "probability": 0.55}, {"verdict": "B", "probability": 0.45}]}']))
    assert r.answer == "A" and r.confidence == 0.55 and r.extra["guess2_normalized"] == "B"
    s = get_task("sroie")
    with pytest.raises(ValueError):
        m.run(s.load_items(1, 0)[0], s, FakeClient("m", []))


def test_stacking_tier_and_map_registration():
    from analysis import map as M, stacking as S
    assert "llm_judge_x" in M.METHODS and M.FULL["llm_judge_x"] == "Cross-model judge (DeepSeek-V3.2)"
    assert M.FULL["verbalized_top2"] == "Top-2 stated probability"
    feats, methods, checkers = S.TIERS["T1-xjudge"]
    assert feats == S.TIERS["T0"][0] + ["xj"] and checkers is None and "llm_judge_x" in methods
    assert "llm_judge_x" not in S.TIERS["T3"][1] and "xj" not in S.SINGLE   # pre-existing tiers/references unchanged

    class C:  # a cell without / with a cross-judge feature
        def __init__(self, feats): self.feats = feats
    assert not S.tier_applies(C({"vn": 1}), "T1-xjudge") and S.tier_applies(C({"xj": 1}), "T1-xjudge")


def test_top2_parse_top2_direct():
    t, _ = _intent()
    pairs, errs = parse_top2('{"guesses": [{"label": "a", "probability": "0.5"}, {"answer": "b", "p": 0.25}]}', t)
    assert pairs == [("a", 0.5), ("b", 0.25)] and errs == []

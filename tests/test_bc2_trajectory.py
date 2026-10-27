"""bc2 task-adapted Bouchard & Chauhan scorers (methods/reflexive_bc.py),
the trajectory versions of the seven methods (methods/trajectory.py), the
rollout's logprob/temperature options, bind_task in harness.run.build and
analysis.aggregate.drop_superseded. No network, no dataset files."""

import json
import math

import tasks.bfcl_multiturn as MT
from analysis.aggregate import drop_superseded
from harness import run as R
from methods import get_method, trajectory
from methods.reflexive_bc import (PTRUE_PROMPT, PTRUE_TEMPLATE, VC_PROMPT, VC_TEMPLATE, CUSTOMER_SERVICE_SPEC,
                                  PTrueBC, VerbalizedBC, bc2_prompts, bc2_spec, render_bc2)
from models.base import Generation, ModelClient
from tasks.base import Item, Task
from tasks.bfcl import Bfcl
from tasks.humanevalplus import HumanEvalPlus
from tasks.intent import IntentTask
from tasks.rewardbench import RewardBench
from tasks.sroie import Sroie

from test_reflexive_bc import GOLD, FakeClient, _bfcl_item, lp


class Intent(IntentTask):
    name = "fake_intent"
    input_name = "Customer message"

    def _rows(self):
        return [("lost my card", "lost_card"), ("hi", "greeting")]


def bound(name, task):
    m = get_method(name)
    m.bind_task(task)
    return m


# --------------------------------------------------------------------------- bc2

def test_bind_task_versions_and_answer_sources():
    for name in ("p_true_bc", "verbalized_bc"):
        m = bound(name, Bfcl())
        assert m.prompt_version == "bc2" and m.reuses_answers_from == "verbalized_numeric"
        t = bound(name, MT.BfclMultiTurn())
        assert t.prompt_version == "bc1"
    assert bound("verbalized_bc", MT.BfclMultiTurn()).reuses_answers_from == "p_true_bc"
    assert PTrueBC.prompt_version == VerbalizedBC.prompt_version == "bc1"  # class attributes unchanged
    a = R.parse_args(["--task", "bfcl", "--method", "p_true_bc", "--model", "fake"])
    assert R.build(a)[1].prompt_version == "bc2"
    a = R.parse_args(["--task", "bfcl_mt", "--method", "token_logprobs", "--model", "fake"])
    assert R.build(a)[1].reuses_answers_from == "verbalized_numeric"


def test_templates_keep_the_papers_fixed_lines():
    pt, vc = bc2_prompts(CUSTOMER_SERVICE_SPEC)
    for line in PTRUE_PROMPT.split("\n")[-6:]:
        if "successfully" not in line:
            assert line in pt
    assert pt.split("\n")[0] == PTRUE_PROMPT.split("\n")[0]
    assert vc.endswith(VC_PROMPT.split("\n")[-1]) and vc.split("\n")[0] == VC_PROMPT.split("\n")[0]
    assert "{" not in PTRUE_TEMPLATE.format(**bc2_spec(Intent())) + VC_TEMPLATE.format(**bc2_spec(Sroie(), "date"))
    for t in (Intent(), Sroie(), Bfcl(), HumanEvalPlus(), RewardBench()):
        p, v = bc2_prompts(bc2_spec(t, "total"))
        assert "customer-service" not in p and "count as failure." in p and "Guess: <Yes or No>" in v


def test_bc2_classification_single_call():
    t = Intent()
    it = t.all_items()[0]
    m = bound("p_true_bc", t)
    m.prepare({it.id: {"raw_answer": "lost_card"}})
    c = FakeClient(["TRUE"], [lp("TRUE", 0.8)])
    r = m.run(it, t, c)
    assert abs(r.confidence - 0.8) < 1e-9 and r.answer == "lost_card" and r.usage["n_calls"] == 1
    system, user = c.prompts[0]
    assert "intent-classification agent" in system["content"] and "Label: lost_card" in user["content"]
    assert "lost my card" in user["content"] and r.usage["n_calls_reused"] == 1
    v = bound("verbalized_bc", t)
    v.prepare({it.id: {"raw_answer": "lost_card"}})
    assert abs(v.run(it, t, FakeClient(["Guess: No, Probability: 0.6"])).confidence - 0.4) < 1e-9


def test_bc2_extraction_rates_each_field():
    t = Sroie()
    it = Item(id="000", input="SHOP SDN BHD\nTOTAL 9.00", gold=json.dumps(
        {"company": "SHOP SDN BHD", "date": "1/1/2018", "address": "X", "total": "9.00"}))
    raw = {"company": "SHOP SDN BHD", "date": "1/1/2018", "address": "Y", "total": "9.00"}
    m = bound("p_true_bc", t)
    m.prepare({it.id: {"raw_answer": raw}})
    c = FakeClient(["TRUE", "TRUE", "FALSE", "TRUE"],
                   [lp("TRUE", 0.9), lp("TRUE", 0.8), lp("FALSE", 0.7), lp("TRUE", 1.0)])
    r = m.run(it, t, c)
    uc = r.extra["unit_confidence"]
    assert r.usage["n_calls"] == 4 and set(uc) == {"company", "date", "address", "total"}
    assert abs(uc["address"] - 0.3) < 1e-9 and abs(r.confidence - 0.9 * 0.8 * 0.3) < 1e-9
    sys3, user3 = c.prompts[2]
    assert "extracted the address field correctly" in sys3["content"]
    assert "=== Field to evaluate ===\naddress: \"Y\"" in user3["content"] and "1. company:" in user3["content"]
    units = t.units({"item_id": it.id, "answer": r.answer, "gold": it.gold, "extra": r.extra})
    assert [u["confidence"] for u in units] == [uc[f] for f in ("company", "date", "address", "total")]


def test_bc2_tool_use_rates_each_call_and_handles_no_calls():
    t, it = Bfcl(), _bfcl_item()
    raw = [{"name": "spotify.play", "arguments": {"artist": "Adele", "duration": 5}},
           {"name": "spotify.play", "arguments": {"artist": "Adele", "duration": 6}}]
    v = bound("verbalized_bc", t)
    v.prepare({it.id: {"raw_answer": raw}})
    c = FakeClient(["Guess: Yes, Probability: 0.9", "Guess: No, Probability: 0.8"])
    r = v.run(it, t, c)
    assert r.usage["n_calls"] == 2 and abs(r.extra["unit_confidence"]["1"] - 0.2) < 1e-9
    assert "=== Call to evaluate ===\ncall spotify.play" in c.prompts[1][1]["content"]
    v.prepare({it.id: {"raw_answer": []}})
    r0 = v.run(it, t, FakeClient([]))
    assert r0.confidence is None and r0.usage["n_calls"] == 0 and r0.extra["unit_confidence"] == {}
    assert t.item_correct(json.dumps(raw[:1]), GOLD)


def test_bc2_code_and_pairwise_rendering():
    he = HumanEvalPlus()
    it = Item(id="HumanEval/0", input="def f(x):\n    \"\"\"double\"\"\"\n", gold="pass all tests")
    txt = render_bc2(he, it, "def f(x):\n    return 2*x", "def f(x):\n    return 2*x")
    assert "```python\ndef f(x):\n    return 2*x\n```" in txt and "=== Agent's solution ===" in txt
    rb = RewardBench()
    it2 = Item(id="1", input="q", gold="A", meta={"response_a": "ra", "response_b": "rb"})
    assert "Verdict: Response B" in render_bc2(rb, it2, "B", "B")
    assert "judge agent" in bc2_prompts(bc2_spec(rb))[0]


def test_bc2_missing_answer_makes_no_call():
    t = Intent()
    m = bound("p_true_bc", t)
    m.prepare({})
    r = m.run(t.all_items()[0], t, FakeClient([]))
    assert r.confidence is None and not r.parse_ok and r.usage["n_calls"] == 0


def test_drop_superseded():
    rows = [{"variant": "bfcl", "model": "m", "method": "p_true_bc", "prompt_version": v} for v in ("bc1", "bc2")]
    rows += [{"variant": "bfcl_mt", "model": "m", "method": "p_true_bc", "prompt_version": "bc1"},
             {"variant": "bfcl", "model": "m2", "method": "verbalized_bc", "prompt_version": "bc1"}]
    kept = drop_superseded(rows)
    assert [(r["variant"], r["model"], r["prompt_version"]) for r in kept] == [
        ("bfcl", "m", "bc2"), ("bfcl_mt", "m", "bc1"), ("bfcl", "m2", "bc1")]


# --------------------------------------------------------------------------- trajectories

class FakeTraj(Task):
    name = "fake_traj"
    trajectory = True
    answer_noun = "trajectory"

    def __init__(self):
        self.calls = []

    def all_items(self):
        return []

    def build_prompt(self, item):
        return "TOOLS"

    def check_question(self):
        return "Is it right?"

    def rollout(self, item, client, temperature=0.0, logprobs=False):
        self.calls.append((temperature, logprobs))
        g = client.generate([{"role": "user", "content": "go"}], temperature=temperature)
        raw = {"turns": [[["f(x=1)"]]], "messages": [
            {"role": "user", "content": "do f"}, {"role": "assistant", "content": "[f(x=1)]"},
            {"role": "user", "content": "[{'role': 'tool', 'name': 'f(x=1)', 'content': 'ok'}]"},
            {"role": "assistant", "content": "Done."}], "stop": "done"}
        if logprobs:
            raw["gen_logprobs"] = [[math.log(0.5) * 4, 4, True], [math.log(0.9), 1, False]]
        return raw, [g]

    def normalize_answer(self, raw):
        return None if raw is None else json.dumps({"turns": raw["turns"]})

    def grade(self, prediction, item):
        return prediction is not None


def test_trajectory_verbalized_numeric_rolls_out_with_logprobs_and_asks_once():
    t, it = FakeTraj(), Item(id="t0", input="do f", gold="{}")
    c = FakeClient(["[f(x=1)]", '{"confidence": 70}'])
    r = get_method("verbalized_numeric").run(it, t, c)
    assert t.calls == [(0.0, True)] and abs(r.confidence - 0.7) < 1e-9 and r.usage["n_calls"] == 2
    assert r.usage["n_rollout_calls"] == 1 and r.raw_answer["gen_logprobs"]
    follow = c.prompts[1]
    assert follow[0] == {"role": "system", "content": "TOOLS"} and follow[-2]["content"] == "Done."
    assert follow[-1]["role"] == "user" and "all of the user's requests" in follow[-1]["content"]
    prior = {it.id: {"raw_answer": r.raw_answer, "confidence": r.confidence}}
    # verbalized_categorical: same rollout, one follow-up call
    vc = bound("verbalized_categorical", t)
    assert vc.reuses_answers_from == "verbalized_numeric"
    vc.prepare(prior)
    r2 = vc.run(it, t, FakeClient(['{"confidence": "Medium"}']))
    assert r2.answer == r.answer and r2.confidence == 0.6 and r2.usage["n_calls"] == 1
    # token_logprobs: no calls, geometric mean over the call messages only
    tl = bound("token_logprobs", t)
    tl.prepare(prior)
    r3 = tl.run(it, t, FakeClient([]))
    assert abs(r3.confidence - 0.5) < 1e-9 and r3.usage["n_calls"] == 0 and r3.extra["n_call_tokens"] == 4
    # p_true / llm_judge / adversarial on the transcript
    pt = get_method("p_true")
    pt.prepare(prior)
    c4 = FakeClient(['{"p_correct": 40}'])
    assert abs(pt.run(it, t, c4).confidence - 0.4) < 1e-9
    assert "Proposed trajectory: \nUSER: do f" in c4.prompts[0] and "Is it right?" in c4.prompts[0]
    lj = get_method("llm_judge")
    lj.prepare(prior)
    assert abs(lj.run(it, t, FakeClient(['{"reasoning": "x", "p_correct": 90}'])).confidence - 0.9) < 1e-9
    ad = get_method("adversarial")
    ad.prepare(prior)
    c5 = FakeClient(['{"alternative": "turn 1", "argument": "wrong arg"}', '{"confidence": 30, "would_switch": true}'])
    r6 = ad.run(it, t, c5)
    assert abs(r6.confidence - 0.3) < 1e-9 and r6.extra["would_switch"] and abs(r6.extra["delta"] + 0.4) < 1e-9
    assert "(your stated confidence: 70/100)" in c5.prompts[1] and "wrong arg" in c5.prompts[1]


def test_trajectory_methods_refuse_without_cached_rollout():
    t, it = FakeTraj(), Item(id="t0", input="do f", gold="{}")
    for name in ("verbalized_categorical", "token_logprobs", "p_true", "llm_judge", "adversarial"):
        m = bound(name, t)
        m.prepare({})
        try:
            m.run(it, t, FakeClient([]))
            raise AssertionError(name)
        except RuntimeError:
            pass


def test_followup_appends_to_a_trailing_tool_message():
    raw = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "[f()]"},
                        {"role": "user", "content": "[{'role': 'tool'}]"}]}
    msgs = trajectory._followup_msgs(FakeTraj(), Item(id="x", input="", gold=""), raw, "HOW SURE?")
    assert len(msgs) == 4 and msgs[-1]["content"].endswith("HOW SURE?") and msgs[-1]["content"].startswith("[{")


def test_cluster_by_state_and_self_consistency(monkeypatch):
    assert trajectory.cluster_by_state([{"a": 1}, {"a": 2}, {"a": 1}, {"a": 3}, {"a": 2}]) == [0, 1, 0, 2, 1]
    t, it = FakeTraj(), Item(id="t0", input="do f", gold="{}", meta={"entry": {"question": [[]]}})
    states = iter([[1], [2], [2], [1], [3]])
    monkeypatch.setattr(MT, "turn_states", lambda turns, entry: next(states))
    sc = get_method("self_consistency", n_samples=5, temperature=1.0)
    r = sc.run(it, t, FakeClient(["a"] * 5))
    assert t.calls == [(1.0, False)] * 5 and r.confidence == 0.4 and r.extra["cluster_sizes"] == [2, 2, 1]
    assert r.extra["tie"] and r.extra["clusters"][0] == 0 and r.usage["n_calls"] == 5
    assert r.extra["exact_calls_agreement"] == 1.0


def test_bfcl_mt_rollout_options(monkeypatch):
    class Env:
        def __init__(self, entry):
            pass

        def execute(self, calls):
            return ["ok"] * len(calls)

    monkeypatch.setattr(MT, "Env", Env)
    monkeypatch.setattr(MT, "system_prompt", lambda entry: "SYS")
    entry = {"question": [[{"role": "user", "content": "q1"}], [{"role": "user", "content": "q2"}]]}
    it = Item(id="m0", input="", gold="", meta={"entry": entry})
    c = FakeClient(["[f(x=1)]", "done", "nothing to do"], [lp("[f", 0.5) + lp("(x=1)]", 1.0), lp("done", 0.9),
                                                           lp("no", 0.8)])
    raw, gens = MT.BfclMultiTurn().rollout(it, c, logprobs=True)
    assert raw["turns"] == [[["f(x=1)"]], []] and len(gens) == 3
    g = raw["gen_logprobs"]
    assert g[0][1] == 2 and g[0][2] is True and abs(g[0][0] - math.log(0.5)) < 1e-6 and g[1][2] is False
    raw2, _ = MT.BfclMultiTurn().rollout(it, FakeClient(["done", "done"]))
    assert "gen_logprobs" not in raw2 and raw2["turns"] == [[], []]


def test_turn_states_replays_through_env(monkeypatch):
    class Inst:
        def __init__(self):
            self.n = 0
            self._hidden = 1

    class Env:
        def __init__(self, entry):
            self.instances = {"A": Inst()}

        def execute(self, calls):
            self.instances["A"].n += len(calls)
            return []

    monkeypatch.setattr(MT, "Env", Env)
    entry = {"question": [[], [], []]}
    assert MT.turn_states([[["f()"], ["g()", "h()"]], []], entry) == [{"A": {"n": 3}}, {"A": {"n": 3}},
                                                                     {"A": {"n": 3}}]

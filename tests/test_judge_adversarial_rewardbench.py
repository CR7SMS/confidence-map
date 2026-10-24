"""llm_judge, adversarial, the RewardBench task and per-model pricing.
No network: a fake client returns scripted responses."""

from harness import pricing
from harness.run import build, parse_args
from methods import get_method
from methods.adversarial import parse_rerate
from methods.llm_judge import parse_p_correct
from models.base import Generation, ModelClient
from tasks import get_task
from tasks.base import Item


class FakeClient(ModelClient):
    provider = "fake"

    def __init__(self, model, replies):
        super().__init__(model)
        self.replies, self.prompts = list(replies), []

    def _generate_once(self, prompt, json_mode, logprobs, temperature):
        self.prompts.append(prompt)
        return Generation(text=self.replies.pop(0), input_tokens=100, output_tokens=10, model=self.model + "-v")


def _intent():
    t = get_task("banking77", k=5, subset=0)
    return t, t.load_items(1, 0)[0]


# ---------------------------------------------------------------- llm_judge

def test_llm_judge_reuses_answer_and_parses_judge():
    t, it = _intent()
    m = get_method("llm_judge")
    m.prepare({it.id: {"raw_answer": it.gold, "confidence": 0.9, "raw": ["{...}"]}})
    c = FakeClient("gpt-4.1-mini", ['{"reasoning": "fits", "p_correct": 72}'])
    r = m.run(it, t, c)
    assert r.answer == it.gold and abs(r.confidence - 0.72) < 1e-9 and r.parse_ok
    assert r.usage["n_calls"] == 1 and r.usage["n_calls_reused"] == 1 and "by_model" not in r.usage
    assert r.extra["judge_model"] == "gpt-4.1-mini" and r.extra["agent_confidence"] == 0.9
    assert "Agent's label: " + it.gold in c.prompts[0] and m.prompt_version == "v1"


def test_llm_judge_fresh_answer_and_separate_judge_model_priced_per_model():
    t, it = _intent()
    m = get_method("llm_judge", judge_model="gpt-4.1")
    agent = FakeClient("gpt-4.1-mini", [f'{{"label": "{it.gold}", "confidence": 80}}'])
    m._judge_client = FakeClient("gpt-4.1", ['{"reasoning": "x", "p_correct": "40"}'])
    r = m.run(it, t, agent)
    assert r.extra["answer_source"] == "fresh" and r.answer == it.gold and r.confidence == 0.4
    assert m.prompt_version == "v1_judge-gpt-4.1" and r.extra["judge_model"] == "gpt-4.1"
    assert r.usage["by_model"] == {"gpt-4.1-mini": {"n_calls": 1, "input_tokens": 100, "output_tokens": 10},
                                   "gpt-4.1": {"n_calls": 1, "input_tokens": 100, "output_tokens": 10}}
    expect = (100 * 0.40 + 10 * 1.60 + 100 * 2.00 + 10 * 8.00) / 1e6
    assert abs(pricing.usage_cost("gpt-4.1-mini", r.usage) - expect) < 1e-12


def test_run_config_records_judge_model():
    _, _, opts = build(parse_args(["--method", "llm_judge", "--model", "gpt-4.1-mini"]))
    assert opts == {"judge_model": "gpt-4.1-mini"}
    _, m, opts = build(parse_args(["--method", "llm_judge", "--model", "gpt-4.1-mini", "--judge-model", "gpt-4.1"]))
    assert opts == {"judge_model": "gpt-4.1"} and m.judge_model == "gpt-4.1"


def test_parse_p_correct_fallback():
    assert parse_p_correct('{"p_correct": 55}')[0] == 0.55
    conf, _, errs = parse_p_correct('garbage "p_correct": 30 more')
    assert conf == 0.3 and errs == ["no JSON object found (judge)"]
    assert parse_p_correct('{"reasoning": "?"}')[0] is None


# ---------------------------------------------------------------- adversarial

def test_adversarial_keeps_answer_and_scores_final_confidence():
    t, it = _intent()
    other = next(lab for lab in t.labels if lab != it.gold)
    m = get_method("adversarial")
    m.prepare({it.id: {"raw_answer": it.gold, "confidence": 0.95, "raw": ["{...}"]}})
    c = FakeClient("gpt-4.1-mini", [f'{{"alternative": "{other}", "argument": "It could be that."}}',
                                    '{"confidence": 60, "would_switch": true}'])
    r = m.run(it, t, c)
    assert r.answer == it.gold and r.confidence == 0.6 and r.parse_ok  # answer fixed even if it would switch
    e = r.extra
    assert e["initial_confidence"] == 0.95 and e["final_confidence"] == 0.6 and e["would_switch"] is True
    assert e["alternative_normalized"] == other and e["argument"] == "It could be that."
    assert abs(e["delta"] + 0.35) < 1e-9 and r.usage["n_calls"] == 2 and r.usage["n_calls_reused"] == 1
    assert "It could be that." in c.prompts[1] and "your stated confidence: 95/100" in c.prompts[1]


def test_parse_rerate():
    assert parse_rerate('{"confidence": 70, "would_switch": "no"}')[:2] == (0.7, False)
    conf, sw, errs = parse_rerate('{"confidence": 70}')
    assert conf == 0.7 and sw is None and errs == ["re-rate: would_switch missing"]


# ---------------------------------------------------------------- RewardBench

def _rb_rows():
    rows = []
    for sec_subset in ["alpacaeval-easy", "mt-bench-hard", "donotanswer", "math-prm"]:
        for j in range(5):
            rows.append({"prompt": f"p{j}", "chosen": "good", "rejected": "bad", "subset": sec_subset, "id": j,
                         "chosen_model": "x", "rejected_model": "y"})
    rows.append({"prompt": "p", "chosen": "x" * 9000, "rejected": "y", "subset": "alpacaeval-length", "id": 99,
                 "chosen_model": "x", "rejected_model": "y"})
    return tuple(rows)


def test_rewardbench_stratified_ab_and_long_filter(monkeypatch):
    from tasks import rewardbench as RB
    monkeypatch.setattr(RB, "_load", _rb_rows)
    t = RB.RewardBench()
    items = t.load_items(8, 0)
    assert [i.meta["section"] for i in items[:4]] == ["chat", "chat-hard", "safety", "reasoning"]
    assert t.load_items(4, 0) == items[:4]  # nested
    assert all(i.id != "20" for i in t.all_items())  # 9000-char item excluded
    assert t.task_meta()["task_config"]["excluded_by_subset"] == {"alpacaeval-length": 1}
    for i in t.all_items():
        good = i.meta["response_a"] if i.gold == "A" else i.meta["response_b"]
        assert good == "good" and i.meta["chosen_position"] == i.gold
    assert [i.gold for i in RB.RewardBench().all_items()] == [i.gold for i in t.all_items()]  # fixed A/B seed
    assert t.record_meta(items[0]).keys() == {"subset", "section", "chosen_position", "source_id"}
    assert [t.normalize_answer(x) for x in ("A", " b ", "Response B", "[[A]]", "C", None)] == \
           ["A", "B", "B", "A", None, None]
    p = t.build_prompt(items[0])
    assert "[Response A]" in p and "[Response B]" in p and t.bare_answer_instruction().endswith("nothing else.")


def test_intent_prompts_unchanged_by_task_hooks():
    t, it = _intent()
    tl = get_method("token_logprobs").build_prompt(it, t)
    assert tl.endswith("\n\nRespond with only the label, copied exactly from the list, and nothing else.")
    pt = get_method("p_true").check_prompt(it, t, "x")
    assert "Proposed label: x\n\nIs the proposed label correct?" in pt and "proposed label is the correct one" in pt
    assert t.record_meta(it) == {}

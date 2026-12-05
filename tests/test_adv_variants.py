"""adv_short / adv_merged / topk_verbal (methods/adv_variants.py): paired with the VN answer. No network."""

import json

from methods import get_method
from methods.adversarial import Adversarial
from methods.verbalized_top2 import VerbalizedTop2
from models.base import Generation, ModelClient
from tasks import get_task
from tasks.base import Item

TASK = get_task("sst2")
F = TASK.answer_field
ITEM = Item(id="7", input="a fine film", gold="positive")
VN_REC = {"7": {"raw_answer": "positive", "confidence": 0.9, "raw": ['{"x": 1}']}}


class Fake(ModelClient):
    provider = "fake"
    supports_logprobs = True

    def __init__(self, replies):
        super().__init__("gpt-4.1", max_output_tokens=1024)
        self.replies, self.calls = list(replies), []

    def _generate_once(self, prompt, json_mode, logprobs, temperature):
        self.calls.append({"prompt": prompt, "max": self.max_output_tokens, "json": json_mode})
        return Generation(text=self.replies.pop(0), input_tokens=100, output_tokens=10, model=self.model)


def make(name):
    m = get_method(name)
    m.bind_task(TASK)
    m.prepare(VN_REC)
    return m


def test_all_reuse_vn_and_are_registered():
    for n in ("adv_short", "adv_merged", "topk_verbal"):
        m = make(n)
        assert m.reuses_answers_from == "verbalized_numeric" and m.name == n


def test_adv_short_caps_attack_only_and_keeps_rerate():
    c = Fake(['{"alternative": "negative", "argument": "meh."}', '{"confidence": 60, "would_switch": false}'])
    r = make("adv_short").run(ITEM, TASK, c)
    assert [x["max"] for x in c.calls] == [80, 1024] and c.calls[0]["json"]
    assert "2-3 short sentences" in c.calls[0]["prompt"] and "at most 4 sentences" not in c.calls[0]["prompt"]
    adv = Adversarial()
    assert c.calls[1]["prompt"] == adv.rerate_prompt(ITEM, TASK, "positive", 0.9, "negative", "meh.")
    assert r.confidence == 0.6 and r.answer == "positive" and r.usage["n_calls"] == 2
    assert c.max_output_tokens == 1024  # restored


def test_adv_short_truncated_attack_falls_back_to_raw_text():
    c = Fake(['{"alternative": "negative", "argument": "cut of', '{"confidence": 50, "would_switch": true}'])
    r = make("adv_short").run(ITEM, TASK, c)
    assert r.confidence == 0.5 and any("argument missing" in e for e in r.parse_errors)


def test_adv_merged_one_call_parses_final_number():
    c = Fake(['{"argument": "could be negative", "confidence": 72}'])
    r = make("adv_merged").run(ITEM, TASK, c)
    assert len(c.calls) == 1 and "(your stated confidence: 90/100)" in c.calls[0]["prompt"]
    assert "You answered: positive" in c.calls[0]["prompt"] and c.calls[0]["json"]
    assert r.confidence == 0.72 and r.answer == "positive" and r.usage["n_calls"] == 1
    assert r.extra["argument"] == "could be negative" and r.extra["delta"] == -0.18
    c2 = Fake(["I think it is fine."])
    r2 = make("adv_merged").run(ITEM, TASK, c2)
    assert r2.confidence is None and not r2.parse_ok


def guesses(a, pa, b, pb):
    return json.dumps({"guesses": [{F: a, "probability": pa}, {F: b, "probability": pb}]})


def test_topk_uses_tian_prompt_and_maps_to_vn_answer():
    c = Fake([guesses("positive", 0.8, "negative", 0.2)])
    r = make("topk_verbal").run(ITEM, TASK, c)
    assert c.calls[0]["prompt"] == VerbalizedTop2().build_prompt(ITEM, TASK)
    assert r.confidence == 0.8 and r.extra["vn_in_top2"] and r.extra["own_top1_is_vn_answer"]
    # the model's own top guess differs from VN: confidence = probability it gives to the VN answer (guess 2)
    r = make("topk_verbal").run(ITEM, TASK, Fake([guesses("negative", 0.7, "positive", 0.3)]))
    assert r.confidence == 0.3 and not r.extra["own_top1_is_vn_answer"] and r.answer == "positive"
    # neither guess is the VN answer -> 0.0 ; unparsable -> None
    r = make("topk_verbal").run(ITEM, TASK, Fake([guesses("neutral", 0.7, "negative", 0.3)]))
    assert r.confidence == 0.0 and not r.extra["vn_in_top2"]
    r = make("topk_verbal").run(ITEM, TASK, Fake(["no idea"]))
    assert r.confidence is None and not r.parse_ok
    # both guesses equal the VN answer: the larger probability
    r = make("topk_verbal").run(ITEM, TASK, Fake([guesses("positive", 0.6, "positive", 0.4)]))
    assert r.confidence == 0.6
    # percentages are rescaled by parse_top2
    r = make("topk_verbal").run(ITEM, TASK, Fake([guesses("positive", 85, "negative", 15)]))
    assert abs(r.confidence - 0.85) < 1e-9

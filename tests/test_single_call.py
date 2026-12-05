"""single_call (methods/single_call.py): one reply -> answer + token-logprob,
verbalized numeric and categorical confidences; span alignment robust to the
trailing special token DeepInfra appends to logprobs.content. No network."""

import json
import math
import re

import pytest

from harness.run import run_metrics
from methods import get_method
from methods.single_call import align_tokens, code_prompt, flat_prompt, parse_code_reply, structured_prompt
from models.base import Generation, ModelClient
from tasks.base import Item, Task
from tasks.bfcl import Bfcl
from tasks.humanevalplus import HumanEvalPlus
from tasks.rewardbench import RewardBench
from tasks.sroie import Sroie


def tokenize(text: str, lp: dict[str, float] | None = None, trailing: str | None = "<|eot_id|>"):
    """Fake tokens: word / punctuation chunks; logprob -0.01 unless a chunk is in lp."""
    lp = lp or {}
    toks = [{"token": t, "logprob": lp.get(t, -0.01), "top": [{"token": t, "logprob": lp.get(t, -0.01)}]}
            for t in re.findall(r'\s+|\w+|[^\w\s]', text)]
    assert "".join(t["token"] for t in toks) == text
    if trailing:
        toks.append({"token": trailing, "logprob": -0.5, "top": []})
    return toks


class FakeClient(ModelClient):
    provider = "fake"
    supports_logprobs = True

    def __init__(self, replies, logprobs):
        super().__init__("fake-model")
        self.replies, self.lps, self.calls = list(replies), list(logprobs), []

    def _generate_once(self, prompt, json_mode, logprobs, temperature):
        self.calls.append({"prompt": prompt, "json_mode": json_mode, "logprobs": logprobs, "temperature": temperature})
        return Generation(text=self.replies.pop(0), input_tokens=100, output_tokens=10, model=self.model,
                          logprobs=self.lps.pop(0) if logprobs else None)


class TinyIntent(Task):
    name = "tiny"
    answer_field = "label"

    def all_items(self):
        return []

    def build_prompt(self, item):
        return "Classify: " + item.input

    def answer_description(self):
        return "one label"

    def normalize_answer(self, raw):
        return raw if raw in ("card_arrival", "card_linking") else None

    def grade(self, prediction, item):
        return prediction == item.gold


# ---------------------------------------------------------------- alignment

def test_align_drops_trailing_special_token_and_exact_offsets():
    text = '{"label": "card_arrival"}'
    offs, info = align_tokens(text, tokenize(text))
    assert info == {"n_trailing_special_dropped": 1, "exact": True}
    assert len(offs) == len(tokenize(text)) - 1 and offs[-1][1] == len(text)
    for tail in ("<|im_end|>", "<|endoftext|>"):
        assert align_tokens(text, tokenize(text, trailing=tail))[1]["n_trailing_special_dropped"] == 1


def test_align_approximate_when_tokens_differ_from_text():
    text = '{"label": "café"}'
    toks = tokenize(text, trailing=None)
    i = next(k for k, t in enumerate(toks) if t["token"] == "café")
    toks[i:i + 1] = [{"token": "caf", "logprob": -0.1, "top": []}, {"token": "�", "logprob": -0.2, "top": []}]
    offs, info = align_tokens(text, toks)
    assert not info["exact"]
    a, b = text.index('"café"'), text.index('"café"') + len('"café"')
    inside = [lp for s, e, lp in offs if s < b and a < e]
    assert -0.1 in inside and -0.2 in inside  # both pieces land in the value span


# ---------------------------------------------------------------- classification / rewardbench

def test_flat_one_call_three_signals_tl_is_value_span_product():
    reply = '{"label": "card_arrival", "confidence": 80, "confidence_level": "High"}'
    lps = tokenize(reply, {"card_arrival": -0.3, "80": -1.0, "High": -2.0})
    client = FakeClient([reply], [lps])
    m = get_method("single_call")
    r = m.run(Item("1", "where is my card", "card_arrival"), TinyIntent(), client)
    assert len(client.calls) == 1 and client.calls[0]["logprobs"] and client.calls[0]["json_mode"]
    assert client.calls[0]["temperature"] == 0.0
    assert r.answer == "card_arrival" and r.parse_ok and r.usage["n_calls"] == 1
    # tokens of '"card_arrival"': the two quotes + the label (each -0.01 except the label)
    assert r.extra["conf_tl"] == pytest.approx(math.exp(-0.3 - 0.02))
    assert r.confidence == r.extra["conf_tl"]  # the trailing <|eot_id|> (-0.5) is not in the span
    assert r.extra["conf_vn"] == 0.8 and r.extra["conf_vc"] == 0.9 and r.extra["level"] == "High"
    assert r.extra["tl_n_tokens"] == 3 and r.extra["vn_first_token_top"][0][0] == "80"


def test_flat_prompt_asks_answer_then_both_confidences():
    p = flat_prompt(Item("1", "x", "A", meta={"response_a": "a", "response_b": "b"}), RewardBench())
    assert p.index('"verdict"') < p.index('"confidence"') < p.index('"confidence_level"')
    assert "0 to 100" in p and "High" in p and "Low" in p


def test_flat_rewardbench_and_missing_level():
    reply = '{"verdict": "B", "confidence": 65}'
    r = get_method("single_call").run(Item("7", "p", "B", meta={"response_a": "a", "response_b": "b"}),
                                      RewardBench(), FakeClient([reply], [tokenize(reply, {"B": -0.7})]))
    assert r.answer == "B" and r.extra["conf_tl"] == pytest.approx(math.exp(-0.7 - 0.02))
    assert r.extra["conf_vn"] == 0.65 and r.extra["conf_vc"] is None and not r.parse_ok


def test_flat_no_logprobs_keeps_verbalized():
    reply = '{"label": "card_linking", "confidence": 40, "confidence_level": "Low"}'
    client = FakeClient([reply], [None])
    r = get_method("single_call").run(Item("1", "x", "card_arrival"), TinyIntent(), client)
    assert r.confidence is None and r.extra["conf_vn"] == 0.4 and r.extra["conf_vc"] == 0.3
    assert "no logprobs returned" in r.parse_errors


# ---------------------------------------------------------------- structured

GOLD = {"company": "ABC HO TRADING", "date": "09/01/2019", "address": "NO.2", "total": "31.00"}


def test_sroie_per_field_spans_exclude_confidence():
    t = Sroie()
    reply = json.dumps({f: {"value": GOLD[f] if f != "date" else "01/09/2019", "confidence": c, "confidence_level": lv}
                        for f, c, lv in zip(GOLD, (90, 30, 80, 70), ("High", "Low", "High", "Medium"))})
    lps = tokenize(reply, {"ABC": -0.2, "01": -0.4, "31": -0.6, "90": -3.0, "High": -3.0})
    p = structured_prompt(Item("005", "receipt", json.dumps(GOLD)), t)
    assert '"confidence_level": "<High|Medium|Low>"' in p and p.count("confidence_level") == 4
    item = Item("005", "receipt", json.dumps(GOLD))
    r = get_method("single_call").run(item, t, FakeClient([reply], [lps]))
    ex = r.extra
    assert r.parse_ok, r.parse_errors
    assert set(ex["unit_conf_tl"]) == set(GOLD) and ex["unit_confidence"] == ex["unit_conf_tl"]
    # company value tokens: 2 quotes + ABC(-0.2) + 2 spaces + HO + TRADING = -0.2 - 6*0.01
    assert ex["unit_conf_tl"]["company"] == pytest.approx(math.exp(-0.2 - 0.06))
    assert ex["unit_conf_vn"] == {"company": 0.9, "date": 0.3, "address": 0.8, "total": 0.7}
    assert ex["unit_conf_vc"]["date"] == 0.3 and ex["levels"]["total"] == "Medium"
    assert ex["conf_vn"] == pytest.approx(0.9 * 0.3 * 0.8 * 0.7) and r.confidence == ex["conf_tl"]
    rec = {"item_id": item.id, "gold": item.gold, "answer": r.answer, "raw_answer": r.raw_answer,
           "confidence": r.confidence, "correct": t.grade(r.answer, item), "parse_ok": r.parse_ok,
           "usage": r.usage, "extra": ex}
    us = t.units(rec)
    assert [u["correct"] for u in us] == [True, False, True, True]
    assert us[0]["confidence"] == ex["unit_conf_tl"]["company"]
    assert run_metrics([rec], t)["n"] == 4


def test_bfcl_per_call_span_is_name_and_arguments():
    t = Bfcl()
    calls = [{"name": "area", "arguments": {"r": 2}, "confidence": 95, "confidence_level": "High"},
             {"name": "vol", "arguments": {"r": 3}, "confidence": 40, "confidence_level": "Low"}]
    reply = json.dumps({"calls": calls})
    lps = tokenize(reply, {"area": -0.1, "vol": -0.9, "3": -0.5, "95": -4.0, "Low": -4.0})
    funcs = [{"name": "area", "parameters": {"properties": {"r": {"type": "integer"}}, "required": ["r"]}},
             {"name": "vol", "parameters": {"properties": {"r": {"type": "integer"}}, "required": ["r"]}}]
    item = Item("parallel_1", "q", json.dumps({"category": "parallel", "calls": [{"area": {"r": [2]}}, {"vol": {"r": [3]}}],
                                                "functions": funcs}), meta={"category": "parallel", "functions": funcs})
    r = get_method("single_call").run(item, t, FakeClient([reply], [lps]))
    ex = r.extra
    assert r.parse_ok, r.parse_errors
    assert json.loads(r.answer) == [{"name": "area", "arguments": {"r": 2}}, {"name": "vol", "arguments": {"r": 3}}]
    assert ex["unit_conf_vn"] == {"0": 0.95, "1": 0.4} and ex["levels"] == {"0": "High", "1": "Low"}
    # call 1: '"vol"' (2 quotes + vol) and '{"r": 3}' ({ " r " : space 3 } = 8 tokens incl. 3 at -0.5)
    assert ex["unit_conf_tl"]["1"] == pytest.approx(math.exp(-0.9 - 0.02 - 0.5 - 7 * 0.01))
    assert ex["unit_conf_tl"]["0"] > ex["unit_conf_tl"]["1"]
    assert all("confidence_level" not in c for c in r.raw_answer)


# ---------------------------------------------------------------- code

def test_code_reply_parsing_and_mean_logprob():
    code = "def add(a, b):\n    return a + b\n"
    reply = f"```python\n{code}```\nConfidence: 85\nConfidence level: High"
    assert parse_code_reply(reply)[0] == code and parse_code_reply(reply)[2:] == ("85", "High")
    assert parse_code_reply(code + "\nConfidence: 70%")[2] == "70%"
    lps = tokenize(reply, {"add": -1.0, "85": -5.0})
    item = Item("HumanEval/0", "def add(a, b):\n", "pass all tests", meta={"entry_point": "add"})
    t = HumanEvalPlus()
    client = FakeClient([reply], [lps])
    r = get_method("single_call").run(item, t, client)
    assert not client.calls[0]["json_mode"] and "```python" in code_prompt(item, t)
    assert r.answer is not None and "return a + b" in r.answer and r.raw_answer == code
    n = r.extra["tl_n_tokens"]
    assert n == len(tokenize(code, trailing=None))  # only the code's tokens (no fence, no confidence)
    assert r.extra["conf_tl"] == pytest.approx(math.exp((-1.0 - (n - 1) * 0.01) / n))
    assert r.extra["conf_vn"] == 0.85 and r.extra["conf_vc"] == 0.9 and r.extra["reduce"] == "mean"


def test_single_call_trajectory_reuses_rollout_one_followup():
    class Traj(TinyIntent):
        trajectory = True

        def normalize_answer(self, raw):
            return json.dumps({"turns": raw["turns"]})

    m = get_method("single_call")
    m.bind_task(Traj())
    assert m.reuses_answers_from == "verbalized_numeric"
    raw = {"turns": [[["f(a=1)"]]], "stop": "done", "messages": [{"role": "user", "content": "go"},
           {"role": "assistant", "content": "[f(a=1)]"}], "gen_logprobs": [[-0.5, 5, True], [-1.0, 5, False]]}
    item = Item("t1", "go", "x")
    m.prepare({"t1": {"raw_answer": raw, "confidence": 0.9}})
    client = FakeClient(['{"confidence": 70, "confidence_level": "Medium"}'], [])
    task = Traj()
    task.build_prompt = lambda it: "SYS"
    r = m.run(item, task, client)
    assert len(client.calls) == 1 and r.usage["n_calls"] == 1
    assert r.extra["conf_vn"] == 0.7 and r.extra["level"] == "Medium"
    assert r.confidence == r.extra["conf_tl"] == pytest.approx(math.exp(-0.5 / 5))
    assert r.parse_ok

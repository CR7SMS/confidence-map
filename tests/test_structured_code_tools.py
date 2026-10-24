"""Extraction (SROIE), tool use (BFCL), code (HumanEval+) and the RewardBench
flipped order: scoring, checkers, per-unit methods and the code sandbox.
No network: fake clients return scripted replies; no dataset files needed."""

import json
import math
import os

import pytest

from harness.run import run_metrics
from methods import get_method
from models.base import Generation, ModelClient
from tasks import sandbox
from tasks.base import Item
from tasks.bfcl import Bfcl, check_call, match_calls, standardize
from tasks.humanevalplus import ExecCache, HumanEvalPlus, extract_code, inputs_source
from tasks.sroie import Sroie, normalize_field
from tasks.structured import element_spans, member_spans


class FakeClient(ModelClient):
    provider = "fake"
    supports_logprobs = True

    def __init__(self, replies, logprobs=None, model="gpt-4.1-mini"):
        super().__init__(model)
        self.replies, self.lps, self.prompts = list(replies), list(logprobs or []), []

    def _generate_once(self, prompt, json_mode, logprobs, temperature):
        self.prompts.append(prompt)
        return Generation(text=self.replies.pop(0), input_tokens=100, output_tokens=10, model=self.model,
                          logprobs=self.lps.pop(0) if logprobs else None)


GOLD = {"company": "ABC HO TRADING", "date": "09/01/2019", "address": "NO.2&4, JALAN HARMONI 3/2", "total": "31.00"}


def _sroie_item():
    return Item(id="005", input="ABC HO TRADING\nNO.2&4, JALAN HARMONI 3/2\nTOTAL RM31.00", gold=json.dumps(GOLD))


def _rec(task, item, r):
    return {"item_id": item.id, "gold": item.gold, "answer": r.answer, "raw_answer": r.raw_answer,
            "confidence": r.confidence, "correct": task.grade(r.answer, item), "parse_ok": r.parse_ok,
            "usage": r.usage, "extra": r.extra}


# ---------------------------------------------------------------- JSON spans

def test_member_and_element_spans():
    t = '{"a": "x y", "b": [1, {"c": 2}],  "d": 3}'
    s = member_spans(t, 0)
    assert t[slice(*s["a"])] == '"x y"' and t[slice(*s["d"])] == "3"
    assert [t[slice(*e)] for e in element_spans(t, s["b"][0])] == ["1", '{"c": 2}']


# ---------------------------------------------------------------- SROIE

def test_sroie_normalization_and_units():
    assert normalize_field("total", "RM 1,031.0") == "1031.00" and normalize_field("total", "9") == "9.00"
    assert normalize_field("company", " abc  ho trading. ") == "ABCHOTRADING"
    t, it = Sroie(), _sroie_item()
    ans = t.normalize_answer({**GOLD, "total": "31", "address": "NO.2&4,JALAN HARMONI 3/2"})
    assert t.grade(ans, it)
    us = t.grade_units(t.normalize_answer({**GOLD, "date": "09/01/2018"}), it.gold)
    assert [u["correct"] for u in us] == [True, False, True, True]
    assert not t.grade(t.normalize_answer({**GOLD, "date": "x"}), it) and not t.grade(None, it)


def test_sroie_vote_is_per_field_majority():
    t = Sroie()
    a = [t.normalize_answer({**GOLD, "total": v}) for v in ("31.00", "31", "30.00", "29")] + [None]
    ans, conf, info = t.vote(a)
    assert json.loads(ans)["total"] == "31.00" and conf["total"] == 2 / 5 and conf["company"] == 4 / 5


def test_sroie_verbalized_numeric_per_field():
    t, it = Sroie(), _sroie_item()
    reply = json.dumps({f: {"value": GOLD[f] if f != "date" else "01/09/2019", "confidence": c}
                        for f, c in zip(GOLD, (90, 40, 80, 100))})
    r = get_method("verbalized_numeric").run(it, t, FakeClient([reply]))
    assert r.extra["unit_confidence"] == {"company": 0.9, "date": 0.4, "address": 0.8, "total": 1.0}
    assert abs(r.confidence - 0.9 * 0.4 * 0.8) < 1e-9 and r.parse_ok
    us = t.units(_rec(t, it, r))
    assert [(u["unit"], u["correct"], u["confidence"]) for u in us][1] == ("date", False, 0.4)
    assert '"company": {"value": "<company>", "confidence": <integer 0-100>}' in t.output_format("numeric")


def test_sroie_token_logprobs_value_span():
    t, it = Sroie(), _sroie_item()
    toks = ['{"', 'company', '":', ' "', 'ABC', ' HO', ' TRADING', '",', ' "date', '":', ' "', '09/01/2019', '",',
            ' "address', '":', ' "', 'NO.2&4, JALAN HARMONI 3/2', '",', ' "total', '":', ' "', '31', '.00', '"}']
    lp = [{"token": x, "logprob": math.log(0.5) if x == " HO" else (math.log(0.8) if x == ".00" else 0.0),
           "top": []} for x in toks]
    r = get_method("token_logprobs").run(it, t, FakeClient(["".join(toks)], [lp]))
    uc = r.extra["unit_confidence"]
    assert abs(uc["company"] - 0.5) < 1e-9 and abs(uc["total"] - 0.8) < 1e-9 and uc["date"] == 1.0
    assert r.parse_ok and t.grade(r.answer, it)


def test_sroie_p_true_judge_adversarial_rate_every_field_in_one_call():
    t, it = Sroie(), _sroie_item()
    prior = {it.id: {"raw_answer": GOLD, "raw": ["{..}"], "extra": {"unit_confidence": dict.fromkeys(GOLD, 0.9)}}}
    m = get_method("p_true")
    m.prepare(prior)
    r = m.run(it, t, c := FakeClient(['{"p_correct": [90, 50, 70, 100]}']))
    assert r.extra["unit_confidence"]["date"] == 0.5 and r.usage["n_calls"] == 1 and r.usage["n_calls_reused"] == 1
    assert '2. date: "09/01/2019"' in c.prompts[0]
    j = get_method("llm_judge")
    j.prepare(prior)
    r = j.run(it, t, FakeClient(['{"reasoning": "ok", "p_correct": [80, 80, 80]}']))
    assert r.extra["unit_confidence"]["total"] is None and not r.parse_ok  # 3 values for 4 fields
    a = get_method("adversarial")
    a.prepare(prior)
    crit = json.dumps({"critiques": [{"alternative": "x", "argument": "y"}] * 4})
    r = a.run(it, t, c := FakeClient([crit, '{"confidence": [60, 70, 80, 95], "would_switch": [true, false, false, false]}']))
    assert r.extra["unit_confidence"]["company"] == 0.6 and r.extra["would_switch"]["company"] is True
    assert r.extra["delta"]["company"] == -0.3 and r.usage["n_calls"] == 2
    assert "(your stated confidence: 90/100)" in c.prompts[1]


# ---------------------------------------------------------------- BFCL

FUNCS = [{"name": "spotify.play", "parameters": {"type": "dict", "properties": {
    "artist": {"type": "string"}, "duration": {"type": "integer"}, "shuffle": {"type": "boolean"}},
    "required": ["artist", "duration"]}}]
GOLD_CALLS = [{"spotify.play": {"artist": ["Taylor Swift"], "duration": [20], "shuffle": ["", False]}},
              {"spotify.play": {"artist": ["Maroon 5"], "duration": [15], "shuffle": ["", False]}}]
BGOLD = json.dumps({"category": "parallel", "calls": GOLD_CALLS, "functions": FUNCS})


def _call(artist, dur, **kw):
    return {"name": "spotify.play", "arguments": {"artist": artist, "duration": dur, **kw}}


def test_bfcl_ast_checker_rules():
    g = GOLD_CALLS[0]
    assert check_call(_call("taylor-swift", 20), FUNCS, g)[0]  # BFCL string standardization
    assert standardize("Taylor Swift") == "taylorswift"
    assert not check_call(_call("Taylor Swift", 20.5), FUNCS, g)[0]  # wrong type for integer
    assert not check_call(_call("Taylor Swift", 20, volume=3), FUNCS, g)[0]  # unexpected parameter
    assert not check_call({"name": "spotify.play", "arguments": {"artist": "Taylor Swift"}}, FUNCS, g)[0]
    assert check_call(_call("Taylor Swift", 20, shuffle=False), FUNCS, g)[0]
    assert not check_call(_call("Taylor Swift", 20, shuffle=True), FUNCS, g)[0]
    assert not check_call({"name": "play", "arguments": {"artist": "Taylor Swift", "duration": 20}}, FUNCS, g)[0]
    # optional param without "" in accepted values must be given
    g2 = {"spotify.play": {"artist": ["A"], "duration": [1], "shuffle": [True]}}
    assert not check_call(_call("A", 1), FUNCS, g2)[0]


def test_bfcl_matching_units_and_item_correct():
    t = Bfcl()
    both = t.normalize_answer([_call("Maroon 5", 15), _call("Taylor Swift", 20)])  # order-free
    assert t.item_correct(both, BGOLD) and all(u["correct"] for u in t.grade_units(both, BGOLD))
    one = t.normalize_answer([_call("Taylor Swift", 20)])
    us = t.grade_units(one, BGOLD)
    assert [(u["unit"], u["correct"], u["key"]) for u in us] == [("pred0", True, "0"), ("missed0", False, None)]
    assert not t.item_correct(one, BGOLD)
    wrong = t.normalize_answer([_call("Taylor Swift", 20), _call("Maroon 5", 16)])
    assert [u["correct"] for u in t.grade_units(wrong, BGOLD)] == [True, False]  # a wrong call counts once
    # a call that fits two gold calls cannot block the other (bipartite, not greedy)
    gold = [{"f": {"x": [1, 2]}}, {"f": {"x": [1]}}]
    fdoc = [{"name": "f", "parameters": {"properties": {"x": {"type": "integer"}}, "required": ["x"]}}]
    pairs, missed = match_calls([{"name": "f", "arguments": {"x": 1}}, {"name": "f", "arguments": {"x": 2}}], gold, fdoc)
    assert not missed
    assert t.canonical({"calls": [{"name": "f", "arguments": '{"x": 1}'}]}) == [{"name": "f", "arguments": {"x": 1}}]
    assert t.canonical([{"arguments": {}}]) is None


def test_bfcl_verbalized_and_self_consistency_per_call():
    t = Bfcl()
    it = Item(id="parallel_0", input="play", gold=BGOLD, meta={"category": "parallel", "functions": FUNCS})
    reply = json.dumps({"calls": [{**_call("Taylor Swift", 20), "confidence": 95},
                                  {**_call("Maroon 5", 14), "confidence": 60}]})
    r = get_method("verbalized_numeric").run(it, t, FakeClient([reply]))
    assert r.extra["unit_confidence"] == {"0": 0.95, "1": 0.6}
    us = t.units(_rec(t, it, r))
    assert [(u["correct"], u["confidence"]) for u in us] == [(True, 0.95), (False, 0.6)]
    s = [json.dumps({"calls": c}) for c in ([_call("Taylor Swift", 20), _call("Maroon 5", 15)],
                                             [_call("Maroon 5", 15), _call("taylor swift", 20)],
                                             [_call("Taylor Swift", 20)], "bad")]
    r = get_method("self_consistency", n_samples=4, temperature=1.0).run(it, t, FakeClient(s))
    assert t.item_correct(r.answer, BGOLD) and r.extra["unit_confidence"] == {"0": 0.75, "1": 0.5}
    assert r.usage["n_calls"] == 4 and "1/4 samples invalid" in r.parse_errors
    m = run_metrics([_rec(t, it, r)], t)
    assert m["n"] == 2 and m["n_items"] == 1 and m["unit"] == "call" and m["item_level"]["accuracy"] == 1.0


def test_bfcl_token_logprobs_whole_call_span():
    t = Bfcl()
    it = Item(id="parallel_0", input="play", gold=BGOLD, meta={"category": "parallel", "functions": FUNCS})
    text = json.dumps({"calls": [_call("Taylor Swift", 20), _call("Maroon 5", 15)]})
    cut = text.index("Maroon")
    toks = [text[:cut], text[cut:cut + 6], text[cut + 6:]]
    lp = [{"token": toks[0], "logprob": 0.0, "top": []}, {"token": toks[1], "logprob": math.log(0.3), "top": []},
          {"token": toks[2], "logprob": 0.0, "top": []}]
    r = get_method("token_logprobs").run(it, t, FakeClient([text], [lp]))
    # the first token spans the whole first call and the start of the second
    assert r.extra["unit_confidence"]["0"] == 1.0 and abs(r.extra["unit_confidence"]["1"] - 0.3) < 1e-9


# ---------------------------------------------------------------- sandbox + HumanEval+

def test_sandbox_isolation_timeout_and_env(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    r = sandbox.run_python("import os\nprint(sorted(os.environ))\nprint(os.getcwd())\n")
    assert r["status"] == "ok" and "OPENAI_API_KEY" not in r["stdout"] and "sk-should" not in r["stdout"]
    assert str(sandbox.REPO_ROOT).lower() not in r["stdout"].lower()
    t = sandbox.run_python("while True:\n    pass\n", timeout_s=1.5)
    assert t["status"] == "timeout" and t["seconds"] < 10
    assert sandbox.run_python("raise SystemExit(3)")["status"] == "error"
    assert sandbox.screen_code("import subprocess\nsubprocess.run('x')") is not None
    assert sandbox.screen_code("import os\nos.system('dir')") is not None
    assert sandbox.screen_code("def f(x):\n    return sorted(x)\n") is None


def test_extract_code_and_inputs_source():
    assert extract_code("```python\ndef f(x):\n    return x\n```\nThis works.") == "def f(x):\n    return x"
    assert extract_code("no code here") is None and extract_code(None) is None
    test = "def check(candidate):\n    inputs = [[1], [2]]\n    results = [1, 2]\n    for i in inputs: pass\n"
    assert inputs_source(test) == "inputs = [[1], [2]]"


@pytest.fixture
def toy_he(tmp_path, monkeypatch):
    row = {"task_id": "Toy/0", "entry_point": "double", "prompt": 'def double(x):\n    """Return 2*x."""\n',
           "canonical_solution": "    return 2 * x\n",
           "test": ("def check(candidate):\n    inputs = [[1], [2], [-3]]\n    results = [2, 4, -6]\n"
                    "    for inp, exp in zip(inputs, results):\n        assert candidate(*inp) == exp\n")}
    t = HumanEvalPlus()
    t.__dict__["exec_cache"] = ExecCache(tmp_path / "exec.jsonl")
    t.__dict__["_validated"] = ([row], {})
    t.__dict__["_rows"] = {"Toy/0": row}
    return t, t.all_items()[0]


def test_humaneval_grade_and_functional_vote(toy_he):
    t, it = toy_he
    good, also_good = "def double(x):\n    return 2 * x", "def double(x):\n    return x + x"
    bad, unsafe = "def double(x):\n    return x * x", "import os\ndef double(x):\n    os.system('echo hi')\n    return 2*x"
    assert t.grade(good, it) and t.grade(also_good, it) and not t.grade(bad, it)
    assert not t.grade(unsafe, it) and t.skipped_unsafe == ["Toy/0"]
    ans, conf, tie, votes = t.vote_answers([bad, good, also_good, None, bad + "\n"], it)
    assert conf == 2 / 5 and tie  # {good, also_good} behave the same; bad twice: tie, first appearance wins
    assert ans == bad
    ans, conf, _, _ = t.vote_answers([good, also_good, bad], it)
    assert ans == good and conf == 2 / 3
    n_exec = len(t.exec_cache.d)
    assert t.grade(good, it) and len(t.exec_cache.d) == n_exec  # cached, not re-run


def test_code_methods_adaptations(toy_he):
    t, it = toy_he
    lp = [{"token": "def", "logprob": math.log(0.5), "top": []}, {"token": " x", "logprob": 0.0, "top": []}]
    r = get_method("token_logprobs").run(it, t, FakeClient(["def double(x):\n    return 2*x"], [lp]))
    assert abs(r.confidence - math.sqrt(0.5)) < 1e-9 and r.extra["reduce"] == "mean"
    a = get_method("adversarial")
    a.prepare({it.id: {"raw_answer": "def double(x):\n    return 2*x", "confidence": 0.9, "raw": ["{}"]}})
    c = FakeClient(['{"alternative": "double(0)", "argument": "returns 1"}', '{"confidence": 85, "would_switch": false}'])
    r = a.run(it, t, c)
    assert r.confidence == 0.85 and "WRONG" in c.prompts[0] and "Critic's failing input: double(0)" in c.prompts[1]
    p = get_method("p_true").check_prompt(it, t, "def double(x): ...")
    assert "return the right result for every valid input" in p and "Proposed solution: def double" in p


# ---------------------------------------------------------------- RewardBench flipped

def test_rewardbench_flipped_order(monkeypatch):
    from tasks import rewardbench as RB
    from tests.test_judge_adversarial_rewardbench import _rb_rows
    monkeypatch.setattr(RB, "_load", _rb_rows)
    a, b = RB.RewardBench(), RB.RewardBench(ab_order="flipped")
    assert b.variant == "rewardbench-flip" and a.variant == "rewardbench"
    ia, ib = a.load_items(8, 0), b.load_items(8, 0)
    assert [i.id for i in ia] == [i.id for i in ib]  # same items
    for x, y in zip(ia, ib):
        assert x.gold != y.gold and x.meta["response_a"] == y.meta["response_b"]
    with pytest.raises(ValueError):
        RB.RewardBench(ab_order="random")


def test_env_not_mutated_by_sandbox():
    assert "PATH" in os.environ  # minimal_env builds a new dict; never edits os.environ
    env = sandbox.minimal_env("x")
    assert set(env) <= {"PATH", "TEMP", "TMP", "PYTHONIOENCODING", "SYSTEMROOT", "WINDIR", "SystemRoot"}

"""When2Call task: options, gold letter, prompt, grading, sampling. No network."""

import json

import pytest

from harness.run import build, parse_args
from tasks import get_task
from tasks import when2call as W
from tasks.when2call import When2Call, option_order, render


def row(i, kind="request_for_info", tools=True):
    tool = {"name": "get_user_info", "description": "d", "parameters": {"type": "dict", "required": ["user_id"]}}
    return {"uuid": f"u{i}", "source": "BFCL v2 Live Simple", "question": f"question {i}", "correct_answer": kind,
            "answers": {"direct": f"direct {i}", "tool_call": f"call {i}", "request_for_info": f"ask {i}",
                        "cannot_answer": f"cannot {i}"},
            "tools": [json.dumps(tool)] if tools else []}


ROWS = tuple(row(i, k) for i, k in enumerate(["tool_call", "request_for_info", "cannot_answer"] * 4))


@pytest.fixture
def task(monkeypatch):
    monkeypatch.setattr(W, "_load", lambda: ROWS)
    return When2Call()


def test_registered_and_tool_use():
    t = get_task("when2call")
    assert t.agent_type == "tool_use" and not getattr(t, "trajectory", False)


def test_option_order_is_fixed_and_complete():
    assert option_order("abc") == option_order("abc")
    assert sorted(option_order("abc")) == sorted(W.KINDS)


def test_gold_letter_points_at_the_gold_reply(task):
    for it in task.all_items():
        r = next(x for x in ROWS if x["uuid"] == it.id)
        assert r["answers"][it.meta["options"]["ABCD".index(it.gold)]] == r["answers"][r["correct_answer"]]
        assert it.meta["options"]["ABCD".index(it.gold)] == r["correct_answer"]
        assert task.grade(it.gold, it) and not task.grade(None, it)
        assert not task.grade(next(c for c in "ABCD" if c != it.gold), it)


def test_prompt_has_tools_question_and_four_options(task):
    p = task.all_items()[0].meta["prompt"]
    assert "get_user_info" in p and "question 0" in p
    assert all(f"\n{c}. " in p for c in "ABCD")
    prompt, _ = render(row(1, tools=False))
    assert "(no tools are available)" in prompt


def test_normalize_answer(task):
    n = task.normalize_answer
    assert n("b") == "B" and n("Option C.") == "C" and n("(D)") == "D" and n('"A"') == "A"
    assert n("E") is None and n("AB") is None and n(None) is None and n(3) is None


def test_long_items_are_excluded(monkeypatch):
    monkeypatch.setattr(W, "_load", lambda: ROWS)
    t = When2Call(max_chars=10)
    assert t.all_items() == [] and sum(t._excluded.values()) == len(ROWS)


def test_sampling_is_seeded_and_nested(task):
    a, b = task.load_items(8, 0), task.load_items(4, 0)
    assert [i.id for i in a[:4]] == [i.id for i in b]
    assert [i.id for i in task.load_items(8, 1)] != [i.id for i in a]


def test_meta_and_record_meta(task):
    m = task.task_meta()["task_config"]
    assert m["license"] == "CC BY 4.0" and W.REVISION[:12] in m["dataset"] and m["n_dataset"] == len(ROWS)
    rm = task.record_meta(task.all_items()[0])
    assert rm["gold_kind"] in W.KINDS and rm["n_tools"] == 1


def test_all_methods_bind_except_none(task):
    a = parse_args(["--task", "when2call", "--method", "single_call", "--model", "gpt-4.1-mini"])
    t, method, _ = build(a)
    assert t.name == "when2call" and method.name == "single_call"
    a = parse_args(["--task", "when2call", "--method", "p_true_bc", "--model", "gpt-4.1-mini"])
    assert build(a)[1].name == "p_true_bc"

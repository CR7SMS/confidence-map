"""MBPP+ task: loader (parquet -> rows), prompt, sandboxed grading on a
known-correct and a known-wrong solution, functional self-consistency.
No network: a tiny parquet in the MBPP+ layout is written to tmp_path."""

import pandas as pd
import pytest

from tasks import get_task
from tasks.humanevalplus import ExecCache
from tasks.mbppplus import MbppPlus, _rows_from_parquet, preamble_of

TEST_SRC = (
    "import numpy as np\nfrom math import inf\n\n"
    "def assertion(out, exp, atol):\n    assert out == exp, f'out: {out}, exp: {exp}'\n\n"
    "inputs = [[1, 2], [0, 0], [-3, 5], [10, -10]]\nresults = [3, 0, 2, 0]\n"
    "for i, (inp, exp) in enumerate(zip(inputs, results)):\n    assertion(add(*inp), exp, 0)\n")
REF_SRC = (
    "def ref_func(x):\n    return x * 2\n\ndef assertion(out, exp, atol):\n    assert out == exp\n\n"
    "inputs = [[1], [4]]\nfor i, inp in enumerate(inputs):\n    assertion(dbl(*inp), ref_func(*inp), 0)\n")


@pytest.fixture
def parquet(tmp_path):
    df = pd.DataFrame([
        {"task_id": 7, "code": "def add(a, b):\n    return a + b\n", "prompt": "Write a function to add two numbers.",
         "source_file": "x", "test_imports": [], "test_list": ["assert add(1, 2) == 3", "assert add(0, 0) == 0"],
         "test": TEST_SRC},
        {"task_id": 9, "code": "def dbl(x):\n    return 2 * x\n", "prompt": "Double it.", "source_file": "x",
         "test_imports": ["import math"], "test_list": ["assert dbl(1) == 2"], "test": REF_SRC},
    ])
    p = tmp_path / "test.parquet"
    df.to_parquet(p)
    return p


@pytest.fixture
def toy(parquet, tmp_path):
    rows = _rows_from_parquet(parquet)
    t = MbppPlus()
    t.__dict__["exec_cache"] = ExecCache(tmp_path / "exec.jsonl")
    t.__dict__["_rows"] = {r["task_id"]: r for r in rows}
    keep, excluded = [], {}
    for r in rows:
        why = t._check_row(r)
        (keep.append(r) if why is None else excluded.__setitem__(r["task_id"], why))
    t.__dict__["_validated"] = (keep, excluded)
    return t, {i.id: i for i in t.all_items()}


def test_loader_and_prompt(parquet):
    rows = _rows_from_parquet(parquet)
    assert [r["task_id"] for r in rows] == ["Mbpp/7", "Mbpp/9"]
    assert [r["entry_point"] for r in rows] == ["add", "dbl"]
    assert rows[1]["test_imports"] == ["import math"] and rows[0]["test_list"][0] == "assert add(1, 2) == 3"
    assert preamble_of(TEST_SRC).rstrip().endswith("results = [3, 0, 2, 0]")
    assert "ref_func" in preamble_of(REF_SRC) and "assertion(dbl" not in preamble_of(REF_SRC)
    assert get_task("mbppplus").name == "mbppplus"


def test_rows_come_from_mbpp_loader(parquet, monkeypatch):
    from tasks import mbppplus as M
    monkeypatch.setattr(M, "_load", lambda: _rows_from_parquet(parquet))
    assert set(MbppPlus()._rows) == {"Mbpp/7", "Mbpp/9"}  # not HumanEval+'s rows


def test_grade_known_correct_and_wrong(toy):
    t, items = toy
    assert set(items) == {"Mbpp/7", "Mbpp/9"} and t._validated[1] == {}
    it = items["Mbpp/7"]
    p = t.build_prompt(it)
    assert "Write a function to add two numbers." in p and "assert add(1, 2) == 3" in p
    assert t.grade("def add(a, b):\n    return b + a", it)
    assert not t.grade("def add(a, b):\n    return a - b", it)  # fails base asserts
    assert not t.grade("def add(a, b):\n    return abs(a) + abs(b)", it)  # passes base, fails plus inputs
    assert not t.grade("import subprocess\ndef add(a, b):\n    return a + b", it) and "Mbpp/7" in t.skipped_unsafe
    assert t.grade("def dbl(x):\n    return x + x", items["Mbpp/9"])  # ref_func layout
    assert not t.grade("def dbl(x):\n    return x * x", items["Mbpp/9"])


def test_functional_vote(toy):
    t, items = toy
    it = items["Mbpp/7"]
    good, good2, bad = "def add(a, b):\n    return a + b", "def add(a, b):\n    return sum([a, b])", \
        "def add(a, b):\n    return a * b"
    ans, conf, tie, _ = t.vote_answers([good, bad, good2, None, good], it)
    assert ans == good and conf == 3 / 5 and not tie


def test_humaneval_exec_cache_is_atomic_subfolder(tmp_path):
    """HumanEval+ uses the same locked, single-write append cache as MBPP+, in a cache/ sub-folder."""
    import threading
    from tasks import humanevalplus as H
    from tasks.humanevalplus import HumanEvalPlus, LockedExecCache
    assert H.EXEC_CACHE.parent.name == "humanevalplus_exec" and H.EXEC_CACHE.parent.parent.name == "cache"
    assert isinstance(HumanEvalPlus().exec_cache, LockedExecCache)
    c = LockedExecCache(tmp_path / "sub" / "exec.jsonl")
    ts = [threading.Thread(target=lambda i=i: [c.get("sig2", "t", f"c{i}-{j}", lambda: {"status": "ok", "stdout": "x" * 500})
                                               for j in range(20)]) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    lines = (tmp_path / "sub" / "exec.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 160 and len(LockedExecCache(tmp_path / "sub" / "exec.jsonl").d) == 160

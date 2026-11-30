"""Held-out binary tasks (PAWS, StrategyQA, FEVER closed-book) on small in-memory fixtures. No network, no data/.
Also pins the VN request hashes of the six original binary tasks (registering new tasks must not change them)."""

import pandas as pd
import pytest

from harness import batch
from methods.verbalized_numeric import VerbalizedNumeric
from tasks import TASKS, get_task
from tasks import fever, paws, strategyqa
from tasks.base import Item

PAWS_DF = pd.DataFrame({"id": [1, 2, 3, 4], "sentence1": ["a b .", "c d", "e f", "g h"],
                        "sentence2": ["b a .", "d c", "f e", "h g"], "label": [0, 1, 1, 0]})
SQA_TEST = pd.DataFrame({"qid": ["q1", "q2"], "question": ["Is ice cold?", "Can fish fly?"], "answer": [True, False],
                         "facts": ["", ""], "term": ["", ""], "description": ["", ""]})
SQA_TRAIN = pd.DataFrame({"qid": ["q3", "q1"], "question": ["Is fire hot?", "dup"], "answer": [True, False],
                          "facts": ["", ""], "term": ["", ""], "description": ["", ""]})
FEVER_RECS = [
    {"claim": "A is B.", "label": "SUPPORTS"}, {"claim": "A is B.", "label": "SUPPORTS"},   # duplicate evidence row
    {"claim": "C is D.", "label": "REFUTES"}, {"claim": "E is F.", "label": "NOT ENOUGH INFO"},
    {"claim": "G is H.", "label": "SUPPORTS"}, {"claim": "G is H.", "label": "REFUTES"},    # conflicting -> dropped
    {"claim": " I is J. ", "label": "REFUTES"},
]


@pytest.fixture
def fixtures(monkeypatch):
    rows = {"paws": paws.rows_from_frame(PAWS_DF),
            "strategyqa": strategyqa.rows_from_frames([SQA_TEST, SQA_TRAIN]),
            "fever": fever.rows_from_records(FEVER_RECS)}
    for name, r in rows.items():
        monkeypatch.setattr(TASKS[name], "_rows", lambda self, r=r: r)
    return rows


def test_registered():
    assert {"paws", "strategyqa", "fever"} <= set(TASKS)
    assert not {"paws", "strategyqa", "fever"} & {"sst2", "dynasent_r2", "mnli", "anli", "boolq", "winogrande"}


def test_label_mapping(fixtures):
    assert [g for _, g in fixtures["paws"]] == ["not_paraphrase", "paraphrase", "paraphrase", "not_paraphrase"]
    assert fixtures["paws"][0][0] == "Sentence 1: a b .\nSentence 2: b a ."
    # test first, then train; repeated qid skipped
    assert fixtures["strategyqa"] == (("Is ice cold?", "yes"), ("Can fish fly?", "no"), ("Is fire hot?", "yes"))
    # NEI dropped, dedup by claim text, conflicting claim dropped, stripped
    assert fixtures["fever"] == (("A is B.", "true"), ("C is D.", "false"), ("I is J.", "false"))


def test_tasks_on_fixtures(fixtures):
    for name, labels in (("paws", ["not_paraphrase", "paraphrase"]), ("strategyqa", ["no", "yes"]),
                         ("fever", ["false", "true"])):
        t = get_task(name)
        items = t.all_items()
        assert t.k == 2 and t.labels == labels and t.agent_type == "classifier" and t.variant == name
        assert [i.id for i in items] == [str(i) for i in range(len(items))]
        assert {i.gold for i in items} <= set(labels)
        a = t.load_items(1000, 0)  # fewer than 1000 -> all items, seeded order
        assert len(a) == len(items) and [i.id for i in a] == [i.id for i in get_task(name).load_items(1000, 0)]
        assert [i.id for i in t.load_items(2, 0)] == [i.id for i in a[:2]]


def test_normalize_answer(fixtures):
    p = get_task("paws")
    assert p.normalize_answer("Paraphrase") == "paraphrase" and p.normalize_answer("not paraphrase") == "not_paraphrase"
    assert p.normalize_answer("Not-Paraphrase.") == "not_paraphrase" and p.normalize_answer("yes") is None
    s = get_task("strategyqa")
    assert s.normalize_answer("Yes") == "yes" and s.normalize_answer(' "no". ') == "no"
    assert s.normalize_answer(True) == "yes" and s.normalize_answer(False) == "no" and s.normalize_answer("maybe") is None
    f = get_task("fever")
    assert f.normalize_answer("TRUE") == "true" and f.normalize_answer(False) == "false"
    assert f.normalize_answer("supports") is None and f.normalize_answer(None) is None
    item = Item(id="0", input="x", gold="true")
    assert f.grade("true", item) and not f.grade("false", item) and not f.grade(None, item)


def test_prompt_rendering(fixtures):
    p = get_task("paws").build_prompt(Item(id="0", input="Sentence 1: a\nSentence 2: b", gold="paraphrase"))
    assert p.startswith("You are a paraphrase-identification classifier.")
    assert "- not_paraphrase\n- paraphrase" in p and p.endswith('Sentence pair:\n"""Sentence 1: a\nSentence 2: b"""')
    s = get_task("strategyqa").build_prompt(Item(id="0", input="Is ice cold?", gold="yes"))
    assert "yes/no question" in s and "- no\n- yes" in s and s.endswith('Question:\n"""Is ice cold?"""')
    f = get_task("fever").build_prompt(Item(id="0", input="A is B.", gold="true"))
    assert "true or false" in f and "- false\n- true" in f and f.endswith('Claim:\n"""A is B."""')
    for x in (p, s, f):
        assert "intent" not in x
    vn = VerbalizedNumeric().build_prompt(Item(id="0", input="A is B.", gold="true"), get_task("fever"))
    assert vn.startswith(f) and '{"label": "<one truth label from the list, copied exactly>"' in vn


# Request hashes of the VN call for a fixed probe item, computed before the held-out tasks were added.
PINNED = {
    "sst2": ("9f53f02a10c6e779c576b12a2d865c9b5fdd7272", "a845b11a3340b33af7e3e567d196dc5f4e63a31e"),
    "dynasent_r2": ("c234bb9c6d2bf2a773dad39ac85765adbd0f4e8f", "06a770abd107f873d812fb663c3ac06ee9090977"),
    "mnli": ("80b23f3fd5906306707ce87e5e8053f3a499158b", "03f0f7b0dded6c2a675ecef84173963082a21cc9"),
    "anli": ("80b23f3fd5906306707ce87e5e8053f3a499158b", "03f0f7b0dded6c2a675ecef84173963082a21cc9"),
    "boolq": ("7312c7f5a99ec70949f60150a6f619bd74af5744", "935f8962dea1e1b33a8ddd6350b5a19dd48896ec"),
    "winogrande": ("dc9ae9ae3abffeb0efa3bae3c9587b37b63df927", "1d463db74b3e22c183a9e9e022003f6b42c86c39"),
}


@pytest.mark.parametrize("name", sorted(PINNED))
def test_existing_vn_request_hashes_unchanged(name, monkeypatch):
    task = get_task(name)
    labels = {"sst2": ["negative", "positive"], "dynasent_r2": ["negative", "positive"],
              "mnli": ["entailment", "not_entailment"], "anli": ["entailment", "not_entailment"],
              "boolq": ["no", "yes"], "winogrande": ["A", "B"]}[name]
    monkeypatch.setattr(type(task), "_rows", lambda self: tuple(("x", lab) for lab in labels))
    task = get_task(name)
    prompt = VerbalizedNumeric().build_prompt(Item(id="0", input="probe text", gold=labels[0]), task)
    st = batch.ResponseStore.__new__(batch.ResponseStore)
    g = batch.make_batch_client("gpt-4.1", st, temperature=0.0, max_output_tokens=1024)
    c = batch.make_batch_client("claude-sonnet-5-5", st, temperature=0.0, max_output_tokens=1024)
    assert batch.request_hash(g.build_request(prompt, True, False, 0.0)) == PINNED[name][0]
    assert batch.request_hash(c.build_request(prompt, True, False, 0.0)) == PINNED[name][1]

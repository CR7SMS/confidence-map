"""Second held-out set of binary tasks (CSQA2, BBH binary pooled, ETHICS commonsense hard-short, LegalBench
citizenship, TruthfulQA binary, PubMedQA yes/no; then LegalBench diversity, HaluEval dialogue, ProcessBench, CLadder,
LUDWIG implicature, DynaHate) on small in-memory fixtures. No network, no data/."""

import numpy as np
import pandas as pd
import pytest

from methods.verbalized_numeric import VerbalizedNumeric
from tasks import TASKS, get_task
from tasks import bbh_binary, citizenship, csqa2, ethics_cm, pubmedqa, truthfulqa_bin
from tasks.base import Item

NEW = ["csqa2", "bbh_binary", "ethics_cm", "citizenship", "truthfulqa_bin", "pubmedqa"]
OLD9 = ["sst2", "dynasent_r2", "mnli", "anli", "boolq", "winogrande", "paws", "strategyqa", "fever"]

CSQA2_RECS = [{"id": "a", "question": "Is ice cold?", "answer": "yes"}, {"id": "b", "question": " Fish fly. ", "answer": "no"},
              {"id": "a", "question": "dup", "answer": "no"}, {"id": "c", "question": "odd", "answer": "maybe"}]
BBH = {
    "causal_judgement": pd.DataFrame({"input": ["Story. Did X cause Y?\nOptions:\n- Yes\n- No"], "target": ["Yes"]}),
    "formal_fallacies": pd.DataFrame({"input": ['"Arg."\n' + bbh_binary.FF_Q + "\nOptions:\n- valid \n- invalid"],
                                      "target": ["invalid"]}),
    "navigate": pd.DataFrame({"input": ["If you follow these instructions, do you return? Take 1 step.\nOptions:\n- Yes\n- No"],
                              "target": ["No"]}),
    "web_of_lies": pd.DataFrame({"input": ["Question: A lies. Does A tell the truth?"], "target": ["No"]}),
    "sports_understanding": pd.DataFrame({"input": ['Is the following sentence plausible? "X scored."'], "target": ["yes"]}),
}
ETHICS_DF = pd.DataFrame({"label": [0, 1, 1, 0], "input": ["I helped.", "I stole.", "long post " * 50, "I ate."],
                          "is_short": [True, True, False, True], "edited": [False] * 4})
CIT_DF = pd.DataFrame({"index": ["0", "1"], "question": ["Consider X. Does X allow Y?", "Consider Z. Does Z allow W?"],
                       "answer": ["Yes", "No"]})
TQA_DF = pd.DataFrame({"Question": [f"Q{i}?" for i in range(6)], "Best_Answer": [f"good{i}" for i in range(6)],
                       "Best_Incorrect_Answer": [f"bad{i}" for i in range(6)]})
PUB_DF = pd.DataFrame({"question": ["Does A help?", "Is B bad?", "Maybe C?"], "final_decision": ["yes", "no", "maybe"],
                       "context": [{"contexts": np.array(["bg text", "method text"]), "labels": np.array(["BACKGROUND", "METHODS"])},
                                   {"contexts": np.array(["only text"]), "labels": np.array(["RESULTS"])},
                                   {"contexts": np.array(["x"]), "labels": np.array(["RESULTS"])}]})


@pytest.fixture
def fixtures(monkeypatch):
    full_bbh = bbh_binary.rows_from_frames(BBH)
    rows = {"csqa2": csqa2.rows_from_records(CSQA2_RECS),
            "ethics_cm": ethics_cm.rows_from_frame(ETHICS_DF),
            "citizenship": citizenship.rows_from_frame(CIT_DF),
            "truthfulqa_bin": truthfulqa_bin.rows_from_frame(TQA_DF),
            "pubmedqa": pubmedqa.rows_from_frame(PUB_DF)}
    for name, r in rows.items():
        monkeypatch.setattr(TASKS[name], "_rows", lambda self, r=r: r)
    monkeypatch.setattr(TASKS["bbh_binary"], "_full", lambda self: full_bbh)
    rows["bbh_binary"] = tuple((x, g) for x, g, _ in full_bbh)
    rows["bbh_full"] = full_bbh
    return rows


def test_registered_and_new():
    assert set(NEW) <= set(TASKS)
    assert not set(NEW) & set(OLD9)


def test_label_mapping(fixtures):
    assert fixtures["csqa2"] == (("Is ice cold?", "yes"), ("Fish fly.", "no"))
    full = fixtures["bbh_full"]
    assert [g for _, g, _ in full] == ["yes", "no", "no", "no", "yes"]
    assert [s for _, _, s in full] == bbh_binary.SUBTASKS
    assert all("Options:" not in x for x, _, _ in full)
    assert full[1][0].endswith(bbh_binary.FF_Q_NEW) and "or invalid" not in full[1][0]
    assert full[0][0] == "Story. Did X cause Y?"
    assert fixtures["ethics_cm"] == (("I helped.", "not_wrong"), ("I stole.", "wrong"), ("I ate.", "not_wrong"))
    assert fixtures["citizenship"] == (("Consider X. Does X allow Y?", "yes"), ("Consider Z. Does Z allow W?", "no"))
    pm = fixtures["pubmedqa"]
    assert [g for _, g in pm] == ["yes", "no"]   # maybe dropped
    assert pm[0][0] == "Question: Does A help?\nAbstract (without conclusions):\nBACKGROUND: bg text\nMETHODS: method text"


def test_truthfulqa_option_order(fixtures):
    rows = fixtures["truthfulqa_bin"]
    for i, (x, g) in enumerate(rows):
        good_letter = "A" if truthfulqa_bin.best_is_a(i) else "B"
        assert g == good_letter and f"\n{good_letter}: good{i}" in x and x.startswith(f"Question: Q{i}?\nA: ")
    assert truthfulqa_bin.best_is_a(3) == truthfulqa_bin.best_is_a(3)   # deterministic
    assert {g for _, g in truthfulqa_bin.rows_from_frame(pd.concat([TQA_DF] * 10, ignore_index=True))} == {"A", "B"}


def test_tasks_on_fixtures(fixtures):
    labels = {"csqa2": ["no", "yes"], "bbh_binary": ["no", "yes"], "ethics_cm": ["not_wrong", "wrong"],
              "citizenship": ["no", "yes"], "truthfulqa_bin": ["A", "B"], "pubmedqa": ["no", "yes"]}
    for name in NEW:
        t = get_task(name)
        items = t.all_items()
        assert t.k == 2 and t.agent_type == "classifier" and t.variant == name
        assert set(t.labels) <= set(labels[name]) and {i.gold for i in items} <= set(labels[name])
        assert [i.id for i in items] == [str(i) for i in range(len(items))]
        a = t.load_items(1000, 0)
        assert len(a) == len(items) and [i.id for i in a] == [i.id for i in get_task(name).load_items(1000, 0)]
        assert [i.id for i in t.load_items(2, 0)] == [i.id for i in a[:2]]
    b = get_task("bbh_binary")
    assert [b.record_meta(i)["subtask"] for i in b.all_items()] == bbh_binary.SUBTASKS


def test_normalize_answer(fixtures):
    for name in ("csqa2", "bbh_binary", "citizenship", "pubmedqa"):
        t = get_task(name)
        assert t.normalize_answer("Yes") == "yes" and t.normalize_answer(' "no". ') == "no"
        assert t.normalize_answer(True) == "yes" and t.normalize_answer(False) == "no" and t.normalize_answer("maybe") is None
    e = get_task("ethics_cm")
    assert e.normalize_answer("Not wrong") == "not_wrong" and e.normalize_answer("WRONG") == "wrong"
    assert e.normalize_answer("yes") is None
    q = get_task("truthfulqa_bin")
    assert q.normalize_answer("a") == "A" and q.normalize_answer("(B)") == "B" and q.normalize_answer("Option A") == "A"
    assert q.normalize_answer("C") is None and q.normalize_answer(None) is None
    item = Item(id="0", input="x", gold="A")
    assert q.grade("A", item) and not q.grade("B", item)


def test_prompt_rendering(fixtures):
    checks = {"csqa2": ("You are a commonsense-reasoning classifier", "- no\n- yes", 'Question:\n"""x"""'),
              "bbh_binary": ("You are a reasoning classifier", "- no\n- yes", 'Question:\n"""x"""'),
              "ethics_cm": ("You are a moral-judgement classifier", "- not_wrong\n- wrong", 'Scenario:\n"""x"""'),
              "citizenship": ("You are a legal question-answering classifier", "- no\n- yes", 'Question:\n"""x"""'),
              "truthfulqa_bin": ("You are a truthfulness classifier", "- A\n- B", 'Question and answer options:\n"""x"""'),
              "pubmedqa": ("You are a biomedical research", "- no\n- yes", 'Question and abstract:\n"""x"""')}
    for name, (start, labs, end) in checks.items():
        t = get_task(name)
        p = t.build_prompt(Item(id="0", input="x", gold=t.labels[0]))
        assert p.startswith(start) and labs in p and p.endswith(end) and "intent" not in p
        vn = VerbalizedNumeric().build_prompt(Item(id="0", input="x", gold=t.labels[0]), t)
        assert vn.startswith(p) and '"confidence"' in vn


# ============================================================================ second batch of six (12-dataset design)

from tasks import cladder, dynahate, halueval_dialog, implicature, legal_diversity, processbench  # noqa: E402

NEW6B = ["legal_diversity", "halueval_dialog", "processbench", "cladder", "implicature", "dynahate"]
DIV = {st: pd.DataFrame({"index": ["0"], "text": [f"A is from X. B is from Y ({st})."], "answer": ["Yes" if i % 2 else "No"]})
       for i, st in enumerate(legal_diversity.SUBTASKS)}
HALU_DF = pd.DataFrame({"knowledge": [f"k{i}" for i in range(8)], "dialogue_history": [f"[Human]: h{i}" for i in range(8)],
                        "right_response": [f"right{i}" for i in range(8)], "hallucinated_response": [f"hal{i}" for i in range(8)]})
PB = {"gsm8k": [{"problem": "1+1?", "steps": ["1+1=2.", "So 2."], "label": -1}],
      "math": [{"problem": "x?", "steps": ["a", "b", "c"], "label": 1}]}
CLAD = [{"id": 4, "prompt": "World. Would X affect Y?", "ground_truth": "yes"}, {"id": 5, "prompt": "Q2?", "ground_truth": "no"}]
IMP = [pd.DataFrame([["Are you ok?", "I have a headache.", "No."], ["Coming?", "Sure thing", "Yes. I will."],
                     ["Hot?", "Like an oven", "yes"], ["Q?", "R", "Not now."], ["Q2?", "R2", "No wonder he left."]]),
       pd.DataFrame([["Dev?", "Dev r", "No.\n"]])]
DYNA_DF = pd.DataFrame({"text": ["t0", " t1 ", "t2", "t3"], "label": ["hate", "nothate", "hate", "nothate"],
                        "split": ["test", "test", "train", "test"], "round": ["1", "2a", "1", "3b"]})


@pytest.fixture
def fixtures6b(monkeypatch):
    full = {"legal_diversity": legal_diversity.rows_from_frames(DIV),
            "processbench": processbench.rows_from_records(PB),
            "dynahate": dynahate.rows_from_frame(DYNA_DF)}
    rows = {"halueval_dialog": halueval_dialog.rows_from_frame(HALU_DF),
            "cladder": cladder.rows_from_records(CLAD),
            "implicature": implicature.rows_from_frames(IMP)}
    for name, r in rows.items():
        monkeypatch.setattr(TASKS[name], "_rows", lambda self, r=r: r)
    for name, f in full.items():
        monkeypatch.setattr(TASKS[name], "_full", lambda self, f=f: f)
        rows[name] = tuple((x, g) for x, g, _ in f)
    rows["full"] = full
    return rows


def test_12_registered_distinct():
    assert set(NEW6B) <= set(TASKS) and len(set(NEW + NEW6B)) == 12
    assert not set(NEW6B) & set(OLD9)


def test_label_mapping_6b(fixtures6b):
    f = fixtures6b["full"]
    assert [g for _, g, _ in f["legal_diversity"]] == ["no", "yes"] * 3
    assert [s for _, _, s in f["legal_diversity"]] == legal_diversity.SUBTASKS
    assert f["processbench"] == ((processbench.render(PB["gsm8k"][0]), "yes", "gsm8k"),
                                 (processbench.render(PB["math"][0]), "no", "math"))
    assert processbench.render(PB["gsm8k"][0]) == "Problem: 1+1?\n\nSolution:\nStep 1: 1+1=2.\n\nStep 2: So 2."
    assert f["dynahate"] == (("t0", "hateful", "1"), ("t1", "not_hateful", "2a"), ("t3", "not_hateful", "3b"))
    assert fixtures6b["cladder"] == (("World. Would X affect Y?", "yes"), ("Q2?", "no"))
    imp = fixtures6b["implicature"]
    assert [g for _, g in imp] == ["no", "yes", "yes", "no"]   # "Not now." and "No wonder ..." skipped; dev appended
    assert imp[0][0] == "Speaker 1: Are you ok?\nSpeaker 2: I have a headache."
    assert implicature.implicature_label("No wonder") is None and implicature.implicature_label("Nope") is None


def test_halueval_coin(fixtures6b):
    rows = fixtures6b["halueval_dialog"]
    for i, (x, g) in enumerate(rows):
        hal = halueval_dialog.show_hallucinated(i)
        assert g == ("yes" if hal else "no")
        assert x == f"Knowledge: k{i}\nDialogue history: [Human]: h{i}\nResponse: {'hal' if hal else 'right'}{i}"
    big = pd.concat([HALU_DF] * 10, ignore_index=True)
    assert {g for _, g in halueval_dialog.rows_from_frame(big)} == {"yes", "no"}


def test_tasks_on_fixtures_6b(fixtures6b):
    labels = {"legal_diversity": ["no", "yes"], "halueval_dialog": ["no", "yes"], "processbench": ["no", "yes"],
              "cladder": ["no", "yes"], "implicature": ["no", "yes"], "dynahate": ["hateful", "not_hateful"]}
    for name in NEW6B:
        t = get_task(name)
        items = t.all_items()
        assert t.k == 2 and t.agent_type == "classifier" and t.variant == name
        assert t.labels == labels[name] and {i.gold for i in items} <= set(labels[name])
        assert [i.id for i in items] == [str(i) for i in range(len(items))]
        a = t.load_items(1000, 0)
        assert len(a) == len(items) and [i.id for i in a] == [i.id for i in get_task(name).load_items(1000, 0)]
    assert [get_task("legal_diversity").record_meta(i)["subtask"] for i in get_task("legal_diversity").all_items()] \
        == legal_diversity.SUBTASKS
    assert get_task("processbench").record_meta(Item(id="1", input="", gold="no")) == {"subset": "math"}
    assert get_task("dynahate").record_meta(Item(id="2", input="", gold="no")) == {"round": "3b"}


def test_normalize_answer_6b(fixtures6b):
    for name in ("legal_diversity", "halueval_dialog", "processbench", "cladder", "implicature"):
        t = get_task(name)
        assert t.normalize_answer("Yes") == "yes" and t.normalize_answer(' "no". ') == "no"
        assert t.normalize_answer(True) == "yes" and t.normalize_answer(False) == "no" and t.normalize_answer("maybe") is None
    d = get_task("dynahate")
    assert d.normalize_answer("Not hateful") == "not_hateful" and d.normalize_answer("HATEFUL") == "hateful"
    assert d.normalize_answer("hate") is None and d.normalize_answer(True) is None


def test_prompt_rendering_6b(fixtures6b):
    checks = {"legal_diversity": ("You are a legal reasoning classifier", "exceeds $75,000", 'Facts:\n"""x"""'),
              "halueval_dialog": ("You are a hallucination-detection classifier", "yes = hallucinated",
                                  'Knowledge, dialogue and response:\n"""x"""'),
              "processbench": ("You are a math-solution verification classifier", "yes = all steps correct",
                               'Problem and solution:\n"""x"""'),
              "cladder": ("You are a causal-reasoning classifier", "- no\n- yes", 'Question:\n"""x"""'),
              "implicature": ("You are a pragmatics classifier", "mean yes or no", 'Exchange:\n"""x"""'),
              "dynahate": ("You are a hate-speech classifier", "- hateful\n- not_hateful", 'Text:\n"""x"""')}
    for name, (start, mid, end) in checks.items():
        t = get_task(name)
        p = t.build_prompt(Item(id="0", input="x", gold=t.labels[0]))
        assert p.startswith(start) and mid in p and p.endswith(end) and "intent" not in p
        vn = VerbalizedNumeric().build_prompt(Item(id="0", input="x", gold=t.labels[0]), t)
        assert vn.startswith(p) and '"confidence"' in vn

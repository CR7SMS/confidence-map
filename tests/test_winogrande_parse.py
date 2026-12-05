"""Winogrande: an exact option-text answer maps to its letter (item-aware normalize). No network."""

from harness.run import regrade
from methods.base import norm
from tasks import get_task
from tasks.base import Item

ITEM = Item(id="1", input="Sentence: Mike likes the _ best.\nA: table\nB: couch", gold="B")
SAME = Item(id="2", input="Sentence: _ x.\nA: Sam\nB: sam", gold="A")


def test_letters_still_work_and_text_maps_to_letter():
    t = get_task("winogrande")
    assert t.normalize_answer("a") == "A" and t.normalize_answer("B") == "B"
    assert t.normalize_answer("couch") is None  # no item: unchanged behaviour
    assert norm(t, "couch", ITEM) == "B" and norm(t, " Table. ", ITEM) == "A" and norm(t, '"COUCH"', ITEM) == "B"


def test_non_matches_stay_invalid():
    t = get_task("winogrande")
    assert norm(t, "sofa", ITEM) is None and norm(t, "the couch", ITEM) is None
    assert norm(t, "", ITEM) is None and norm(t, None, ITEM) is None and norm(t, 3, ITEM) is None
    assert norm(t, "Sam", SAME) is None  # both options identical text: ambiguous


def test_other_tasks_ignore_item():
    t = get_task("sst2")
    assert norm(t, "Positive", Item(id="0", input="x", gold="positive")) == "positive"


def test_regrade_recovers_option_text_answers():
    t = get_task("winogrande")
    rec = {"raw_answer": "couch", "answer": None, "correct": False, "parse_errors": ["answer not a valid option: 'couch'"],
           "parse_ok": False}
    out = regrade(rec, t, ITEM)
    assert out["answer"] == "B" and out["correct"] is True and out["parse_ok"] and out["parse_errors"] == []

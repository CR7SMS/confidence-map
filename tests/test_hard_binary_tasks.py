"""MNLI and DynaSent binary tasks (k = 2)."""

from tasks import get_task
from tasks.base import Item


def test_mnli_pool_and_prompt():
    t = get_task("mnli")
    items = t.all_items()
    assert len(items) == 9815 and t.k == 2 and t.labels == ["entailment", "not_entailment"]
    assert t.agent_type == "classifier" and {i.gold for i in items} == set(t.labels)
    assert items[0].input.startswith("Premise: ") and "\n\nHypothesis: " in items[0].input
    assert [i.id for i in t.load_items(100, 0)[:5]] == [i.id for i in get_task("mnli").load_items(10, 0)[:5]]
    p = t.build_prompt(Item(id="0", input="Premise: p\n\nHypothesis: h", gold="entailment"))
    assert "- entailment\n- not_entailment" in p and "intent" not in p
    assert t.normalize_answer("Not Entailment") == "not_entailment" and t.normalize_answer("neutral") is None


def test_dynasent_pools_and_prompt():
    for name, n in (("dynasent_r1", 2400), ("dynasent_r2", 480)):
        t = get_task(name)
        items = t.all_items()
        assert len(items) == n and t.k == 2 and t.labels == ["negative", "positive"]
        assert t.variant == name and t.agent_type == "classifier"
        assert {i.gold for i in items} == {"negative", "positive"} and len({i.id for i in items}) == n
        a, b = t.load_items(50, 0), get_task(name).load_items(50, 0)
        assert [i.id for i in a] == [i.id for i in b] and [i.id for i in t.load_items(10, 0)] == [i.id for i in a[:10]]
        s = t.build_prompt(Item(id="0", input="great food", gold="positive"))
        assert "exactly one of the following 2 sentiment labels" in s and "- negative\n- positive" in s
        assert s.endswith('Sentence:\n"""great food"""') and "intent" not in s
        item = Item(id="0", input="x", gold="positive")
        assert t.normalize_answer("Positive.") == "positive" and t.normalize_answer("neutral") is None
        assert t.grade("positive", item) and not t.grade("negative", item) and not t.grade(None, item)

"""SST-2 and BoolQ binary classification tasks (k = 2)."""

from tasks import get_task
from tasks.base import Item


def test_sst2_pool_labels_and_ids():
    t = get_task("sst2")
    items = t.all_items()
    assert len(items) == 872 + 1821 and t.k == 2 and t.labels == ["negative", "positive"]
    assert t.agent_type == "classifier" and t.variant == "sst2" and t.task_meta()["k"] == 2
    assert [i.id for i in items[:3]] == ["0", "1", "2"] and len({i.id for i in items}) == len(items)
    assert {i.gold for i in items} == {"negative", "positive"}


def test_boolq_pool_labels_and_ids():
    t = get_task("boolq")
    items = t.all_items()
    assert len(items) == 3270 and t.k == 2 and t.labels == ["no", "yes"]
    assert t.agent_type == "classifier" and t.variant == "boolq"
    assert {i.gold for i in items} == {"yes", "no"} and len({i.id for i in items}) == len(items)
    assert items[0].input.startswith("Passage: ") and "\n\nQuestion: " in items[0].input


def test_samples_are_seeded_and_nested():
    for name in ("sst2", "boolq"):
        t = get_task(name)
        a, b = t.load_items(1000, 0), get_task(name).load_items(1000, 0)
        assert len(a) == 1000 and [i.id for i in a] == [i.id for i in b]
        assert [i.id for i in t.load_items(10, 0)] == [i.id for i in a[:10]]
        assert [i.id for i in t.load_items(1000, 1)] != [i.id for i in a]


def test_prompts():
    s = get_task("sst2").build_prompt(Item(id="0", input="great fun", gold="positive"))
    assert s.startswith("You are a sentiment classifier")
    assert "exactly one of the following 2 sentiment labels" in s and "- negative\n- positive" in s
    assert s.endswith('Sentence:\n"""great fun"""')
    b = get_task("boolq").build_prompt(Item(id="0", input="Passage: p\n\nQuestion: q?", gold="yes"))
    assert "yes/no question" in b and "- no\n- yes" in b and "Question: q?" in b
    assert "intent" not in s and "intent" not in b


def test_normalize_and_grade():
    for name, good, other in (("sst2", "positive", "negative"), ("boolq", "yes", "no")):
        t = get_task(name)
        item = Item(id="0", input="x", gold=good)
        assert t.normalize_answer(good.upper()) == good and t.normalize_answer(f' "{good}". ') == good
        assert t.normalize_answer("maybe") is None and t.normalize_answer(None) is None
        assert t.grade(t.normalize_answer(good), item) and not t.grade(t.normalize_answer(other), item)
        assert not t.grade(None, item)


def test_bc2_spec_uses_label_noun():
    from methods.reflexive_bc import bc2_spec
    assert bc2_spec(get_task("sst2"))["agent"] == "sentiment-classification agent"
    assert bc2_spec(get_task("banking77"))["agent"] == "intent-classification agent"


def test_anli_pool_and_prompt():
    t = get_task("anli")
    items = t.all_items()
    assert len(items) == 2200 and t.k == 2 and t.labels == ["entailment", "not_entailment"]
    assert t.agent_type == "classifier" and {i.gold for i in items} == set(t.labels)
    assert items[0].input.startswith("Premise: ") and "\n\nHypothesis: " in items[0].input
    assert [i.id for i in t.load_items(1000, 0)[:5]] == [i.id for i in get_task("anli").load_items(100, 0)[:5]]
    p = t.build_prompt(Item(id="0", input="Premise: p\n\nHypothesis: h", gold="entailment"))
    assert "- entailment\n- not_entailment" in p and "intent" not in p
    assert t.normalize_answer("Not Entailment") == "not_entailment" and t.normalize_answer("neutral") is None


def test_winogrande_pool_and_prompt():
    t = get_task("winogrande")
    items = t.all_items()
    assert len(items) == 1267 and t.k == 2 and t.labels == ["A", "B"] and t.agent_type == "classifier"
    assert {i.gold for i in items} == {"A", "B"} and "\nA: " in items[0].input and "\nB: " in items[0].input
    p = t.build_prompt(items[0])
    assert "- A\n- B" in p and "blank" in p and "intent" not in p
    assert t.normalize_answer("a") == "A" and t.normalize_answer("1") is None

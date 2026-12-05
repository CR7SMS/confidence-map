"""SST-5 and Yahoo Answers multi-class tasks."""

from tasks import get_task
from tasks.base import Item


def test_sst5_pool_and_prompt():
    t = get_task("sst5")
    items = t.all_items()
    assert len(items) == 2210 and t.k == 5 and t.agent_type == "classifier" and t.variant == "sst5"
    assert t.labels == ["very negative", "negative", "neutral", "positive", "very positive"]
    assert {i.gold for i in items} == set(t.labels) and len({i.id for i in items}) == 2210
    a, b = t.load_items(50, 0), get_task("sst5").load_items(50, 0)
    assert [i.id for i in a] == [i.id for i in b] and [i.id for i in t.load_items(10, 0)] == [i.id for i in a[:10]]
    s = t.build_prompt(Item(id="0", input="great film", gold="positive"))
    assert "exactly one of the following 5 sentiment labels" in s
    assert "- very negative\n- negative\n- neutral\n- positive\n- very positive" in s and "intent" not in s
    assert s.endswith('Sentence:\n"""great film"""')
    assert t.normalize_answer("Very Positive.") == "very positive"
    assert t.normalize_answer("very_negative") == "very negative" and t.normalize_answer("mixed") is None
    item = Item(id="0", input="x", gold="very positive")
    assert t.grade("very positive", item) and not t.grade("positive", item) and not t.grade(None, item)


def test_yahoo_pool_and_prompt():
    t = get_task("yahoo")
    items = t.all_items()
    assert len(items) == 1000 and t.k == 10 and t.agent_type == "classifier" and t.variant == "yahoo"
    assert len({i.gold for i in items}) == 10 and set(i.gold for i in items) == set(t.labels)
    assert [i.id for i in items][:3] == ["0", "1", "2"] and all(i.input for i in items)
    a, b = t.load_items(50, 0), get_task("yahoo").load_items(50, 0)
    assert [i.id for i in a] == [i.id for i in b] and [i.id for i in t.load_items(10, 0)] == [i.id for i in a[:10]]
    s = t.build_prompt(Item(id="0", input="how do i lose weight?", gold="Health"))
    assert "exactly one of the following 10 topic labels" in s and "- Society & Culture" in s
    assert s.endswith('Question:\n"""how do i lose weight?"""') and "intent" not in s
    assert t.normalize_answer("health") == "Health" and t.normalize_answer("Society & Culture.") == "Society & Culture"
    assert t.normalize_answer("Cooking") is None

def test_agnews_pool_and_prompt():
    t = get_task("agnews")
    items = t.all_items()
    assert len(items) == 1000 and t.k == 4 and t.agent_type == "classifier" and t.variant == "agnews"
    assert t.labels == ["Business", "Sci/Tech", "Sports", "World"] and set(i.gold for i in items) == set(t.labels)
    assert all(i.input for i in items) and [i.id for i in items][:3] == ["0", "1", "2"]
    a, b = t.load_items(50, 0), get_task("agnews").load_items(50, 0)
    assert [i.id for i in a] == [i.id for i in b]
    s = t.build_prompt(Item(id="0", input="Stocks rally.", gold="Business"))
    assert "exactly one of the following 4 topic labels" in s and "- Sci/Tech" in s and s.endswith('Article:\n"""Stocks rally."""')
    assert t.normalize_answer("sports.") == "Sports" and t.normalize_answer("sci tech") is None
    assert t.normalize_answer("Sci/Tech") == "Sci/Tech"


def test_finphrase_pool_and_prompt():
    t = get_task("finphrase")
    items = t.all_items()
    assert len(items) == 2264 and t.k == 3 and t.agent_type == "classifier" and t.variant == "finphrase"
    assert t.labels == ["negative", "neutral", "positive"] and set(i.gold for i in items) == set(t.labels)
    assert all(i.input and "@" not in i.input[-12:] for i in items) and len({i.id for i in items}) == 2264
    a, b = t.load_items(50, 0), get_task("finphrase").load_items(50, 0)
    assert [i.id for i in a] == [i.id for i in b]
    s = t.build_prompt(Item(id="0", input="Profit rose.", gold="positive"))
    assert "exactly one of the following 3 sentiment labels" in s and s.endswith('Sentence:\n"""Profit rose."""')
    assert t.normalize_answer("Positive.") == "positive" and t.normalize_answer("mixed") is None

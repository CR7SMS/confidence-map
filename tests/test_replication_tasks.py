"""Second datasets for extraction (BC5CDR) and pairwise judging (MT-Bench
human judgments): loaders, graders, per-field methods, bc2 renderings, A/B
order. No network: tiny inline data and scripted fake clients."""

import json
import math

import pytest

from harness.run import build, parse_args
from methods import get_method
from methods.reflexive_bc import bc2_prompts, bc2_spec, render_bc2
from models.base import Generation, ModelClient
from tasks import bc5cdr as CDR
from tasks import get_task
from tasks import mtbench_human as MT
from tasks.base import Item
from tasks.bc5cdr import Bc5cdr, gold_concepts, normalize_name, parse_pubtator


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


# ---------------------------------------------------------------- BC5CDR

PUBTATOR = (
    "3403780|t|Paracetamol-associated coma, metabolic acidosis, renal and hepatic failure.\n"
    "3403780|a|A case of metabolic acidosis, acute renal failure and hepatic failure following paracetamol "
    "ingestion is presented.\n"
    "3403780\t0\t11\tParacetamol\tChemical\tD000082\t\n"
    "3403780\t23\t27\tcoma\tDisease\tD003128\t\n"
    "3403780\t29\t47\tmetabolic acidosis\tDisease\tD000138\t\n"
    "3403780\t39\t47\tacidosis\tDisease\tD000138\t\n"
    "3403780\t49\t74\trenal and hepatic failure\tDisease\tD058186|D017093\trenal failure|hepatic failure\n"
    "3403780\t156\t167\tparacetamol\tChemical\tD000082\t\n"
    "3403780\tCID\tD000082\tD000138\n"
    "\n"
    "111|t|Drug X and an unmapped thing.\n"
    "111|a|Nothing else.\n"
    "111\t0\t6\tDrug X\tChemical\t-1\t\n"
)


@pytest.fixture
def cdr(monkeypatch):
    monkeypatch.setattr(CDR, "_load", lambda: tuple(parse_pubtator(PUBTATOR)))
    return Bc5cdr()


def test_bc5cdr_parse_and_gold_concepts():
    docs = parse_pubtator(PUBTATOR)
    assert [d["id"] for d in docs] == ["3403780", "111"] and docs[0]["title"].startswith("Paracetamol")
    g = gold_concepts(docs[0]["entities"], "Disease")
    assert set(g) == {"D003128", "D000138", "D058186", "D017093"}  # CID relation line ignored
    assert g["D017093"] == ["hepatic failure", "renal and hepatic failure"]  # composite: whole + its part
    assert gold_concepts(docs[0]["entities"], "Chemical") == {"D000082": ["Paracetamol", "paracetamol"]}
    assert gold_concepts(docs[1]["entities"], "Chemical") == {"-1:drugx": ["Drug X"]}  # unmapped -> by name


def test_bc5cdr_items_and_concept_level_grading(cdr):
    it = next(i for i in cdr.all_items() if i.id == "3403780")
    assert it.input.startswith("Paracetamol-associated coma") and it.meta["n_concepts"] == {"chemicals": 1,
                                                                                            "diseases": 4}
    ok = {"chemicals": ["paracetamol"], "diseases": ["coma", "acidosis", "renal failure", "hepatic failure"]}
    assert cdr.grade(cdr.normalize_answer(ok), it)
    # one name may cover several concepts (composite); synonyms of one concept count once
    alt = {"chemicals": ["Paracetamol", "paracetamol "], "diseases": ["Coma", "metabolic acidosis", "acidosis",
                                                                      "renal and hepatic failure"]}
    assert cdr.grade(cdr.normalize_answer(alt), it)
    us = cdr.grade_units(cdr.normalize_answer({"chemicals": ["paracetamol", "ethanol"],
                                               "diseases": ["coma", "acidosis", "renal failure"]}), it.gold)
    assert [(u["unit"], u["correct"]) for u in us] == [("chemicals", False), ("diseases", False)]  # extra / missing
    assert not cdr.grade(None, it)
    assert normalize_name(" Non-Steroidal  anti–inflammatory drugs. ") == "nonsteroidalantiinflammatorydrugs"


def test_bc5cdr_canonical_and_vote(cdr):
    a = cdr.canonical({"chemicals": "aspirin", "diseases": None})
    assert a == {"chemicals": ["aspirin"], "diseases": []}
    assert cdr.canonical({"chemicals": ["A", "a ", "", "B"], "diseases": []})["chemicals"] == ["A", "B"]
    assert cdr.canonical("not a dict") is None
    s = [cdr.normalize_answer(x) for x in (
        {"chemicals": ["x", "y"], "diseases": ["d"]}, {"chemicals": ["Y", "X"], "diseases": ["d"]},
        {"chemicals": ["x"], "diseases": ["d"]})] + [None]
    ans, conf, info = cdr.vote(s)
    assert json.loads(ans)["chemicals"] == ["x", "y"] and conf["chemicals"] == 2 / 4 and conf["diseases"] == 3 / 4


def test_bc5cdr_verbalized_and_token_logprobs_per_field(cdr):
    it = next(i for i in cdr.all_items() if i.id == "3403780")
    reply = json.dumps({"chemicals": {"value": ["paracetamol"], "confidence": 90},
                        "diseases": {"value": ["coma"], "confidence": 30}})
    r = get_method("verbalized_numeric").run(it, cdr, FakeClient([reply]))
    assert r.extra["unit_confidence"] == {"chemicals": 0.9, "diseases": 0.3} and r.parse_ok
    assert '"chemicals": {"value": ["<chemical name>", ...], "confidence": <integer 0-100>}' in cdr.output_format(
        "numeric")
    toks = ['{"', 'chemicals', '":', ' ["', 'parac', 'etamol', '"],', ' "', 'diseases', '":', ' ["', 'coma', '"]}']
    lp = [{"token": x, "logprob": math.log(0.5) if x == "etamol" else (math.log(0.8) if x == "coma" else 0.0),
           "top": []} for x in toks]
    r = get_method("token_logprobs").run(it, cdr, FakeClient(["".join(toks)], [lp]))
    uc = r.extra["unit_confidence"]
    assert abs(uc["chemicals"] - 0.5) < 1e-9 and abs(uc["diseases"] - 0.8) < 1e-9
    units = cdr.units({"item_id": it.id, "gold": it.gold, "answer": r.answer, "extra": r.extra})
    assert [(u["unit"], u["correct"]) for u in units] == [("chemicals", True), ("diseases", False)]


def test_bc5cdr_bc2_rendering_and_sroie_unchanged(cdr):
    spec = bc2_spec(cdr, "diseases")
    assert spec["agent"] == "biomedical entity-extraction agent" and "every disease mentioned" in spec["criteria"]
    pt, vc = bc2_prompts(spec)
    assert "extracted the diseases field correctly" in pt and "Guess: <Yes or No>" in vc
    it = cdr.all_items()[0]
    ans = cdr.normalize_answer({"chemicals": ["paracetamol"], "diseases": ["coma"]})
    msg = render_bc2(cdr, it, None, ans, cdr.unit_items(ans)[1])
    assert '2. diseases: ["coma"]' in msg and '=== Field to evaluate ===\ndiseases: ["coma"]' in msg
    from tasks.sroie import Sroie
    assert bc2_spec(Sroie(), "total")["agent"] == "receipt-extraction agent"  # SROIE bc2 text unchanged


# ---------------------------------------------------------------- MT-Bench human

def _conv(q, a):
    return [{"role": "user", "content": q}, {"role": "assistant", "content": a},
            {"role": "user", "content": "follow-up"}, {"role": "assistant", "content": "t2"}]


def _row(qid, ma, mb, winner, turn=1, judge="expert_1"):
    q = f"question {qid}"
    return {"question_id": qid, "model_a": ma, "model_b": mb, "winner": winner, "judge": judge, "turn": turn,
            "conversation_a": _conv(q, f"{ma} answers {qid}"), "conversation_b": _conv(q, f"{mb} answers {qid}")}


ROWS = (
    # q81 gpt-4 vs llama-13b: 2 votes gpt-4 (one with A/B swapped), 1 tie -> gpt-4, agreement 1.0
    _row(81, "gpt-4", "llama-13b", "model_a"), _row(81, "llama-13b", "gpt-4", "model_b"),
    _row(81, "gpt-4", "llama-13b", "tie"),
    # q81 claude-v1 vs gpt-4: split 1-1 -> dropped
    _row(81, "claude-v1", "gpt-4", "model_a"), _row(81, "claude-v1", "gpt-4", "model_b"),
    # q91 only ties -> dropped
    _row(91, "alpaca-13b", "vicuna-13b-v1.2", "tie (bothbad)"),
    # q91 2-1 majority -> vicuna wins, agreement 2/3
    _row(91, "alpaca-13b", "vicuna-13b-v1.2", "model_b"), _row(91, "alpaca-13b", "vicuna-13b-v1.2", "model_b"),
    _row(91, "alpaca-13b", "vicuna-13b-v1.2", "model_a"),
    # turn 2 ignored
    _row(101, "gpt-4", "llama-13b", "model_a", turn=2),
    _row(111, "gpt-4", "llama-13b", "model_b"),
)


@pytest.fixture
def mt(monkeypatch):
    MT._load.cache_clear()
    monkeypatch.setattr(MT, "_raw", lambda: ROWS)
    yield
    MT._load.cache_clear()


def test_mtbench_aggregate_drops_ties_and_splits_and_dedupes(mt):
    pairs, stats = MT.aggregate(ROWS)
    by = {p["id"]: p for p in pairs}
    assert set(by) == {"81:gpt-4:llama-13b", "91:alpaca-13b:vicuna-13b-v1.2", "111:gpt-4:llama-13b"}
    p = by["81:gpt-4:llama-13b"]
    assert p["chosen_model"] == "gpt-4" and p["chosen"] == "gpt-4 answers 81" and p["rejected"] == "llama-13b answers 81"
    assert (p["n_votes"], p["n_tie_votes"], p["agreement"]) == (2, 1, 1.0)
    assert by["91:alpaca-13b:vicuna-13b-v1.2"]["agreement"] == round(2 / 3, 4)
    assert stats["pairs_dropped_split"] == 1 and stats.get("pairs_dropped_all_tie", 0) == 0  # q91 tie vote + 3 real votes
    assert stats["turn2_judgments_skipped"] == 1 and stats["tie_votes_dropped"] == 2
    assert MT.category_of(81) == "writing" and MT.category_of(111) == "math" and MT.category_of(160) == "humanities"


def test_mtbench_items_ab_order_flip_and_grading(mt):
    t, f = get_task("mtbench_human"), get_task("mtbench_human", ab_order="flipped")
    assert t.variant == "mtbench_human" and f.variant == "mtbench_human-flip" and t.agent_type == "llm_judge"
    a, b = t.load_items(None, 0), f.load_items(None, 0)
    assert [x.id for x in a] == [x.id for x in b] and all(x.gold != y.gold for x, y in zip(a, b))
    for it in a:
        chosen = it.meta["response_a"] if it.gold == "A" else it.meta["response_b"]
        assert chosen.startswith(it.meta["chosen_model"])
        assert t.grade(t.normalize_answer("Response " + it.gold), it) and not t.grade(None, it)
    assert [x.meta["category"] for x in a] == ["writing", "roleplay", "math"]  # round-robin over categories
    assert t.load_items(2, 0) == a[:2]  # nested
    p = t.build_prompt(a[0])
    assert "[Response A]" in p and a[0].meta["response_a"] in p and "question 81" in p
    meta = t.task_meta()["task_config"]
    assert meta["license"] == "CC BY 4.0" and meta["n_dataset"] == 3
    assert set(t.record_meta(a[0])) >= {"category", "chosen_model", "agreement", "chosen_position"}


def test_mtbench_harness_build_and_bc2_rendering(mt):
    task, method, _ = build(parse_args(["--task", "mtbench_human", "--method", "p_true_bc", "--ab-order", "flipped"]))
    assert task.variant == "mtbench_human-flip" and method.prompt_version == "bc2"
    assert method.reuses_answers_from == "verbalized_numeric"
    it = task.load_items(1, 0)[0]
    assert "Verdict: Response B" in render_bc2(task, it, "B", "B")
    assert bc2_spec(task)["did"] == "picked the better response"

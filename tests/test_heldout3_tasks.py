"""Third held-out set of binary tasks (preregistration/heldout3_datasets.md): parsers on small in-memory fixtures (no network,
no data/), the length filter, determinism, answer parsing, prompts, and no answer leakage. The last tests check the
exact pool sizes / sample balances on the real data and are skipped when data/ has not been downloaded (they never
download anything)."""

import collections

import pandas as pd
import pytest

from methods.verbalized_numeric import VerbalizedNumeric
from tasks import TASKS, get_task
from tasks import (bigtom, equibench, hc3, heldout3_base, logicbench, medec, privacy_qa, proofwriter, scitab,
                   selfaware, supply_chain, tabfact, xcopa)
from tasks.base import Item

H3 = ["proofwriter", "logicbench", "privacy_qa", "medec", "bigtom", "xcopa", "tabfact", "equibench", "selfaware",
      "scitab", "hc3", "supply_chain"]
OLD = ["sst2", "dynasent_r2", "mnli", "anli", "boolq", "winogrande", "paws", "strategyqa", "fever",
       "csqa2", "bbh_binary", "ethics_cm", "citizenship", "truthfulqa_bin", "pubmedqa", "legal_diversity",
       "halueval_dialog", "processbench", "cladder", "implicature", "dynahate"]
LABELS = {"proofwriter": ["false", "true"], "logicbench": ["no", "yes"], "privacy_qa": ["irrelevant", "relevant"],
          "medec": ["error", "no_error"], "bigtom": ["A", "B"], "xcopa": ["1", "2"], "tabfact": ["entailed", "refuted"],
          "equibench": ["equivalent", "not_equivalent"], "selfaware": ["answerable", "unanswerable"],
          "scitab": ["refuted", "supported"], "hc3": ["chatgpt", "human"], "supply_chain": ["no", "yes"]}
CAPS = {"tabfact": 2500, "equibench": 2500, "hc3": 2500, "supply_chain": 4000}

# ---------------------------------------------------------------------------------------------------- fixtures
PW = [{"theory": "Anne is red. If someone is red then they are big.",
       "questions": {"Q1": {"question": "Anne is big.", "answer": True, "QDep": 1},
                     "Q2": {"question": "Anne is not big.", "answer": False, "QDep": 3},
                     "Q3": {"question": "Bob is big.", "answer": False, "QDep": 5},
                     "Q4": {"question": "Anne is red.", "answer": True, "QDep": 4}}}]
LB = {k: {"samples": [{"context": f"ctx {k}", "qa_pairs": [{"question": "does it follow?", "answer": "yes"},
                                                            {"question": "and this?", "answer": "no"}]}]}
      for k in logicbench.FILES}
PRIV = pd.DataFrame({"index": ["0", "1"], "question": ["do you sell data?", "q2"], "text": ["We never sell.", "c2"],
                     "answer": ["Relevant", "Irrelevant"]})
MED = {sp: pd.DataFrame({"text": [f"note {sp} 1", f"note {sp} 2"], "error_flag": [True, False],
                         "error_sentence": ["LEAK-ERR", "NA"], "corrected_sentence": ["LEAK-FIX", "NA"],
                         "corrected_text": ["LEAK-TEXT", "NA"], "error_type": ["LEAK-TYPE", "NA"]})
       for sp in medec.SPLITS}
STORY = "S1 setting. S2 desire. S3 initial belief. S4 event. S5 more. S6 extra"
TOM = [[STORY, "She sees it.", "She does not see it.", "She acts aware.", "She acts unaware.", "What does she believe?",
        "desire q", "What will she do?", "believes new", "d", "does new", "believes old", "d2", "does old",
        "r", "ra", "rn", "x", "y"],
       ["too", "short"]]
XC = {lang: pd.DataFrame({"premise": ["p"], "choice1": ["c1"], "choice2": ["c2"], "question": ["cause"],
                          "label": [i % 2]}) for i, lang in enumerate(xcopa.LANGS)}
TAB = pd.DataFrame({"table_id": ["t1", "t1", "t1", "t2", "t2"], "table_caption": ["cap"] * 5,
                    "table_text": ["a#b\n1#2"] * 3 + ["x#y\n3#4"] * 2,
                    "statement": ["s1", "s1", "s2", "s3", "s3"], "label": [1, 0, 1, 0, 0]})
EQ = {cat: [{"program_1_code": f"print(1)  # {cat}", "program_2_code": "print(2)", "truth_label": i == 0}
            for i in range(2)] for cat in equibench.CATEGORIES}
SA = [{"question": " Is the sky blue? ", "answerable": True, "source": "squadqa_train"},
      {"question": "What happens after death?", "answerable": False, "source": "SelfAware"}]
SCI = [{"table_caption": "T1", "table_column_names": ["m", "acc"], "table_content_values": [["a", "1"], ["b", "2"]],
        "claim": "a beats b", "label": "refutes", "paper_id": "p1"},
       {"table_caption": "T2", "table_column_names": ["m"], "table_content_values": [["c"]],
        "claim": "c", "label": "not enough info", "paper_id": "p2"},
       {"table_caption": "T3", "table_column_names": ["m"], "table_content_values": [["d"]],
        "claim": "d", "label": "supports", "paper_id": "p3"}]
HC = {dom: [] for dom in hc3.DOMAINS}
HC["finance"] = [{"question": "Q1?", "human_answers": ["", "h1"], "chatgpt_answers": ["c1", "c1b"]},
                 {"question": "Q2?", "human_answers": [], "chatgpt_answers": ["c2"]},
                 {"question": "Q1?", "human_answers": ["h1 again"], "chatgpt_answers": ["c1 again"]}]
HC["open_qa"] = [{"question": "Q3?", "human_answers": ["h3"], "chatgpt_answers": ["c3"]}]
SUP = {st: pd.DataFrame({"index": ["0", "1"], "text": [f"doc {st}", "doc 2"], "answer": ["Yes", "No"]})
       for st in supply_chain.SUBTASKS}


def _set_raw(monkeypatch, name, rows):
    monkeypatch.setattr(TASKS[name], "_raw_rows", classmethod(lambda cls, r=rows: r))


@pytest.fixture
def fx(monkeypatch):
    heldout3_base._kept.cache_clear()
    rows = {"proofwriter": proofwriter.rows_from_records(PW), "logicbench": logicbench.rows_from_files(LB),
            "privacy_qa": privacy_qa.rows_from_frame(PRIV), "medec": medec.rows_from_frames(MED),
            "bigtom": bigtom.rows_from_records(TOM), "xcopa": xcopa.rows_from_frames(XC),
            "tabfact": tabfact.rows_from_frame(TAB), "equibench": equibench.rows_from_records(EQ),
            "selfaware": selfaware.rows_from_examples(SA), "scitab": scitab.rows_from_records(SCI),
            "hc3": hc3.rows_from_records(HC), "supply_chain": supply_chain.rows_from_frames(SUP)}
    for name, r in rows.items():
        _set_raw(monkeypatch, name, r)
    yield rows
    heldout3_base._kept.cache_clear()


# ---------------------------------------------------------------------------------------------------- tests
def test_registered_and_new():
    assert set(H3) <= set(TASKS) and len(set(H3)) == 12
    assert not set(H3) & set(OLD)


def test_parsers(fx):
    pw = fx["proofwriter"]
    assert [(g, d) for _, g, d in pw] == [("false", "3"), ("false", "5"), ("true", "4")]   # QDep 1 dropped
    assert pw[0][0] == "Theory: Anne is red. If someone is red then they are big.\nStatement: Anne is not big."
    lb = fx["logicbench"]
    assert len(lb) == 2 * len(logicbench.FILES) and [g for _, g, _ in lb[:2]] == ["yes", "no"]
    assert lb[0] == ("Context: ctx first_order_logic/bidirectional_dilemma\nQuestion: does it follow?", "yes",
                     "first_order_logic/bidirectional_dilemma")
    assert fx["privacy_qa"][0][:2] == ("Clause: We never sell.\nQuestion: do you sell data?", "relevant")
    assert [(x, g, s) for x, g, s in fx["medec"]] == [("note test 1", "error", "test"), ("note test 2", "no_error", "test"),
                                                     ("note validation 1", "error", "validation"),
                                                     ("note validation 2", "no_error", "validation")]
    assert [g for _, g, _ in fx["xcopa"]] == ["1", "2"] * 5 + ["1"]
    assert fx["xcopa"][0][0] == "Premise: p\nQuestion: What was the cause of this?\nOption 1: c1\nOption 2: c2"
    assert fx["equibench"][0][:2] == ("Program 1:\nprint(1)  # OJ_A\n\nProgram 2:\nprint(2)", "equivalent")
    assert [g for _, g, _ in fx["equibench"]] == ["equivalent", "not_equivalent"] * 4
    assert fx["selfaware"] == (("Is the sky blue?", "answerable", "squadqa_train"),
                               ("What happens after death?", "unanswerable", "SelfAware"))
    assert fx["scitab"] == (("Table caption: T1\nm | acc\na | 1\nb | 2\n\nClaim: a beats b", "refuted", "p1"),
                            ("Table caption: T3\nm\nd\n\nClaim: d", "supported", "p3"))   # NEI dropped
    sup = fx["supply_chain"]
    assert len(sup) == 20 and [s for _, _, s in sup[::2]] == supply_chain.SUBTASKS
    assert sup[0][0] == ("Disclosure:\ndoc best_practice_accountability\n\nQuestion: "
                         + supply_chain.CRITERIA["best_practice_accountability"])
    assert all(c.startswith("Does the above statement disclose ") and "  " not in c
               for c in supply_chain.CRITERIA.values())


def test_tabfact_conflicts_dropped(fx):
    tf = fx["tabfact"]
    # (cap, table t1, s1) has labels 1 and 0 -> both copies dropped; same-label duplicate s3 kept twice
    assert [(x.rsplit("Statement: ", 1)[1], g) for x, g, _ in tf] == [("s2", "entailed"), ("s3", "refuted"),
                                                                     ("s3", "refuted")]
    assert tf[0][0] == "Table caption: cap\na | b\n1 | 2\n\nStatement: s2"


def test_bigtom_construction(fx):
    rows = fx["bigtom"]
    assert len(rows) == 6        # 3 variables x 2 conditions; the malformed second record is skipped
    assert [m for _, _, m in rows] == [f"{v}/{c}" for v in bigtom.VARIABLES for c in bigtom.CONDITIONS]
    ctx = "S1 setting. S2 desire. S3 initial belief. S4 event. S5 more."
    expect = [("She sees it.", "What does she believe?", "believes new", "believes old"),
              ("She does not see it.", "What does she believe?", "believes old", "believes new"),
              ("She sees it.", "What will she do?", "does new", "does old"),
              ("She does not see it.", "What will she do?", "does old", "does new"),
              ("She acts aware.", "What does she believe?", "believes new", "believes old"),
              ("She acts unaware.", "What does she believe?", "believes old", "believes new")]
    for k, ((x, g, _), (extra, q, right, wrong)) in enumerate(zip(rows, expect)):
        a, b = (right, wrong) if bigtom.correct_is_a(k) else (wrong, right)
        assert g == ("A" if bigtom.correct_is_a(k) else "B")
        assert x == f"Story: {ctx} {extra}\nQuestion: {q}\nA: {a}\nB: {b}"
        assert "S6" not in x
    many = bigtom.rows_from_records(TOM[:1] * 30)
    assert {g for _, g, _ in many} == {"A", "B"} and many == bigtom.rows_from_records(TOM[:1] * 30)


def test_hc3_one_pair_per_question_no_leak(fx):
    rows = fx["hc3"]
    assert [(x, g) for x, g, _ in rows] == [("Question: Q1?\n\nAnswer: h1", "human"),
                                           ("Question: Q1?\n\nAnswer: c1", "chatgpt"),
                                           ("Question: Q3?\n\nAnswer: h3", "human"),
                                           ("Question: Q3?\n\nAnswer: c3", "chatgpt")]
    for x, _, _ in rows:      # nothing but the question and one answer: no domain, field name or source marker
        assert not any(w in x.lower() for w in ("human", "chatgpt", "finance", "open_qa", "source"))


def test_medec_never_reads_error_fields(fx):
    t = get_task("medec")
    for it in t.all_items():
        assert "LEAK" not in it.input and "LEAK" not in t.build_prompt(it)


def test_length_filter(fx, monkeypatch):
    heldout3_base._kept.cache_clear()
    t = get_task("tabfact")
    short, long_ = "Statement: short", "Statement: " + "x" * 3000
    raw = ((short, "entailed", "a"), (long_, "refuted", "b"), (short + "2", "refuted", "c"))
    _set_raw(monkeypatch, "tabfact", raw)
    assert heldout3_base.vn_chars(t, long_) > 2500 >= heldout3_base.vn_chars(t, short)
    items = get_task("tabfact").all_items()
    assert [(i.id, i.input, i.gold) for i in items] == [("0", short, "entailed"), ("1", short + "2", "refuted")]
    assert get_task("tabfact").record_meta(items[1]) == {"table_id": "c"}
    # the cap is on the rendered VN prompt, exactly
    edge = "y" * (2500 - heldout3_base.vn_chars(t, ""))
    assert heldout3_base.vn_chars(t, edge) == 2500
    heldout3_base._kept.cache_clear()
    _set_raw(monkeypatch, "tabfact", ((edge, "entailed", ""), (edge + "z", "refuted", "")))
    assert [i.input for i in get_task("tabfact").all_items()] == [edge]
    assert {n: TASKS[n].MAX_VN_CHARS for n in H3 if TASKS[n].MAX_VN_CHARS} == CAPS


def test_tasks_on_fixtures(fx):
    for name in H3:
        t = get_task(name)
        items = t.all_items()
        assert t.k == 2 and t.agent_type == "classifier" and t.variant == name and t.labels == LABELS[name]
        assert {i.gold for i in items} <= set(LABELS[name])
        assert [i.id for i in items] == [str(i) for i in range(len(items))]
        a = t.load_items(1000, 0)
        assert [i.id for i in a] == [i.id for i in get_task(name).load_items(1000, 0)]   # deterministic
        assert sorted(i.id for i in a) == sorted(i.id for i in items)
        assert [i.id for i in t.load_items(2, 0)] == [i.id for i in a[:2]]                 # nested
        for it in items:
            assert t.record_meta(it) is not None


def test_normalize_answer(fx):
    for name in ("logicbench", "supply_chain"):
        t = get_task(name)
        assert t.normalize_answer("Yes") == "yes" and t.normalize_answer(' "no". ') == "no"
        assert t.normalize_answer(True) == "yes" and t.normalize_answer(False) == "no"
        assert t.normalize_answer("maybe") is None
    p = get_task("proofwriter")
    assert p.normalize_answer(True) == "true" and p.normalize_answer("False") == "false" and p.normalize_answer("yes") is None
    assert get_task("privacy_qa").normalize_answer(True) is None
    assert get_task("privacy_qa").normalize_answer("Irrelevant") == "irrelevant"
    assert get_task("medec").normalize_answer("No error") == "no_error" and get_task("medec").normalize_answer("ERROR") == "error"
    assert get_task("equibench").normalize_answer("not equivalent") == "not_equivalent"
    assert get_task("selfaware").normalize_answer("Unanswerable") == "unanswerable"
    assert get_task("scitab").normalize_answer("Supported") == "supported" and get_task("scitab").normalize_answer("supports") is None
    assert get_task("hc3").normalize_answer("ChatGPT") == "chatgpt" and get_task("hc3").normalize_answer("Human") == "human"
    b = get_task("bigtom")
    assert b.normalize_answer("a") == "A" and b.normalize_answer("(B)") == "B" and b.normalize_answer("Option A") == "A"
    assert b.normalize_answer("B)") == "B" and b.normalize_answer("C") is None and b.normalize_answer(None) is None
    x = get_task("xcopa")
    assert x.normalize_answer(1) == "1" and x.normalize_answer("2") == "2" and x.normalize_answer("Option 2") == "2"
    assert x.normalize_answer(3) is None and x.normalize_answer(True) is None
    assert x.grade("1", Item(id="0", input="", gold="1")) and not x.grade("2", Item(id="0", input="", gold="1"))


def test_prompt_rendering(fx):
    checks = {"proofwriter": ("You are a logical-reasoning classifier for statements", "closed-world assumption",
                              'Theory and statement:\n"""x"""'),
              "logicbench": ("You are a logical-reasoning classifier.", "- no\n- yes", 'Context and question:\n"""x"""'),
              "privacy_qa": ("You are a privacy-policy", "- irrelevant\n- relevant", 'Clause and question:\n"""x"""'),
              "medec": ("You are a clinical-note error-detection", "- error\n- no_error", 'Clinical note:\n"""x"""'),
              "bigtom": ("You are a theory-of-mind", "2 option labels", 'Story, question and options:\n"""x"""'),
              "xcopa": ("You are a commonsense causal-reasoning", "- 1\n- 2", 'Premise, question and options:\n"""x"""'),
              "tabfact": ("You are a table fact-verification", "- entailed\n- refuted", 'Table and statement:\n"""x"""'),
              "equibench": ("You are a program-equivalence", "- equivalent\n- not_equivalent", 'Two programs:\n"""x"""'),
              "selfaware": ("You are a question-answerability", "- answerable\n- unanswerable", 'Question:\n"""x"""'),
              "scitab": ("You are a scientific-claim verification", "- refuted\n- supported", 'Table and claim:\n"""x"""'),
              "hc3": ("You are a text-origin classifier", "- chatgpt\n- human", 'Question and answer:\n"""x"""'),
              "supply_chain": ("You are a legal classifier for corporate supply-chain", "- no\n- yes",
                               'Disclosure and question:\n"""x"""')}
    for name, (start, mid, end) in checks.items():
        t = get_task(name)
        it = Item(id="0", input="x", gold=t.labels[0])
        p = t.build_prompt(it)
        assert p.startswith(start) and mid in p and p.endswith(end) and "intent" not in p
        assert "Use the label string exactly as written." in p
        vn = VerbalizedNumeric().build_prompt(it, t)
        assert vn.startswith(p) and '"confidence"' in vn
    assert "cannot be proven" in get_task("proofwriter").build_prompt(Item(id="0", input="x", gold="true"))


# ---------------------------------------------------------------------------------------------------- real data
# Expected after all filters (preregistration/heldout3_datasets.md): pool kept, n sampled, sample balance (label: count).
REAL = {
    "proofwriter": (6706, 1000, {"false": 485, "true": 515}),
    "logicbench": (1520, 1000, {"no": 647, "yes": 353}),
    "privacy_qa": (10923, 1000, {"irrelevant": 503, "relevant": 497}),
    "medec": (1171, 1000, {"error": 535, "no_error": 465}),
    "bigtom": (1200, 1000, {"A": 502, "B": 498}),
    "xcopa": (5500, 1000, {"1": 509, "2": 491}),
    "tabfact": (10951, 1000, {"entailed": 487, "refuted": 513}),
    "equibench": (974, 974, {"equivalent": 475, "not_equivalent": 499}),
    "selfaware": (3369, 1000, {"answerable": 697, "unanswerable": 303}),
    "scitab": (868, 868, {"refuted": 411, "supported": 457}),
    "hc3": (43758, 1000, {"chatgpt": 516, "human": 484}),
    "supply_chain": (2087, 1000, {"no": 278, "yes": 722}),
}
DATA_FILES = {"proofwriter": "proofwriter/meta-test.jsonl", "logicbench": "logicbench",
              "privacy_qa": "privacy_qa/test.tsv", "medec": "medec/validation.parquet",
              "bigtom": "bigtom/bigtom.csv", "xcopa": "xcopa/zh_test.parquet", "tabfact": "tabfact/test.parquet",
              "equibench": "equibench/DCE_pairs.jsonl", "selfaware": "selfaware/SelfAware.json",
              "scitab": "scitab/sci_tab.json", "hc3": "hc3/wiki_csai.jsonl",
              "supply_chain": "supply_chain/disclosed_verification.tsv"}


def _have(name):
    return (heldout3_base.DATA_ROOT / DATA_FILES[name]).exists()


@pytest.mark.parametrize("name", H3)
def test_real_data_counts(name):
    if not _have(name):
        pytest.skip(f"data/{DATA_FILES[name]} not downloaded")
    heldout3_base._kept.cache_clear()
    t = get_task(name)
    pool, n, bal = REAL[name]
    items = t.all_items()
    sample = t.load_items(1000, 0)
    assert len(items) == pool and len(sample) == n
    assert dict(collections.Counter(i.gold for i in sample)) == bal
    assert [i.id for i in sample] == [i.id for i in get_task(name).load_items(1000, 0)]
    if t.MAX_VN_CHARS:
        vn = VerbalizedNumeric()
        assert max(len(vn.build_prompt(i, t)) for i in items) <= t.MAX_VN_CHARS
        assert len(type(t)._raw_rows()) > pool          # the filter removed something
    by_input = collections.defaultdict(set)
    for i in items:
        by_input[i.input].add(i.gold)
    assert all(len(v) == 1 for v in by_input.values())  # no input with conflicting labels
    for i in sample:                                     # the gold label is never spelled out as a field in the input
        assert f"label: {i.gold}".lower() not in i.input.lower() and f"answer: {i.gold}\n" not in i.input


def test_real_medec_no_correction_shown():
    if not _have("medec"):
        pytest.skip("MEDEC not downloaded")
    frames = [pd.read_parquet(heldout3_base.DATA_ROOT / "medec" / f"{sp}.parquet") for sp in medec.SPLITS]
    df = pd.concat(frames, ignore_index=True)
    heldout3_base._kept.cache_clear()
    items = get_task("medec").all_items()
    assert len(items) == len(df)
    for it, (_, r) in zip(items, df.iterrows()):
        assert it.input == str(r["text"]).strip()
        if r["error_flag"]:                       # the shown note is the erroneous one, never the corrected text
            assert isinstance(r["error_sentence"], str) and r["error_sentence"].strip().rstrip(".") in it.input
            assert it.input != str(r["corrected_text"]).strip()

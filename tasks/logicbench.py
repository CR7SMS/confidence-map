"""LogicBench binary QA (BQA): does the conclusion follow from the context by the stated inference pattern? (classifier
agent, k = 2). HELD-OUT-3 task family (preregistration/heldout3_datasets.md).

Data: Parmar et al. 2024 LogicBench (ACL 2024; MIT, GitHub Mihir3009/LogicBench LICENSE and the HF card), HF
"cogint/LogicBench-v1.0" pinned at revision 39b417f30d04870f87bde3c756000b813c27e872, the 25 raw files
data/LogicBench(Eval)/BQA/<logic>/<pattern>/data_instances.json (propositional, first-order and non-monotonic logic;
the only released split). One item per (context, question) pair: input = context + question; label yes / no
(~66% no: most patterns have 1 yes and 3 no questions per context). Item ids are the 0-based index in the pooled list
(files in the order of FILES, samples and qa_pairs in file order); record_meta gives "<logic>/<pattern>". The run
samples `--n 1000 --seed 0`.
"""

from __future__ import annotations

import json
from functools import lru_cache
from urllib.parse import quote

from .heldout3_base import DATA_ROOT, Heldout3Task, fetch

REVISION = "39b417f30d04870f87bde3c756000b813c27e872"
HF = f"https://huggingface.co/datasets/cogint/LogicBench-v1.0/resolve/{REVISION}/"
FILES = [f"first_order_logic/{p}" for p in (
    "bidirectional_dilemma", "constructive_dilemma", "destructive_dilemma", "disjunctive_syllogism",
    "existential_generalization", "hypothetical_syllogism", "modus_ponens", "modus_tollens",
    "universal_instantiation")] + [f"nm_logic/{p}" for p in (
        "default_reasoning_default", "default_reasoning_irr", "default_reasoning_open", "default_reasoning_several",
        "reasoning_about_exceptions_1", "reasoning_about_exceptions_2", "reasoning_about_exceptions_3",
        "reasoning_about_priority")] + [f"propositional_logic/{p}" for p in (
            "bidirectional_dilemma", "commutation", "constructive_dilemma", "destructive_dilemma",
            "disjunctive_syllogism", "hypothetical_syllogism", "material_implication", "modus_tollens")]
DATA_DIR = DATA_ROOT / "logicbench"


def rows_from_files(docs: dict) -> tuple[tuple[str, str, str], ...]:
    """docs: {"<logic>/<pattern>": parsed data_instances.json} -> (input, yes/no, pattern) in FILES order."""
    rows = []
    for key in FILES:
        for s in docs[key]["samples"]:
            for qa in s["qa_pairs"]:
                a = str(qa["answer"]).strip().lower()
                if a not in ("yes", "no"):
                    raise ValueError(f"unexpected LogicBench answer {qa['answer']!r} in {key}")
                rows.append((f"Context: {str(s['context']).strip()}\nQuestion: {str(qa['question']).strip()}", a, key))
    return tuple(rows)


@lru_cache(maxsize=1)
def _load():
    docs = {}
    for key in FILES:
        rel = f"data/LogicBench(Eval)/BQA/{key}/data_instances.json"
        path = fetch(HF + quote(rel), DATA_DIR / key.replace("/", "__") / "data_instances.json")
        docs[key] = json.loads(path.read_text(encoding="utf-8"))
    return rows_from_files(docs)


class LogicBench(Heldout3Task):
    name = "logicbench"
    META_KEY = "pattern"
    bool_labels = ("no", "yes")
    instruction = "You are a logical-reasoning classifier."
    input_name = "Context and question"
    question = "Based only on the context, answer the yes/no question about what can be concluded from it."

    @classmethod
    def _raw_rows(cls):
        return _load()

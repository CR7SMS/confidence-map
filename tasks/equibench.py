"""EquiBench: are the two programs semantically equivalent? (classifier agent, k = 2). HELD-OUT-3 task family
(preregistration/heldout3_datasets.md).

Data: Wei et al. 2025 EquiBench, HF "anjiangwei/EquiBench-Datasets" (MIT card; the GitHub code repository
Anjiang-Wei/equibench is Apache-2.0) pinned at revision 620244852a8bf20614265647ab751219dfc35094, files
preprocess/<category>/pairs.jsonl for the categories OJ_A, OJ_V, OJ_VA (competitive-programming Python pairs:
algorithmic / variable-renaming / both kinds of transformation) and DCE (C programs, dead-code elimination), 400 pairs
each (200 equivalent). Input = the two programs' code only (program_1_code, program_2_code); truth_label True ->
equivalent, False -> not_equivalent. Filter on the whole pool before sampling: rendered VN prompt <= 2,500 characters
(MAX_VN_CHARS); DCE pairs are all longer, so in practice only the three OJ categories remain. Item ids are the
0-based index among the kept rows (categories in the order above, file order); record_meta gives the category. The
run samples `--n 1000 --seed 0`.
"""

from __future__ import annotations

import json
from functools import lru_cache

from .heldout3_base import DATA_ROOT, Heldout3Task, fetch

REVISION = "620244852a8bf20614265647ab751219dfc35094"
HF = f"https://huggingface.co/datasets/anjiangwei/EquiBench-Datasets/resolve/{REVISION}/preprocess"
CATEGORIES = ("OJ_A", "OJ_V", "OJ_VA", "DCE")
DATA_DIR = DATA_ROOT / "equibench"


def rows_from_records(recs_by_cat: dict) -> tuple[tuple[str, str, str], ...]:
    rows = []
    for cat in CATEGORIES:
        for r in recs_by_cat[cat]:
            if not isinstance(r["truth_label"], bool):
                raise ValueError(f"unexpected truth_label {r['truth_label']!r}")
            x = f"Program 1:\n{str(r['program_1_code']).strip()}\n\nProgram 2:\n{str(r['program_2_code']).strip()}"
            rows.append((x, "equivalent" if r["truth_label"] else "not_equivalent", cat))
    return tuple(rows)


@lru_cache(maxsize=1)
def _load():
    recs = {}
    for cat in CATEGORIES:
        path = fetch(f"{HF}/{cat}/pairs.jsonl", DATA_DIR / f"{cat}_pairs.jsonl")
        with path.open(encoding="utf-8") as f:
            recs[cat] = [json.loads(line) for line in f if line.strip()]
    return rows_from_records(recs)


class EquiBench(Heldout3Task):
    name = "equibench"
    LABELS = ("equivalent", "not_equivalent")
    MAX_VN_CHARS = 2500
    META_KEY = "category"
    label_noun = "class"
    instruction = "You are a program-equivalence classifier."
    input_name = "Two programs"
    question = ("Decide whether the two programs are semantically equivalent, i.e. produce the same observable "
                "behaviour (output) for every valid input, or not equivalent.")

    @classmethod
    def _raw_rows(cls):
        return _load()

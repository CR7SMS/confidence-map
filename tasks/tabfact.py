"""TabFact: is the statement entailed or refuted by the table? (classifier agent, k = 2). HELD-OUT-3 task family
(preregistration/heldout3_datasets.md).

Data: Chen et al. 2020 TabFact (ICLR 2020; CC-BY-4.0 per the HF card, MIT per GitHub wenhuchen/Table-Fact-Checking),
HF "wenhu/tab_fact" parquet conversion (branch refs/convert/parquet) pinned at commit
cecfbe87432b0e7fdcac4578f8ac6fc87d08db76, file tab_fact/test/0000.parquet (12,779 statements over 1,695 Wikipedia
tables). Input = the caption, the table (rows from table_text split on newlines, cells on '#', rendered as
"cell | cell | ...") and the statement; labels 1 -> entailed, 0 -> refuted.
Filters, in this order, on the whole pool before sampling: (1) inputs that occur with both labels are dropped (every
copy); same-label duplicates are kept; (2) rendered VN prompt <= 2,500 characters (MAX_VN_CHARS). Item ids are the
0-based index among the kept rows (file order). The run samples `--n 1000 --seed 0`.
"""

from __future__ import annotations

from functools import lru_cache

from .heldout3_base import DATA_ROOT, Heldout3Task, drop_conflicting, fetch

COMMIT = "cecfbe87432b0e7fdcac4578f8ac6fc87d08db76"
DATA_URL = f"https://huggingface.co/datasets/wenhu/tab_fact/resolve/{COMMIT}/tab_fact/test/0000.parquet"
DATA_DIR = DATA_ROOT / "tabfact"


def render_table(table_text: str) -> str:
    return "\n".join(" | ".join(c.strip() for c in line.split("#")) for line in str(table_text).strip().split("\n"))


def rows_from_frame(df) -> tuple[tuple[str, str, str], ...]:
    rows = []
    for r in df.itertuples():
        if int(r.label) not in (0, 1):
            raise ValueError(f"unexpected TabFact label {r.label!r}")
        x = (f"Table caption: {str(r.table_caption).strip()}\n{render_table(r.table_text)}\n\n"
             f"Statement: {str(r.statement).strip()}")
        rows.append((x, "entailed" if int(r.label) == 1 else "refuted", str(r.table_id)))
    return drop_conflicting(rows)


@lru_cache(maxsize=1)
def _load():
    import pandas as pd
    return rows_from_frame(pd.read_parquet(fetch(DATA_URL, DATA_DIR / "test.parquet")))


class TabFact(Heldout3Task):
    name = "tabfact"
    LABELS = ("entailed", "refuted")
    MAX_VN_CHARS = 2500
    META_KEY = "table_id"
    label_noun = "class"
    instruction = "You are a table fact-verification classifier."
    input_name = "Table and statement"
    question = "Decide whether the statement is entailed (supported) by the table or refuted by it."

    @classmethod
    def _raw_rows(cls):
        return _load()

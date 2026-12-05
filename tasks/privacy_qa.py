"""LegalBench privacy_policy_qa: is the privacy-policy clause relevant to the user's question? (classifier agent,
k = 2). HELD-OUT-3 task family (preregistration/heldout3_datasets.md).

Data: Guha et al. 2023 LegalBench, task privacy_policy_qa (from Ravichander et al. 2019 PrivacyQA; MIT per the
LegalBench task README, which links the PrivacyQA_EMNLP LICENSE), HF "nguha/legalbench" pinned at revision
daec8237410aa23e3faf4bc41ad8b3a7e1696826 (the held-out-2 revision), file data/privacy_policy_qa/test.tsv (10,923
rows). Input = clause + question; labels Relevant -> relevant, Irrelevant -> irrelevant. Item ids are the 0-based row
index in test.tsv. The run samples `--n 1000 --seed 0`.
"""

from __future__ import annotations

from functools import lru_cache

from .heldout3_base import DATA_ROOT, Heldout3Task, fetch

REVISION = "daec8237410aa23e3faf4bc41ad8b3a7e1696826"
DATA_URL = f"https://huggingface.co/datasets/nguha/legalbench/resolve/{REVISION}/data/privacy_policy_qa/test.tsv"
DATA_DIR = DATA_ROOT / "privacy_qa"


def rows_from_frame(df) -> tuple[tuple[str, str, str], ...]:
    rows = []
    for r in df.itertuples():
        g = str(r.answer).strip().lower()
        if g not in ("relevant", "irrelevant"):
            raise ValueError(f"unexpected privacy_policy_qa label {r.answer!r}")
        rows.append((f"Clause: {str(r.text).strip()}\nQuestion: {str(r.question).strip()}", g, ""))
    return tuple(rows)


@lru_cache(maxsize=1)
def _load():
    import pandas as pd
    path = fetch(DATA_URL, DATA_DIR / "test.tsv")
    return rows_from_frame(pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False))


class PrivacyQA(Heldout3Task):
    name = "privacy_qa"
    LABELS = ("irrelevant", "relevant")
    instruction = "You are a privacy-policy question-answering classifier."
    input_name = "Clause and question"
    question = ("A user asked a question about a company's privacy policy. Decide whether the policy clause is relevant "
                "to answering the user's question.")

    @classmethod
    def _raw_rows(cls):
        return _load()

    def record_meta(self, item):
        return {}

"""SciTab: is the scientific claim supported or refuted by the table? (classifier agent, k = 2). HELD-OUT-3 task
family (preregistration/heldout3_datasets.md).

Data: Lu et al. 2023 SciTab (EMNLP 2023), GitHub XinyuanLu00/SciTab (MIT, repository LICENSE) pinned at commit
217cfbd71ebf39ba26a0938f0d87a9fce560e0fe, file dataset/sci_tab.json (1,224 expert-verified claims over tables of
computer-science papers: 457 supports / 411 refutes / 356 not enough info). "not enough info" claims are dropped ->
868 items. Input = the table caption, the table (column names, then the rows, cells joined with " | ", the
dataset's own markup such as [BOLD] / [EMPTY] kept) and the claim; labels supports -> supported, refutes -> refuted.
No length filter. Item ids are the 0-based index among the kept claims (file order); record_meta gives the paper id.
The run samples `--n 1000 --seed 0` (= all 868 items, seeded order).
"""

from __future__ import annotations

import json
from functools import lru_cache

from .heldout3_base import DATA_ROOT, Heldout3Task, fetch

COMMIT = "217cfbd71ebf39ba26a0938f0d87a9fce560e0fe"
DATA_URL = f"https://raw.githubusercontent.com/XinyuanLu00/SciTab/{COMMIT}/dataset/sci_tab.json"
DATA_DIR = DATA_ROOT / "scitab"
LABEL = {"supports": "supported", "refutes": "refuted"}


def rows_from_records(recs) -> tuple[tuple[str, str, str], ...]:
    rows = []
    for r in recs:
        lab = str(r["label"]).strip()
        if lab not in LABEL:
            if lab != "not enough info":
                raise ValueError(f"unexpected SciTab label {lab!r}")
            continue
        table = [r["table_column_names"]] + list(r["table_content_values"])
        body = "\n".join(" | ".join(str(c).strip() for c in row) for row in table)
        rows.append((f"Table caption: {str(r['table_caption']).strip()}\n{body}\n\nClaim: {str(r['claim']).strip()}",
                     LABEL[lab], str(r.get("paper_id", ""))))
    return tuple(rows)


@lru_cache(maxsize=1)
def _load():
    path = fetch(DATA_URL, DATA_DIR / "sci_tab.json")
    return rows_from_records(json.loads(path.read_text(encoding="utf-8")))


class SciTab(Heldout3Task):
    name = "scitab"
    LABELS = ("refuted", "supported")
    META_KEY = "paper_id"
    label_noun = "class"
    instruction = "You are a scientific-claim verification classifier."
    input_name = "Table and claim"
    question = "Decide whether the claim about the paper's results is supported or refuted by the table."

    @classmethod
    def _raw_rows(cls):
        return _load()

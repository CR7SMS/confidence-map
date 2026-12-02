"""MNLI binary entailment (classifier agent, k = 2).

Data: Williams et al. 2018 MultiNLI as packaged in GLUE (HF "nyu-mll/glue",
config mnli), validation_matched split (9,815 items), downloaded as parquet and
cached under data/mnli/. Binarized exactly like ANLI: `entailment` (original
label 0) vs `not_entailment` (neutral + contradiction). Same prompt as ANLI.
Item ids are the 0-based row index. The run samples a seeded subset via
Task.load_items.
"""

from __future__ import annotations

import urllib.request
from functools import lru_cache
from pathlib import Path

from .anli import Anli

URL = "https://huggingface.co/datasets/nyu-mll/glue/resolve/main/mnli/validation_matched-00000-of-00001.parquet"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "mnli"


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[str, str], ...]:
    import pandas as pd
    path = DATA_DIR / "validation_matched.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(URL, timeout=120).read())
    return tuple((f"Premise: {str(r.premise).strip()}\n\nHypothesis: {str(r.hypothesis).strip()}",
                  "entailment" if int(r.label) == 0 else "not_entailment")
                 for r in pd.read_parquet(path).itertuples())


class Mnli(Anli):
    name = "mnli"

    def _rows(self):
        return _load()

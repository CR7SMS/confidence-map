"""CLINC150 intent classification (classifier agent, 150 in-scope intents).

Data: Larson et al. 2019, "An Evaluation Dataset for Intent Classification and
Out-of-Scope Prediction" (CC-BY-3.0), file data_full.json from the authors'
GitHub repo (github.com/clinc/oos-eval); the same test split as the HF
"clinc_oos" configs ("plus" only adds out-of-scope *training* data). We use
the in-scope test split: 4,500 queries, 150 intents x 30, across 10 domains.
Item ids are the 0-based index in that split.

Future condition (not run yet): the 1,000 out-of-scope test queries
("oos_test"), where the correct behaviour is to abstain / say "oos". That is
a different question (does confidence flag inputs outside the label space?)
and should be its own cell, not mixed into in-scope accuracy.
"""

from __future__ import annotations

import json
import urllib.request
from functools import lru_cache
from pathlib import Path

from .intent import IntentTask

DATA_URL = "https://raw.githubusercontent.com/clinc/oos-eval/master/data/data_full.json"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "clinc150"


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[str, str], ...]:
    path = DATA_DIR / "data_full.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(DATA_URL, timeout=60).read())
    d = json.loads(path.read_text(encoding="utf-8"))
    return tuple((t, lab) for t, lab in d["test"])


class Clinc150(IntentTask):
    name = "clinc150"
    instruction = "You are an intent classifier for a general-purpose virtual assistant."
    input_name = "User query"

    def _rows(self):
        return _load()

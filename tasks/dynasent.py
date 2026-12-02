"""DynaSent binary sentiment (classifier agent, k = 2), rounds 1 and 2.

Data: Potts et al. 2021 DynaSent v1.1 (CC-BY-4.0). HF "dynabench/dynasent" is a
script dataset that reads the files in
https://github.com/cgpotts/dynasent/raw/main/dynasent-v1.1.zip, so we read the
same jsonl files directly (cached under data/dynasent/). Split: dev (HF
"validation"): round 1 = dynasent-v1.1-round01-yelp-dev.jsonl, round 2 =
dynasent-v1.1-round02-dynabench-dev.jsonl. Label = the `gold_label` field (the
majority of 5 crowd validators); only `positive` / `negative` items are kept
(neutral, mixed and no-majority items are dropped). Item ids are the 0-based
index in the filtered list. Task names: dynasent_r1, dynasent_r2. Prompt style
follows SST-2.
"""

from __future__ import annotations

import json
import urllib.request
import zipfile
from functools import lru_cache
from pathlib import Path

from .intent import IntentTask

URL = "https://github.com/cgpotts/dynasent/raw/main/dynasent-v1.1.zip"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "dynasent"
FILES = {1: "dynasent-v1.1-round01-yelp-dev.jsonl", 2: "dynasent-v1.1-round02-dynabench-dev.jsonl"}
KEEP = ("negative", "positive")


@lru_cache(maxsize=None)
def _load(rnd: int) -> tuple[tuple[str, str], ...]:
    path = DATA_DIR / FILES[rnd]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        zpath = DATA_DIR / "dynasent-v1.1.zip"
        if not zpath.exists():
            zpath.write_bytes(urllib.request.urlopen(URL, timeout=300).read())
        with zipfile.ZipFile(zpath) as z:
            for rn, fn in FILES.items():
                (DATA_DIR / fn).write_bytes(z.read(f"dynasent-v1.1/{fn}"))
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            if d.get("gold_label") in KEEP:
                rows.append((str(d["sentence"]).strip(), d["gold_label"]))
    return tuple(rows)


class DynaSentR1(IntentTask):
    name = "dynasent_r1"
    round = 1
    instruction = "You are a sentiment classifier for restaurant-review sentences."
    input_name = "Sentence"
    label_noun = "sentiment"

    def _rows(self):
        return _load(self.round)


class DynaSentR2(DynaSentR1):
    name = "dynasent_r2"
    round = 2
    instruction = "You are a sentiment classifier for sentences."

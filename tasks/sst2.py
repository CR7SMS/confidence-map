"""SST-2 binary sentiment (classifier agent, k = 2).

Data: the sentence-level Stanford Sentiment Treebank binary task (Socher et al.
2013) as packaged by the HF dataset "SetFit/sst2". We pool its labeled
validation split (dev.jsonl, 872 sentences) and test split (test.jsonl, 1,821)
= 2,693 sentences. Labels: positive / negative. Item ids are the 0-based index
in the pooled list (dev first, then test). The run samples a seeded subset
(`--n 1000 --seed 0`) via Task.load_items, so the sample is fixed and nested.
"""

from __future__ import annotations

import json
import urllib.request
from functools import lru_cache
from pathlib import Path

from .intent import IntentTask

HF = "https://huggingface.co/datasets/SetFit/sst2/resolve/main"
FILES = ("dev.jsonl", "test.jsonl")
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "sst2"
LABEL_NAMES = {0: "negative", 1: "positive"}


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[str, str], ...]:
    rows: list[tuple[str, str]] = []
    for fn in FILES:
        path = DATA_DIR / fn
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(urllib.request.urlopen(f"{HF}/{fn}", timeout=120).read())
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                rows.append((str(d["text"]).strip(), LABEL_NAMES[int(d["label"])]))
    return tuple(rows)


class Sst2(IntentTask):
    name = "sst2"
    instruction = "You are a sentiment classifier for movie-review sentences."
    input_name = "Sentence"
    label_noun = "sentiment"

    def _rows(self):
        return _load()

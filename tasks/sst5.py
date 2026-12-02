"""SST-5 fine-grained sentiment (classifier agent, k = 5).

Data: the sentence-level Stanford Sentiment Treebank 5-class task (Socher et
al. 2013) as packaged by the HF dataset "SetFit/sst5". We use the test split,
all 2,210 sentences, cached under data/sst5/. Labels, in intensity order:
very negative / negative / neutral / positive / very positive (the labels
contain a space, and "very negative" / "very positive" share their first
token). Item ids are the 0-based row index. The run samples a seeded subset
via Task.load_items.

Added to test the Merdjanovska et al. (Findings ACL 2026) claim that token
logprobs are the worst confidence method on SST-5 etc.
"""

from __future__ import annotations

import json
import re
import urllib.request
from functools import cached_property, lru_cache
from pathlib import Path

from .intent import IntentTask

URL = "https://huggingface.co/datasets/SetFit/sst5/resolve/main/test.jsonl"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "sst5"
LABEL_NAMES = {0: "very negative", 1: "negative", 2: "neutral", 3: "positive", 4: "very positive"}


def key(s: str) -> str:
    """Normal form for matching answers to labels (case, spaces, hyphens, underscores)."""
    return re.sub(r"[\s\-_]+", "_", s.strip().strip("\"'`.").lower())


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[str, str], ...]:
    path = DATA_DIR / "test.jsonl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(URL, timeout=120).read())
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            rows.append((str(d["text"]).strip(), LABEL_NAMES[int(d["label"])]))
    return tuple(rows)


class Sst5(IntentTask):
    name = "sst5"
    instruction = "You are a sentiment classifier for movie-review sentences."
    input_name = "Sentence"
    label_noun = "sentiment"

    def _rows(self):
        return _load()

    @cached_property
    def all_labels(self) -> list[str]:  # intensity order, not alphabetical
        return list(LABEL_NAMES.values())

    @cached_property
    def _canonical(self) -> dict[str, str]:
        return {key(lab): lab for lab in self.labels}

    def normalize_answer(self, raw):
        return self._canonical.get(key(raw)) if isinstance(raw, str) else None

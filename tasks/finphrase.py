"""Financial PhraseBank, sentences_allagree (classifier agent, k = 3).

Data: Malo et al. 2014 Financial PhraseBank, the "Sentences_AllAgree.txt"
subset (all 5-8 annotators agreed), 2,264 English sentences from financial
news. The HF script dataset "takala/financial_phrasebank" does not load with
current `datasets`, so we fetch the same original FinancialPhraseBank-v1.0.zip
it hosts (data/FinancialPhraseBank-v1.0.zip) and read the AllAgree file
(latin-1, lines "sentence@label"), cached under data/finphrase/. It has no
test split, so the pool is all 2,264 sentences in file order; item ids are the
0-based line index. The run samples a seeded subset via Task.load_items.
Classes: positive / negative / neutral (natural, imbalanced: ~61% neutral).
"""

from __future__ import annotations

import urllib.request
import zipfile
from functools import cached_property, lru_cache
from pathlib import Path

from .intent import IntentTask
from .sst5 import key

URL = "https://huggingface.co/datasets/takala/financial_phrasebank/resolve/main/data/FinancialPhraseBank-v1.0.zip"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "finphrase"
MEMBER = "FinancialPhraseBank-v1.0/Sentences_AllAgree.txt"
LABELS = ("positive", "negative", "neutral")


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[str, str], ...]:
    path = DATA_DIR / "Sentences_AllAgree.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        zpath = DATA_DIR / "fpb.zip"
        if not zpath.exists():
            zpath.write_bytes(urllib.request.urlopen(URL, timeout=300).read())
        with zipfile.ZipFile(zpath) as z:
            path.write_bytes(z.read(MEMBER))
    rows = []
    for line in path.read_text(encoding="latin-1").splitlines():
        if not line.strip():
            continue
        text, _, lab = line.rpartition("@")
        lab = lab.strip()
        if lab in LABELS:
            rows.append((" ".join(text.split()), lab))
    return tuple(rows)


class FinPhrase(IntentTask):
    name = "finphrase"
    instruction = "You are a sentiment classifier for sentences from financial news."
    input_name = "Sentence"
    label_noun = "sentiment"

    def _rows(self):
        return _load()

    @cached_property
    def _canonical(self) -> dict[str, str]:
        return {key(lab): lab for lab in self.labels}

    def normalize_answer(self, raw):
        return self._canonical.get(key(raw)) if isinstance(raw, str) else None

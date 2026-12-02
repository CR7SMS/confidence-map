"""AG News topic classification (classifier agent, k = 4).

Data: Zhang et al. 2015 AG News, HF "fancyzhx/ag_news", test split (7,600
articles; 1,900 per class), downloaded as parquet and cached under
data/agnews/. The HF "text" column is already the title and description concatenated\n(space-joined), which is the input; the dataset has no separate fields.
The pool is a NATURAL (unbalanced, seeded random) sample of 1,000 test
articles (random.Random(0)), kept in dataset order; item ids are the 0-based
index in that pool. Classes: World, Sports, Business, Sci/Tech.
"""

from __future__ import annotations

import random
import urllib.request
from functools import cached_property, lru_cache
from pathlib import Path

from .intent import IntentTask
from .sst5 import key

URL = "https://huggingface.co/api/datasets/fancyzhx/ag_news/parquet/default/test/0.parquet"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "agnews"
LABEL_NAMES = ["World", "Sports", "Business", "Sci/Tech"]
POOL_SIZE = 1000
POOL_SEED = 0


def _clean(s) -> str:
    return " ".join(str(s).replace("\\", " ").split())


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[str, str], ...]:
    import pandas as pd
    path = DATA_DIR / "test.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(URL, timeout=300).read())
    df = pd.read_parquet(path)
    idx = sorted(random.Random(POOL_SEED).sample(range(len(df)), POOL_SIZE))
    rows = []
    for i in idx:
        rows.append((_clean(df.text.iloc[i]), LABEL_NAMES[int(df.label.iloc[i])]))
    return tuple(rows)


class AgNews(IntentTask):
    name = "agnews"
    instruction = "You are a topic classifier for news articles."
    input_name = "Article"
    label_noun = "topic"

    def _rows(self):
        return _load()

    @cached_property
    def _canonical(self) -> dict[str, str]:
        return {key(lab): lab for lab in self.labels}

    def normalize_answer(self, raw):
        return self._canonical.get(key(raw)) if isinstance(raw, str) else None


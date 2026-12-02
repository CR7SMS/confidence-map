"""Yahoo Answers Topics (classifier agent, k = 10).

Data: Zhang et al. 2015 Yahoo! Answers topic classification, HF
"community-datasets/yahoo_answers_topics", test split (60,000 questions),
downloaded as parquet and cached under data/yahoo/. The input is the question
title only (as in Merdjanovska et al., Findings ACL 2026). The pool is a fixed
seeded sample of 1,000 test questions (random.Random(0)); item ids are the
0-based index in that pool, kept in dataset order. The run samples a seeded
subset of the pool via Task.load_items.
"""

from __future__ import annotations

import random
import urllib.request
from functools import cached_property, lru_cache
from pathlib import Path

from .intent import IntentTask
from .sst5 import key

URL = ("https://huggingface.co/datasets/community-datasets/yahoo_answers_topics/resolve/main/"
       "yahoo_answers_topics/test-00000-of-00001.parquet")
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "yahoo"
LABEL_NAMES = ["Society & Culture", "Science & Mathematics", "Health", "Education & Reference",
               "Computers & Internet", "Sports", "Business & Finance", "Entertainment & Music",
               "Family & Relationships", "Politics & Government"]
POOL_SIZE = 1000
POOL_SEED = 0


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[str, str], ...]:
    import pandas as pd
    path = DATA_DIR / "test.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(URL, timeout=300).read())
    df = pd.read_parquet(path)
    idx = sorted(random.Random(POOL_SEED).sample(range(len(df)), POOL_SIZE))
    return tuple((" ".join(str(df.question_title.iloc[i]).split()), LABEL_NAMES[int(df.topic.iloc[i])])
                 for i in idx)


class Yahoo(IntentTask):
    name = "yahoo"
    instruction = "You are a topic classifier for questions posted on a community question-answering site."
    input_name = "Question"
    label_noun = "topic"

    def _rows(self):
        return _load()

    @cached_property
    def _canonical(self) -> dict[str, str]:
        return {key(lab): lab for lab in self.labels}

    def normalize_answer(self, raw):
        return self._canonical.get(key(raw)) if isinstance(raw, str) else None

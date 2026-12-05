"""XCOPA: which option is the more plausible cause / effect of the premise? 11 languages pooled (classifier agent,
k = 2). HELD-OUT-3 task family (preregistration/heldout3_datasets.md).

Data: Ponti et al. 2020 XCOPA (EMNLP 2020; CC-BY-4.0 per the HF card), HF "cambridgeltl/xcopa" pinned at revision
042f78955ba48e6404616762fa6e05e839c3907a, files <lang>/test-00000-of-00001.parquet for the 11 languages et, ht, id, it,
qu, sw, ta, th, tr, vi, zh (500 each, 5,500 items; the translation-* configs are not used). Input = premise, the
question in English ("What was the cause of this?" / "What was the effect of this?") and the two options in the
item's language; label 0 -> "1", 1 -> "2" (exactly 50/50 per language). Item ids are the 0-based index in the pooled
list (languages in the order above, file order within a language); record_meta gives the language. The run samples
`--n 1000 --seed 0`.
"""

from __future__ import annotations

from functools import lru_cache

from .heldout3_base import DATA_ROOT, OptionTask, fetch

REVISION = "042f78955ba48e6404616762fa6e05e839c3907a"
HF = f"https://huggingface.co/datasets/cambridgeltl/xcopa/resolve/{REVISION}"
LANGS = ("et", "ht", "id", "it", "qu", "sw", "ta", "th", "tr", "vi", "zh")
DATA_DIR = DATA_ROOT / "xcopa"


def rows_from_frames(frames: dict) -> tuple[tuple[str, str, str], ...]:
    rows = []
    for lang in LANGS:
        for r in frames[lang].itertuples():
            q = str(r.question).strip()
            if q not in ("cause", "effect") or int(r.label) not in (0, 1):
                raise ValueError(f"unexpected XCOPA row in {lang}: {q!r} {r.label!r}")
            rows.append((f"Premise: {str(r.premise).strip()}\nQuestion: What was the {q} of this?\n"
                         f"Option 1: {str(r.choice1).strip()}\nOption 2: {str(r.choice2).strip()}",
                         str(int(r.label) + 1), lang))
    return tuple(rows)


@lru_cache(maxsize=1)
def _load():
    import pandas as pd
    frames = {lang: pd.read_parquet(fetch(f"{HF}/{lang}/test-00000-of-00001.parquet", DATA_DIR / f"{lang}_test.parquet"))
              for lang in LANGS}
    return rows_from_frames(frames)


class Xcopa(OptionTask):
    name = "xcopa"
    LABELS = ("1", "2")
    META_KEY = "lang"
    instruction = "You are a commonsense causal-reasoning classifier."
    input_name = "Premise, question and options"
    question = ("Choose the option that is the more plausible cause or effect of the premise, as the question asks "
                "(the premise and options may be in any language).")

    @classmethod
    def _raw_rows(cls):
        return _load()

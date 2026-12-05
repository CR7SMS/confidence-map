"""MEDEC-MS: does the clinical note contain a medical error? (classifier agent, k = 2). HELD-OUT-3 task family
(preregistration/heldout3_datasets.md).

Data: Ben Abacha et al. 2025 MEDEC (MEDIQA-CORR 2024 shared task), MS subset (notes built from MedQA questions), as
packaged by HF "mkieffer/MEDEC-MS" (CC-BY-4.0 card) pinned at revision b7427f3f80c36f5a4f81173ff6e28bb333156db5, files
data/test-00000-of-00001.parquet (597) and data/validation-00000-of-00001.parquet (574), pooled in that order (1,171;
the train split is not used). Input = the `text` column only (the note as given, which contains the error if there is
one); the error_type / error_sentence / corrected_sentence / corrected_text / sentences columns are never read.
Labels: error_flag True -> error, False -> no_error. Item ids are the 0-based index in the pooled list; record_meta
gives the split. The run samples `--n 1000 --seed 0`.
"""

from __future__ import annotations

from functools import lru_cache

from .heldout3_base import DATA_ROOT, Heldout3Task, fetch

REVISION = "b7427f3f80c36f5a4f81173ff6e28bb333156db5"
HF = f"https://huggingface.co/datasets/mkieffer/MEDEC-MS/resolve/{REVISION}/data"
SPLITS = ("test", "validation")
DATA_DIR = DATA_ROOT / "medec"


def rows_from_frames(frames: dict) -> tuple[tuple[str, str, str], ...]:
    rows = []
    for sp in SPLITS:
        df = frames[sp]
        for text, flag in zip(df["text"], df["error_flag"]):   # only these two columns are read
            if str(flag) not in ("True", "False"):
                raise ValueError(f"unexpected error_flag {flag!r}")
            rows.append((str(text).strip(), "error" if str(flag) == "True" else "no_error", sp))
    return tuple(rows)


@lru_cache(maxsize=1)
def _load():
    import pandas as pd
    frames = {sp: pd.read_parquet(fetch(f"{HF}/{sp}-00000-of-00001.parquet", DATA_DIR / f"{sp}.parquet"),
                                  columns=["text", "error_flag"]) for sp in SPLITS}
    return rows_from_frames(frames)


class Medec(Heldout3Task):
    name = "medec"
    LABELS = ("error", "no_error")
    META_KEY = "split"
    label_noun = "class"
    instruction = "You are a clinical-note error-detection classifier."
    input_name = "Clinical note"
    question = ("Decide whether the clinical note contains a medical error (in diagnosis, management, treatment, "
                "pharmacotherapy or the causal organism) or is correct as written.")

    @classmethod
    def _raw_rows(cls):
        return _load()

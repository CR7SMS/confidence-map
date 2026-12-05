"""ProofWriter, closed-world assumption, proof depth 3-5: is the statement true given the theory? (classifier agent,
k = 2). HELD-OUT-3 task family (preregistration/heldout3_datasets.md).

Data: Tafjord et al. 2021 ProofWriter, AI2 release V2020.12.3 (https://allenai.org/data/proofwriter ->
aristo-data-public S3 zip, 214,185,889 bytes, ETag "abe79e94eb3205ff0978c88eeffaeedc-26"), file
proofwriter-dataset-V2020.12.3/CWA/depth-5/meta-test.jsonl (985 theories; only this member is extracted, its SHA-256 is
checked). Every question of a theory with QDep in {3, 4, 5} is one item: input = the theory (facts + rules, as given)
and the statement; label true / false (the CWA files have no "unknown"). The prompt states the closed-world
assumption. Item ids are the 0-based index in the pooled list (file order, then question order Q1, Q2, ...);
record_meta gives the proof depth. The run samples `--n 1000 --seed 0`.
"""

from __future__ import annotations

import hashlib
import json
import zipfile
from functools import lru_cache

from .heldout3_base import DATA_ROOT, Heldout3Task, fetch

ZIP_URL = "https://aristo-data-public.s3.amazonaws.com/proofwriter/proofwriter-dataset-V2020.12.3.zip"
MEMBER = "proofwriter-dataset-V2020.12.3/CWA/depth-5/meta-test.jsonl"
SHA256 = "6dd28311742605bc06c282fa26f4fe11dfe4fba785da8a5c8931e3afe142e5c8"  # of the extracted member
DEPTHS = (3, 4, 5)
DATA_DIR = DATA_ROOT / "proofwriter"


def rows_from_records(recs) -> tuple[tuple[str, str, str], ...]:
    rows = []
    for r in recs:
        theory = str(r["theory"]).strip()
        for q in r["questions"].values():
            if q["QDep"] not in DEPTHS:
                continue
            a = str(q["answer"]).strip().lower()
            if a not in ("true", "false"):
                raise ValueError(f"unexpected CWA answer {q['answer']!r}")
            rows.append((f"Theory: {theory}\nStatement: {str(q['question']).strip()}", a, str(q["QDep"])))
    return tuple(rows)


def _member_path():
    path = DATA_DIR / "meta-test.jsonl"
    if not path.exists():
        z = fetch(ZIP_URL, DATA_DIR / "proofwriter-dataset-V2020.12.3.zip", timeout=1800)
        with zipfile.ZipFile(z) as zf:           # read one member's bytes only; nothing is executed
            path.write_bytes(zf.read(MEMBER))
        z.unlink()
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError(f"{path} does not match the pinned SHA-256; delete it to re-download")
    return path


@lru_cache(maxsize=1)
def _load() -> tuple[tuple[str, str, str], ...]:
    with _member_path().open(encoding="utf-8") as f:
        return rows_from_records(json.loads(line) for line in f if line.strip())


class ProofWriter(Heldout3Task):
    name = "proofwriter"
    LABELS = ("false", "true")
    META_KEY = "depth"
    bool_labels = ("false", "true")
    instruction = "You are a logical-reasoning classifier for statements about a small theory of facts and rules."
    input_name = "Theory and statement"
    question = ("Decide whether the statement is true or false given the theory, under the closed-world assumption: "
                "a fact is true only if it is stated in the theory or follows from its facts and rules, and anything "
                "that cannot be proven from them is false (so \"X is not Y\" is true exactly when \"X is Y\" cannot be "
                "proven).")

    @classmethod
    def _raw_rows(cls):
        return _load()

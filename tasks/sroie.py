"""SROIE receipt key-information extraction (extraction / structured-output agent).

Data: ICDAR 2019 SROIE task 3 (Huang et al. 2019), the 626 annotated
receipts as mirrored in github.com/zzzDavid/ICDAR-2019-SROIE (MIT): per
receipt `data/box/<id>.csv` (the dataset's OCR text lines, one text box per
line: 8 corner coordinates, then the text) and `data/key/<id>.json` (gold
company / date / address / total). Downloaded as plain data files into
data/sroie/box and data/sroie/key (no images, nothing from the repo is
executed). Text only: the agent sees the OCR lines, never the image.

- Fields (the unit of confidence): company, date, address, total.
- Correct = exact match after light normalization (normalize_field):
  upper-case, all whitespace removed, leading/trailing punctuation
  (. , : ; -) stripped; for total also a leading currency marker (RM, MYR,
  $) and thousands commas removed, and a number is compared at 2 decimals
  (9 == 9.00). The gold comes from the receipt image, so a field whose OCR
  text is wrong (e.g. "SDN BND" for "SDN BHD") can only be right if the
  agent repairs it; the prompt allows obvious OCR repairs.
- Per-item "all fields correct" = all 4 fields correct (record `correct`).
- Ids = the receipt file stem ("000" ... "625"); sample = seeded shuffle
  (base Task), nested. Receipts whose key file lacks a field or whose OCR
  text is empty are excluded (counted in task_config).
"""

from __future__ import annotations

import json
import re
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

from .base import Item
from .structured import StructuredTask, dumps, member_spans

RAW_URL = "https://raw.githubusercontent.com/zzzDavid/ICDAR-2019-SROIE/master/data"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "sroie"
N_RECEIPTS = 626
FIELDS = ("company", "date", "address", "total")
FIELD_DESC = {
    "company": "the name of the company or shop that issued the receipt",
    "date": "the date of the receipt, as printed (the date only, without the time)",
    "address": "the full address of that company, as printed (join its lines with a single space)",
    "total": "the total amount paid, as printed, number only (no currency symbol)",
}
_PUNCT = " .,:;-"


def _fetch(rel: str) -> None:
    path = DATA_DIR / rel
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(f"{RAW_URL}/{rel}", timeout=60).read())


@lru_cache(maxsize=1)
def _load() -> tuple[dict, ...]:
    """All receipts: {id, text, key}. Files are read as text/JSON data only."""
    ids = [f"{i:03d}" for i in range(N_RECEIPTS)]
    missing = [f"{d}/{i}.{ext}" for i in ids for d, ext in (("box", "csv"), ("key", "json"))
               if not (DATA_DIR / d / f"{i}.{ext}").exists()]
    if missing:
        with ThreadPoolExecutor(8) as ex:
            list(ex.map(_fetch, missing))
    out = []
    for i in ids:
        lines = []
        for ln in (DATA_DIR / "box" / f"{i}.csv").read_text(encoding="utf-8", errors="replace").splitlines():
            parts = ln.split(",", 8)
            if len(parts) == 9 and parts[8].strip():
                lines.append(parts[8].strip())
        key = json.loads((DATA_DIR / "key" / f"{i}.json").read_text(encoding="utf-8", errors="replace"))
        out.append({"id": i, "text": "\n".join(lines), "key": key})
    return tuple(out)


def normalize_field(field: str, value: Any) -> str:
    """Light normalization used for grading and for self-consistency votes."""
    s = "" if value is None else str(value)
    s = re.sub(r"\s+", "", s.upper()).strip(_PUNCT)
    if field == "total":
        s = re.sub(r"^(RM|MYR|\$)", "", s).replace(",", "").strip(_PUNCT)
        if re.fullmatch(r"\d+(\.\d+)?", s):
            s = f"{float(s):.2f}"
    return s


class Sroie(StructuredTask):
    name = "sroie"
    agent_type = "extraction"
    unit = "field"
    units_noun = "fields"
    answer_field = "fields"
    answer_noun = "extraction"
    unit_correct_hint = "its value is exactly that field as printed on the receipt"

    def _valid(self, r: dict) -> bool:
        return bool(r["text"]) and all(isinstance(r["key"].get(f), str) and r["key"][f].strip() for f in FIELDS)

    def task_meta(self) -> dict[str, Any]:
        rows = _load()
        return {"variant": self.variant, "task_config": {
            "dataset": "ICDAR2019 SROIE task 3 (zzzDavid/ICDAR-2019-SROIE mirror, 626 receipts)",
            "fields": list(FIELDS), "n_dataset": len(rows),
            "n_excluded_incomplete": sum(not self._valid(r) for r in rows),
            "unit": "field", "correct": "exact match after normalize_field (case/whitespace/punct; total at 2dp)"}}

    def all_items(self) -> list[Item]:
        return [Item(id=r["id"], input=r["text"], gold=dumps({f: r["key"][f] for f in FIELDS}))
                for r in _load() if self._valid(r)]

    def build_prompt(self, item: Item) -> str:
        fields = "\n".join(f"- {f}: {FIELD_DESC[f]}" for f in FIELDS)
        return (
            "You are extracting key information from a scanned receipt. Below is the receipt's OCR text "
            "(one text box per line, in reading order; it may contain OCR errors).\n\n"
            f"Extract these fields:\n{fields}\n\n"
            "Copy each value from the receipt text. You may repair an obvious OCR character error, but do "
            "not reformat values (keep the date as printed). If a field is not on the receipt, use an "
            "empty string.\n\n"
            f"[Receipt OCR text]\n\"\"\"\n{item.input}\n\"\"\""
        )

    def output_format(self, conf: str | None) -> str:
        if conf is None:
            return "{" + ", ".join(f'"{f}": "<{f}>"' for f in FIELDS) + "}"
        c = "<integer 0-100>" if conf == "numeric" else '"<High|Medium|Low>"'
        return "{" + ", ".join(f'"{f}": {{"value": "<{f}>", "confidence": {c}}}' for f in FIELDS) + "}"

    def split_output(self, obj: dict) -> tuple[Any, dict[str, Any], list[str]]:
        raw, conf, errs = {}, {}, []
        for f in FIELDS:
            e = obj.get(f)
            if isinstance(e, dict):
                raw[f], conf[f] = e.get("value"), e.get("confidence")
            else:
                raw[f], conf[f] = e, None
                errs.append(f"{f}: no value/confidence object")
        return raw, conf, errs

    def canonical(self, raw: Any) -> dict | None:
        if not isinstance(raw, dict):
            return None
        out = {}
        for f in FIELDS:
            v = raw.get(f)
            out[f] = "" if v is None else (str(v) if not isinstance(v, str) else v).strip()
        return out

    def unit_items(self, answer: str | None) -> list[tuple[str, str]]:
        a = json.loads(answer) if answer else {}
        return [(f, f"{f}: {json.dumps(a.get(f, ''), ensure_ascii=False)}") for f in FIELDS] if a else []

    def unit_spans(self, text: str) -> dict[str, tuple[int, int]]:
        spans = member_spans(text, text.index("{"))
        return {f: spans[f] for f in FIELDS if f in spans}

    def vote(self, answers: list[str | None]) -> tuple[str | None, dict[str, float], dict]:
        valid = [json.loads(a) for a in answers if a is not None]
        if not valid:
            return None, {}, {"votes": {}}
        n, out, conf, votes = len(answers), {}, {}, {}
        for f in FIELDS:
            norms = [normalize_field(f, a[f]) for a in valid]
            counts = Counter(norms)
            top = max(counts.values())
            win = next(x for x in norms if counts[x] == top)  # first appearance breaks ties
            out[f] = next(a[f] for a, x in zip(valid, norms) if x == win)
            conf[f] = top / n
            votes[f] = dict(counts)
        return dumps(out), conf, {"votes": votes}

    def grade_units(self, answer: str | None, gold: str) -> list[dict]:
        g = json.loads(gold)
        a = json.loads(answer) if answer else None
        return [{"unit": f, "key": f, "group": f,
                 "correct": a is not None and normalize_field(f, a.get(f)) == normalize_field(f, g[f]),
                 "value": None if a is None else a.get(f)} for f in FIELDS]

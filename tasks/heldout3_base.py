"""Shared machinery of the twelve HELD-OUT-3 binary tasks (preregistration/heldout3_datasets.md, preregistration/preregistration_heldout3.md).

Every held-out-3 task is a two-label classifier task (IntentTask, full label set) with:
- a FIXED label set `LABELS` (so the prompt does not depend on which rows survive the filters);
- `_raw()`: all pool rows as (input text, gold label, meta) in canonical order, parsed from the canonical source
  (downloaded on first use into data/<task>/, like the held-out-2 tasks);
- an optional length filter `MAX_VN_CHARS`: a row is kept iff the rendered verbalized_numeric (VN) prompt of the row
  (`VerbalizedNumeric().build_prompt`, the longest of the three prompts the test sends for an item's answer) has at
  most that many characters. The filter is applied to the whole pool, deterministically, BEFORE the seed-0 sample
  (`Task.load_items(1000, 0)`); item ids are the 0-based index among the KEPT rows.
- the shared prompt template of the held-out-2 tasks: instruction line, task sentence, the label list, the input.
"""

from __future__ import annotations

import urllib.request
from functools import cached_property, lru_cache
from pathlib import Path

from .base import Item
from .intent import IntentTask

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"
YES_NO = ("no", "yes")


def fetch(url: str, path: Path, timeout: int = 600) -> Path:
    """Download url to path once (data/ is git-ignored); never executes anything from the download."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": "confidence-map-dataset-loader"})
        with urllib.request.urlopen(req, timeout=timeout) as r, tmp.open("wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
        tmp.replace(path)
    return path


def vn_chars(task: "Heldout3Task", text: str) -> int:
    """Length (characters) of the rendered verbalized_numeric prompt for an item with this input."""
    from methods.verbalized_numeric import VerbalizedNumeric
    return len(VerbalizedNumeric().build_prompt(Item(id="0", input=text, gold=task.LABELS[0]), task))


@lru_cache(maxsize=None)
def _kept(cls) -> tuple:
    """Pool rows of task class `cls` after its length filter (cached per class)."""
    raw = cls._raw_rows()
    if cls.MAX_VN_CHARS is None:
        return raw
    t = cls()
    return tuple(r for r in raw if vn_chars(t, r[0]) <= cls.MAX_VN_CHARS)


class Heldout3Task(IntentTask):
    LABELS: tuple[str, ...] = YES_NO
    MAX_VN_CHARS: int | None = None
    META_KEY: str = "group"          # record_meta key for the row's third field
    question: str = ""               # task sentence before "Answer with exactly one of ..."
    label_noun = "answer"
    bool_labels: tuple[str, str] | None = None   # (false label, true label) for JSON booleans, e.g. ("no", "yes")

    # ---- data -------------------------------------------------------------
    @classmethod
    def _raw_rows(cls) -> tuple[tuple[str, str, str], ...]:
        """All pool rows (text, gold, meta) in canonical order (before the length filter)."""
        raise NotImplementedError

    def _full(self):
        return _kept(type(self))

    def _rows(self):
        return tuple((x, g) for x, g, _ in self._full())

    @cached_property
    def all_labels(self) -> list[str]:
        return sorted(self.LABELS)

    def record_meta(self, item):
        return {self.META_KEY: self._full()[int(item.id)][2]}

    # ---- prompting / parsing ---------------------------------------------
    def normalize_answer(self, raw):
        if isinstance(raw, bool):
            return None if self.bool_labels is None else self.bool_labels[int(raw)]
        if isinstance(raw, int) and str(raw) in self.LABELS:
            return str(raw)
        return super().normalize_answer(raw)

    def build_prompt(self, item):
        label_list = "\n".join(f"- {lab}" for lab in self.labels)
        return (
            f"{self.instruction}\n"
            f"{self.question} Answer with exactly one of the following {len(self.labels)} {self.label_noun} labels. "
            "Use the label string exactly as written.\n\n"
            f"Labels:\n{label_list}\n\n"
            f"{self.input_name}:\n\"\"\"{item.input}\"\"\""
        )


class OptionTask(Heldout3Task):
    """Two-option tasks with labels such as A/B or 1/2: accepts "(A)", "Option A", "a", 1."""
    label_noun = "option"

    def normalize_answer(self, raw):
        if isinstance(raw, str):
            s = raw.strip().strip("()").strip()
            s = s[len("option "):] if s.lower().startswith("option ") else s
            s = s.strip().rstrip(")").strip()
            return super().normalize_answer(s)
        return super().normalize_answer(raw)


def drop_conflicting(rows):
    """Drop every row whose input text occurs with more than one gold label (keeps same-label duplicates)."""
    labels: dict[str, set] = {}
    for x, g, *_ in rows:
        labels.setdefault(x, set()).add(g)
    return tuple(r for r in rows if len(labels[r[0]]) == 1)

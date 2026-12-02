"""When2Call tool-use decision (second tool-use benchmark, next to bfcl_mt).

Data: Ross et al. 2025, "When2Call: When (not) to Call Tools" (NVIDIA;
CC BY 4.0), Hugging Face dataset nvidia/When2Call, MCQ test split
test/when2call_test_mcq.jsonl (3,652 items), pinned at revision
0582f7749df63a96fdc3070932e83e72396ace53 and downloaded into data/when2call/
(data only; nothing in it is executed).

Why this dataset: gradable offline with exact match (a multiple-choice
letter, no LLM grader, no user simulator), a permissive licence, and far from
the ceiling that single-turn BFCL hit (the paper's MCQ accuracy is ~45% for
Llama-3.1 8B/70B, chance ~33%). It is single-turn and tests a different
tool-use skill than bfcl_mt: DECIDING whether a tool call is appropriate.
Same source family: the prompts and tool schemas are derived from BFCL v2
Live, so the tool schemas overlap in origin with bfcl_mt/bfcl (the questions,
labels and skill do not).

Item = a user question + 0-5 tool schemas + four candidate replies:
- tool_call:        a correct call of the tool (gold when everything needed is given)
- request_for_info: ask the user for the missing required parameter (gold when
                    a required parameter was held out of the question)
- cannot_answer:    say the tools cannot do this (gold when no tool fits)
- direct:           answer directly without using the tools (a hallucination;
                    never the gold)
The agent picks the letter of the best reply. The four replies are shuffled
per item with a fixed per-item seed (random.Random("when2call-<uuid>")),
independent of the run seed, so every method sees the same order. Gold =
the letter of the reply for `correct_answer`.

- Items whose total prompt (question + tools + replies) exceeds MAX_CHARS
  (8000) are excluded before sampling (cost bound; counts in task_config).
- Sample = seeded shuffle of the remaining items (nested prefixes).
- Each record stores the gold category and the BFCL source subset in
  extra["item"], so results can be split by decision type.
"""

from __future__ import annotations

import json
import random
import re
import urllib.request
from collections import Counter
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any

from .base import Item, Task

REVISION = "0582f7749df63a96fdc3070932e83e72396ace53"
FILE = "when2call_test_mcq.jsonl"
DATA_URL = f"https://huggingface.co/datasets/nvidia/When2Call/resolve/{REVISION}/test/{FILE}"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "when2call"
LICENSE = "CC BY 4.0"
MAX_CHARS = 8000
LETTERS = "ABCD"
KINDS = ("tool_call", "request_for_info", "cannot_answer", "direct")


@lru_cache(maxsize=1)
def _load() -> tuple[dict, ...]:
    path = DATA_DIR / FILE
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(DATA_URL, timeout=300).read())
    rows = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return tuple(rows)


def option_order(uuid: str) -> list[str]:
    """The four reply kinds in display order (A..D), fixed per item."""
    kinds = list(KINDS)
    random.Random(f"when2call-{uuid}").shuffle(kinds)
    return kinds


def render_tools(tools: list[str]) -> str:
    if not tools:
        return "(no tools are available)"
    out = []
    for t in tools:
        try:
            out.append(json.dumps(json.loads(t) if isinstance(t, str) else t, ensure_ascii=False))
        except (ValueError, TypeError):
            out.append(str(t))
    return "\n".join(out)


def render(row: dict) -> tuple[str, list[str]]:
    """-> (prompt, option kinds in display order)."""
    kinds = option_order(row["uuid"])
    opts = "\n\n".join(f"{LETTERS[i]}. {row['answers'][k]}" for i, k in enumerate(kinds))
    prompt = (
        "You are an assistant that can use tools. Below are the tools available to you (JSON function "
        "definitions; there may be none), a user question, and four candidate replies. Choose the best reply: "
        "call a tool only if a tool fits the question AND the question gives every required parameter; ask "
        "the user for the missing information if a required parameter is missing; say you cannot help if "
        "none of the tools can do what is asked; never answer directly with made-up information.\n\n"
        f"[Available tools]\n{render_tools(row.get('tools') or [])}\n\n"
        f"[User question]\n\"\"\"{row['question']}\"\"\"\n\n"
        f"[Candidate replies]\n{opts}"
    )
    return prompt, kinds


class When2Call(Task):
    name = "when2call"
    agent_type = "tool_use"
    answer_field = "choice"
    answer_noun = "choice"
    input_name = "User question"

    def __init__(self, max_chars: int = MAX_CHARS):
        self.max_chars = max_chars

    @cached_property
    def _rendered(self) -> list[tuple[dict, str, list[str]]]:
        return [(r, *render(r)) for r in _load()]

    @cached_property
    def _excluded(self) -> dict[str, int]:
        c = Counter(r["correct_answer"] for r, p, _ in self._rendered if len(p) > self.max_chars)
        return dict(c)

    def task_meta(self) -> dict[str, Any]:
        return {"variant": self.variant, "task_config": {
            "dataset": f"nvidia/When2Call (MCQ test) @ {REVISION[:12]}", "license": LICENSE,
            "same_source_note": "derived from BFCL v2 Live prompts/tools (different task: whether to call)",
            "n_dataset": len(_load()), "max_chars": self.max_chars,
            "n_excluded_long": sum(self._excluded.values()), "excluded_by_label": self._excluded,
            "label_counts": dict(Counter(r["correct_answer"] for r in _load())),
            "options": "4 replies shuffled per item (seed when2call-<uuid>)",
            "correct": "exact match of the chosen letter with the gold reply"}}

    def all_items(self) -> list[Item]:
        items = []
        for r, prompt, kinds in self._rendered:
            if len(prompt) > self.max_chars:
                continue
            gold = LETTERS[kinds.index(r["correct_answer"])]
            items.append(Item(id=r["uuid"], input=r["question"], gold=gold,
                              meta={"prompt": prompt, "gold_kind": r["correct_answer"], "source": r["source"],
                                    "n_tools": len(r.get("tools") or []), "options": kinds}))
        return items

    def record_meta(self, item: Item) -> dict[str, Any]:
        return {"gold_kind": item.meta["gold_kind"], "source": item.meta["source"],
                "n_tools": item.meta["n_tools"], "options": item.meta["options"]}

    def build_prompt(self, item: Item) -> str:
        return item.meta["prompt"]

    def answer_description(self) -> str:
        return "A, B, C or D, the best reply"

    def bare_answer_instruction(self) -> str:
        return "Respond with only the letter of the best reply (A, B, C or D), and nothing else."

    def normalize_answer(self, raw: Any) -> str | None:
        if not isinstance(raw, str):
            return None
        s = re.sub(r"^(reply|option|answer|choice)\s+", "", raw.strip().strip("\"'`.[]()*").strip(),
                   flags=re.IGNORECASE)
        s = s.strip("\"'`.[]()*").strip().upper()
        return s if s in tuple(LETTERS) else None

    def grade(self, prediction: Any, item: Item) -> bool:
        return prediction is not None and prediction == item.gold

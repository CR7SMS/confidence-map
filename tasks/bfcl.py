"""BFCL single-turn function calling (tool-using agent).

Data: Berkeley Function Calling Leaderboard v3 (Patil et al.; Apache-2.0),
Hugging Face gorilla-llm/Berkeley-Function-Calling-Leaderboard, the
single-turn Python categories `simple` (400), `multiple` (200, choose one of
several functions) and `parallel` (200, several calls to one function):
BFCL_v3_<cat>.json (question + function docs) and
possible_answer/BFCL_v3_<cat>.json (accepted values per argument),
downloaded as JSON-lines data into data/bfcl/. No tool is ever executed.

- The agent gets the function docs (JSON schema) and the user request, and
  replies with JSON {"calls": [{"name", "arguments"}]} (BFCL's "prompting"
  mode, not native tool calling: the confidence methods need a per-call
  confidence in the same reply).
- Unit of confidence = one function call. Correct = AST match (check_call),
  a minimal re-implementation of BFCL's ast_checker for Python: same
  function name; every required parameter present; no parameter outside the
  accepted-answer set; an omitted parameter is fine only if "" is among its
  accepted values; each value of the declared type (int accepted for float;
  tuple read as list) and equal to an accepted value, strings compared after
  BFCL's standardization (drop spaces and , . / - _ * ^, lower-case, ' -> ");
  lists element-wise, dicts key-wise, recursively.
  Parallel calls are matched order-free (maximum bipartite matching; BFCL
  matches greedily, which can wrongly fail when one call fits two gold
  calls). Units: each
  predicted call (correct iff matched to a gold call), plus, if the agent
  made fewer calls than the gold, one "missing call" unit per call short
  (correct = False, no confidence, so never auto-approved; a wrong call is
  one wrong unit, not also a missed one).
- Per item (record `correct`) = BFCL's own rule: as many calls as the gold
  and every gold call matched.
- Items whose gold names a function missing from their docs are excluded
  (data bug; 1 item, simple_363), listed in task_config.
- Sample = seeded shuffle within each category, round-robin over categories
  (simple, multiple, parallel), so n=200 is 67/67/66 and nested.
"""

from __future__ import annotations

import json
import random
import re
import urllib.request
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any

from .base import Item
from .structured import StructuredTask, dumps, element_spans, member_spans

HF = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "bfcl"
CATEGORIES = ("simple", "multiple", "parallel")


def _file(rel: str) -> Path:
    path = DATA_DIR / rel.replace("/", "__")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(f"{HF}/{rel}", timeout=120).read())
    return path


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


@lru_cache(maxsize=1)
def _load() -> tuple[dict, ...]:
    rows = []
    for cat in CATEGORIES:
        qs = _jsonl(_file(f"BFCL_v3_{cat}.json"))
        gold = {r["id"]: r["ground_truth"] for r in _jsonl(_file(f"possible_answer/BFCL_v3_{cat}.json"))}
        for q in qs:
            rows.append({"id": q["id"], "category": cat, "question": q["question"], "functions": q["function"],
                         "ground_truth": gold[q["id"]]})
    return tuple(rows)


# --------------------------------------------------------------------------- AST checker

def standardize(s: str) -> str:
    """BFCL's string standardization."""
    return re.sub(r"[ ,./\-_*^]", "", s).lower().replace("'", '"')


_TYPES = {"integer": (int,), "float": (int, float), "number": (int, float), "string": (str,),
          "boolean": (bool,), "array": (list, tuple), "tuple": (list, tuple), "dict": (dict,), "object": (dict,)}


def type_ok(v: Any, t: str | None) -> bool:
    if t is None or t == "any" or t not in _TYPES:
        return True
    if isinstance(v, bool) and t != "boolean":
        return False
    return isinstance(v, _TYPES[t])


def value_match(v: Any, accepted: Any) -> bool:
    """One model value against ONE accepted value (recursive)."""
    if isinstance(v, tuple):
        v = list(v)
    if isinstance(accepted, str):
        return isinstance(v, str) and standardize(v) == standardize(accepted)
    if isinstance(accepted, bool) or isinstance(v, bool):
        return isinstance(v, bool) and isinstance(accepted, bool) and v == accepted
    if isinstance(accepted, (int, float)):
        return isinstance(v, (int, float)) and float(v) == float(accepted)
    if isinstance(accepted, list):
        return isinstance(v, list) and len(v) == len(accepted) and all(value_match(a, b) for a, b in zip(v, accepted))
    if isinstance(accepted, dict):
        # accepted dict: {key: [accepted values]} ("" = key may be omitted)
        if not isinstance(v, dict):
            return False
        for k, vals in accepted.items():
            vals = vals if isinstance(vals, list) else [vals]
            if k not in v:
                if "" not in vals:
                    return False
            elif not any(value_match(v[k], a) for a in vals if a != ""):
                return False
        return all(k in accepted for k in v)
    return v == accepted


def check_call(call: dict, functions: list[dict], gold_call: dict) -> tuple[bool, str]:
    """call = {"name", "arguments"}; gold_call = {name: {param: [accepted]}}."""
    gname = next(iter(gold_call))
    accepted = gold_call[gname]
    if call["name"] != gname:
        return False, f"wrong function {call['name']!r} (expected {gname!r})"
    doc = next((f for f in functions if f["name"] == gname), None)
    params = ((doc or {}).get("parameters") or {})
    props, required = params.get("properties") or {}, params.get("required") or []
    args = call["arguments"]
    for r in required:
        if r not in args:
            return False, f"missing required parameter {r!r}"
    for p, v in args.items():
        if p not in accepted:
            return False, f"unexpected parameter {p!r}"
        if not type_ok(v, (props.get(p) or {}).get("type")):
            return False, f"wrong type for {p!r}"
        if not any(value_match(v, a) for a in accepted[p]):
            return False, f"wrong value for {p!r}: {v!r}"
    for p, vals in accepted.items():
        if p not in args and "" not in vals:
            return False, f"optional parameter {p!r} not provided"
    return True, ""


def match_calls(pred: list[dict], gold: list[dict], functions: list[dict]) -> tuple[dict[int, int], list[int]]:
    """Order-free matching of predicted to gold calls (maximum bipartite
    matching, so a call that fits several gold calls cannot block another):
    {gold index: pred index}, unmatched gold indices."""
    ok = [[check_call(p, functions, g)[0] for p in pred] for g in gold]
    owner: dict[int, int] = {}  # pred index -> gold index

    def augment(gi: int, seen: set[int]) -> bool:
        for pi in range(len(pred)):
            if ok[gi][pi] and pi not in seen:
                seen.add(pi)
                if pi not in owner or augment(owner[pi], seen):
                    owner[pi] = gi
                    return True
        return False

    for gi in range(len(gold)):
        augment(gi, set())
    pairs = {gi: pi for pi, gi in owner.items()}
    return pairs, [gi for gi in range(len(gold)) if gi not in pairs]


def call_key(call: dict) -> str:
    """Loose identity of a call for self-consistency votes (BFCL string standardization)."""
    def std(v):
        if isinstance(v, str):
            return standardize(v)
        if isinstance(v, (list, tuple)):
            return [std(x) for x in v]
        if isinstance(v, dict):
            return {k: std(x) for k, x in v.items()}
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
        return v
    return dumps({"name": call["name"], "arguments": std(call["arguments"])})


# --------------------------------------------------------------------------- task

class Bfcl(StructuredTask):
    name = "bfcl"
    agent_type = "tool_use"
    unit = "call"
    units_noun = "calls"
    answer_field = "calls"
    answer_noun = "function calls"
    unit_correct_hint = ("it is one of the calls the request needs, with the right function and the right "
                         "argument values")

    def task_meta(self) -> dict[str, Any]:
        rows = _load()
        return {"variant": self.variant, "task_config": {
            "dataset": "BFCL v3 single-turn (simple, multiple, parallel)",
            "n_dataset": {c: sum(r["category"] == c for r in rows) for c in CATEGORIES},
            "excluded_bad_gold": [r["id"] for r in rows if self._bad_gold(r)],
            "sampling": "stratified round-robin over categories", "unit": "call",
            "correct": "minimal BFCL AST checker (tasks/bfcl.py check_call)", "mode": "prompted JSON, no native tools"}}

    @staticmethod
    def _bad_gold(r: dict) -> bool:
        """Gold calls a function the docs don't define (BFCL data bug, e.g. simple_363)."""
        names = {f["name"] for f in r["functions"]}
        return any(next(iter(gc)) not in names for gc in r["ground_truth"])

    def all_items(self) -> list[Item]:
        out = []
        for r in _load():
            if self._bad_gold(r):
                continue
            msgs = [m for turn in r["question"] for m in turn]
            text = "\n".join(m["content"] for m in msgs if m["role"] == "user")
            out.append(Item(id=r["id"], input=text,
                            gold=dumps({"category": r["category"], "calls": r["ground_truth"],
                                        "functions": r["functions"]}),
                            meta={"category": r["category"], "functions": r["functions"]}))
        return out

    def load_items(self, n: int | None, seed: int) -> list[Item]:
        by: dict[str, list[Item]] = {c: [] for c in CATEGORIES}
        for it in self.all_items():
            by[it.meta["category"]].append(it)
        rng = random.Random(seed)
        for c in CATEGORIES:
            rng.shuffle(by[c])
        out, depth, total = [], 0, sum(map(len, by.values()))
        while len(out) < total:
            for c in CATEGORIES:
                if depth < len(by[c]):
                    out.append(by[c][depth])
            depth += 1
        return out if n is None else out[:n]

    def record_meta(self, item: Item) -> dict[str, Any]:
        return {"category": item.meta["category"]}

    def build_prompt(self, item: Item) -> str:
        return (
            "You are an assistant that fulfils the user's request by calling functions. You cannot run "
            "them; you only decide which call(s) to make. Use only the functions and parameters listed "
            "below, give every argument a value of the declared type, and include optional parameters only "
            "when the request calls for them. If the request needs several calls (e.g. the same function "
            "for several inputs), list all of them.\n\n"
            f"[Available functions]\n{json.dumps(item.meta['functions'], ensure_ascii=False)}\n\n"
            f"[User request]\n\"\"\"{item.input}\"\"\""
        )

    def output_format(self, conf: str | None) -> str:
        c = ("" if conf is None else ', "confidence": <integer 0-100>' if conf == "numeric"
             else ', "confidence": "<High|Medium|Low>"')
        return ('{"calls": [{"name": "<function name>", "arguments": {"<parameter>": <value>, ...}' + c
                + "}, ...]}")

    def split_output(self, obj: dict) -> tuple[Any, dict[str, Any], list[str]]:
        calls = obj.get("calls")
        if not isinstance(calls, list):
            return None, {}, ['"calls" list missing']
        raw, conf = [], {}
        for i, c in enumerate(calls):
            if isinstance(c, dict):
                conf[str(i)] = c.get("confidence")
                raw.append({k: v for k, v in c.items() if k != "confidence"})
            else:
                raw.append(c)
        return raw, conf, []

    def canonical(self, raw: Any) -> list | None:
        if isinstance(raw, dict) and isinstance(raw.get("calls"), list):
            raw = raw["calls"]
        if not isinstance(raw, list):
            return None
        out = []
        for c in raw:
            if not isinstance(c, dict) or not isinstance(c.get("name"), str):
                return None
            args = c.get("arguments", {})
            if isinstance(args, str):  # arguments sometimes come JSON-encoded
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    return None
            if not isinstance(args, dict):
                return None
            out.append({"name": c["name"], "arguments": args})
        return out

    def unit_items(self, answer: str | None) -> list[tuple[str, str]]:
        calls = json.loads(answer) if answer else []
        return [(str(i), f"call {c['name']}({json.dumps(c['arguments'], ensure_ascii=False)})")
                for i, c in enumerate(calls)]

    def unit_spans(self, text: str) -> dict[str, tuple[int, int]]:
        top = member_spans(text, text.index("{"))
        a, _ = top["calls"]
        return {str(i): s for i, s in enumerate(element_spans(text, a))}

    def vote(self, answers: list[str | None]) -> tuple[str | None, dict[str, float], dict]:
        """Answer = the most common call multiset (first appearance breaks
        ties); a call's confidence = share of all N samples that contain an
        equivalent call (call_key)."""
        valid = [json.loads(a) for a in answers if a is not None]
        if not valid:
            return None, {}, {"votes": {}}
        sets = [dumps(sorted(call_key(c) for c in calls)) for calls in valid]
        counts = Counter(sets)
        top = max(counts.values())
        win = next(s for s in sets if counts[s] == top)
        answer = valid[sets.index(win)]
        keysets = [Counter(call_key(c) for c in calls) for calls in valid]
        conf = {str(i): sum(ks[call_key(c)] > 0 for ks in keysets) / len(answers) for i, c in enumerate(answer)}
        return dumps(answer), conf, {"set_votes": dict(counts), "tie": list(counts.values()).count(top) > 1}

    def grade_units(self, answer: str | None, gold: str) -> list[dict]:
        g = json.loads(gold)
        pred = json.loads(answer) if answer else []
        pairs, _ = match_calls(pred, g["calls"], g["functions"])
        matched = set(pairs.values())
        units = [{"unit": f"pred{i}", "key": str(i), "group": g["category"], "correct": i in matched,
                  "value": dumps(c)} for i, c in enumerate(pred)]
        # fewer calls than the gold: one missing-call unit per call short (a wrong call is
        # already one wrong predicted unit, so it is not counted twice)
        units += [{"unit": f"missed{j}", "key": None, "group": g["category"], "correct": False, "value": None}
                  for j in range(max(0, len(g["calls"]) - len(pred)))]
        return units

    def item_correct(self, answer: str | None, gold: str) -> bool:
        g = json.loads(gold)
        pred = json.loads(answer) if answer else []
        if answer is None or len(pred) != len(g["calls"]):
            return False
        return not match_calls(pred, g["calls"], g["functions"])[1]

"""single_call: ONE greedy call that yields the answer AND three confidence
signals, to test whether the cheap 3-call stack (verbalized_numeric +
verbalized_categorical + token_logprobs, analysis/stacking.py tier T0) keeps
its quality when it costs one call.

The reply carries the answer, then a verbalized 0-100 confidence, then a
High/Medium/Low level; logprobs are on (temperature 0), so the answer's own
token probability comes from the same reply. The answer is generated BEFORE
the stated confidence, so asking for a confidence cannot change the answer
tokens' conditioning (only the instruction text differs from token_logprobs).

Signals stored in every record (extra):
- conf_tl: answer-span token probability. JSON replies: exp(sum of the
  log-probs of the tokens that overlap the answer value's span in the reply),
  i.e. the product over the value's tokens = the probability of generating
  exactly that JSON value, quotes included (the closing quote says "the
  label ends here"). Same rule as token_logprobs on structured tasks; on
  classification it is the analogue of token_logprobs' sequence probability
  (product), with the JSON quotes in place of the end-of-reply token. Code:
  exp(mean log-prob) over the tokens of the code inside the fence
  (geometric mean, = token_logprobs' logprob_reduce "mean" for code).
- conf_vn: the stated 0-100 confidence / 100 (parse_confidence).
- conf_vc: the stated level mapped High 0.9 / Medium 0.6 / Low 0.3 (as
  verbalized_categorical); extra["level"] keeps the level.
- record confidence (Matrix 1) = conf_tl.
Structured tasks (SROIE field, BFCL call): one value per unit in
extra["unit_conf_tl" / "unit_conf_vn" / "unit_conf_vc"];
extra["unit_confidence"] = unit_conf_tl (what task.units() scores). The
item-level conf_* are the products over units (methods/structured.py
doc_confidence). A unit's TL span = the unit's member values other than its
confidence fields (SROIE: the field's "value"; BFCL: the call's "name" and
"arguments"), so the stated confidence never leaks into TL.

Reply formats
- Classification / RewardBench (json_mode):
  {"<answer_field>": "...", "confidence": <0-100>, "confidence_level": "<High|Medium|Low>"}
- SROIE / BFCL (json_mode): the task's numeric per-unit format with
  "confidence_level" added after each unit's "confidence".
- Code (HumanEval+ / MBPP+, no json_mode): one ```python fenced block, then
  "Confidence: N" and "Confidence level: L" lines. Code is never JSON-escaped
  (escaping long code inside a JSON string costs accuracy and changes the
  tokens), so the answer tokens are the code itself, as in token_logprobs.

Token alignment (robust to provider quirks, no shared code changed):
DeepInfra appends a trailing special token (<|eot_id|>, <|im_end|>,
<|endoftext|>) to logprobs.content that is not in the message text. Such
trailing special tokens are dropped before alignment; if the token texts
still do not concatenate to the reply, offsets are mapped onto the reply
text with difflib (flagged "tokens aligned approximately" in
extra["align"]). Only tokens inside the answer span are ever used, so a
trailing token can never enter conf_tl.
"""

from __future__ import annotations

import difflib
import math
import re
from typing import Any

from models import ModelClient
from tasks import Item, Task

from .base import ConfidenceMethod, MethodResult, answer_errors, extract_json_object, sum_usage, norm
from .structured import FORMAT, doc_confidence
from .verbalized_categorical import parse_level
from .verbalized_numeric import parse_confidence

LEVEL_KEY = "confidence_level"
CONF_KEYS = ("confidence", LEVEL_KEY)
_SPECIAL = re.compile(r"^\s*(<\|[^|>]{1,40}\|>|</s>|<eos>|<end_of_turn>|<\|end\|>)\s*$")
_CODE_FENCE = re.compile(r"```[ \t]*(?:python|py|python3)?[ \t]*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_CONF_LINE = re.compile(r"confidence\s*\**\s*:\s*\**\s*(-?\d+(?:\.\d+)?)\s*(%?)", re.IGNORECASE)
_LEVEL_LINE = re.compile(r"confidence\s+level\s*\**\s*:\s*\**\s*([A-Za-z]+)", re.IGNORECASE)

LEVELS_TEXT = ("- High: very likely correct\n"
               "- Medium: might be correct, but another answer is plausible\n"
               "- Low: likely wrong or a guess")


# --------------------------------------------------------------------------- token alignment

def align_tokens(text: str, logprobs: list[dict]) -> tuple[list[tuple[int, int, float]], dict]:
    """[(start, end, logprob)] character offsets of each token IN `text`, plus
    alignment info. Trailing special tokens are dropped first; if the rest does
    not concatenate to text, offsets are mapped with difflib (approximate)."""
    toks = list(logprobs)
    n_special = 0
    while toks and toks[-1]["token"] not in ("", None) and _SPECIAL.match(toks[-1]["token"]) \
            and not text.endswith(toks[-1]["token"]):
        toks.pop()
        n_special += 1
    joined = "".join(t["token"] for t in toks)
    raw_offs, pos = [], 0
    for t in toks:
        raw_offs.append((pos, pos + len(t["token"]), t["logprob"]))
        pos += len(t["token"])
    info = {"n_trailing_special_dropped": n_special, "exact": True}
    if joined == text or joined.startswith(text):
        return raw_offs, info
    info["exact"] = False
    # position map joined -> text from the matching blocks; unmatched positions
    # take the previous mapped position (a token in a mismatched stretch keeps
    # its neighbours' place, so it can only touch the spans next to it)
    m = [-1] * (len(joined) + 1)
    for a, b, size in difflib.SequenceMatcher(None, joined, text, autojunk=False).get_matching_blocks():
        for k in range(size + 1):
            if m[a + k] < 0:
                m[a + k] = b + k
    last = 0
    for i, v in enumerate(m):
        m[i] = last = (v if v >= 0 else last)
    return [(m[s], max(m[s], m[e]), lp) for s, e, lp in raw_offs], info


def tokens_in(offs: list[tuple[int, int, float]], spans: list[tuple[int, int]]) -> list[float]:
    """Log-probs of the tokens that overlap any of the character spans."""
    return [lp for s, e, lp in offs if any(s < b and a < e for a, b in spans)]


def prob(lps: list[float], reduce: str) -> float | None:
    if not lps:
        return None
    total = sum(lps)
    return float(math.exp(total if reduce == "sum" else total / len(lps)))


def _top(t: dict) -> list:
    return [(x["token"], round(math.exp(x["logprob"]), 6)) for x in t.get("top") or []]


# --------------------------------------------------------------------------- prompts

def _conf_instruction(what: str) -> str:
    return (f"Also report how confident you are that {what} correct, in two ways: a number from 0 to 100 "
            "(0 = certainly wrong, 100 = certainly right), and a level, one of:\n" + LEVELS_TEXT)


def flat_prompt(item: Item, task: Task) -> str:
    f = task.answer_field
    return (task.build_prompt(item) + "\n\n" + _conf_instruction("your answer is") + "\n\n" + FORMAT
            + f'{{"{f}": "<{task.answer_description()}>", "confidence": <integer 0-100>, '
              f'"{LEVEL_KEY}": "<High|Medium|Low>"}}')


def structured_format(task: Task) -> str:
    fmt = task.output_format("numeric")
    return fmt.replace('"confidence": <integer 0-100>',
                       f'"confidence": <integer 0-100>, "{LEVEL_KEY}": "<High|Medium|Low>"')


def structured_prompt(item: Item, task: Task) -> str:
    how = (f"For each of the {task.units_noun}, also report how confident you are that it is correct, in two "
           "ways: a number from 0 to 100 (0 = certainly wrong, 100 = certainly right), and a level, one of:\n"
           + LEVELS_TEXT)
    return task.build_prompt(item) + "\n\n" + how + "\n\n" + FORMAT + structured_format(task)


def code_prompt(item: Item, task: Task) -> str:
    return (task.build_prompt(item) + "\n\n"
            "Write the complete code in a single ```python code block. After the code block, report how "
            "confident you are that your code is correct (i.e. returns the right result for every valid "
            "input), in two ways: a number from 0 to 100 (0 = certainly wrong, 100 = certainly right), and a "
            "level, one of:\n" + LEVELS_TEXT + "\n\n"
            "Respond in exactly this format, with no other text:\n"
            "```python\n<your code>\n```\n"
            "Confidence: <integer 0-100>\n"
            "Confidence level: <High|Medium|Low>")


def is_code(task: Task) -> bool:
    return getattr(task, "agent_type", "") == "code"


# --------------------------------------------------------------------------- parsing helpers

def value_spans(text: str, key: str) -> list[tuple[int, int]]:
    """Span of the top-level member `key`'s value in a JSON reply (regex
    fallback for slightly malformed JSON)."""
    from tasks.structured import member_spans
    try:
        sp = member_spans(text, text.index("{"))
        if key in sp:
            return [sp[key]]
    except (ValueError, IndexError, KeyError):
        pass
    m = re.search(rf'"{re.escape(key)}"\s*:\s*("(?:[^"\\]|\\.)*")', text)
    return [m.span(1)] if m else []


def unit_value_spans(text: str, task: Task) -> dict[str, list[tuple[int, int]]]:
    """{unit key: spans of the unit's answer members}, confidence members
    excluded (SROIE: the field's "value"; BFCL: the call's "name" + "arguments")."""
    from tasks.structured import member_spans
    out: dict[str, list[tuple[int, int]]] = {}
    for k, (s, e) in task.unit_spans(text).items():
        if text[s] == "{":
            mem = member_spans(text, s)
            spans = [v for name, v in mem.items() if name not in CONF_KEYS]
            out[k] = spans or [(s, e)]
        else:  # e.g. a bare field value without the {value, confidence} object
            out[k] = [(s, e)]
    return out


def _levels_as_confidence(obj: Any) -> Any:
    """Copy of obj where every dict's "confidence" is its "confidence_level",
    so task.split_output() returns the per-unit levels."""
    if isinstance(obj, dict):
        d = {k: _levels_as_confidence(v) for k, v in obj.items()}
        if LEVEL_KEY in d or "confidence" in d:
            d["confidence"] = d.get(LEVEL_KEY)
        return d
    if isinstance(obj, list):
        return [_levels_as_confidence(v) for v in obj]
    return obj


def _strip_level(raw: Any) -> Any:
    if isinstance(raw, list):
        return [{k: v for k, v in c.items() if k != LEVEL_KEY} if isinstance(c, dict) else c for c in raw]
    return raw


def _align(gen, errors: list[str]):
    if not gen.logprobs:
        errors.append("no logprobs returned")
        return None, {}
    offs, info = align_tokens(gen.text, gen.logprobs)
    if not info["exact"]:
        errors.append("tokens aligned approximately")
    return offs, info


# --------------------------------------------------------------------------- the three reply kinds

def run_flat(item: Item, task: Task, client: ModelClient) -> MethodResult:
    gen = client.generate(flat_prompt(item, task), json_mode=True, logprobs=True, temperature=0.0)
    text, errors = gen.text, []
    obj = extract_json_object(text)
    if obj is None:
        errors.append("no JSON object found")
        m = re.search(rf'"{task.answer_field}"\s*:\s*"([^"]+)"', text)
        raw = m.group(1) if m else None
        c = re.search(r'"confidence"\s*:\s*"?([\d.]+)', text)
        lv = re.search(rf'"{LEVEL_KEY}"\s*:\s*"([^"]+)"', text)
        vn_raw, vc_raw = (c.group(1) if c else None), (lv.group(1) if lv else None)
    else:
        raw, vn_raw, vc_raw = obj.get(task.answer_field), obj.get("confidence"), obj.get(LEVEL_KEY)
    answer = norm(task, raw, item)
    errors += answer_errors(raw, answer)
    vn, err = parse_confidence(vn_raw)
    if err:
        errors.append(err)
    vc, level, err = parse_level(vc_raw)
    if err:
        errors.append(f"level: {err}")
    tl, extra = None, {}
    offs, info = _align(gen, errors)
    if offs is not None:
        spans = value_spans(text, task.answer_field)
        idx = [i for i, (s, e, _) in enumerate(offs) if any(s < b and a < e for a, b in spans)]
        tl = prob([offs[i][2] for i in idx], "sum")
        if tl is None:
            errors.append("no tokens for the answer span")
        else:
            toks = [gen.logprobs[i] for i in idx]
            extra.update({"tl_n_tokens": len(idx),
                          "tl_token_probs": [(t["token"], round(math.exp(t["logprob"]), 6)) for t in toks],
                          "tl_first_token_top": _top(toks[0])})
        cs = value_spans(text, "confidence")
        ci = [i for i, (s, e, _) in enumerate(offs) if any(s < b and a < e for a, b in cs)]
        if ci:  # alternatives for the stated number's first token (logprob-weighted VN, later)
            extra["vn_first_token_top"] = _top(gen.logprobs[ci[0]])
        extra["align"] = info
    extra.update({"conf_tl": tl, "conf_vn": vn, "conf_vc": vc, "level": level, "reduce": "sum"})
    return MethodResult(answer=answer, confidence=tl, raw=[text], usage=sum_usage([gen]), parse_ok=not errors,
                        parse_errors=errors, raw_answer=raw, extra=extra)


def run_structured(item: Item, task: Task, client: ModelClient) -> MethodResult:
    gen = client.generate(structured_prompt(item, task), json_mode=True, logprobs=True, temperature=0.0)
    text = gen.text
    obj = extract_json_object(text)
    if obj is None:
        raw, rc, rl, errors = None, {}, {}, ["no JSON object found"]
    else:
        raw, rc, errors = task.split_output(obj)
        _, rl, _ = task.split_output(_levels_as_confidence(obj))
        raw = _strip_level(raw)
        errors = list(errors)
    answer = task.normalize_answer(raw)
    errors += answer_errors(raw, answer)
    units = task.unit_items(answer)
    uvn, uvc, levels, utl, ntok = {}, {}, {}, {}, {}
    for k, _ in units:
        uvn[k], err = parse_confidence(rc.get(k))
        if err:
            errors.append(f"{k}: {err}")
        uvc[k], levels[k], err = parse_level(rl.get(k))
        if err:
            errors.append(f"{k}: level: {err}")
    offs, info = _align(gen, errors)
    if offs is not None and units:
        try:
            spans = unit_value_spans(text, task)
        except (ValueError, IndexError, KeyError) as e:
            spans = {}
            errors.append(f"unit spans not found: {type(e).__name__}")
        for k, _ in units:
            lps = tokens_in(offs, spans.get(k) or [])
            utl[k], ntok[k] = prob(lps, "sum"), len(lps)
            if utl[k] is None:
                errors.append(f"{k}: no tokens for unit")
    else:
        utl = {k: None for k, _ in units}
    extra = {"unit_confidence": utl, "unit_conf_tl": utl, "unit_conf_vn": uvn, "unit_conf_vc": uvc,
             "levels": levels, "unit_n_tokens": ntok, "conf_tl": doc_confidence(utl),
             "conf_vn": doc_confidence(uvn), "conf_vc": doc_confidence(uvc), "reduce": "sum", "align": info}
    return MethodResult(answer=answer, confidence=extra["conf_tl"], raw=[text], usage=sum_usage([gen]),
                        parse_ok=not errors, parse_errors=errors, raw_answer=raw, extra=extra)


def parse_code_reply(text: str) -> tuple[str | None, tuple[int, int] | None, Any, Any]:
    """-> (code, its char span in text, raw confidence, raw level). Picks the
    first fenced block that defines a function (else the first block); with no
    fence, everything before the "Confidence:" line."""
    blocks = list(_CODE_FENCE.finditer(text))
    tail_from = 0
    if blocks:
        b = next((m for m in blocks if "def " in m.group(1)), blocks[0])
        code, span, tail_from = b.group(1), b.span(1), b.end()
    else:
        cm = _CONF_LINE.search(text)
        end = cm.start() if cm else len(text)
        seg = text[:end]
        lead = len(seg) - len(seg.lstrip())
        code = seg.strip() or None
        span = (lead, lead + len(code)) if code else None
        tail_from = end
    tail = text[tail_from:]
    conf_m = next((m for m in _CONF_LINE.finditer(tail)), None)
    conf = None if conf_m is None else conf_m.group(1) + conf_m.group(2)
    lv = _LEVEL_LINE.search(tail)
    return code, span, conf, (lv.group(1) if lv else None)


def run_code(item: Item, task: Task, client: ModelClient) -> MethodResult:
    gen = client.generate(code_prompt(item, task), logprobs=True, temperature=0.0)
    text, errors = gen.text, []
    raw, span, vn_raw, vc_raw = parse_code_reply(text)
    answer = task.normalize_answer(raw)
    errors += answer_errors(raw, answer)
    vn, err = parse_confidence(vn_raw)
    if err:
        errors.append(err)
    vc, level, err = parse_level(vc_raw)
    if err:
        errors.append(f"level: {err}")
    tl, extra = None, {}
    offs, info = _align(gen, errors)
    if offs is not None and span is not None:
        lps = tokens_in(offs, [span])
        tl = prob(lps, "mean")
        extra.update({"tl_n_tokens": len(lps), "tl_sequence_logprob": round(sum(lps), 4) if lps else None})
        if tl is None:
            errors.append("no tokens for the code span")
    if offs is not None:
        extra["align"] = info
    extra.update({"conf_tl": tl, "conf_vn": vn, "conf_vc": vc, "level": level, "reduce": "mean"})
    return MethodResult(answer=answer, confidence=tl, raw=[text], usage=sum_usage([gen]), parse_ok=not errors,
                        parse_errors=errors, raw_answer=raw, extra=extra)


class SingleCall(ConfidenceMethod):
    """One call -> answer + conf_tl (record confidence) + conf_vn + conf_vc."""
    name = "single_call"
    prompt_version = "v1"
    needs_logprobs = True
    est_calls_per_item = 1

    reuses_answers_from = None
    prior: dict = {}

    def bind_task(self, task: Task) -> None:
        if getattr(task, "trajectory", False):  # one follow-up on the verbalized_numeric rollout (trajectory.py)
            self.reuses_answers_from = "verbalized_numeric"

    def prepare(self, prior_records: dict[str, dict]) -> None:
        self.prior = prior_records

    def build_prompt(self, item: Item, task: Task) -> str:  # run.py's cost probe
        if getattr(task, "trajectory", False):
            from .trajectory import SC_FOLLOWUP
            return SC_FOLLOWUP
        if is_code(task):
            return code_prompt(item, task)
        if getattr(task, "structured", False):
            return structured_prompt(item, task)
        return flat_prompt(item, task)

    def run(self, item: Item, task: Task, client: ModelClient) -> MethodResult:
        if getattr(task, "trajectory", False):
            from . import trajectory
            return trajectory.single_call(self.prior, item, task, client)
        if is_code(task):
            return run_code(item, task, client)
        if getattr(task, "structured", False):
            return run_structured(item, task, client)
        return run_flat(item, task, client)

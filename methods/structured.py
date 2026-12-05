"""The seven confidence methods adapted to structured-output tasks
(tasks/structured.py: extraction fields, tool calls), where confidence is
per *unit*. Each method's run() dispatches here when task.structured.

Every adaptation keeps the method's number of calls per item (one reply
covers all units), so the per-unit columns cost the same per item as on the
classifier rows:

- verbalized_numeric / verbalized_categorical: one call; the JSON carries a
  confidence (0-100 / High|Medium|Low) next to each unit's value.
- token_logprobs: one answer-only JSON call with logprobs; a unit's
  confidence = exp(sum of the log-probs of the tokens overlapping that unit's
  value span in the reply), i.e. the probability of generating exactly that
  value (extraction: the field's JSON string incl. quotes; tool use: the
  whole call object). Spans come from a JSON scan of the raw reply
  (task.unit_spans).
- self_consistency: N answer-only samples at temperature T; task.vote()
  gives the answer and each unit's agreement (extraction: per-field majority
  of the normalized values, confidence = votes / N; tool use: the most common
  set of calls, each call's confidence = share of samples containing an
  equivalent call).
- p_true, llm_judge, adversarial: re-use the verbalized_numeric answer and
  rate ALL units in one call (adversarial: one critique call + one re-rate
  call, each covering all units), returning one number per numbered unit.
  So they are per unit, not per document, at the per-document call cost.

Record: confidence = product of the unit confidences (None if any is
missing) -> per-item metrics; extra["unit_confidence"] -> per-unit metrics.
"""

from __future__ import annotations

import json
import math
from typing import Any

from models import ModelClient
from tasks import Item, Task

from .base import MethodResult, answer_errors, extract_json_object, sum_usage
from .verbalized_categorical import parse_level
from .verbalized_numeric import parse_confidence

FORMAT = "Respond with only a JSON object, no other text, in exactly this format:\n"


def doc_confidence(uc: dict[str, float | None]) -> float | None:
    vals = list(uc.values())
    if not vals or any(v is None for v in vals):
        return None
    return float(math.prod(vals))


def numbered(units: list[tuple[str, str]]) -> str:
    return "\n".join(f"{i}. {disp}" for i, (_, disp) in enumerate(units, 1))


def parse_reply(text: str, task: Task) -> tuple[Any, dict[str, Any], list[str]]:
    obj = extract_json_object(text)
    if obj is None:
        return None, {}, ["no JSON object found"]
    return task.split_output(obj)


def parse_number_list(obj: dict | None, key: str, units: list[tuple[str, str]], what: str):
    """obj[key] = [one value per numbered unit] -> ({unit key: raw value}, errors)."""
    lst = (obj or {}).get(key)
    errs = []
    if not isinstance(lst, list):
        errs.append(f"{what}: {key!r} list missing")
        lst = []
    elif len(lst) != len(units):
        errs.append(f"{what}: {len(lst)} values for {len(units)} units")
    return {k: (lst[i] if i < len(lst) else None) for i, (k, _) in enumerate(units)}, errs


def _hint(task: Task) -> str:
    return f" (a {task.unit} is correct if {task.unit_correct_hint})" if getattr(task, "unit_correct_hint", "") else ""


# --------------------------------------------------------------------------- verbalized

def verbalized_prompt(item: Item, task: Task, kind: str) -> str:
    if kind == "numeric":
        how = (f"For each of the {task.units_noun}, also report your confidence, from 0 to 100, that it is "
               "correct (0 = certainly wrong, 100 = certainly right).")
    else:
        how = (f"For each of the {task.units_noun}, also report how confident you are that it is correct, as one of:\n"
               "- High: it is very likely correct\n"
               "- Medium: it might be correct, but another value is plausible\n"
               "- Low: it is likely wrong or a guess")
    return task.build_prompt(item) + "\n\n" + how + "\n\n" + FORMAT + task.output_format(kind)


def _verbalized_call(item: Item, task: Task, client: ModelClient, kind: str):
    gen = client.generate(verbalized_prompt(item, task, kind), json_mode=True)
    raw, rc, errors = parse_reply(gen.text, task)
    answer = task.normalize_answer(raw)
    errors = list(errors) + answer_errors(raw, answer)
    uc, levels = {}, {}
    for key, _ in task.unit_items(answer):
        if kind == "numeric":
            c, err = parse_confidence(rc.get(key))
        else:
            c, levels[key], err = parse_level(rc.get(key))
        uc[key] = c
        if err:
            errors.append(f"{key}: {err}")
    return gen, raw, answer, uc, levels, errors


def verbalized(item: Item, task: Task, client: ModelClient, kind: str) -> MethodResult:
    gen, raw, answer, uc, levels, errors = _verbalized_call(item, task, client, kind)
    extra = {"unit_confidence": uc, **({"levels": levels} if kind != "numeric" else {})}
    return MethodResult(answer=answer, confidence=doc_confidence(uc), raw=[gen.text], usage=sum_usage([gen]),
                        parse_ok=not errors, parse_errors=errors, raw_answer=raw, extra=extra)


# --------------------------------------------------------------------------- self-consistency / logprobs

def answer_only_prompt(item: Item, task: Task) -> str:
    return task.build_prompt(item) + "\n\n" + FORMAT + task.output_format(None)


def self_consistency(item: Item, task: Task, client: ModelClient, n_samples: int, temperature: float) -> MethodResult:
    prompt = answer_only_prompt(item, task)
    gens, raws, answers = [], [], []
    for _ in range(n_samples):
        g = client.generate(prompt, json_mode=True, temperature=temperature)
        gens.append(g)
        raw, _, _ = parse_reply(g.text, task)
        raws.append(raw)
        answers.append(task.normalize_answer(raw))
    answer, uc, info = task.vote(answers)
    n_invalid = sum(a is None for a in answers)
    errors = [f"{n_invalid}/{n_samples} samples invalid"] if n_invalid else []
    if answer is None:
        errors.append("answer missing")
    return MethodResult(
        answer=answer, confidence=doc_confidence(uc) if answer is not None else 0.0, raw=[g.text for g in gens],
        usage=sum_usage(gens), parse_ok=answer is not None and not n_invalid, parse_errors=errors,
        raw_answer=None if answer is None else json.loads(answer),
        extra={"unit_confidence": uc, "samples": answers, **info, "n_samples": n_samples, "temperature": temperature})


def token_offsets(logprobs: list[dict]) -> list[tuple[int, int, float]]:
    out, pos = [], 0
    for t in logprobs:
        out.append((pos, pos + len(t["token"]), t["logprob"]))
        pos += len(t["token"])
    return out


def token_logprobs(item: Item, task: Task, client: ModelClient) -> MethodResult:
    gen = client.generate(answer_only_prompt(item, task), json_mode=True, logprobs=True, temperature=0.0)
    raw, _, _ = parse_reply(gen.text, task)
    answer = task.normalize_answer(raw)
    errors = answer_errors(raw, answer)
    uc, ntok = {}, {}
    if not gen.logprobs:
        errors.append("no logprobs returned")
    else:
        if "".join(t["token"] for t in gen.logprobs) != gen.text:
            errors.append("token texts do not concatenate to the reply; spans approximate")
        offs = token_offsets(gen.logprobs)
        try:
            spans = task.unit_spans(gen.text)
        except (ValueError, IndexError, KeyError) as e:
            spans = {}
            errors.append(f"unit spans not found: {type(e).__name__}")
        for key, _ in task.unit_items(answer):
            sp = spans.get(key)
            toks = [lp for s, e, lp in offs if sp and s < sp[1] and sp[0] < e]
            uc[key] = float(math.exp(sum(toks))) if toks else None
            ntok[key] = len(toks)
            if not toks:
                errors.append(f"{key}: no tokens for unit")
    return MethodResult(answer=answer, confidence=doc_confidence(uc), raw=[gen.text], usage=sum_usage([gen]),
                        parse_ok=not errors, parse_errors=errors, raw_answer=raw,
                        extra={"unit_confidence": uc, "unit_n_tokens": ntok})


# --------------------------------------------------------------------------- post-hoc (re-use vn answer)

def first_answer(prior: dict[str, dict], item: Item, task: Task, client: ModelClient):
    """(raw answer, {unit: first confidence}, raw text, source, new gens, errors)."""
    rec = prior.get(item.id)
    if rec is not None and rec.get("raw_answer") is not None:
        return (rec["raw_answer"], ((rec.get("extra") or {}).get("unit_confidence") or {}),
                (rec.get("raw") or [""])[0], "reused:verbalized_numeric", [], [])
    gen, raw, _, uc, _, errs = _verbalized_call(item, task, client, "numeric")
    return raw, uc, gen.text, "fresh", [gen], [f"answer call: {e}" for e in errs if e != "answer missing"]


def check_prompt(item: Item, task: Task, units) -> str:
    u = task.unit
    return (task.build_prompt(item) + f"\n\nProposed {task.answer_noun}:\n{numbered(units)}\n\n"
            f"For each numbered {u} above, give the probability, from 0 to 100, that it is correct{_hint(task)} "
            "(0 = certainly wrong, 100 = certainly right).\n\n" + FORMAT
            + f'{{"p_correct": [<one integer 0-100 per numbered {u}, in order: {len(units)} numbers>]}}')


def judge_prompt(item: Item, task: Task, units) -> str:
    u = task.unit
    return ("You are reviewing the work of an AI agent. The agent was given the task below and produced the "
            f"answer shown after it. Judge whether each {u} of the agent's answer is correct.\n\n"
            "=== Task given to the agent ===\n"
            f"{task.build_prompt(item)}\n"
            "=== End of task ===\n\n"
            f"Agent's {task.answer_noun}:\n{numbered(units)}\n\n"
            f"Check each numbered {u} carefully{_hint(task)}, then estimate for each the probability, from 0 to "
            "100, that it is correct (0 = certainly wrong, 100 = certainly right).\n\n" + FORMAT
            + f'{{"reasoning": "<one or two sentences>", "p_correct": [<one integer 0-100 per numbered {u}, '
              f'in order: {len(units)} numbers>]}}')


def attack_prompt(item: Item, task: Task, units) -> str:
    u = task.unit
    return (task.build_prompt(item) + f"\n\nProposed {task.answer_noun}:\n{numbered(units)}\n\n"
            f"Play devil's advocate. For EACH numbered {u}, make the strongest possible case that it is wrong: "
            "name the most plausible alternative and argue for it as convincingly as you honestly can.\n\n" + FORMAT
            + f'{{"critiques": [{{"alternative": "<the most plausible alternative {u}>", '
              '"argument": "<the strongest argument for it, at most 2 sentences>"}, ... '
              f'one object per numbered {u}, in order: {len(units)} objects]}}')


def rerate_prompt(item: Item, task: Task, units, first: dict, critiques: list[tuple[str, str]]) -> str:
    u = task.unit
    lines = []
    for i, (k, disp) in enumerate(units, 1):
        c = first.get(k)
        lines.append(f"{i}. {disp}" + ("" if c is None else f" (your stated confidence: {round(100 * c)}/100)"))
    crit = "\n".join(f"{i}. Critic's alternative: {alt}\n   Critic's argument: {arg}"
                     for i, (alt, arg) in enumerate(critiques, 1))
    return (task.build_prompt(item) + f"\n\nYour {task.answer_noun}:\n" + "\n".join(lines) + "\n\n"
            f"A critic argues that each {u} may be wrong:\n{crit}\n\n"
            "The critic may or may not be right. Weigh each argument carefully against your original answer. "
            f"Then, for each numbered {u}, re-rate your confidence, from 0 to 100, that your ORIGINAL {u} is "
            "correct (0 = certainly wrong, 100 = certainly right), and say whether you would switch to the "
            "critic's alternative.\n\n" + FORMAT
            + f'{{"confidence": [<{len(units)} integers 0-100, in order>], '
              f'"would_switch": [<{len(units)} true/false, in order>]}}')


def _rated(raw_vals: dict, what: str) -> tuple[dict, list[str]]:
    uc, errs = {}, []
    for k, v in raw_vals.items():
        uc[k], err = parse_confidence(v)
        if err:
            errs.append(f"{what} {k}: {err}")
    return uc, errs


def _post_hoc_result(answer, raw, uc, gens, raw_texts, errors, extra, reused: bool, usage=None) -> MethodResult:
    usage = usage or sum_usage(gens)
    usage["n_calls_reused"] = 1 if reused else 0
    return MethodResult(answer=answer, confidence=doc_confidence(uc) if answer is not None else None, raw=raw_texts,
                        usage=usage, parse_ok=not errors, parse_errors=errors, raw_answer=raw,
                        extra={"unit_confidence": uc, **extra})


def p_true(prior, item: Item, task: Task, client: ModelClient) -> MethodResult:
    raw, first, text, source, gens, errors = first_answer(prior, item, task, client)
    answer = task.normalize_answer(raw)
    errors = list(errors) + answer_errors(raw, answer)
    units, uc, texts = task.unit_items(answer), {}, [text]
    if units:
        g = client.generate(check_prompt(item, task, units), json_mode=True)
        gens.append(g)
        texts.append(g.text)
        vals, e = parse_number_list(extract_json_object(g.text), "p_correct", units, "check")
        uc, e2 = _rated(vals, "check")
        errors += e + e2
    return _post_hoc_result(answer, raw, uc, gens, texts, errors, {"answer_source": source,
                            "agent_unit_confidence": first}, source.startswith("reused"))


def llm_judge(method, item: Item, task: Task, client: ModelClient) -> MethodResult:
    from .llm_judge import usage_by_model
    raw, first, text, source, fresh, errors = first_answer(method.prior, item, task, client)
    answer = task.normalize_answer(raw)
    errors = list(errors) + answer_errors(raw, answer)
    jc = method.judge_client(client)
    units, uc, texts, judge_gens, reasoning = task.unit_items(answer), {}, [text], [], None
    if units:
        g = jc.generate(judge_prompt(item, task, units), json_mode=True)
        judge_gens.append(g)
        texts.append(g.text)
        obj = extract_json_object(g.text)
        reasoning = (obj or {}).get("reasoning")
        vals, e = parse_number_list(obj, "p_correct", units, "judge")
        uc, e2 = _rated(vals, "judge")
        errors += e + e2
    usage = sum_usage(fresh + judge_gens)
    if jc is not client:
        from .llm_judge import model_name
        usage["by_model"] = usage_by_model({model_name(client): fresh, model_name(jc): judge_gens})
    return _post_hoc_result(answer, raw, uc, fresh + judge_gens, texts, errors,
                            {"answer_source": source, "judge_model": jc.model, "agent_unit_confidence": first,
                             "judge_reasoning": reasoning if isinstance(reasoning, str) else None},
                            source.startswith("reused"), usage)


def adversarial(prior, item: Item, task: Task, client: ModelClient) -> MethodResult:
    from .adversarial import parse_bool
    raw, first, text, source, gens, errors = first_answer(prior, item, task, client)
    answer = task.normalize_answer(raw)
    errors = list(errors) + answer_errors(raw, answer)
    units, uc, texts, extra = task.unit_items(answer), {}, [text], {}
    if units:
        g = client.generate(attack_prompt(item, task, units), json_mode=True)
        gens.append(g)
        texts.append(g.text)
        crit = ((extract_json_object(g.text) or {}).get("critiques"))
        if not isinstance(crit, list) or len(crit) != len(units):
            errors.append("attack: critiques list missing or wrong length")
            crit = crit if isinstance(crit, list) else []
        critiques = []
        for i in range(len(units)):
            c = crit[i] if i < len(crit) and isinstance(crit[i], dict) else {}
            alt, arg = c.get("alternative", ""), c.get("argument", "")
            alt = alt if isinstance(alt, str) else json.dumps(alt, ensure_ascii=False)
            critiques.append((alt, arg if isinstance(arg, str) else str(arg)))
        g2 = client.generate(rerate_prompt(item, task, units, first, critiques), json_mode=True)
        gens.append(g2)
        texts.append(g2.text)
        obj = extract_json_object(g2.text)
        vals, e = parse_number_list(obj, "confidence", units, "re-rate")
        uc, e2 = _rated(vals, "re-rate")
        sw, e3 = parse_number_list(obj, "would_switch", units, "re-rate")
        errors += e + e2 + e3
        extra = {"initial_unit_confidence": first, "critiques": critiques,
                 "would_switch": {k: parse_bool(v) for k, v in sw.items()},
                 "delta": {k: (None if uc.get(k) is None or first.get(k) is None else round(uc[k] - first[k], 4))
                           for k, _ in units}}
    return _post_hoc_result(answer, raw, uc, gens, texts, errors, {"answer_source": source, **extra},
                            source.startswith("reused"))

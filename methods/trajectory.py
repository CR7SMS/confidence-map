"""The seven confidence methods on trajectory tasks (task.trajectory, e.g.
bfcl_mt = BFCL v4 multi-turn, tasks/bfcl_multiturn.py). Each method's run()
dispatches here when task.trajectory. The answer is a whole multi-turn
rollout (task.rollout: the agent's calls are executed by the task's safe
executor, never eval), the unit is the trajectory, correct = BFCL's checker.

Answers (paired, like the single-turn rows): verbalized_numeric makes the
greedy rollout (with token logprobs on) and every other method except
self_consistency re-uses that cached rollout (verbalized_categorical and
token_logprobs too: on a trajectory task they set reuses_answers_from =
"verbalized_numeric" in bind_task). p_true_bc / verbalized_bc
(methods/reflexive_bc.py, bc1) also re-use it through p_true_bc's prior.
So accuracy is identical across all methods but self_consistency.

Adaptations (a trajectory has no single "answer" to attach a confidence to in
the same reply: BFCL's prompting format requires each agent message to be only
calls, so a confidence field there would break decoding):

- verbalized_numeric: after the rollout ends, ONE more user message in the
  agent's own conversation (system prompt with the tool docs + the full
  transcript, same model): VN_FOLLOWUP, the single-turn prompt's wording
  ("report your confidence, from 0 to 100, that ... (0 = certainly wrong,
  100 = certainly right)") applied to "all of the user's requests". It is the
  agent's self-report with its full context, the closest thing to an in-reply
  confidence. If the rollout ended at the step limit (last message = tool
  results), the question is appended to that user message.
- verbalized_categorical: the same follow-up with the High / Medium / Low
  scale (Medium's "another label is plausible" -> "you may have made a
  mistake"), on the SAME verbalized_numeric rollout (the single-turn rows
  make a separate answer call; a second full rollout per method would double
  the row's cost and break pairing).
- token_logprobs: exp(mean token log-prob) over the tokens of the agent
  messages that decoded to calls, from the verbalized_numeric rollout's
  logprobs (raw_answer["gen_logprobs"]); the geometric-mean token probability,
  as for code (task.logprob_reduce = "mean"), because trajectory length varies.
  If no message decoded to calls: over all agent messages. Also stored: the
  mean over all agent messages and the lowest per-message mean.
- self_consistency: N rollouts at temperature T (no greedy rollout re-used,
  as on the single-turn rows). Samples are clustered by the environment
  state after every user turn (tasks/bfcl_multiturn.turn_states, compared
  with == like the checker's state check); answer = the first sample of the
  largest cluster (first appearance breaks ties), confidence = its size / N.
  Stored too: the share of samples with exactly the answer's call sequence
  (a stricter agreement). Cost: N full rollouts per item.
- p_true / llm_judge / adversarial: their single-turn prompts with the
  rendered transcript as the proposed answer (task.answer_noun =
  "trajectory"; p_true's question = task.check_question()). The transcript is
  the one p_true_bc / verbalized_bc see (USER / AGENT / TOOL lines, tool
  outputs cut to reflexive_bc.TOOL_CHARS, ending at the agent's final
  action). adversarial uses a trajectory critique ("find the user request the
  agent most plausibly failed") instead of "a different label".
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from models import ModelClient
from tasks import Item, Task

from .base import MethodResult, extract_json_object, sum_usage
from .reflexive_bc import TOOL_CHARS, _cut
from .verbalized_categorical import parse_level
from .verbalized_numeric import parse_confidence

FORMAT = "Respond with only a JSON object, no other text, in exactly this format:\n"
VN_FOLLOWUP = (
    "That is the end of the task. Also report your confidence, from 0 to 100, that you accomplished all of the "
    "user's requests correctly (0 = certainly wrong, 100 = certainly right).\n\n" + FORMAT
    + '{"confidence": <integer 0-100>}'
)
VC_FOLLOWUP = (
    "That is the end of the task. Also report how confident you are that you accomplished all of the user's "
    "requests correctly, as one of:\n"
    "- High: you are very likely correct\n"
    "- Medium: you might be correct, but you may have made a mistake\n"
    "- Low: you are likely wrong or guessing\n\n" + FORMAT + '{"confidence": "<High|Medium|Low>"}'
)


def transcript(raw: dict, tool_chars: int = TOOL_CHARS) -> str:
    """USER / AGENT / TOOL lines up to the agent's final action (as reflexive_bc.render_trajectory)."""
    msgs = raw["messages"]
    last_agent = max((i for i, m in enumerate(msgs) if m["role"] == "assistant"), default=-1)
    lines = []
    for m in msgs[:last_agent + 1]:
        if m["role"] == "assistant":
            lines.append(f"AGENT: {m['content']}")
        elif m["content"].startswith("[{'role': 'tool'"):
            lines.append(f"TOOL: {_cut(m['content'], tool_chars)}")
        else:
            lines.append(f"USER: {m['content']}")
    return "\n\n".join(lines)


def cached_rollout(prior: dict[str, dict], item: Item) -> tuple[dict, dict]:
    """(raw rollout, cached verbalized_numeric record). Raises if missing, so
    run.py logs the item as an error instead of caching a record without an answer."""
    rec = prior.get(item.id)
    if rec is None or not isinstance(rec.get("raw_answer"), dict):
        raise RuntimeError("no cached verbalized_numeric rollout for this item (run verbalized_numeric first)")
    return rec["raw_answer"], rec


def _followup_msgs(task: Task, item: Item, raw: dict, question: str) -> list[dict]:
    msgs = [{"role": "system", "content": task.build_prompt(item)}] + [dict(m) for m in raw["messages"]]
    if msgs[-1]["role"] == "user":  # rollout stopped at the step limit: last message = tool results
        msgs[-1] = {"role": "user", "content": msgs[-1]["content"] + "\n\n" + question}
    else:
        msgs.append({"role": "user", "content": question})
    return msgs


def _conf_field(text: str) -> Any:
    obj = extract_json_object(text)
    if obj is not None:
        return obj.get("confidence"), []
    m = re.search(r'"confidence"\s*:\s*"?([A-Za-z]+|[\d.]+)', text)
    return (m.group(1) if m else None), ["no JSON object found"]


def _extra(raw: dict, **kw) -> dict:
    return {"stop": raw.get("stop"), "n_steps": sum(len(t) for t in raw.get("turns", [])), **kw}


def _result(task, raw, conf, gens, texts, errors, extra, reused: bool, n_rollout: int = 0) -> MethodResult:
    answer = task.normalize_answer(raw)
    if answer is None:
        errors = list(errors) + ["answer missing"]
    usage = sum_usage(gens)
    usage["n_calls_reused"] = 1 if reused else 0
    usage["n_rollout_calls"] = n_rollout
    return MethodResult(answer=answer, confidence=conf, raw=texts, usage=usage, parse_ok=not errors,
                        parse_errors=errors, raw_answer=raw, extra=extra)


# --------------------------------------------------------------------------- verbalized

def verbalized_numeric(item: Item, task: Task, client: ModelClient) -> MethodResult:
    raw, gens = task.rollout(item, client, logprobs=bool(getattr(client, "supports_logprobs", False)))
    n_roll = len(gens)
    g = client.generate(_followup_msgs(task, item, raw, VN_FOLLOWUP), json_mode=True)
    val, errors = _conf_field(g.text)
    conf, err = parse_confidence(val)
    if err:
        errors.append(err)
    return _result(task, raw, conf, gens + [g], [g.text], errors, _extra(raw), False, n_roll)


def verbalized_categorical(prior: dict, item: Item, task: Task, client: ModelClient) -> MethodResult:
    raw, _ = cached_rollout(prior, item)
    g = client.generate(_followup_msgs(task, item, raw, VC_FOLLOWUP), json_mode=True)
    val, errors = _conf_field(g.text)
    conf, level, err = parse_level(val)
    if err:
        errors.append(err)
    return _result(task, raw, conf, [g], [g.text], errors,
                   _extra(raw, level=level, answer_source="reused:verbalized_numeric"), True)


# --------------------------------------------------------------------------- token logprobs

def token_logprobs(prior: dict, item: Item, task: Task) -> MethodResult:
    """No new calls: the logprobs of the cached greedy rollout."""
    raw, _ = cached_rollout(prior, item)
    glp = raw.get("gen_logprobs") or []
    errors, conf = [], None
    calls = [(s, n) for s, n, is_call in glp if is_call and n]
    alln = [(s, n) for s, n, _ in glp if n]
    use = calls or alln
    if not glp:
        errors.append("no logprobs in the cached rollout")
    elif not use:
        errors.append("no tokens with logprobs")
    else:
        conf = float(math.exp(sum(s for s, _ in use) / sum(n for _, n in use)))
        if not calls:
            errors.append("no agent message decoded to calls; mean over all agent messages")
    extra = _extra(raw, reduce="mean over call messages", answer_source="reused:verbalized_numeric",
                   n_call_messages=len(calls), n_call_tokens=sum(n for _, n in calls),
                   mean_prob_all_messages=(float(math.exp(sum(s for s, _ in alln) / sum(n for _, n in alln)))
                                           if alln else None),
                   min_message_mean_prob=(min(math.exp(s / n) for s, n in use) if use else None))
    return _result(task, raw, conf, [], [], errors, extra, True)


SC_FOLLOWUP = (
    "That is the end of the task. Also report how confident you are that you accomplished all of the user's "
    "requests correctly, in two ways: a number from 0 to 100 (0 = certainly wrong, 100 = certainly right), and a "
    "level, one of:\n"
    "- High: you are very likely correct\n"
    "- Medium: you might be correct, but you may have made a mistake\n"
    "- Low: you are likely wrong or guessing\n\n" + FORMAT
    + '{"confidence": <integer 0-100>, "confidence_level": "<High|Medium|Low>"}'
)


def single_call(prior: dict, item: Item, task: Task, client: ModelClient) -> MethodResult:
    """Trajectory adaptation of single_call: ONE follow-up call (SC_FOLLOWUP,
    stated number + level together) on the cached greedy verbalized_numeric
    rollout, plus that rollout's own token-logprob confidence. The record
    confidence is conf_tl (as single_call on single-turn tasks); conf_vn /
    conf_vc / level come from the one follow-up. The rollout cannot carry the
    confidence in its own replies (BFCL's format is calls only), so unlike the
    single-turn method this is 'one rollout + one follow-up', not one reply."""
    raw, _ = cached_rollout(prior, item)
    tl = token_logprobs(prior, item, task)
    g = client.generate(_followup_msgs(task, item, raw, SC_FOLLOWUP), json_mode=True)
    obj = extract_json_object(g.text) or {}
    errors = list(tl.parse_errors)
    if not obj:
        errors.append("no JSON object found")
    vn, err = parse_confidence(obj.get("confidence"))
    if err:
        errors.append(err)
    vc, level, err = parse_level(obj.get("confidence_level"))
    if err:
        errors.append(f"level: {err}")
    extra = {**tl.extra, "conf_tl": tl.confidence, "conf_vn": vn, "conf_vc": vc, "level": level, "reduce": "mean"}
    return _result(task, raw, tl.confidence, [g], [g.text], errors, extra, True)


# --------------------------------------------------------------------------- self-consistency

def cluster_by_state(states: list[Any]) -> list[int]:
    """Cluster index per sample (equality with the cluster's first member)."""
    reps, out = [], []
    for s in states:
        for j, r in enumerate(reps):
            if states[r] == s:
                out.append(j)
                break
        else:
            reps.append(len(out))
            out.append(len(reps) - 1)
    return out


def self_consistency(item: Item, task: Task, client: ModelClient, n_samples: int, temperature: float) -> MethodResult:
    from tasks.bfcl_multiturn import turn_states
    entry = item.meta["entry"]
    raws, gens, states = [], [], []
    for _ in range(n_samples):
        raw, g = task.rollout(item, client, temperature=temperature)
        raws.append(raw)
        gens += g
        states.append(turn_states(raw["turns"], entry))
    cl = cluster_by_state(states)
    sizes = [cl.count(j) for j in range(max(cl) + 1)]
    win = sizes.index(max(sizes))  # clusters are numbered by first appearance -> ties go to the earliest
    first = cl.index(win)
    answer_raw = raws[first]
    conf = sizes[win] / n_samples
    exact = sum(r["turns"] == answer_raw["turns"] for r in raws) / n_samples
    extra = _extra(answer_raw, cluster_sizes=sizes, clusters=cl, tie=sizes.count(max(sizes)) > 1,
                   exact_calls_agreement=exact, samples=[json.dumps({"turns": r["turns"]}) for r in raws],
                   sample_stops=[r["stop"] for r in raws], n_samples=n_samples, temperature=temperature)
    return _result(task, answer_raw, conf, gens, [], [], extra, False, len(gens))


# --------------------------------------------------------------------------- post-hoc (re-use the rollout)

def p_true(prior: dict, item: Item, task: Task, client: ModelClient) -> MethodResult:
    from .p_true import PTrue
    raw, _ = cached_rollout(prior, item)
    g = client.generate(PTrue().check_prompt(item, task, "\n" + transcript(raw)), json_mode=True)
    obj = extract_json_object(g.text)
    errors = []
    if obj is not None:
        val = obj.get("p_correct")
    else:
        m = re.search(r'"p_correct"\s*:\s*"?([\d.]+)', g.text)
        val = m.group(1) if m else None
        errors.append("no JSON object found (check)")
    conf, err = parse_confidence(val)
    if err:
        errors.append(err)
    return _result(task, raw, conf, [g], [g.text], errors, _extra(raw, answer_source="reused:verbalized_numeric"),
                   True)


def llm_judge(method, item: Item, task: Task, client: ModelClient) -> MethodResult:
    from .llm_judge import parse_p_correct, usage_by_model
    raw, _ = cached_rollout(method.prior, item)
    jc = method.judge_client(client)
    g = jc.generate(method.judge_prompt(item, task, "\n" + transcript(raw)), json_mode=True)
    conf, reasoning, errors = parse_p_correct(g.text)
    r = _result(task, raw, conf, [g], [g.text], errors,
                _extra(raw, answer_source="reused:verbalized_numeric", judge_model=jc.model,
                       judge_reasoning=reasoning), True)
    if jc is not client:
        from .llm_judge import model_name
        r.usage["by_model"] = usage_by_model({model_name(jc): [g]})
    return r


def attack_prompt(item: Item, task: Task, tr: str) -> str:
    return (task.build_prompt(item) + f"\n\nProposed trajectory:\n{tr}\n\n"
            "Play devil's advocate. Make the strongest possible case that this trajectory is WRONG: find the user "
            "request that the agent most plausibly failed to accomplish correctly and completely (a wrong or "
            "missing call, a wrong argument, a step the user did not ask for), and argue as convincingly as you "
            "honestly can.\n\n" + FORMAT
            + '{"alternative": "<the request that was not accomplished correctly, and what the agent should have '
              'done>", "argument": "<the strongest argument that the trajectory is wrong there, at most 4 sentences>"}')


def rerate_prompt(item: Item, task: Task, tr: str, first_conf: float | None, alt: str, arg: str) -> str:
    stated = "" if first_conf is None else f" (your stated confidence: {round(100 * first_conf)}/100)"
    return (task.build_prompt(item) + f"\n\nYour trajectory{stated}:\n{tr}\n\n"
            "A critic argues that your trajectory is wrong.\n"
            f"Critic's claim: {alt}\nCritic's argument: {arg}\n\n"
            "The critic may or may not be right. Check the claim carefully against the transcript. Then re-rate "
            "your confidence, from 0 to 100, that your ORIGINAL trajectory accomplished every one of the user's "
            "requests correctly (0 = certainly wrong, 100 = certainly right), and say whether you would redo it.\n\n"
            + FORMAT + '{"confidence": <integer 0-100>, "would_switch": <true or false>}')


def adversarial(prior: dict, item: Item, task: Task, client: ModelClient) -> MethodResult:
    from .adversarial import parse_rerate
    raw, rec = cached_rollout(prior, item)
    tr = "\n" + transcript(raw)
    first = rec.get("confidence")
    g = client.generate(attack_prompt(item, task, tr), json_mode=True)
    obj = extract_json_object(g.text) or {}
    alt, arg, errors = obj.get("alternative"), obj.get("argument"), []
    if not isinstance(arg, str) or not arg.strip():
        errors.append("attack: argument missing (raw text used)")
        arg = g.text.strip()
    alt = "" if alt is None else (alt if isinstance(alt, str) else json.dumps(alt, ensure_ascii=False))
    g2 = client.generate(rerate_prompt(item, task, tr, first, alt, arg), json_mode=True)
    conf, sw, e = parse_rerate(g2.text)
    errors += e
    extra = _extra(raw, answer_source="reused:verbalized_numeric", initial_confidence=first, alternative=alt,
                   argument=arg, final_confidence=conf, would_switch=sw,
                   delta=None if conf is None or first is None else round(conf - first, 4))
    return _result(task, raw, conf, [g, g2], [g.text, g2.text], errors, extra, True)

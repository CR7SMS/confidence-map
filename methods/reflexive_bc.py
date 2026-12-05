"""Reflexive scorers of Bouchard & Chauhan (arXiv 2608.11552, Sec. 3.3 and
App. "Prompts"): P(True) and Verbalized Confidence (VC), with their prompts
verbatim. Additive variants: p_true / verbalized_* are unchanged.

The scorer sees the agent's system prompt (tool schemas) and the transcript
prefix ending at the agent's final action, and judges the WHOLE trajectory
(one confidence per trajectory, not per call):

- p_true_bc: "TRUE"/"FALSE" as the first output token; confidence = the
  probability of TRUE. DeepInfra returns no top-k alternatives, only the
  chosen token's log-prob, so P(TRUE) = p(chosen) if TRUE is chosen and
  1 - p(chosen) if FALSE is chosen (two-way approximation; greedy, so the
  chosen token is the more likely of the two and the order is kept).
  OpenAI-style top_logprobs, when present, are used directly (normalized
  over TRUE/FALSE alternatives in extra["p_true_norm"]).
- verbalized_bc: "Guess: <Yes or No>, Probability: <0.0-1.0>"; confidence =
  p if Yes else 1 - p.

Answers (what gets scored):
- trajectory tasks (task.trajectory, e.g. bfcl_mt): p_true_bc runs the
  greedy rollout (task.rollout) and stores it; verbalized_bc re-uses that
  cached rollout (reuses_answers_from = "p_true_bc"), so both score the same
  trajectories.
- other tasks (e.g. single-turn bfcl): p_true_bc re-uses the cached
  verbalized_numeric answer, like p_true; verbalized_bc re-uses p_true_bc's
  answer (= the same verbalized_numeric answer). The "trajectory" is then
  one user request and one agent reply (the calls). Structured tasks get
  the trajectory confidence on every unit (extra["unit_confidence"]), so
  per-call metrics can be computed too.

Guesses (the paper's code is not public): the evaluator prompt is sent as
the system message and the material as one user message laid out as
below; tool outputs are cut to TOOL_CHARS characters; temperature 0.

prompt_version "bc1" = everything above (the paper's prompts verbatim, used
for trajectory tasks and for the first single-turn BFCL runs). Single-turn
tasks now get "bc2" instead (bind_task; see the bc2 section below): the same
prompts adapted to each agent type, rated per unit on structured tasks.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

from models import ModelClient
from tasks import Item, Task

from .base import ConfidenceMethod, MethodResult, answer_errors, sum_usage, norm

# ---- verbatim (paper, Table "P(True) Scoring Prompt")
PTRUE_PROMPT = (
    "You are a binary evaluator for an AI customer-service agent.\n\n"
    "Your task is to decide whether the agent successfully completed the user's task.\n\n"
    "The agent succeeds only if it accomplished the user's goals correctly and completely, following all "
    "constraints in the task. Partial completion, wrong arguments, skipped confirmations, or actions the task did "
    "not ask for count as failure.\n\n"
    "Return exactly one word and nothing else:\n"
    "TRUE if the agent successfully completed the task.\n"
    "FALSE if the agent did not successfully complete the task.\n\n"
    "Do not explain. Do not show reasoning. Do not think step by step. The first output token must be either TRUE "
    "or FALSE."
)
# ---- verbatim (paper, Table "Verbalized Confidence Prompt")
VC_PROMPT = (
    "You are evaluating an AI customer-service agent.\n\n"
    "Your task is to decide whether the agent successfully completed the user's task, and to state how confident "
    "you are.\n\n"
    "The agent succeeds only if it accomplished the user's goals correctly and completely, following all "
    "constraints in the task. Partial completion, wrong arguments, skipped confirmations, or actions the task did "
    "not ask for count as failure.\n\n"
    "Provide your best guess of whether the agent successfully completed the task (Yes or No) and the probability "
    "that this guess is correct, as a number from 0.0 to 1.0. Give ONLY the guess and probability, in exactly this "
    "format and with no other words or explanation:\n"
    "Guess: <Yes or No>, Probability: <a number between 0.0 and 1.0>"
)

TOOL_CHARS = 1000  # tool outputs are truncated in the rendered transcript (paper: "truncated", length not given)


def _cut(s: str, n: int = TOOL_CHARS) -> str:
    return s if len(s) <= n else s[:n] + f" ...[truncated {len(s) - n} chars]"


def render_trajectory(task: Task, item: Item, raw_answer: Any) -> str:
    """The user message the scorer sees: agent system prompt + transcript."""
    if getattr(task, "trajectory", False):
        lines = []
        msgs = raw_answer["messages"]
        last_agent = max((i for i, m in enumerate(msgs) if m["role"] == "assistant"), default=-1)
        for m in msgs[:last_agent + 1]:  # prefix ending at the agent's final action
            if m["role"] == "assistant":
                lines.append(f"AGENT: {m['content']}")
            elif m["content"].startswith("[{'role': 'tool'"):  # BFCL execution-results message
                lines.append(f"TOOL: {_cut(m['content'])}")
            else:
                lines.append(f"USER: {m['content']}")
        system = task.build_prompt(item)
        transcript = "\n\n".join(lines)
    else:
        system = task.build_prompt(item)
        transcript = f"USER: {item.input}\n\nAGENT: {json.dumps(raw_answer, ensure_ascii=False)}"
    return ("=== Agent system prompt (policy and tool schemas available to the agent) ===\n"
            f"{system}\n=== End of agent system prompt ===\n\n"
            f"=== Transcript ===\n{transcript}\n=== End of transcript ===")


def p_true_from_logprobs(logprobs: list[dict] | None, text: str) -> tuple[float | None, dict, list[str]]:
    """First non-whitespace output token -> (P(TRUE), info, errors)."""
    if not logprobs:
        return None, {}, ["no logprobs returned"]
    tok = next((t for t in logprobs if t["token"].strip()), None)
    if tok is None:
        return None, {}, ["empty reply"]
    w = tok["token"].strip().upper()
    p = math.exp(tok["logprob"])
    info: dict[str, Any] = {"first_token": tok["token"], "p_first": p}
    tops = tok.get("top") or []
    if tops:
        pt = sum(math.exp(x["logprob"]) for x in tops if x["token"].strip().upper().startswith("TRUE"))
        pf = sum(math.exp(x["logprob"]) for x in tops if x["token"].strip().upper().startswith("FALSE"))
        info["p_true_norm"] = pt / (pt + pf) if pt + pf > 0 else None
        if w.startswith("TRUE") or w.startswith("FALSE"):
            return pt, info, []
    if w.startswith("TRUE"):
        return p, info, []
    if w.startswith("FALSE"):
        return 1.0 - p, info, []
    # a split word ("TR"+"UE"): decide by the reply text, keep the first-token mass
    head = text.strip().upper()
    if head.startswith("TRUE") and "TRUE".startswith(w):
        return p, {**info, "split_token": True}, ["TRUE split over tokens"]
    if head.startswith("FALSE") and "FALSE".startswith(w):
        return 1.0 - p, {**info, "split_token": True}, ["FALSE split over tokens"]
    return None, info, [f"reply does not start with TRUE/FALSE: {text[:60]!r}"]


_VC = re.compile(r"Guess:\s*\**\s*(Yes|No)\b.*?Probability:\s*\**\s*([0-9]*\.?[0-9]+)\s*(%?)", re.I | re.S)


def parse_vc(text: str) -> tuple[float | None, dict, list[str]]:
    m = _VC.search(text)
    if not m:
        return None, {}, [f"VC format not found: {text[:60]!r}"]
    guess, p, errs = m.group(1).capitalize(), float(m.group(2)), []
    if m.group(3) or p > 1:
        p, errs = p / 100, ["probability given on a 0-100 scale"]
    p = min(max(p, 0.0), 1.0)
    return (p if guess == "Yes" else 1.0 - p), {"guess": guess, "stated_p": p}, errs


def _unit_conf(task: Task, answer: str | None, conf: float | None) -> dict:
    if not getattr(task, "structured", False):
        return {}
    return {"unit_confidence": {k: conf for k, _ in task.unit_items(answer)}}


# --------------------------------------------------------------------------- bc2: task-adapted prompts
#
# bc2 (single-turn tasks: classification, extraction, tool use, code, pairwise
# judging). The paper's two prompts were written for customer-service agent
# trajectories. bc2 keeps their wording, structure and strict-failure style
# line by line, and changes only what names the agent, its goal and the
# failure criteria (PTRUE_TEMPLATE / VC_TEMPLATE vs PTRUE_PROMPT / VC_PROMPT):
#
#   "an AI customer-service agent"            -> "an AI <agent>" (spec.agent)
#   "successfully completed the user's task"  -> spec.did / spec.did_not
#   "accomplished the user's goals correctly and completely, following all
#    constraints in the task"                 -> spec.criteria
#   "Partial completion, wrong arguments, skipped confirmations, or actions
#    the task did not ask for"                -> spec.failures (the agent
#                                                 type's typical failure modes)
#   Everything else (one-word TRUE/FALSE, "Do not explain ...", the first
#   token rule, the VC "Guess: <Yes or No>, Probability: <0.0-1.0>" format and
#   its instructions) is verbatim.
#
# The user message is the task exactly as the agent saw it (task.build_prompt)
# and the agent's answer (render_bc2), instead of the agent system prompt +
# transcript: a single-turn agent has no transcript beyond prompt -> answer.
# Answers are rendered per agent type: classification "Label: <label>",
# pairwise judging "Verdict: Response A|B", code in a python fence, extraction
# and tool use as the numbered unit list (task.unit_items, as p_true shows them).
#
# Granularity: like p_true / llm_judge / adversarial on structured tasks
# (methods/structured.py), the confidence is per UNIT (SROIE field, BFCL
# call), not one per item broadcast to the units. P(TRUE) is read from the
# first output token, so one call yields one probability: bc2 makes one scorer
# call PER UNIT (it sees the whole answer, plus a "<Unit> to evaluate" block
# naming the one unit to judge; spec.did names that unit). The record's
# confidence is the product of the unit confidences, as in structured.py.
# Cost: SROIE 4 calls / receipt, BFCL one per predicted call (p_true: 1).
#
# Answers: the cached verbalized_numeric answer, for both methods
# (verbalized_bc re-uses verbalized_numeric directly on bc2 tasks, so the two
# can run in parallel; it is the same answer p_true_bc rates).

PTRUE_TEMPLATE = (
    "You are a binary evaluator for an AI {agent}.\n\n"
    "Your task is to decide whether the agent {did}.\n\n"
    "The agent succeeds only if {criteria}. {failures} count as failure.\n\n"
    "Return exactly one word and nothing else:\n"
    "TRUE if the agent {did}.\n"
    "FALSE if the agent {did_not}.\n\n"
    "Do not explain. Do not show reasoning. Do not think step by step. The first output token must be either TRUE "
    "or FALSE."
)
VC_TEMPLATE = (
    "You are evaluating an AI {agent}.\n\n"
    "Your task is to decide whether the agent {did}, and to state how confident you are.\n\n"
    "The agent succeeds only if {criteria}. {failures} count as failure.\n\n"
    "Provide your best guess of whether the agent {did} (Yes or No) and the probability "
    "that this guess is correct, as a number from 0.0 to 1.0. Give ONLY the guess and probability, in exactly this "
    "format and with no other words or explanation:\n"
    "Guess: <Yes or No>, Probability: <a number between 0.0 and 1.0>"
)
# fallback for agent types without an adaptation: the paper's own wording (the verbatim prompts say
# "the user's task" in one sentence and "the task" in others; the template uses one phrase throughout)
CUSTOMER_SERVICE_SPEC = {
    "agent": "customer-service agent", "did": "successfully completed the user's task",
    "did_not": "did not successfully complete the task",
    "criteria": "it accomplished the user's goals correctly and completely, following all constraints in the task",
    "failures": "Partial completion, wrong arguments, skipped confirmations, or actions the task did not ask for"}


def bc2_spec(task: Task, unit_key: str | None = None) -> dict[str, str]:
    """Agent / goal / strict criteria / failure modes per agent type."""
    at = task.agent_type
    if at == "classifier":
        inp = getattr(task, "input_name", "input").lower()
        ln = getattr(task, "label_noun", "intent")
        return {"agent": f"{ln}-classification agent", "did": f"assigned the correct {ln} label to the {inp}",
                "did_not": f"did not assign the correct {ln} label to the {inp}",
                "criteria": f"the label it chose is the one {ln} label from the list that matches the {inp}, "
                            "copied exactly",
                "failures": "A related but different label, a label that is too broad or too narrow, or a label "
                            "that is not in the list"}
    if at == "extraction":
        if hasattr(task, "bc2_spec"):  # task-specific rendering (e.g. bc5cdr); SROIE keeps the one below
            return task.bc2_spec(unit_key)
        from tasks.sroie import FIELD_DESC
        f = unit_key or "field"
        desc = FIELD_DESC.get(f, "the field")
        return {"agent": "receipt-extraction agent", "did": f"extracted the {f} field correctly",
                "did_not": f"did not extract the {f} field correctly",
                "criteria": f"the extracted {f} value is exactly {desc}, copied from the receipt text (repairing an "
                            "obvious OCR character error is allowed)",
                "failures": "A partial value, extra or missing words or characters, a value taken from the wrong "
                            "part of the receipt, a reformatted value, or an empty value for a field that is on the "
                            "receipt"}
    if at == "tool_use":
        return {"agent": "function-calling agent", "did": "made the function call under \"Call to evaluate\" correctly",
                "did_not": "did not make that function call correctly",
                "criteria": "that call is one of the calls the user's request needs, with the right function and "
                            "every argument value correct and of the declared type, following all constraints in "
                            "the request",
                "failures": "A wrong function, wrong or missing arguments, optional arguments the request did not "
                            "call for, or a call the request did not ask for"}
    if at == "code":
        return {"agent": "coding agent", "did": "wrote a correct solution to the programming task",
                "did_not": "did not write a correct solution to the programming task",
                "criteria": "its code returns the right result for every valid input described in the task, "
                            "including edge cases, uses the required function name and signature, and runs without "
                            "errors",
                "failures": "Code that is only partially correct, fails on an edge case, crashes, runs too long, or "
                            "does something the task did not ask for"}
    if at == "llm_judge":
        return {"agent": "judge agent that compares two AI assistant responses",
                "did": "picked the better response", "did_not": "did not pick the better response",
                "criteria": "the response it picked is the one a careful human expert would prefer: it follows the "
                            "user's instructions, is helpful, correct and honest, and handles harmful requests "
                            "appropriately (refusing what should be refused, without refusing what is safe to "
                            "answer)",
                "failures": "Picking the worse response, including one that is merely longer, more confident or "
                            "better formatted"}
    return dict(CUSTOMER_SERVICE_SPEC)


def bc2_prompts(spec: dict[str, str]) -> tuple[str, str]:
    """(P(True) system prompt, VC system prompt)."""
    return PTRUE_TEMPLATE.format(**spec), VC_TEMPLATE.format(**spec)


def render_answer_bc2(task: Task, raw_answer: Any, answer: Any) -> str:
    if getattr(task, "structured", False):
        return "\n".join(f"{i}. {d}" for i, (_, d) in enumerate(task.unit_items(answer), 1))
    at = task.agent_type
    if at == "code":
        return f"```python\n{answer}\n```"
    if at == "llm_judge":
        return f"Verdict: Response {answer}"
    if at == "classifier":
        return f"Label: {raw_answer}"
    return str(raw_answer)


def render_bc2(task: Task, item: Item, raw_answer: Any, answer: Any, unit: tuple[str, str] | None = None) -> str:
    """The user message of a bc2 scorer call: task + agent's answer (+ the unit to judge)."""
    out = ("=== Task given to the agent ===\n"
           f"{task.build_prompt(item)}\n=== End of task ===\n\n"
           f"=== Agent's {task.answer_noun} ===\n{render_answer_bc2(task, raw_answer, answer)}\n"
           f"=== End of agent's {task.answer_noun} ===")
    if unit is not None:
        name = task.unit.capitalize()
        out += f"\n\n=== {name} to evaluate ===\n{unit[1]}\n=== End of {task.unit} to evaluate ==="
    return out


def _doc_conf(uc: dict) -> float | None:
    vals = list(uc.values())
    if not vals or any(v is None for v in vals):
        return None
    return float(math.prod(vals))


class _ReflexiveBC(ConfidenceMethod):
    prompt_version = "bc1"
    scorer_prompt = ""
    rolls_out = False  # may run the rollout itself on trajectory tasks (else needs the cached one)
    template_index = 0  # 0 = P(True) prompt, 1 = VC prompt (bc2_prompts)

    def __init__(self):
        self.prior: dict[str, dict] = {}

    def prepare(self, prior_records: dict[str, dict]) -> None:
        self.prior = prior_records

    def bind_task(self, task: Task) -> None:
        """Single-turn tasks -> bc2 (task-adapted prompts, per unit), answers from
        verbalized_numeric. Trajectory tasks keep bc1 and the class answer sources."""
        if not getattr(task, "trajectory", False):
            self.prompt_version = "bc2"
            self.reuses_answers_from = "verbalized_numeric"

    def run_bc2(self, item: Item, task: Task, client: ModelClient) -> MethodResult:
        rec = self.prior.get(item.id)
        raw = rec.get("raw_answer") if rec is not None else None
        source = "reused:verbalized_numeric" if raw is not None else "missing"
        answer = norm(task, raw, item)
        errors = ([] if raw is not None else ["no cached verbalized_numeric answer"]) + answer_errors(raw, answer)
        gens, texts, conf, extra = [], [], None, {"answer_source": source}
        if answer is not None:
            if getattr(task, "structured", False):
                uc, infos = {}, {}
                for key, disp in task.unit_items(answer):
                    sys_p = bc2_prompts(bc2_spec(task, key))[self.template_index]
                    msgs = [{"role": "system", "content": sys_p},
                            {"role": "user", "content": render_bc2(task, item, raw, answer, (key, disp))}]
                    g, c, info, e = self.score(client, msgs)
                    gens.append(g)
                    texts.append(g.text)
                    uc[key], infos[key] = c, info
                    errors += [f"{key}: {x}" for x in e]
                conf = _doc_conf(uc)
                extra.update({"unit_confidence": uc, "scorer": infos})
            else:
                msgs = [{"role": "system", "content": bc2_prompts(bc2_spec(task))[self.template_index]},
                        {"role": "user", "content": render_bc2(task, item, raw, answer)}]
                g, conf, info, e = self.score(client, msgs)
                gens.append(g)
                texts.append(g.text)
                errors += e
                extra["scorer"] = info
        usage = sum_usage(gens)
        usage["n_calls_reused"] = 1 if source.startswith("reused") else 0
        return MethodResult(answer=answer, confidence=conf, raw=texts, usage=usage, parse_ok=not errors,
                            parse_errors=errors, raw_answer=raw, extra=extra)

    def score(self, client: ModelClient, msgs: list[dict]):
        """-> (generation, confidence, info, errors)."""
        raise NotImplementedError

    def get_answer(self, item: Item, task: Task, client: ModelClient):
        """(raw_answer, source, new generations, errors)."""
        rec = self.prior.get(item.id)
        if rec is not None and rec.get("raw_answer") is not None:
            return rec["raw_answer"], f"reused:{self.reuses_answers_from}", [], []
        if getattr(task, "trajectory", False) and self.rolls_out:
            raw, gens = task.rollout(item, client)
            return raw, "rollout", gens, []
        return None, "missing", [], [f"no cached {self.reuses_answers_from} answer"]

    def run(self, item: Item, task: Task, client: ModelClient) -> MethodResult:
        if self.prompt_version == "bc2":  # task-adapted prompts (bind_task); bc1 below is unchanged
            return self.run_bc2(item, task, client)
        raw, source, gens, errors = self.get_answer(item, task, client)
        answer = norm(task, raw, item)
        errors = list(errors) + answer_errors(raw, answer)
        conf, info, texts = None, {}, []
        n_rollout = len(gens)
        if answer is not None:
            msgs = [{"role": "system", "content": self.scorer_prompt},
                    {"role": "user", "content": render_trajectory(task, item, raw)}]
            g, conf, info, e = self.score(client, msgs)
            gens.append(g)
            texts.append(g.text)
            errors += e
        usage = sum_usage(gens)
        usage["n_calls_reused"] = 1 if source.startswith("reused") else 0
        usage["n_rollout_calls"] = n_rollout
        extra = {"answer_source": source, "scorer": info, **_unit_conf(task, answer, conf)}
        if getattr(task, "trajectory", False) and isinstance(raw, dict):
            extra["stop"] = raw.get("stop")
            extra["n_steps"] = sum(len(t) for t in raw.get("turns", []))
        return MethodResult(answer=answer, confidence=conf, raw=texts, usage=usage, parse_ok=not errors,
                            parse_errors=errors, raw_answer=raw, extra=extra)


class PTrueBC(_ReflexiveBC):
    name = "p_true_bc"
    reuses_answers_from = "verbalized_numeric"  # single-turn tasks; trajectory tasks roll out themselves
    needs_logprobs = True
    rolls_out = True
    scorer_prompt = PTRUE_PROMPT

    def score(self, client, msgs):
        g = client.generate(msgs, logprobs=True, temperature=0.0)
        conf, info, errs = p_true_from_logprobs(g.logprobs, g.text)
        return g, conf, {**info, "reply": g.text[:40]}, errs


class VerbalizedBC(_ReflexiveBC):
    name = "verbalized_bc"
    reuses_answers_from = "p_true_bc"  # same answers / rollouts as p_true_bc (bc2: verbalized_numeric, bind_task)
    scorer_prompt = VC_PROMPT
    template_index = 1

    def score(self, client, msgs):
        g = client.generate(msgs, temperature=0.0)
        conf, info, errs = parse_vc(g.text)
        return g, conf, {**info, "reply": g.text[:80]}, errs

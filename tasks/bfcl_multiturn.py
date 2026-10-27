"""BFCL-v4 multi-turn (base) as a trajectory-level task, for reproducing
Bouchard & Chauhan, "Beyond Single-Turn Confidence: Trajectory-Adapted UQ for
LLM Agents" (arXiv 2608.11552).

Data and executable backends: Berkeley Function Calling Leaderboard v4
(Patil et al.; Apache-2.0), gorilla repo pinned at COMMIT:
bfcl_eval/data/BFCL_v4_multi_turn_base.json (200 tasks), its possible_answer
file, multi_turn_func_doc/*.json and the stateful API classes in
eval_checker/multi_turn_eval/func_source_code/*.py, downloaded into
data/bfcl_v4/ on first use. The API sources are imported as the package
`bfcl_v4_envs` (their absolute bfcl_eval import of long_context is rewritten
to a relative one; nothing else is changed). MathAPI needs `mpmath`.

- Agent loop = BFCL's prompting mode (base_handler.inference_multi_turn_prompting):
  system prompt = BFCL's default prompt (classic style, python call format,
  JSON function docs, compact: see DOC_INDENT; docs of the task's involved classes minus its
  excluded_function), the user turns are added one by one; per turn the
  model is queried until its reply does not decode to a non-empty list of
  python calls (decode error or []), each decoded step is executed and the
  results go back as one user message (BFCL's format_execution_results_prompting),
  at most MAX_STEPS steps per turn (BFCL MAXIMUM_STEP_LIMIT=20; over it the
  trajectory stops). Greedy (temperature 0).
- Calls are decoded with ast and executed WITHOUT eval(): the function must be
  a public method of an involved class instance, arguments must be Python
  literals (BFCL evals arbitrary expressions; a non-literal argument here is
  an execution error instead).
- Correct (unit = one trajectory) = BFCL's multi_turn_checker: per turn,
  execute the model's decoded steps and the ground-truth calls on fresh
  instances (state persists across turns), then (1) the model's turn must be
  non-empty, (2) every public attribute of every instance must equal the
  ground truth's (state check), (3) the ground-truth execution results of
  the turn must all appear (unordered, with multiplicity) among the model's
  results of all turns so far (response check). multi_turn_base has no
  irrelevance turns.

answer = canonical JSON {"turns": [[[call str, ...] per step] per turn]};
raw_answer additionally holds "messages" (the transcript without the
system prompt) and "stop" (why the rollout ended).

The confidence methods' trajectory versions (verbalized_*, token_logprobs,
self_consistency, p_true, llm_judge, adversarial) are in
methods/trajectory.py; p_true_bc / verbalized_bc in methods/reflexive_bc.py.
"""

from __future__ import annotations

import ast
import copy
import importlib
import inspect
import json
import sys
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Any

from .base import Item, Task

COMMIT = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"
RAW = f"https://raw.githubusercontent.com/ShishirPatil/gorilla/{COMMIT}/berkeley-function-call-leaderboard/bfcl_eval"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "bfcl_v4"
PKG = "bfcl_v4_envs"
MAX_STEPS = 20

CLASS_MODULE = {"GorillaFileSystem": "gorilla_file_system", "MathAPI": "math_api", "MessageAPI": "message_api",
                "TwitterAPI": "posting_api", "TicketAPI": "ticket_api", "TradingBot": "trading_bot",
                "TravelAPI": "travel_booking", "VehicleControlAPI": "vehicle_control"}
STATELESS = {"MathAPI"}
DOC_FILE = {"GorillaFileSystem": "gorilla_file_system.json", "MathAPI": "math_api.json",
            "MessageAPI": "message_api.json", "TwitterAPI": "posting_api.json", "TicketAPI": "ticket_api.json",
            "TradingBot": "trading_bot.json", "TravelAPI": "travel_booking.json",
            "VehicleControlAPI": "vehicle_control.json"}

# bfcl_eval/constants/default_prompts.py, DEFAULT_SYSTEM_PROMPT_FORMAT
# (ret_fmt=python, no tool-call tag, func_doc_fmt=json, plaintext, classic)
SYSTEM_PROMPT = (
    "You are an expert in composing functions.You are given a question and a set of possible functions. Based on "
    "the question, you will need to make one or more function/tool calls to achieve the purpose. If none of the "
    "functions can be used, point it out. If the given question lacks the parameters required by the function, "
    "also point it out.\n\n"
    "You should only return the function calls in your response.\n\nIf you decide to invoke any of the "
    "function(s), you MUST put it in the format of [func_name1(params_name1=params_value1, "
    "params_name2=params_value2...), func_name2(params)].  You SHOULD NOT include any other text in the "
    "response.\n\n"
    "At each turn, you should try your best to complete the tasks requested by the user within the current turn. "
    "Continue to output functions to call until you have fulfilled the user's request to the best of your "
    "ability. Once you have no more functions to call, the system will consider the current turn complete and "
    "proceed to the next turn or task.\n\n"
    "Here is a list of functions in json format that you can invoke.\n{functions}\n"
)


# --------------------------------------------------------------------------- data + backends

def _fetch(rel: str) -> Path:
    path = DATA_DIR / rel
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        data = urllib.request.urlopen(f"{RAW}/{rel}", timeout=120).read()
        if rel.endswith(".py"):
            data = data.replace(b"from bfcl_eval.eval_checker.multi_turn_eval.func_source_code.", b"from .")
        path.write_bytes(data)
    return path


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


@lru_cache(maxsize=1)
def _load() -> tuple[dict, ...]:
    qs = _jsonl(_fetch("data/BFCL_v4_multi_turn_base.json"))
    gold = {r["id"]: r["ground_truth"] for r in _jsonl(_fetch("data/possible_answer/BFCL_v4_multi_turn_base.json"))}
    return tuple({**q, "ground_truth": gold[q["id"]]} for q in qs)


@lru_cache(maxsize=None)
def _docs(cls: str) -> tuple[dict, ...]:
    return tuple(_jsonl(_fetch(f"data/multi_turn_func_doc/{DOC_FILE[cls]}")))


def _module(cls: str):
    pkg_dir = DATA_DIR / PKG
    for mod in ("long_context", *CLASS_MODULE.values()):
        src = _fetch(f"eval_checker/multi_turn_eval/func_source_code/{mod}.py")
        dst = pkg_dir / f"{mod}.py"
        if not dst.exists():
            pkg_dir.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(src.read_bytes())
    init = pkg_dir / "__init__.py"
    if not init.exists():
        init.write_text("", encoding="utf-8")
    if str(DATA_DIR) not in sys.path:
        sys.path.insert(0, str(DATA_DIR))
    return importlib.import_module(f"{PKG}.{CLASS_MODULE[cls]}")


def function_docs(entry: dict) -> list[dict]:
    excluded = set(entry.get("excluded_function") or [])
    return [d for cls in entry["involved_classes"] for d in _docs(cls) if d["name"] not in excluded]


# BFCL formats the docs with json.dumps(indent=4) (~35k chars/task); compact
# JSON (~21k chars) cuts the cost of every agent step by ~40% with the same
# content. Bouchard & Chauhan do not say how they format the schemas.
DOC_INDENT: int | None = None


def system_prompt(entry: dict) -> str:
    return SYSTEM_PROMPT.replace("{functions}", json.dumps(function_docs(entry), indent=DOC_INDENT))


# --------------------------------------------------------------------------- decoding + safe execution

def decode_calls(text: str) -> list[str]:
    """BFCL default_decode_execute_prompting without eval: the reply as a
    python list of calls -> canonical call strings "f(a=1, b='x')". Raises
    ValueError/SyntaxError if the reply is not a list of calls."""
    s = text.strip("`\n ")
    if not s.startswith("["):
        s = "[" + s
    if not s.endswith("]"):
        s = s + "]"
    tree = ast.parse(s.strip().strip("'"), mode="eval")
    elts = [tree.body] if isinstance(tree.body, ast.Call) else getattr(tree.body, "elts", None)
    if elts is None:
        raise ValueError("not a list of calls")
    out = []
    for e in elts:
        if not isinstance(e, ast.Call):
            raise ValueError("list element is not a call")
        out.append(ast.unparse(e))
    return out


def _parse_call(call: str) -> tuple[str, list, dict]:
    node = ast.parse(call.strip(), mode="eval").body
    if not isinstance(node, ast.Call):
        raise ValueError(f"not a call: {call[:80]!r}")
    f = node.func
    name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else None
    if name is None:
        raise ValueError("unsupported callee")
    args = [ast.literal_eval(a) for a in node.args]
    kwargs = {k.arg: ast.literal_eval(k.value) for k in node.keywords}
    return name, args, kwargs


class Env:
    """The involved API instances of one task, state persisting across calls."""

    def __init__(self, entry: dict):
        self.instances: dict[str, Any] = {}
        self.methods: dict[str, Any] = {}
        for cls in entry["involved_classes"]:
            inst = getattr(_module(cls), cls)()
            if cls not in STATELESS:
                inst._load_scenario(copy.deepcopy(entry["initial_config"].get(cls, {})), long_context=False)
            self.instances[cls] = inst
            for name, m in inspect.getmembers(inst, predicate=inspect.ismethod):
                if not name.startswith("_"):
                    self.methods[name] = m

    def execute(self, calls: list[str]) -> list[str]:
        out = []
        for c in calls:
            try:
                name, args, kwargs = _parse_call(c)
                if name not in self.methods:
                    raise NameError(f"name '{name}' is not defined")
                r = self.methods[name](*args, **kwargs)
                if isinstance(r, dict):
                    try:
                        r = json.dumps(r)
                    except (TypeError, ValueError):
                        r = str(r)
                elif not isinstance(r, str):
                    r = str(r)
                out.append(r)
            except Exception as e:  # noqa: BLE001 - BFCL returns the error text to the model
                out.append(f"Error during execution: {e}")
        return out


def _state(inst) -> dict:
    return {k: v for k, v in vars(inst).items() if not k.startswith("_")}


def _unordered_subseq(needed: list, have: list) -> list:
    pool, missing = list(have), []
    for x in needed:
        try:
            pool.remove(x)
        except ValueError:
            missing.append(x)
    return missing


def check(turns: list[list[list[str]]], entry: dict) -> tuple[bool, str]:
    """BFCL multi_turn_checker (state + response checks) -> (valid, error)."""
    gt = entry["ground_truth"]
    model_env, gt_env = Env(entry), Env(entry)
    all_model_results: list[str] = []
    for ti, gt_calls in enumerate(gt):
        steps = turns[ti] if ti < len(turns) else []
        for step in steps:
            all_model_results += model_env.execute(step)
        gt_results = gt_env.execute(gt_calls)
        if not gt_calls:
            continue
        if not steps or (len(steps) == 1 and not steps[0]):
            return False, f"empty model response for turn {ti}"
        for cls, g in gt_env.instances.items():
            if _state(model_env.instances[cls]) != _state(g):
                return False, f"state mismatch ({cls}) at turn {ti}"
        missing = _unordered_subseq(gt_results, all_model_results)
        if missing:
            return False, f"execution response mismatch at turn {ti}"
    return True, ""


def turn_states(turns: list[list[list[str]]], entry: dict) -> list[dict]:
    """The environment state after each user turn of a trajectory (replayed on
    fresh instances through Env.execute, as check() does): one {class: public
    attributes} per turn of the task (missing turns = no calls). Compared with
    ==, like the checker's state check (self_consistency on trajectories)."""
    env, out = Env(entry), []
    for ti in range(len(entry["question"])):
        for step in (turns[ti] if ti < len(turns) else []):
            env.execute(step)
        out.append({cls: copy.deepcopy(_state(inst)) for cls, inst in env.instances.items()})
    return out


# --------------------------------------------------------------------------- task

class BfclMultiTurn(Task):
    name = "bfcl_mt"
    agent_type = "tool_use"
    trajectory = True  # methods/reflexive_bc.py: answer = a rollout, unit = trajectory
    answer_noun = "trajectory"

    def task_meta(self) -> dict[str, Any]:
        return {"variant": self.variant, "task_config": {
            "dataset": f"BFCL v4 multi_turn_base (gorilla {COMMIT[:10]})", "n_dataset": len(_load()),
            "unit": "trajectory", "agent": f"BFCL prompting mode, greedy, <= {MAX_STEPS} steps/turn",
            "correct": "BFCL multi_turn_checker (state + response), tasks/bfcl_multiturn.py"}}

    def all_items(self) -> list[Item]:
        return [Item(id=r["id"], input="\n".join(m["content"] for t in r["question"] for m in t),
                     gold=json.dumps({"ground_truth": r["ground_truth"]}, ensure_ascii=False),
                     meta={"entry": r}) for r in _load()]

    def build_prompt(self, item: Item) -> str:
        return system_prompt(item.meta["entry"])

    def record_meta(self, item: Item) -> dict[str, Any]:
        return {"involved_classes": item.meta["entry"]["involved_classes"],
                "n_turns": len(item.meta["entry"]["question"])}

    def check_question(self) -> str:
        """p_true (methods/p_true.py check_prompt) on a trajectory."""
        return ("Is the proposed trajectory correct, i.e. did the agent accomplish every one of the user's requests "
                "correctly and completely? Give the probability, from 0 to 100, that it is correct "
                "(0 = certainly wrong, 100 = certainly right).")

    def rollout(self, item: Item, client, temperature: float = 0.0, logprobs: bool = False) -> tuple[dict, list]:
        """BFCL prompting-mode trajectory -> (raw_answer, generations). Greedy by
        default. temperature > 0: a sampled trajectory (self_consistency).
        logprobs=True also stores, per agent generation, [sum of token
        log-probs, number of tokens, decoded to a non-empty call list] in
        raw_answer["gen_logprobs"] (token_logprobs; methods/trajectory.py)."""
        entry = item.meta["entry"]
        env = Env(entry)
        msgs: list[dict] = [{"role": "system", "content": system_prompt(entry)}]
        gens, turns, stop, glp = [], [], "done", []
        for turn in entry["question"]:
            msgs += [dict(m) for m in turn]
            steps: list[list[str]] = []
            for n_step in range(MAX_STEPS + 1):
                if n_step == MAX_STEPS:
                    stop = f"step limit ({MAX_STEPS}) reached"
                    break
                g = (client.generate(msgs, temperature=temperature, logprobs=True) if logprobs
                     else client.generate(msgs, temperature=temperature))
                gens.append(g)
                msgs.append({"role": "assistant", "content": g.text})
                try:
                    calls = decode_calls(g.text)
                except (SyntaxError, ValueError, TypeError):
                    calls = None
                if logprobs:
                    lp = g.logprobs or []
                    glp.append([round(sum(t["logprob"] for t in lp), 6), len(lp), bool(calls)])
                if not calls:
                    break
                steps.append(calls)
                results = env.execute(calls)
                tool = [{"role": "tool", "name": c, "content": r} for c, r in zip(calls, results)]
                msgs.append({"role": "user", "content": repr(tool)})
            turns.append(steps)
            if stop != "done":
                break
        raw = {"turns": turns, "messages": msgs[1:], "stop": stop}
        if logprobs:
            raw["gen_logprobs"] = glp
        return raw, gens

    def normalize_answer(self, raw: Any) -> str | None:
        if not isinstance(raw, dict) or not isinstance(raw.get("turns"), list):
            return None
        return json.dumps({"turns": raw["turns"]}, ensure_ascii=False)

    def grade(self, prediction: Any, item: Item) -> bool:
        if prediction is None:
            return False
        return check(json.loads(prediction)["turns"], item.meta["entry"])[0]

"""Bouchard & Chauhan reflexive scorers (methods/reflexive_bc.py), the BFCL
multi-turn task's decoding/checking helpers (tasks/bfcl_multiturn.py) and the
chat-list prompt path of the OpenAI client. No network, no dataset files."""

import json
import math

from methods import get_method
from methods.p_true import PTrue
from methods.reflexive_bc import (PTRUE_PROMPT, VC_PROMPT, PTrueBC, VerbalizedBC, p_true_from_logprobs, parse_vc,
                                  render_trajectory)
from models.base import Generation, ModelClient
from models.openai_client import OpenAIClient
from tasks.base import Item, Task
from tasks.bfcl import Bfcl
from tasks.bfcl_multiturn import _parse_call, _unordered_subseq, decode_calls


class FakeClient(ModelClient):
    provider = "fake"
    supports_logprobs = True

    def __init__(self, replies, logprobs=None):
        super().__init__("fake")
        self.replies, self.lps, self.prompts = list(replies), list(logprobs or []), []

    def _generate_once(self, prompt, json_mode, logprobs, temperature):
        self.prompts.append(prompt)
        return Generation(text=self.replies.pop(0), input_tokens=100, output_tokens=2, model="fake",
                          logprobs=self.lps.pop(0) if logprobs else None)


def lp(token, p):
    return [{"token": token, "logprob": math.log(p), "top": []}]


FUNCS = [{"name": "spotify.play", "parameters": {"type": "dict", "properties": {
    "artist": {"type": "string"}, "duration": {"type": "integer"}}, "required": ["artist", "duration"]}}]
GOLD = json.dumps({"category": "simple", "calls": [{"spotify.play": {"artist": ["Adele"], "duration": [5]}}],
                   "functions": FUNCS})


def _bfcl_item():
    return Item(id="simple_0", input="play Adele for 5 minutes", gold=GOLD,
                meta={"category": "simple", "functions": FUNCS})


def test_prompts_are_the_papers_verbatim_text():
    assert PTRUE_PROMPT.startswith("You are a binary evaluator for an AI customer-service agent.")
    assert PTRUE_PROMPT.endswith("The first output token must be either TRUE or FALSE.")
    assert VC_PROMPT.endswith("Guess: <Yes or No>, Probability: <a number between 0.0 and 1.0>")
    assert "Partial completion, wrong arguments, skipped confirmations" in VC_PROMPT


def test_p_true_from_logprobs():
    assert abs(p_true_from_logprobs(lp("TRUE", 0.9), "TRUE")[0] - 0.9) < 1e-9
    assert abs(p_true_from_logprobs(lp("FALSE", 0.8), "FALSE")[0] - 0.2) < 1e-9
    lead = [{"token": "\n", "logprob": 0.0, "top": []}] + lp("True", 0.7)
    assert abs(p_true_from_logprobs(lead, "\nTrue")[0] - 0.7) < 1e-9  # skips whitespace, case-insensitive
    split = lp("TR", 0.6) + lp("UE", 1.0)
    c, info, errs = p_true_from_logprobs(split, "TRUE")
    assert abs(c - 0.6) < 1e-9 and info["split_token"] and errs
    assert p_true_from_logprobs(lp("Yes", 0.9), "Yes")[0] is None
    assert p_true_from_logprobs(None, "TRUE")[0] is None
    # OpenAI-style alternatives: P(TRUE) read directly, normalized share kept in info
    tops = [{"token": "TRUE", "logprob": math.log(0.6), "top": [
        {"token": "TRUE", "logprob": math.log(0.6)}, {"token": "FALSE", "logprob": math.log(0.3)}]}]
    c, info, _ = p_true_from_logprobs(tops, "TRUE")
    assert abs(c - 0.6) < 1e-9 and abs(info["p_true_norm"] - 2 / 3) < 1e-9


def test_parse_vc():
    assert parse_vc("Guess: Yes, Probability: 0.8")[0] == 0.8
    assert abs(parse_vc("Guess: No, Probability: 0.9")[0] - 0.1) < 1e-9
    c, info, errs = parse_vc("**Guess:** Yes, **Probability:** 85%")
    assert abs(c - 0.85) < 1e-9 and errs
    assert parse_vc("I think it worked.")[0] is None


def test_single_turn_bfcl_reuses_verbalized_answer_and_sets_unit_confidence():
    t, it = Bfcl(), _bfcl_item()
    raw = [{"name": "spotify.play", "arguments": {"artist": "Adele", "duration": 5}}]
    m = get_method("p_true_bc")
    m.prepare({it.id: {"raw_answer": raw}})
    client = FakeClient(["TRUE"], [lp("TRUE", 0.75)])
    r = m.run(it, t, client)
    assert abs(r.confidence - 0.75) < 1e-9 and r.extra["unit_confidence"] == {"0": r.confidence}
    assert r.usage["n_calls"] == 1 and r.usage["n_calls_reused"] == 1 and t.item_correct(r.answer, GOLD)
    system, user = client.prompts[0]
    assert system == {"role": "system", "content": PTRUE_PROMPT}
    assert "USER: play Adele for 5 minutes" in user["content"] and '"spotify.play"' in user["content"]
    v = get_method("verbalized_bc")
    v.prepare({it.id: {"raw_answer": raw}})
    r2 = v.run(it, t, FakeClient(["Guess: No, Probability: 0.7"]))
    assert abs(r2.confidence - 0.3) < 1e-9 and r2.answer == r.answer


def test_missing_answer_is_not_scored():
    t, it = Bfcl(), _bfcl_item()
    m = get_method("verbalized_bc")
    m.prepare({})
    r = m.run(it, t, FakeClient([]))
    assert r.confidence is None and r.answer is None and not r.parse_ok and r.usage["n_calls"] == 0


class FakeTrajectoryTask(Task):
    name = "fake_traj"
    trajectory = True

    def all_items(self):
        return []

    def build_prompt(self, item):
        return "SYSTEM WITH TOOLS"

    def rollout(self, item, client):
        g = client.generate([{"role": "user", "content": "go"}])
        return {"turns": [[["f(x=1)"]]], "messages": [
            {"role": "user", "content": "do f"}, {"role": "assistant", "content": "[f(x=1)]"},
            {"role": "user", "content": "[{'role': 'tool', 'name': 'f(x=1)', 'content': '" + "y" * 3000 + "'}]"},
            {"role": "assistant", "content": "Done."}, {"role": "user", "content": "after the final action"}],
            "stop": "done"}, [g]

    def normalize_answer(self, raw):
        return None if raw is None else json.dumps({"turns": raw["turns"]})

    def grade(self, prediction, item):
        return prediction is not None


def test_trajectory_rollout_render_and_reuse():
    t, it = FakeTrajectoryTask(), Item(id="t0", input="do f", gold="{}")
    m = get_method("p_true_bc")
    m.prepare({})
    client = FakeClient(["[f(x=1)]", "FALSE"], [lp("FALSE", 0.9)])
    r = m.run(it, t, client)
    assert abs(r.confidence - 0.1) < 1e-9 and r.usage["n_calls"] == 2 and r.usage["n_rollout_calls"] == 1
    assert r.extra["stop"] == "done" and r.extra["n_steps"] == 1 and "unit_confidence" not in r.extra
    text = render_trajectory(t, it, r.raw_answer)
    assert "SYSTEM WITH TOOLS" in text and "AGENT: Done." in text and "TOOL: [{'role': 'tool'" in text
    assert "after the final action" not in text and "truncated" in text  # prefix ends at the final action
    v = get_method("verbalized_bc")  # re-uses the cached rollout, never rolls out itself
    v.prepare({it.id: {"raw_answer": r.raw_answer}})
    c2 = FakeClient(["Guess: Yes, Probability: 0.6"])
    r2 = v.run(it, t, c2)
    assert r2.answer == r.answer and r2.usage["n_calls"] == 1 and abs(r2.confidence - 0.6) < 1e-9
    v.prepare({})
    assert v.run(it, t, FakeClient([])).confidence is None


def test_existing_methods_unchanged():
    assert PTrue.prompt_version == "v1" and PTrue.reuses_answers_from == "verbalized_numeric"
    assert PTrueBC.prompt_version == VerbalizedBC.prompt_version == "bc1"
    assert VerbalizedBC.reuses_answers_from == "p_true_bc"


def test_bfcl_multiturn_decoding():
    assert decode_calls("[cd(folder='a'), ls()]") == ["cd(folder='a')", "ls()"]
    assert decode_calls("```\nmkdir(dir_name=\"t\")\n```") == ["mkdir(dir_name='t')"]
    assert decode_calls("[]") == []
    for bad in ("I have finished the task.", "{'file_content': 'x'}"):
        try:
            decode_calls(bad)
            raise AssertionError(bad)
        except (SyntaxError, ValueError):
            pass
    assert _parse_call("sort('f.pdf')") == ("sort", ["f.pdf"], {})
    assert _parse_call("post(tags=['#a'], n=-1)") == ("post", [], {"tags": ["#a"], "n": -1})
    try:  # no eval: non-literal arguments are rejected
        _parse_call("f(x=__import__('os'))")
        raise AssertionError
    except ValueError:
        pass
    assert _unordered_subseq(["a", "b", "a"], ["b", "a", "c", "a"]) == []
    assert _unordered_subseq(["a", "a"], ["a"]) == ["a"]


def test_openai_client_accepts_message_lists():
    class Fake(OpenAIClient):
        def __init__(self):
            ModelClient.__init__(self, "m")
            self.extra_body = {"chat_template_kwargs": {"enable_thinking": False}}
            self.kw = None
            outer = self

            class Completions:
                def create(self, **kw):
                    outer.kw = kw
                    raise RuntimeError("stop")

            self.client = type("C", (), {"chat": type("Ch", (), {"completions": Completions()})()})()

    c = Fake()
    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    for prompt, expect in ((msgs, msgs), ("hi", [{"role": "user", "content": "hi"}])):
        try:
            c._generate_once(prompt, False, False, 0.0)
        except RuntimeError:
            pass
        assert c.kw["messages"] == expect and c.kw["extra_body"] == c.extra_body

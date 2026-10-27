"""MBPP+ (code agent), the second code benchmark next to HumanEval+.

Data: EvalPlus MBPP+ (Liu et al. 2023; Apache-2.0), Hugging Face
evalplus/mbppplus at revision b2d74c91837c3f2a20c1299ae98133cbe7cfa077
(2024-04-17; = EvalPlus MbppPlus v0.2.0, 378 problems), one parquet file
downloaded into data/mbppplus/. Each row: task_id (int), prompt (one-line
natural-language task), code (canonical solution), test_imports, test_list
(the original MBPP base asserts) and `test`: a self-contained module that
defines `inputs` (base + EvalPlus inputs) and `results`, then loops
`assertion(<entry>(*inp), exp, atol)` (3 problems compare to a `ref_func`
defined in the test instead of a results list).

Same design as tasks/humanevalplus.py (subclassed; that module is unchanged):
- The agent sees the task sentence plus the first base assert (as EvalPlus
  does, so it knows the function name / signature) and writes the function.
- correct = the base asserts (test_list) AND the full EvalPlus `test` pass.
- Program under test = test_imports + the model's code + base asserts + test.
- ALL code runs only through tasks/sandbox.run_python (own subprocess, hard
  timeout with tree kill, temp dir outside the repo, minimal env without API
  keys); code failing sandbox.screen_code() is never run (graded wrong).
  The timeout here is TIMEOUT_S = 30 s (some MBPP+ tests are big / slow, e.g.
  Mbpp/599 canonical ~18 s, and every test imports numpy); timeouts are graded wrong and counted in
  task_config.
- Validation: a problem is kept only if its canonical solution passes, and
  its signature run succeeds, inside the sandbox.
- Functional self-consistency: the test module minus its final assertion loop
  (so `inputs` and any imports / ref_func exist), then each sample's outputs
  on up to MAX_SIG_INPUTS inputs are hashed (humanevalplus.SIG_TEMPLATE).
- Execution results are cached in cache/mbppplus__exec.jsonl.
"""

from __future__ import annotations

import json
import os
import re
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any

from . import sandbox
from .base import Item
from .humanevalplus import MAX_SIG_INPUTS, PASS, SIG, SIG_KIND, SIG_TEMPLATE, ExecCache, HumanEvalPlus

HF_REVISION = "b2d74c91837c3f2a20c1299ae98133cbe7cfa077"
DATA_URL = ("https://huggingface.co/datasets/evalplus/mbppplus/resolve/"
            f"{HF_REVISION}/data/test-00000-of-00001-d5781c9c51e02795.parquet")
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "mbppplus"
# In a SUB-directory of cache/: harness.pricing.cache_spend json-parses every cache/*.jsonl, so a torn
# exec-cache line there (several runner processes append to it at once) would break spend tracking.
EXEC_CACHE = Path(__file__).resolve().parent.parent / "cache" / "mbppplus_exec" / "exec.jsonl"
TIMEOUT_S = 30.0
_ENTRY = re.compile(r"assertion\((\w+)\(\*inp\)")
_LOOP = re.compile(r"^for i, .*$", re.MULTILINE)


def _rows_from_parquet(path: Path) -> tuple[dict, ...]:
    import pandas as pd
    df = pd.read_parquet(path)
    out = []
    for r in df.to_dict("records"):
        test = r["test"]
        m = _ENTRY.search(test[test.rfind("\nfor "):])
        out.append({"task_id": f"Mbpp/{int(r['task_id'])}", "prompt": r["prompt"].strip(),
                    "canonical_solution": r["code"], "test": test,
                    "test_imports": list(r["test_imports"]), "test_list": list(r["test_list"]),
                    "entry_point": m.group(1) if m else None})
    return tuple(out)


@lru_cache(maxsize=1)
def _load() -> tuple[dict, ...]:
    path = DATA_DIR / "test.parquet"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(DATA_URL, timeout=120).read())
    return _rows_from_parquet(path)


def preamble_of(test: str) -> str | None:
    """The test module up to (not including) its final assertion loop: the
    imports, helpers, `inputs` (and `results` / ref_func). Text only."""
    ms = list(_LOOP.finditer(test))
    return test[:ms[-1].start()] if ms else None


class _LockedExecCache(ExecCache):
    """ExecCache whose appends are serialized within a process (items are
    graded on threads) and written as one unbuffered O_APPEND write each, to
    keep lines from different processes from interleaving (readers still
    skip a torn line and just re-run that entry)."""
    _lock = threading.Lock()

    def get(self, kind: str, task_id: str, code: str, run) -> dict:
        k = self.key(kind, task_id, code)
        if k not in self.d:
            r = {"key": k, "kind": kind, "task_id": task_id, **run()}
            with self._lock:
                if k not in self.d:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    data = (json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8")
                    fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0))
                    try:
                        os.write(fd, data)
                    finally:
                        os.close(fd)
                    self.d[k] = r
        return self.d[k]


class MbppPlus(HumanEvalPlus):
    name = "mbppplus"

    @cached_property
    def exec_cache(self) -> ExecCache:
        return _LockedExecCache(EXEC_CACHE)

    # ------------------------------------------------------------ data
    @cached_property
    def _rows(self) -> dict[str, dict]:
        return {r["task_id"]: r for r in _load()}

    def _check_row(self, r: dict) -> str | None:
        if r["entry_point"] is None or preamble_of(r["test"]) is None:
            return "unrecognised test layout"
        t = self._run_tests(r, r["canonical_solution"])
        if t["status"] != "ok" or PASS not in t["stdout"]:
            return f"canonical solution fails its test ({t['status']})"
        if self._run_sig(r, r["canonical_solution"]) is None:
            return "signature run of the canonical solution failed"
        return None

    @cached_property
    def _validated(self) -> tuple[list[dict], dict[str, str]]:
        rows = list(_load())
        with ThreadPoolExecutor(8) as ex:
            why = list(ex.map(self._check_row, rows))
        keep = [r for r, w in zip(rows, why) if w is None]
        excluded = {r["task_id"]: w for r, w in zip(rows, why) if w is not None}
        if excluded:
            print(f"  mbppplus: excluded {len(excluded)} problem(s): {excluded}")
        return keep, excluded

    def task_meta(self) -> dict[str, Any]:
        keep, excluded = self._validated
        return {"variant": self.variant, "task_config": {
            "dataset": f"evalplus/mbppplus@{HF_REVISION[:12]} (MBPP+ v0.2.0, base + plus tests)",
            "n_dataset": len(_load()), "n_excluded": len(excluded), "excluded": excluded, "timeout_s": TIMEOUT_S,
            "n_skipped_unsafe": len(self.skipped_unsafe), "skipped_unsafe": self.skipped_unsafe,
            "self_consistency": f"functional (outputs on up to {MAX_SIG_INPUTS} test inputs)",
            "unit": "problem"}}

    def all_items(self) -> list[Item]:
        keep, _ = self._validated
        return [Item(id=r["task_id"], input=f"{r['prompt']}\n{r['test_list'][0]}", gold="pass all tests",
                     meta={"entry_point": r["entry_point"]}) for r in keep]

    # ------------------------------------------------------------ prompts
    def build_prompt(self, item: Item) -> str:
        task, example = item.input.split("\n", 1)
        return (
            "Write a Python function for the task below. Write the complete function (plus any imports or "
            "helper functions it needs) so that it is correct for every valid input. Use exactly the function "
            "name and arguments shown in the example test.\n\n"
            f"Task: {task}\n\nExample test:\n```python\n{example}\n```"
        )

    # ------------------------------------------------------------ execution
    def _run_tests(self, r: dict, code: str, raw_prompt_only: bool = False) -> dict:
        src = ("\n".join(r["test_imports"]) + "\n\n" + code + "\n\n" + "\n".join(r["test_list"])
               + "\n\n" + r["test"] + f"\n\nprint({PASS!r})\n")
        return self.exec_cache.get("test", r["task_id"], code, lambda: sandbox.run_python(src, timeout_s=TIMEOUT_S))

    def _run_sig(self, r: dict, code: str, raw_prompt_only: bool = False) -> str | None:
        src = ("\n".join(r["test_imports"]) + "\n\n" + code + "\n\n" + preamble_of(r["test"])
               + SIG_TEMPLATE.format(inputs_src="", max_inputs=MAX_SIG_INPUTS, entry=r["entry_point"], sig=SIG))
        res = self.exec_cache.get(SIG_KIND, r["task_id"], code, lambda: sandbox.run_python(src, timeout_s=TIMEOUT_S))
        m = re.search(SIG + r"([0-9a-f]{64})", res.get("stdout", ""))
        return m.group(1) if res["status"] == "ok" and m else None

    def timeouts(self) -> dict[str, int]:
        """Count of cached test runs that timed out, by kind (for reporting)."""
        out: dict[str, int] = {}
        for r in self.exec_cache.d.values():
            if r.get("status") == "timeout":
                out[r["kind"]] = out.get(r["kind"], 0) + 1
        return out

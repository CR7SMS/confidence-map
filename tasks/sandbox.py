"""Run untrusted (model-generated) Python in a separate, throw-away process.

Safety measures, all enforced in run_python():
- every run is its own subprocess (`python -I`: isolated mode, ignores
  PYTHON* env vars and the user site dir, script dir not trusted) with a hard
  wall-clock timeout (default 10 s); on timeout the whole process tree is
  killed (taskkill /T /F on Windows, killpg elsewhere);
- the working directory is a fresh temporary directory outside the repo
  (asserted), deleted afterwards; the program file lives there;
- a minimal environment: only the few variables the interpreter needs to
  start (SYSTEMROOT/WINDIR on Windows, PATH = the interpreter's dir, TEMP/TMP
  = the temp dir). No API keys or other secrets: anything matching
  OPENAI/GEMINI/GOOGLE/ANTHROPIC/KEY/TOKEN/SECRET is never passed (asserted);
- stdin is closed, output is captured and truncated;
- nothing needs the network, and nothing is ever run in the repo root.

screen_code() is a coarse static pre-check: code that imports process,
network, filesystem-deletion or FFI modules, or calls os.system & co., is not
executed at all (the caller logs and skips it).
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
TIMEOUT_S = 10.0
MAX_OUTPUT = 20_000
_SECRET = re.compile(r"OPENAI|GEMINI|GOOGLE|ANTHROPIC|KEY|TOKEN|SECRET|PASSWORD|CREDENTIAL", re.IGNORECASE)
_UNSAFE = re.compile(
    r"\b(?:import|from)\s+(?:subprocess|socket|shutil|ctypes|requests|urllib|http|ftplib|smtplib|"
    r"multiprocessing|threading|asyncio|signal|pathlib|tempfile|webbrowser|winreg|_winapi|pty)\b"
    r"|\bos\.(?:system|popen|remove|unlink|rmdir|removedirs|rename|replace|kill|fork|exec\w*|spawn\w*|"
    r"startfile|chmod|chdir|makedirs|mkdir|environ)\b"
    r"|__import__\s*\(|\bopen\s*\(|\bimportlib\b|\bsys\.modules\b|\bbuiltins\b")


def screen_code(code: str) -> str | None:
    """None if the code passes the static screen, else the offending snippet."""
    m = _UNSAFE.search(code)
    return None if m is None else m.group(0)


def minimal_env(tmp: str) -> dict[str, str]:
    env = {"PATH": str(Path(sys.executable).parent), "TEMP": tmp, "TMP": tmp, "PYTHONIOENCODING": "utf-8"}
    for k in ("SYSTEMROOT", "WINDIR", "SystemRoot"):
        if k in os.environ:
            env[k] = os.environ[k]
    bad = [k for k in env if _SECRET.search(k)]
    assert not bad, f"refusing to pass secret-looking env vars: {bad}"
    return env


def _kill_tree(proc: subprocess.Popen) -> None:
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True, timeout=10)
        else:
            os.killpg(proc.pid, signal.SIGKILL)
    except Exception:  # noqa: BLE001 - fall through to proc.kill()
        pass
    try:
        proc.kill()
    except Exception:  # noqa: BLE001
        pass


def run_python(source: str, timeout_s: float = TIMEOUT_S) -> dict:
    """Run `source` as a script in a fresh temp dir. Returns {status: ok |
    error | timeout, returncode, stdout, stderr, seconds}."""
    with tempfile.TemporaryDirectory(prefix="cm_exec_", ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp).resolve()
        assert REPO_ROOT not in tmp_path.parents and tmp_path != REPO_ROOT, "sandbox dir inside the repo"
        (tmp_path / "prog.py").write_text(source, encoding="utf-8")
        kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        t0 = time.perf_counter()
        proc = subprocess.Popen([sys.executable, "-I", "prog.py"], cwd=tmp_path, env=minimal_env(str(tmp_path)),
                                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)
        try:
            out, err = proc.communicate(timeout=timeout_s)
            status = "ok" if proc.returncode == 0 else "error"
        except subprocess.TimeoutExpired:
            _kill_tree(proc)
            out, err = proc.communicate()
            status = "timeout"
        secs = round(time.perf_counter() - t0, 3)
    dec = lambda b: (b or b"").decode("utf-8", errors="replace")[-MAX_OUTPUT:]  # noqa: E731
    return {"status": status, "returncode": proc.returncode, "stdout": dec(out), "stderr": dec(err), "seconds": secs}

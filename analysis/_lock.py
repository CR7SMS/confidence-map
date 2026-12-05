"""Cross-process lock around anything that rebuilds results or paper outputs.

    with results_lock():
        ...

A lock FILE created with O_EXCL (works on Windows and POSIX): scratchpad/results.lock under the repo root. A stale
lock (older than STALE_S seconds) is taken over. The analyses that only read results/ and write new files in
paper/ take it too, so two rebuilds never interleave.
"""

from __future__ import annotations

import contextlib
import os
import time
from pathlib import Path

LOCK_PATH = Path(__file__).resolve().parent.parent / "scratchpad" / "results.lock"
STALE_S = 6 * 3600


@contextlib.contextmanager
def results_lock(path: Path = LOCK_PATH, timeout_s: float = 900.0, poll_s: float = 1.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    while True:
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()} {time.time()}\n".encode())
            os.close(fd)
            break
        except FileExistsError:
            try:
                if time.time() - path.stat().st_mtime > STALE_S:
                    path.unlink()
                    continue
            except OSError:
                pass
            if time.time() - t0 > timeout_s:
                raise TimeoutError(f"could not take {path} within {timeout_s:.0f}s")
            time.sleep(poll_s)
    try:
        yield
    finally:
        with contextlib.suppress(OSError):
            path.unlink()

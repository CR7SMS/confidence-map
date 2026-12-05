"""Where the model-response caches live (no heavy imports, so anything can use it).

Layout: cache/<task>/<task>__<method>__<model>.jsonl  (one folder per base task;
file names are unchanged from the old flat layout).

Not covered by this module, on purpose:
- cache/humanevalplus_exec/ and cache/mbppplus_exec/ hold the code-execution caches
  (sandbox results, not model responses). They stay where they are: the exec-cache
  paths are hard-coded in tasks/ and analysis/stacking.py, and they must stay out of
  cache_spend (they have no usage records). `iter_cache_files` skips every `*_exec` dir.
- other non-response files in cache/ (e.g. label_embeddings__*.json, legacy
  humanevalplus__exec.jsonl) stay flat.

Backward compatibility: a file still in the old flat location cache/<name>.jsonl is
found for reading (`read_paths`, `iter_cache_files`); writing always goes to the new
location (`cache_path`).
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "cache"


def safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s)


def cache_name(task: str, method: str, model: str) -> str:
    return f"{safe(task)}__{safe(method)}__{safe(model)}.jsonl"


def cache_path(task: str, method: str, model: str, cache_dir: Path | None = None) -> Path:
    """The (new-layout) file a (task, method, model) cache is written to."""
    return Path(cache_dir or CACHE_DIR) / safe(task) / cache_name(task, method, model)


def legacy_cache_path(task: str, method: str, model: str, cache_dir: Path | None = None) -> Path:
    """The old flat location, read-only fallback."""
    return Path(cache_dir or CACHE_DIR) / cache_name(task, method, model)


def read_paths(task: str, method: str, model: str, cache_dir: Path | None = None) -> list[Path]:
    """Existing files to read, oldest layout first (later files win on duplicate keys)."""
    return [p for p in (legacy_cache_path(task, method, model, cache_dir),
                        cache_path(task, method, model, cache_dir)) if p.exists()]


def iter_cache_files(cache_dir: Path | None = None, task: str | None = None) -> list[Path]:
    """Every model-response *.jsonl under cache_dir, sorted by file name (the order the
    old flat glob gave). Looks in per-task folders and the flat location; skips `*_exec`
    folders. A name present in both places is returned once, preferring the task folder.
    With `task`, only that task's files (name starts with `<task>__`)."""
    d = Path(cache_dir or CACHE_DIR)
    found: dict[str, Path] = {}
    for p in sorted(d.glob("*.jsonl")):
        found[p.name] = p
    for sub in sorted(x for x in d.iterdir() if x.is_dir() and not x.name.endswith("_exec")) if d.is_dir() else []:
        for p in sorted(sub.glob("*.jsonl")):
            found[p.name] = p
    names = sorted(found, key=lambda n: (n.lower(), n))  # same order as sorted(Path) on Windows
    if task is not None:
        names = [n for n in names if n.startswith(f"{safe(task)}__")]
    return [found[n] for n in names]

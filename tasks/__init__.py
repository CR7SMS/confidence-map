"""Task registry. Add a new task by importing it and adding it to TASKS."""

from __future__ import annotations

from .banking77 import Banking77
from .base import Item, Task

TASKS: dict[str, type[Task]] = {
    Banking77.name: Banking77,
}


def get_task(name: str) -> Task:
    try:
        return TASKS[name]()
    except KeyError:
        raise ValueError(f"Unknown task {name!r}. Available: {sorted(TASKS)}") from None


__all__ = ["TASKS", "get_task", "Item", "Task"]

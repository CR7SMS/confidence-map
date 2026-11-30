"""Task registry. Add a new task by importing it and adding it to TASKS."""

from __future__ import annotations

from .banking77 import Banking77
from .base import Item, Task
from .bfcl import Bfcl
from .bfcl_multiturn import BfclMultiTurn
from .clinc150 import Clinc150
from .fever import Fever
from .humanevalplus import HumanEvalPlus
from .mbppplus import MbppPlus
from .paws import Paws
from .rewardbench import RewardBench
from .sroie import Sroie
from .strategyqa import StrategyQA

TASKS: dict[str, type[Task]] = {
    Banking77.name: Banking77,
    Clinc150.name: Clinc150,
    RewardBench.name: RewardBench,
    Sroie.name: Sroie,
    HumanEvalPlus.name: HumanEvalPlus,
    Bfcl.name: Bfcl,
    MbppPlus.name: MbppPlus,
    BfclMultiTurn.name: BfclMultiTurn,
    # held-out binary task families for the pre-registered Peer Check test (docs/heldout_datasets.md)
    Paws.name: Paws,
    StrategyQA.name: StrategyQA,
    Fever.name: Fever,
}


def get_task(name: str, **opts) -> Task:
    """opts are task options, e.g. k=5, subset=0 for intent tasks."""
    try:
        cls = TASKS[name]
    except KeyError:
        raise ValueError(f"Unknown task {name!r}. Available: {sorted(TASKS)}") from None
    return cls(**opts)


__all__ = ["TASKS", "get_task", "Item", "Task"]

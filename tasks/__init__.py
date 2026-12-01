"""Task registry. Add a new task by importing it and adding it to TASKS."""

from __future__ import annotations

from .banking77 import Banking77
from .base import Item, Task
from .bbh_binary import BbhBinary
from .bfcl import Bfcl
from .bfcl_multiturn import BfclMultiTurn
from .citizenship import Citizenship
from .cladder import CLadder
from .clinc150 import Clinc150
from .csqa2 import Csqa2
from .dynahate import DynaHate
from .ethics_cm import EthicsCm
from .fever import Fever
from .halueval_dialog import HaluEvalDialog
from .humanevalplus import HumanEvalPlus
from .implicature import Implicature
from .legal_diversity import LegalDiversity
from .mbppplus import MbppPlus
from .paws import Paws
from .processbench import ProcessBench
from .pubmedqa import PubMedQA
from .rewardbench import RewardBench
from .sroie import Sroie
from .strategyqa import StrategyQA
from .truthfulqa_bin import TruthfulQABin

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
    # second held-out set of binary task families (docs/heldout2_datasets.md, docs/preregistration_heldout2.md)
    Csqa2.name: Csqa2,
    BbhBinary.name: BbhBinary,
    EthicsCm.name: EthicsCm,
    Citizenship.name: Citizenship,
    TruthfulQABin.name: TruthfulQABin,
    PubMedQA.name: PubMedQA,
    LegalDiversity.name: LegalDiversity,
    HaluEvalDialog.name: HaluEvalDialog,
    ProcessBench.name: ProcessBench,
    CLadder.name: CLadder,
    Implicature.name: Implicature,
    DynaHate.name: DynaHate,
}


def get_task(name: str, **opts) -> Task:
    """opts are task options, e.g. k=5, subset=0 for intent tasks."""
    try:
        cls = TASKS[name]
    except KeyError:
        raise ValueError(f"Unknown task {name!r}. Available: {sorted(TASKS)}") from None
    return cls(**opts)


__all__ = ["TASKS", "get_task", "Item", "Task"]

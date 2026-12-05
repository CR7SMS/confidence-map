"""Task registry. Add a new task by importing it and adding it to TASKS."""

from __future__ import annotations

from .agnews import AgNews
from .anli import Anli
from .banking77 import Banking77
from .base import Item, Task
from .bbh_binary import BbhBinary
from .boolq import BoolQ
from .bc5cdr import Bc5cdr
from .citizenship import Citizenship
from .csqa2 import Csqa2
from .ethics_cm import EthicsCm
from .bfcl import Bfcl
from .bfcl_multiturn import BfclMultiTurn
from .clinc150 import Clinc150
from .dynasent import DynaSentR1, DynaSentR2
from .fever import Fever
from .finphrase import FinPhrase
from .humanevalplus import HumanEvalPlus
from .mbppplus import MbppPlus
from .mnli import Mnli
from .mtbench_human import MTBenchHuman
from .paws import Paws
from .pubmedqa import PubMedQA
from .rewardbench import RewardBench
from .sroie import Sroie
from .sst2 import Sst2
from .sst5 import Sst5
from .strategyqa import StrategyQA
from .truthfulqa_bin import TruthfulQABin
from .legal_diversity import LegalDiversity
from .halueval_dialog import HaluEvalDialog
from .processbench import ProcessBench
from .cladder import CLadder
from .implicature import Implicature
from .dynahate import DynaHate
from .when2call import When2Call
from .winogrande import Winogrande
from .yahoo import Yahoo
# third held-out set (preregistration/heldout3_datasets.md)
from .proofwriter import ProofWriter
from .logicbench import LogicBench
from .privacy_qa import PrivacyQA
from .medec import Medec
from .bigtom import BigToM
from .xcopa import Xcopa
from .tabfact import TabFact
from .equibench import EquiBench
from .selfaware import SelfAware
from .scitab import SciTab
from .hc3 import HC3
from .supply_chain import SupplyChain

TASKS: dict[str, type[Task]] = {
    Banking77.name: Banking77,
    Clinc150.name: Clinc150,
    RewardBench.name: RewardBench,
    Sroie.name: Sroie,
    HumanEvalPlus.name: HumanEvalPlus,
    Bfcl.name: Bfcl,
    MbppPlus.name: MbppPlus,
    BfclMultiTurn.name: BfclMultiTurn,
    # second datasets for extraction and pairwise judging (replication)
    Bc5cdr.name: Bc5cdr,
    MTBenchHuman.name: MTBenchHuman,
    # second tool-use benchmark (whether/how to call a tool)
    When2Call.name: When2Call,
    # clean binary classification (k = 2)
    Sst2.name: Sst2,
    BoolQ.name: BoolQ,
    Anli.name: Anli,
    Winogrande.name: Winogrande,
    # harder binary candidates (smoke-tested)
    Mnli.name: Mnli,
    DynaSentR1.name: DynaSentR1,
    DynaSentR2.name: DynaSentR2,
    # multi-class classification replicating Merdjanovska et al. (Findings ACL 2026)
    Sst5.name: Sst5,
    Yahoo.name: Yahoo,
    AgNews.name: AgNews,
    FinPhrase.name: FinPhrase,
    # held-out binary task families for the pre-registered Peer Check test (preregistration/heldout_datasets.md)
    Paws.name: Paws,
    StrategyQA.name: StrategyQA,
    Fever.name: Fever,
    # second held-out set of binary task families (preregistration/heldout2_datasets.md, preregistration/preregistration_heldout2.md)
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
    # third held-out set of binary task families (preregistration/heldout3_datasets.md, preregistration/preregistration_heldout3.md)
    ProofWriter.name: ProofWriter,
    LogicBench.name: LogicBench,
    PrivacyQA.name: PrivacyQA,
    Medec.name: Medec,
    BigToM.name: BigToM,
    Xcopa.name: Xcopa,
    TabFact.name: TabFact,
    EquiBench.name: EquiBench,
    SelfAware.name: SelfAware,
    SciTab.name: SciTab,
    HC3.name: HC3,
    SupplyChain.name: SupplyChain,
}


def get_task(name: str, **opts) -> Task:
    """opts are task options, e.g. k=5, subset=0 for intent tasks."""
    try:
        cls = TASKS[name]
    except KeyError:
        raise ValueError(f"Unknown task {name!r}. Available: {sorted(TASKS)}") from None
    return cls(**opts)


__all__ = ["TASKS", "get_task", "Item", "Task"]


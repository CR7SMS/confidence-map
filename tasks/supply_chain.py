"""LegalBench supply_chain_disclosure_* (10 tasks pooled): does the corporate supply-chain disclosure meet the coding
criterion? (classifier agent, k = 2). HELD-OUT-3 task family (preregistration/heldout3_datasets.md).

Data: Guha et al. 2023 LegalBench, the ten supply_chain_disclosure_{best_practice,disclosed}_{accountability,audits,
certification,training,verification} tasks (Chilton & Sarfaty; disclosures under the California Transparency in
Supply Chains Act; CC-BY-4.0 per each task README), HF "nguha/legalbench" pinned at revision
daec8237410aa23e3faf4bc41ad8b3a7e1696826 (the held-out-2 revision), files data/<task>/test.tsv (378-379 each, 3,787
items over 383 distinct disclosures), pooled in the order of SUBTASKS like legal_diversity. Input = the disclosure and
the task's coding criterion (CRITERIA, copied from LegalBench's task README / base prompt, whitespace collapsed);
labels Yes -> yes, No -> no. Filter on the whole pool before sampling: rendered VN prompt <= 4,000 characters
(MAX_VN_CHARS). Item ids are the 0-based index among the kept rows; record_meta gives the subtask. The run samples
`--n 1000 --seed 0`.
"""

from __future__ import annotations

from functools import lru_cache

from .heldout3_base import DATA_ROOT, Heldout3Task, fetch

REVISION = "daec8237410aa23e3faf4bc41ad8b3a7e1696826"
HF = f"https://huggingface.co/datasets/nguha/legalbench/resolve/{REVISION}/data"
DATA_DIR = DATA_ROOT / "supply_chain"
_PRE = "Does the above statement disclose "
CRITERIA = {  # subtask suffix -> coding criterion (LegalBench supply_chain_disclosure_<suffix>)
    "best_practice_accountability":
        _PRE + "whether the retail seller or manufacturer maintains internal compliance procedures on company "
        "standards regarding human trafficking and slavery? This includes any type of internal accountability "
        "mechanism. Requiring independently of the supply to comply with laws does not qualify or asking for "
        "documentary evidence of compliance does not count either.",
    "best_practice_audits":
        _PRE + "whether the retail seller or manufacturer performs any type of audit, or reserves the right to audit?",
    "best_practice_certification":
        _PRE + "whether the retail seller or manufacturer requires direct suppliers to certify that they comply with "
        "labor and anti-trafficking laws?",
    "best_practice_training":
        _PRE + "whether the retail seller or manufacturer provides training to employees on human trafficking and "
        "slavery? Broad policies such as ongoing dialogue on mitigating risks of human trafficking and slavery or "
        "increasing managers and purchasers knowledge about health, safety and labor practices qualify as training. "
        "Providing training to contractors who failed to comply with human trafficking laws counts as training.",
    "best_practice_verification":
        _PRE + "whether the retail seller or manufacturer engages in verification and auditing as one practice, "
        "expresses that it may conduct an audit, or expressess that it is assessing supplier risks through a review "
        "of the US Dept. of Labor's List?",
    "disclosed_accountability":
        _PRE + "to what extent, if any, that the retail seller or manufacturer maintains internal accountability "
        "standards and procedures for employees or contractors failing to meet company standards regarding slavery "
        "and trafficking?",
    "disclosed_audits":
        _PRE + "to what extent, if any, that the retail seller or manufacturer conducts audits of suppliers to "
        "evaluate supplier compliance with company standards for trafficking and slavery in supply chains? The "
        "disclosure shall specify if the verification was not an independent, unannounced audit.",
    "disclosed_certification":
        _PRE + "to what extent, if any, that the retail seller or manufacturer requires direct suppliers to certify "
        "that materials incorporated into the product comply with the laws regarding slavery and human trafficking "
        "of the country or countries in which they are doing business?",
    "disclosed_training":
        _PRE + "to what extent, if any, that the retail seller or manufacturer provides company employees and "
        "management, who have direct responsibility for supply chain management, training on human trafficking and "
        "slavery, particularly with respect to mitigating risks within the supply chains of products?",
    "disclosed_verification":
        _PRE + "to what extent, if any, that the retail seller or manufacturer engages in verification of product "
        "supply chains to evaluate and address risks of human trafficking and slavery? If the company conducts "
        "verification], the disclosure shall specify if the verification was not conducted by a third party.",
}
SUBTASKS = list(CRITERIA)


def rows_from_frames(frames: dict) -> tuple[tuple[str, str, str], ...]:
    rows = []
    for st in SUBTASKS:
        for r in frames[st].itertuples():
            g = str(r.answer).strip().lower()
            if g not in ("yes", "no"):
                raise ValueError(f"unexpected label {r.answer!r} in {st}")
            rows.append((f"Disclosure:\n{str(r.text).strip()}\n\nQuestion: {CRITERIA[st]}", g, st))
    return tuple(rows)


@lru_cache(maxsize=1)
def _load():
    import pandas as pd
    frames = {st: pd.read_csv(fetch(f"{HF}/supply_chain_disclosure_{st}/test.tsv", DATA_DIR / f"{st}.tsv"),
                              sep="\t", dtype=str, keep_default_na=False) for st in SUBTASKS}
    return rows_from_frames(frames)


class SupplyChain(Heldout3Task):
    name = "supply_chain"
    MAX_VN_CHARS = 4000
    META_KEY = "subtask"
    bool_labels = ("no", "yes")
    instruction = "You are a legal classifier for corporate supply-chain disclosure statements."
    input_name = "Disclosure and question"
    question = ("Read the company's supply-chain disclosure (on slavery and human trafficking) and answer the yes/no "
                "question about whether it meets the coding criterion.")

    @classmethod
    def _raw_rows(cls):
        return _load()

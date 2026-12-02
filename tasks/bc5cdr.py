"""BC5CDR chemical / disease extraction (extraction agent, second dataset).

Data: BioCreative V CDR task corpus (Li et al. 2016, Database, doi
10.1093/database/baw068): 1,500 PubMed titles + abstracts with every
chemical and disease mention annotated and normalized to MeSH. Public Domain
Mark 1.0 (as recorded by BigBio, bigbio/bc5cdr; PubMed abstracts / NCBI
annotations). Downloaded as data/bc5cdr/CDR_Data.zip from the BioCreative
mirror github.com/JHnlp/BioCreative-V-CDR-Corpus pinned at commit
dd0b3165a94338874979a2a8aaedf74b67466b9c (the archive is read as data only:
the PubTator text file of the TEST set, 500 abstracts, is parsed from the zip;
nothing is extracted or executed).

The agent sees the title + abstract (plain text, no OCR) and fills two
list-valued fields, so the structure matches SROIE (tasks/sroie.py): fixed
fields, one confidence per field, per-field JSON value spans for
token_logprobs, per-field majority vote for self_consistency.

- Fields (the unit of confidence): chemicals, diseases. Each value is a list
  of names copied from the text.
- Gold per field = the set of annotated CONCEPTS of that type (MeSH ids; a
  composite mention such as "renal and hepatic failure" contributes each of
  its ids, with its individual-mention names; a mention without an id (-1) is
  its own concept, keyed by its normalized name). Every annotated surface form
  (and every individual-mention name of a composite) is an accepted name for
  its concept(s).
- Correct (per field) = every predicted name matches an annotated name of that
  type (after normalize_name) AND the matched names cover every gold concept.
  So synonyms / abbreviations of one concept count once, a missing concept or
  any extra name (an unannotated term, a general class, a name of the other
  type) makes the field wrong. Strict, like SROIE's exact match.
- normalize_name: lower-case, all whitespace and hyphen/dash characters
  removed, leading/trailing punctuation stripped.
- Per-item "all fields correct" = both fields correct (record `correct`).
- Ids = PubMed ids; sample = seeded shuffle (base Task), nested.
"""

from __future__ import annotations

import json
import re
import urllib.request
import zipfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

from .base import Item
from .structured import StructuredTask, dumps, member_spans

REVISION = "dd0b3165a94338874979a2a8aaedf74b67466b9c"
DATA_URL = f"https://github.com/JHnlp/BioCreative-V-CDR-Corpus/raw/{REVISION}/CDR_Data.zip"
DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "bc5cdr"
FILE = "CDR_Data.zip"
MEMBER = "CDR_Data/CDR.Corpus.v010516/CDR_TestSet.PubTator.txt"
LICENSE = "Public Domain Mark 1.0 (BioCreative V CDR corpus, as recorded by BigBio bigbio/bc5cdr)"
FIELDS = ("chemicals", "diseases")
TYPE_OF = {"chemicals": "Chemical", "diseases": "Disease"}
FIELD_DESC = {
    "chemicals": "every distinct chemical or drug named in the article: substances, drugs and named drug classes "
                 "(e.g. \"non-steroidal anti-inflammatory drugs\"), by name or abbreviation (not generic words such "
                 "as \"drug\" or \"agent\")",
    "diseases": "every distinct disease named in the article: diseases, disorders, symptoms, signs and adverse "
                "effects, by name or abbreviation",
}
SINGULAR = {"chemicals": "chemical or drug", "diseases": "disease"}
_EDGE = " .,:;\"'()[]{}"
_DASH = re.compile(r"[\s\-‐-―−]+")


def normalize_name(s: Any) -> str:
    s = "" if s is None else str(s)
    return _DASH.sub("", s.lower()).strip(_EDGE)


def parse_pubtator(text: str) -> list[dict]:
    """PubTator documents -> [{id, title, abstract, entities: [(type, mention, ids, parts)]}]."""
    out = []
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [ln for ln in block.split("\n") if ln.strip()]
        if len(lines) < 2 or "|t|" not in lines[0] or "|a|" not in lines[1]:
            continue
        pmid, title = lines[0].split("|t|", 1)
        abstract = lines[1].split("|a|", 1)[1]
        ents = []
        for ln in lines[2:]:
            p = ln.split("\t")
            if len(p) >= 6 and p[1] != "CID":
                parts = p[6].split("|") if len(p) >= 7 and p[6].strip() else []
                ents.append((p[4], p[3], p[5].split("|"), parts))
        out.append({"id": pmid.strip(), "title": title.strip(), "abstract": abstract.strip(), "entities": ents})
    return out


def gold_concepts(entities: list[tuple], etype: str) -> dict[str, list[str]]:
    """{concept key: sorted accepted names} for one entity type."""
    names: dict[str, set] = defaultdict(set)
    for t, mention, ids, parts in entities:
        if t != etype:
            continue
        keys = [i if i != "-1" else f"-1:{normalize_name(mention)}" for i in ids]
        for k in keys:
            names[k].add(mention)
        if parts and len(parts) == len(keys):
            for k, part in zip(keys, parts):
                names[k].add(part)
    return {k: sorted(v) for k, v in sorted(names.items())}


@lru_cache(maxsize=1)
def _load() -> tuple[dict, ...]:
    path = DATA_DIR / FILE
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(urllib.request.urlopen(DATA_URL, timeout=300).read())
    with zipfile.ZipFile(path) as z:
        text = z.read(MEMBER).decode("utf-8")
    return tuple(parse_pubtator(text))


class Bc5cdr(StructuredTask):
    name = "bc5cdr"
    agent_type = "extraction"
    unit = "field"
    units_noun = "fields"
    answer_field = "fields"
    answer_noun = "extraction"
    unit_correct_hint = ("its list names every entity of that type in the article (as written in the text) and "
                         "nothing else")

    def task_meta(self) -> dict[str, Any]:
        rows = _load()
        return {"variant": self.variant, "task_config": {
            "dataset": f"BioCreative V CDR (BC5CDR) test set, PubTator, JHnlp mirror @ {REVISION[:12]}",
            "license": LICENSE, "fields": list(FIELDS), "n_dataset": len(rows), "unit": "field",
            "correct": "every predicted name matches an annotated name of the type (normalize_name) and the "
                       "matches cover every gold concept (MeSH id)"}}

    def all_items(self) -> list[Item]:
        items = []
        for r in _load():
            gold = {f: gold_concepts(r["entities"], TYPE_OF[f]) for f in FIELDS}
            items.append(Item(id=r["id"], input=f"{r['title']}\n{r['abstract']}", gold=dumps(gold),
                              meta={"n_concepts": {f: len(gold[f]) for f in FIELDS}}))
        return items

    def record_meta(self, item: Item) -> dict[str, Any]:
        return dict(item.meta)

    def build_prompt(self, item: Item) -> str:
        fields = "\n".join(f"- {f}: {FIELD_DESC[f]}" for f in FIELDS)
        return (
            "You are extracting named entities from a biomedical article. Below is the article's title (first "
            "line) and abstract.\n\n"
            f"Extract these fields, each as a list of names:\n{fields}\n\n"
            "Copy each name exactly as it is written in the text. List each distinct name once; an abbreviation "
            "that the text uses is listed as its own name. Do not add entities that are not named in the text. "
            "If there are none of a type, use an empty list.\n\n"
            f"[Article]\n\"\"\"\n{item.input}\n\"\"\""
        )

    def bc2_spec(self, unit_key: str | None = None) -> dict[str, str]:
        """bc2 (methods/reflexive_bc.py) agent / goal / criteria / failures for one field."""
        f = unit_key or "field"
        one = SINGULAR.get(f, "entity")
        return {"agent": "biomedical entity-extraction agent", "did": f"extracted the {f} field correctly",
                "did_not": f"did not extract the {f} field correctly",
                "criteria": f"the extracted {f} list names every {one} mentioned in the article, each copied as it "
                            f"is written in the text, and nothing else",
                "failures": f"A missing {one}, an extra name that is not a {one} named in the text, a generic word "
                            "instead of a name, or a name that is not written as in the text"}

    def output_format(self, conf: str | None) -> str:
        ex = {"chemicals": '["<chemical name>", ...]', "diseases": '["<disease name>", ...]'}
        if conf is None:
            return "{" + ", ".join(f'"{f}": {ex[f]}' for f in FIELDS) + "}"
        c = "<integer 0-100>" if conf == "numeric" else '"<High|Medium|Low>"'
        return "{" + ", ".join(f'"{f}": {{"value": {ex[f]}, "confidence": {c}}}' for f in FIELDS) + "}"

    def split_output(self, obj: dict) -> tuple[Any, dict[str, Any], list[str]]:
        raw, conf, errs = {}, {}, []
        for f in FIELDS:
            e = obj.get(f)
            if isinstance(e, dict):
                raw[f], conf[f] = e.get("value"), e.get("confidence")
            else:
                raw[f], conf[f] = e, None
                errs.append(f"{f}: no value/confidence object")
        return raw, conf, errs

    def canonical(self, raw: Any) -> dict | None:
        if not isinstance(raw, dict):
            return None
        out = {}
        for f in FIELDS:
            v = raw.get(f)
            vals = v if isinstance(v, list) else ([] if v is None or (isinstance(v, str) and not v.strip()) else [v])
            seen, lst = set(), []
            for x in vals:
                s = (x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)).strip()
                k = normalize_name(s)
                if k and k not in seen:
                    seen.add(k)
                    lst.append(s)
            out[f] = lst
        return out

    def unit_items(self, answer: str | None) -> list[tuple[str, str]]:
        a = json.loads(answer) if answer else {}
        return [(f, f"{f}: {json.dumps(a.get(f, []), ensure_ascii=False)}") for f in FIELDS] if a else []

    def unit_spans(self, text: str) -> dict[str, tuple[int, int]]:
        spans = member_spans(text, text.index("{"))
        return {f: spans[f] for f in FIELDS if f in spans}

    @staticmethod
    def _set_key(names: list[str]) -> str:
        return "\x1f".join(sorted({normalize_name(x) for x in names}))

    def vote(self, answers: list[str | None]) -> tuple[str | None, dict[str, float], dict]:
        valid = [json.loads(a) for a in answers if a is not None]
        if not valid:
            return None, {}, {"votes": {}}
        n, out, conf, votes = len(answers), {}, {}, {}
        for f in FIELDS:
            keys = [self._set_key(a[f]) for a in valid]
            counts = Counter(keys)
            top = max(counts.values())
            win = next(k for k in keys if counts[k] == top)  # first appearance breaks ties
            out[f] = next(a[f] for a, k in zip(valid, keys) if k == win)
            conf[f] = top / n
            votes[f] = {k.replace("\x1f", " | "): c for k, c in counts.items()}
        return dumps(out), conf, {"votes": votes}

    @staticmethod
    def field_correct(pred: list[str] | None, concepts: dict[str, list[str]]) -> bool:
        if pred is None:
            return False
        name_to = defaultdict(set)
        for k, names in concepts.items():
            for nm in names:
                name_to[normalize_name(nm)].add(k)
        covered = set()
        for p in pred:
            ks = name_to.get(normalize_name(p))
            if not ks:
                return False
            covered |= ks
        return covered >= set(concepts)

    def grade_units(self, answer: str | None, gold: str) -> list[dict]:
        g = json.loads(gold)
        a = json.loads(answer) if answer else None
        return [{"unit": f, "key": f, "group": f,
                 "correct": a is not None and self.field_correct(a.get(f), g[f]),
                 "value": None if a is None else a.get(f)} for f in FIELDS]

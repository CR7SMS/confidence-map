"""Label-confusability score for a label set (Matrix 2 confounder).

Score = mean pairwise cosine similarity of the label-name embeddings
(sentence-transformers/all-MiniLM-L6-v2, run locally through `fastembed`,
an ONNX runtime wrapper, so no torch install is needed). Label names are
embedded with underscores replaced by spaces ("card_arrival" -> "card
arrival"). Higher = labels are more similar to each other = presumably harder
to tell apart. This is a cheap, model-independent proxy; it only sees the
label *names*, not the data.

Embeddings are cached in cache/label_embeddings__all-MiniLM-L6-v2.json
(committed), so compare.py works without fastembed once they exist. If
neither the cache nor fastembed is available, the score is None.
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CACHE = Path(__file__).resolve().parent.parent / "cache" / "label_embeddings__all-MiniLM-L6-v2.json"


def label_text(label: str) -> str:
    return label.replace("_", " ").strip(" ?").lower()


def _load() -> dict[str, list[float]]:
    return json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}


def embeddings(labels: list[str]) -> dict[str, np.ndarray] | None:
    cache = _load()
    missing = sorted({label_text(lab) for lab in labels} - set(cache))
    if missing:
        try:
            from fastembed import TextEmbedding
        except ImportError:
            return None
        model = TextEmbedding(MODEL)
        for txt, vec in zip(missing, model.embed(missing)):
            cache[txt] = [round(float(x), 6) for x in vec]
        CACHE.parent.mkdir(exist_ok=True)
        CACHE.write_text(json.dumps(cache, sort_keys=True), encoding="utf-8")
    return {lab: np.asarray(cache[label_text(lab)]) for lab in labels}


def mean_pairwise_cosine(vectors: list[np.ndarray]) -> float | None:
    if len(vectors) < 2:
        return None
    sims = [float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b))) for a, b in combinations(vectors, 2)]
    return float(np.mean(sims))


def confusability(labels: list[str]) -> float | None:
    emb = embeddings(labels)
    if emb is None:
        return None
    return mean_pairwise_cosine([emb[lab] for lab in labels])

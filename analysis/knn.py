"""Nearest-neighbour "history" confidence (trust score in the spirit of Jiang
et al. 2018, "To Trust or Not to Trust a Classifier", adapted to LLM outputs).

Deployment story: a team has logs of past items with known correctness of
the model's answer. For a new item, look up the most similar past items (by a
LOCAL sentence embedding of the item input, or of input + answer) and ask how
often the model was right on them. No LLM call is made; the only cost is a
small CPU embedding model.

Scores for a test unit given a labelled history pool (same task; same model
unless stated; never the same item; for SROIE only units of the same field):
- knn:    share of the k most similar history units whose answer was correct,
          optionally distance-weighted (w = 1 / (1 - cos + 0.02), normalised to
          mean 1), shrunk towards the history base rate with one pseudo-unit.
- trust:  log(d_wrong / d_right), d_* = mean cosine distance to the m nearest
          wrong / right history units (Jiang et al.'s ratio with "classes" =
          right / wrong; their high-density filtering is not used).
- knnans: knn restricted to history units whose answer key equals this unit's
          (same label / verdict / called function); falls back to knn when no
          history unit has the same answer.
- prior:  the history base rate of the unit's group, no similarity at all
          (SROIE: per-field accuracy) - the baseline kNN must beat.
k (and weighting) / m are chosen by inner CV (folds grouped by item) on the
history alone, maximising pooled AUROC.

Embeddings: fastembed (ONNX runtime, CPU, no torch) with BAAI/bge-small-en-v1.5
by default (sentence-transformers is used instead if fastembed is missing).
Vectors are cached in data/knn_embeddings/<model>.npz (gitignored; NOT under
cache/, whose *.jsonl files harness.pricing reads). Tests pass a stub embedder.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
EMB_DIR = ROOT / "data" / "knn_embeddings"
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

GRID_K = (3, 5, 10, 20, 40)
KNN_GRID = [(k, w) for k in GRID_K for w in (False, True)]
TRUST_GRID = [(m, False) for m in (1, 3, 5, 10)]
SCORES = ("knn", "trust", "knnans")
INNER_FOLDS = 5
EPS_W = 0.02


# --------------------------------------------------------------------------- embedding

Embedder = Callable[[list[str]], np.ndarray]


def _slug(name: str) -> str:
    return name.replace("/", "--")


class CachedEmbedder:
    """Local sentence embedder with an on-disk cache keyed by sha1(text).
    Returns L2-normalised float32 vectors."""

    def __init__(self, model: str = DEFAULT_MODEL, cache_dir: Path = EMB_DIR, batch_size: int = 32):
        self.model_name, self.batch_size = model, batch_size
        self.path = Path(cache_dir) / f"{_slug(model)}.npz"
        self._model = None
        self._cache: dict[str, np.ndarray] = {}
        self.n_computed = 0
        self.seconds = 0.0
        if self.path.exists():
            z = np.load(self.path, allow_pickle=False)
            self._cache = dict(zip(z["keys"].tolist(), z["vecs"]))

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def _load_model(self):
        if self._model is not None:
            return
        cache = self.path.parent / "_models"
        try:
            from fastembed import TextEmbedding
            m = TextEmbedding(self.model_name, cache_dir=str(cache))
            self._model = lambda xs: np.asarray(list(m.embed(xs, batch_size=self.batch_size)), np.float32)
        except ImportError:
            from sentence_transformers import SentenceTransformer  # optional fallback
            m = SentenceTransformer(self.model_name, device="cpu", cache_folder=str(cache))
            self._model = lambda xs: np.asarray(m.encode(xs, batch_size=self.batch_size), np.float32)

    def __call__(self, texts: list[str]) -> np.ndarray:
        keys = [self.key(t) for t in texts]
        missing = sorted({k: t for k, t in zip(keys, texts) if k not in self._cache}.items())
        if missing:
            self._load_model()
            t0 = time.time()
            vecs = self._model([t for _, t in missing])
            self.seconds += time.time() - t0
            self.n_computed += len(missing)
            for (k, _), v in zip(missing, vecs):
                self._cache[k] = normalise(v[None])[0].astype(np.float32)
            self.save()
        if not texts:
            return np.zeros((0, 1), np.float32)
        return np.vstack([self._cache[k] for k in keys])

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        ks = sorted(self._cache)
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez(tmp, keys=np.array(ks), vecs=np.vstack([self._cache[k] for k in ks]))
        tmp.replace(self.path)


def normalise(E: np.ndarray) -> np.ndarray:
    E = np.asarray(E, np.float64)
    n = np.linalg.norm(E, axis=1, keepdims=True)
    return E / np.where(n == 0, 1, n)


# --------------------------------------------------------------------------- units

@dataclass
class Units:
    """Labelled units of one cell (or a pool of cells) in one embedding mode."""
    E: np.ndarray        # (n, d) L2-normalised
    y: np.ndarray        # (n,) bool: was the model's answer (unit) correct
    items: np.ndarray    # (n,) str: clusters; a unit never sees its own item
    groups: np.ndarray   # (n,) str: neighbours only within the same group (SROIE field)
    ans: np.ndarray      # (n,) object: answer key for knnans (None = n/a)

    def __len__(self) -> int:
        return len(self.y)

    def take(self, idx) -> "Units":
        idx = np.asarray(idx)
        return Units(self.E[idx], self.y[idx], self.items[idx], self.groups[idx], self.ans[idx])

    @staticmethod
    def concat(us: Sequence["Units"]) -> "Units":
        us = [u for u in us if len(u)]
        if not us:
            raise ValueError("no units")
        return Units(np.vstack([u.E for u in us]), np.concatenate([u.y for u in us]),
                     np.concatenate([u.items for u in us]), np.concatenate([u.groups for u in us]),
                     np.concatenate([u.ans for u in us]))


def auroc(score: np.ndarray, y: np.ndarray) -> float:
    """Mann-Whitney AUROC (ties 0.5) of score for y = correct; NaN if one class."""
    s, y = np.asarray(score, float), np.asarray(y, bool)
    ok = ~np.isnan(s)
    s, y = s[ok], y[ok]
    n1, n0 = int(y.sum()), int((~y).sum())
    if n1 == 0 or n0 == 0:
        return math.nan
    vals, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    start = np.cumsum(cnt) - cnt
    r = (start + (cnt + 1) / 2.0)[inv]
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# --------------------------------------------------------------------------- scoring

def _valid(test: Units, hist: Units, match_ans: bool = False) -> np.ndarray:
    v = (test.items[:, None] != hist.items[None, :]) & (test.groups[:, None] == hist.groups[None, :])
    if match_ans:
        ta = np.array([str(a) if a is not None else "\0none" for a in test.ans])
        ha = np.array([str(a) if a is not None else "\0nohist" for a in hist.ans])
        v &= ta[:, None] == ha[None, :]
    return v


def _knn_all(S: np.ndarray, valid: np.ndarray, y: np.ndarray, p0: float,
             params: Sequence[tuple[int, bool]]) -> dict[tuple[int, bool], np.ndarray]:
    """knn score of every test row for every (k, weighted) in params."""
    nt = S.shape[0]
    out = {}
    if S.shape[1] == 0:
        return {p: np.full(nt, p0) for p in params}
    Sm = np.where(valid, S, -np.inf)
    order = np.argsort(-Sm, axis=1, kind="stable")
    ss = np.take_along_axis(Sm, order, 1)
    ys = y[order].astype(float)
    ok = np.isfinite(ss)
    nval = ok.sum(1)
    kmax = max(k for k, _ in params)
    kk = min(kmax, S.shape[1])
    ss, ys, ok = ss[:, :kk], ys[:, :kk], ok[:, :kk]
    wd = np.where(ok, 1.0 / (1.0 - np.where(ok, ss, 0) + EPS_W), 0.0)
    for k, weighted in params:
        kc = min(k, kk)
        sel = ok[:, :kc]
        if weighted:
            w = wd[:, :kc]
            cnt = sel.sum(1)
            w = w / np.where(cnt > 0, w.sum(1) / np.maximum(cnt, 1), 1)[:, None]
        else:
            w = sel.astype(float)
        num = (w * ys[:, :kc]).sum(1) + p0
        den = w.sum(1) + 1.0
        out[(k, weighted)] = num / den
    _ = nval
    return out


def _trust_all(S: np.ndarray, valid: np.ndarray, y: np.ndarray,
               params: Sequence[tuple[int, bool]]) -> dict[tuple[int, bool], np.ndarray]:
    nt = S.shape[0]
    D = np.where(valid, 1.0 - S, np.inf)
    out = {}
    res = {}
    for cls in (True, False):
        Dc = D[:, y == cls] if (y == cls).any() else np.full((nt, 0), np.inf)
        Dc = np.sort(Dc, axis=1)
        res[cls] = Dc
    for m, _ in params:
        dd = {}
        for cls, Dc in res.items():
            mc = min(m, Dc.shape[1])
            if mc == 0:
                dd[cls] = np.full(nt, 2.0)
                continue
            part = Dc[:, :mc]
            fin = np.isfinite(part)
            cnt = fin.sum(1)
            dd[cls] = np.where(cnt > 0, np.where(fin, part, 0).sum(1) / np.maximum(cnt, 1), 2.0)
        out[(m, False)] = np.log((dd[False] + 1e-3) / (dd[True] + 1e-3))
    return out


def score_all(test: Units, hist: Units, kind: str, params: Sequence[tuple[int, bool]] | None = None
              ) -> dict[tuple[int, bool], np.ndarray]:
    """{param: score per test unit} for one score kind."""
    params = list(params or (TRUST_GRID if kind == "trust" else KNN_GRID))
    S = test.E @ hist.E.T if len(hist) else np.zeros((len(test), 0))
    y = hist.y.astype(bool)
    p0 = float(y.mean()) if len(y) else 0.5
    valid = _valid(test, hist)
    if kind == "knn":
        return _knn_all(S, valid, y, p0, params)
    if kind == "trust":
        return _trust_all(S, valid, y, params)
    if kind == "prior":  # history base rate of the unit's group (SROIE: per-field accuracy); no similarity
        v = next(iter(_knn_all(np.zeros_like(S), valid, y, p0, [(max(1, S.shape[1]), False)]).values()))
        return {p: v for p in params}
    if kind == "knnans":
        base = _knn_all(S, valid, y, p0, params)
        va = _valid(test, hist, match_ans=True)
        # prior of the same-answer pool: the base rate among history units with that answer
        has = va.any(1)
        same = _knn_all(S, va, y, p0, params)
        return {p: np.where(has, same[p], base[p]) for p in params}
    raise ValueError(kind)


def inner_folds(items: np.ndarray, k: int = INNER_FOLDS, seed: int = 0) -> np.ndarray:
    uniq = sorted(set(map(str, items)))
    perm = np.random.default_rng(seed).permutation(len(uniq))
    f = {uniq[j]: i % k for i, j in enumerate(perm)}
    return np.array([f[str(i)] for i in items])


def select_param(hist: Units, kind: str, seed: int = 0) -> tuple[int, bool]:
    """Best (k, weighted) / (m, -) by inner grouped CV on the history (pooled
    AUROC of the out-of-fold scores); default = (10, False) / (5, False)."""
    if kind == "prior":
        return (0, False)
    grid = TRUST_GRID if kind == "trust" else KNN_GRID
    default = (5, False) if kind == "trust" else (10, False)
    y = hist.y.astype(bool)
    if len(hist) < 10 or y.all() or (~y).all():
        return default
    nf = min(INNER_FOLDS, len(set(map(str, hist.items))))
    fo = inner_folds(hist.items, nf, seed)
    oof = {p: np.full(len(hist), np.nan) for p in grid}
    for f in range(nf):
        te = fo == f
        if not te.any() or te.all():
            continue
        sc = score_all(hist.take(np.flatnonzero(te)), hist.take(np.flatnonzero(~te)), kind, grid)
        for p in grid:
            oof[p][te] = sc[p]
    best, best_a = default, -1.0
    for p in grid:
        a = auroc(oof[p], y)
        if not math.isnan(a) and a > best_a + 1e-12:
            best, best_a = p, a
    return best


def predict(test: Units, hist: Units, kind: str, param: tuple[int, bool] | None = None, seed: int = 0
            ) -> np.ndarray:
    """Score test units against a history pool (param chosen on the pool by
    inner CV unless given)."""
    if param is None:
        param = select_param(hist, kind, seed)
    return score_all(test, hist, kind, [param])[param]


def oof(units: Units, folds: np.ndarray, kind: str, param: tuple[int, bool] | None = None,
        seed: int = 0) -> np.ndarray:
    """Out-of-fold scores: each fold scored against the other folds (param
    chosen per fold on the other folds unless fixed)."""
    out = np.full(len(units), np.nan)
    for f in np.unique(folds):
        te = folds == f
        if te.all():
            continue
        out[te] = predict(units.take(np.flatnonzero(te)), units.take(np.flatnonzero(~te)), kind, param, seed)
    return out


def oof_external(units: Units, folds: np.ndarray, pool: Units, kind: str, seed: int = 0) -> np.ndarray:
    """Out-of-fold scores of `units` against an external pool (e.g. other
    models' labels on the same task): fold f is scored against the pool minus
    every item of fold f; the parameter is chosen on that pool alone (no
    labels of `units` are used at all)."""
    out = np.full(len(units), np.nan)
    for f in np.unique(folds):
        te = folds == f
        bad = set(map(str, units.items[te]))
        keep = np.array([str(i) not in bad for i in pool.items])
        if not keep.any():
            continue
        out[te] = predict(units.take(np.flatnonzero(te)), pool.take(np.flatnonzero(keep)), kind, None, seed)
    return out


def learning_curve(units: Units, sizes: Iterable[int], reps: int = 20, test_items: int = 50, kind: str = "knn",
                   seed: int = 0, refs: dict[str, np.ndarray] | None = None) -> list[dict]:
    """AUROC of kNN on held-out items vs number of labelled past items.
    Per rep: a random permutation of the items; the first `test_items` items
    are the test set, history = the next h items (nested in h). refs: other
    per-unit scores evaluated on the same test units (e.g. token_logprobs)."""
    items = np.array(sorted(set(map(str, units.items))))
    n_items = len(items)
    rows = []
    rng = np.random.default_rng(seed)
    perms = [rng.permutation(n_items) for _ in range(reps)]
    t_items = min(test_items, max(1, n_items // 4))
    for h in sizes:
        if h + t_items > n_items:
            continue
        a_k, a_r = [], {k: [] for k in (refs or {})}
        for perm in perms:
            te_items = set(items[perm[:t_items]])
            hi_items = set(items[perm[t_items:t_items + h]])
            te = np.array([str(i) in te_items for i in units.items])
            hi = np.array([str(i) in hi_items for i in units.items])
            y = units.y[te]
            if y.all() or (~y).all():
                continue
            s = predict(units.take(np.flatnonzero(te)), units.take(np.flatnonzero(hi)), kind, None, seed)
            a_k.append(auroc(s, y))
            for k, v in (refs or {}).items():
                a_r[k].append(auroc(v[te], y))
        if a_k:
            row = {"h": h, "n_test_items": t_items, "reps": len(a_k), "auroc": float(np.nanmean(a_k)),
                   "sd": float(np.nanstd(a_k))}
            for k, v in a_r.items():
                row[f"ref_{k}"] = float(np.nanmean(v)) if v else math.nan
            rows.append(row)
    return rows

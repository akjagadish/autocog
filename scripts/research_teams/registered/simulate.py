"""Models -> predictions: load a model file, draw simulated participants, call predict.

A model file (see models/_template.py) defines NAME, OWN_DATA, PARAMS and
predict(params, A, B, validities) -> P(choose B) on every pair of an experiment.

A model is a population of simulated participants: theta ~ p(theta), uniform over PARAMS
(ranges, per-expert ranges, lists of equally likely values, fixed values). If every
parameter is fixed or discrete, the population is every combination of values once,
equally weighted (exact, no random draws).

simulate() yields the predictions P[s, j] of n simulated participants in chunks, which
metrics.py turns into the MSE and LML. For speed, predict is called once per chunk with
each parameter as a column of draws, shape (S, 1) (per expert: (S, 1, n_experts)), so
numpy broadcasting gives (S, J). check_model() makes sure that this gives the same values
as one draw at a time; otherwise predict is called one draw at a time.

Random numbers: numpy default_rng, seeded per (experiment, model NAME, tag) with
crc32("experiment|NAME|tag") + 1.
"""

from __future__ import annotations

import hashlib
import importlib.util
import itertools
import warnings
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

SEED_OFFSET = 1
CHUNK = 20_000


@dataclass
class Model:
    name: str
    own_data: str | None
    params: dict
    predict: Callable               # predict(params, A, B, validities)
    path: Path
    source_hash: str
    mode: str = "columns"           # set by check_model: "columns" (all draws at once), "one" or "scalar"

    @property
    def vectorized(self):
        return self.mode == "columns"

    @property
    def exact(self):
        """All parameters fixed or discrete: evaluate every combination instead of drawing."""
        return all(not _is_continuous(r) for r in self.params.values())


def _is_continuous(r):
    if isinstance(r, tuple) and len(r) == 3 and r[0] == "per_expert":
        return True
    return isinstance(r, tuple) and len(r) == 2


def load_model(path) -> Model:
    path = Path(path).resolve()
    spec = importlib.util.spec_from_file_location(f"model_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for attr in ("NAME", "PARAMS"):
        if not hasattr(mod, attr):
            raise ValueError(f"{path.name}: missing {attr}")
    if not hasattr(mod, "predict"):
        raise ValueError(f"{path.name}: define predict(params, A, B, validities)")
    params = {}
    for n, r in mod.PARAMS.items():                  # normalise: tuple range, ("per_expert", lo, hi), list, or float
        if isinstance(r, (list, tuple)) and len(r) == 3 and r[0] == "per_expert":
            params[n] = ("per_expert", float(r[1]), float(r[2]))
        elif isinstance(r, list):
            params[n] = list(r)
        elif isinstance(r, tuple) and len(r) == 2:
            params[n] = (float(r[0]), float(r[1]))
        elif np.isscalar(r):
            params[n] = float(r)
        else:
            raise ValueError(f"{path.name}: parameter {n!r}: use (lo, hi), ('per_expert', lo, hi), [v1, v2, ...] or a number")
    return Model(mod.NAME, getattr(mod, "OWN_DATA", None), params, mod.predict, path,
                 hashlib.sha256(path.read_bytes()).hexdigest()[:12])


def _columns(th, lo=None, hi=None):
    """Draws (S,) / (S, k) -> params of shape (S, 1) / (S, 1, k), optionally rows lo:hi."""
    return {n: (v[lo:hi, None] if v.ndim == 1 else v[lo:hi, None, :]) for n, v in th.items()}


def _scalars(th, s):
    """Draw s as plain numbers (arrays of length n_experts for "per_expert")."""
    return {n: (v[s] if v.ndim == 2 else v[s].item()) for n, v in th.items()}


def call(m, th, A, B, val, mode=None):
    """(S, J) P(B) for S draws.
    columns  one call; each parameter has shape (S, 1) (per expert: (S, 1, k))
    one      one call per draw; parameters of shape (1, 1) (per expert: (1, 1, k))
    scalar   one call per draw; parameters as plain numbers (per expert: (k,))"""
    mode = mode or m.mode
    S, J = len(next(iter(th.values()))), len(A)
    if mode == "columns":
        return np.broadcast_to(np.asarray(m.predict(_columns(th), A, B, val), dtype=float), (S, J))
    get = (lambda s: _columns(th, s, s + 1)) if mode == "one" else (lambda s: _scalars(th, s))
    return np.vstack([np.broadcast_to(np.asarray(m.predict(get(s), A, B, val), dtype=float).reshape(-1), (J,))
                      for s in range(S)])


def check_model(m, n_designs=20, n_draws=8, seed=0):
    """Pick how to call predict: all draws at once if that gives the same values as one draw
    at a time, otherwise one draw at a time. predict must return one P(B) per pair."""
    rng = np.random.default_rng(seed)
    ok = {"columns": True, "one": True, "scalar": True}
    errors = {}
    for _ in range(n_designs):
        k = int(rng.integers(2, 11))
        val = np.round(rng.uniform(0.5, 1, k), 2)
        A = rng.integers(0, 11, (20, k)).astype(float)
        B = rng.integers(0, 11, (20, k)).astype(float)
        B[:3] = A[:3]
        th = grid(m) if m.exact else draw(m, n_draws, k, rng)
        out = {}
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            for mode in ok:
                if ok[mode]:
                    try:
                        out[mode] = call(m, th, A, B, val, mode)
                    except Exception as e:
                        ok[mode], errors[mode] = False, f"{type(e).__name__}: {e}"
        ref = out.get("scalar", out.get("one"))
        if ref is None:
            break
        for mode, P in out.items():
            same = np.where(np.isnan(P) & np.isnan(ref), 0.0, np.abs(P - ref))
            if not (np.all(np.isfinite(same)) and same.max() <= 1e-9):
                ok[mode] = False
    if not (ok["one"] or ok["scalar"]):
        raise ValueError(f"{m.name}: predict(params, A, B, validities) must return one P(B) per pair: "
                         f"{errors.get('scalar') or errors.get('one')}")
    m.mode = "columns" if ok["columns"] else ("one" if ok["one"] else "scalar")
    if m.mode != "columns" and not m.exact:
        print(f"  note: {m.name}: predict does not broadcast over draws; it is run one draw at a time (slow)")


def draw(model, S, k, rng):
    """Random draws, in PARAMS order (the same order and calls as lml_models.draw)."""
    th = {}
    for n, r in model.params.items():
        if isinstance(r, tuple) and r[0] == "per_expert":
            th[n] = rng.uniform(r[1], r[2], (S, k))
        elif isinstance(r, tuple):
            th[n] = rng.uniform(r[0], r[1], S)
        elif isinstance(r, list):
            th[n] = np.asarray(r)[rng.integers(0, len(r), S)]
        else:
            th[n] = np.full(S, r)
    return th


def grid(model):
    """Every combination of the fixed/discrete values, equally weighted."""
    names = list(model.params)
    vals = [r if isinstance(r, list) else [r] for r in model.params.values()]
    combos = list(itertools.product(*vals))
    return {n: np.asarray([c[i] for c in combos], dtype=float) for i, n in enumerate(names)}


def seed(experiment, model_name, tag):
    return (zlib.crc32(f"{experiment}|{model_name}|{tag}".encode()) + SEED_OFFSET) % (2**32)


def simulate(m, experiment, A, B, validities, n, tag, nan_count=None, chunk=CHUNK):
    """Yield P (s, J): P(choose B) of n simulated participants of model m on the pairs (A, B),
    in chunks of at most `chunk` draws. Exact models yield their grid once (n is ignored).
    Undefined predictions (NaN) count as 0.5; their number is added to nan_count[0]."""
    def clean(P):
        bad = ~np.isfinite(P)
        if nan_count is not None:
            nan_count[0] += int(bad.sum())
        return np.where(bad, 0.5, P)

    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        if m.exact:
            yield clean(call(m, grid(m), A, B, validities))
            return
        rng = np.random.default_rng(seed(experiment, m.name, tag))
        for lo in range(0, n, chunk):
            yield clean(call(m, draw(m, min(chunk, n - lo), len(validities), rng), A, B, validities))

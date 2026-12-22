"""Ordinal diagnostic checks for four binary features. No study data."""

from itertools import product, permutations
from functools import lru_cache
import numpy as np
from scipy.optimize import linprog

OPTIONS = np.array(list(product([0.0, 1.0], repeat=4)))
PAIRS = np.array(list(product(OPTIONS, repeat=2)))
DX = PAIRS[:, 0] - PAIRS[:, 1]
# Integer percentages keep equal weighted differences exact.
LEVELS = np.array([x for low in (60, 55, 65) for x in permutations((90, 80, 70, low))])
V = LEVELS / 100.0
DESIGN = (LEVELS[:, None, :] * DX.astype(int)[None, :, :]).reshape(-1, 4)
ORDER = np.argsort(-V, axis=1)


def lex(o):
    d = DX[:, o]
    return d[np.arange(len(d)), np.argmax(d != 0, axis=1)]


# Reference preferences for TTB (T), Tallying (A) and equal-multiplier
# WADD (W). Positive signs favor A. The WADD test allows unequal weights.
T = np.array([lex(o) for o in ORDER], dtype=np.int8)
A = np.broadcast_to(np.sign(DX.sum(axis=1)).astype(np.int8), T.shape)
W = np.sign(DESIGN.sum(axis=1)).reshape(T.shape).astype(np.int8)
# Reduce repeated constraints, retaining their signs, position reversals and ties.
ROWS, FIRST, MAP = np.unique(DESIGN, axis=0, return_index=True, return_inverse=True)
MAP = MAP.reshape(-1)
RULES = ("ttb", "tallying", "wadd")
NOISE_LEVELS = (0.0, 0.5, 0.75, 1.0)


def fit(X, s):
    """For all rows, constrain sign(X @ w) == s. Maximize the least strict gap."""
    X = np.asarray(X, float)
    s = np.asarray(s).reshape(-1)
    if (
        X.ndim != 2
        or X.shape != (len(s), 4)
        or not np.isfinite(X).all()
        or not np.isin(s, [-1, 0, 1]).all()
    ):
        raise ValueError("invalid design")
    if not np.any(s):
        return False, 0.0, None  # whole-grid indifference is uninformative
    strict = X[s != 0] * s[s != 0, None]
    eq = X[s == 0]
    res = linprog(
        [0, 0, 0, 0, -1],
        A_ub=np.c_[-strict, np.ones(len(strict))],
        b_ub=np.zeros(len(strict)),
        A_eq=np.r_[np.c_[eq, np.zeros(len(eq))], [[1, 1, 1, 1, 0]]],
        b_eq=np.r_[np.zeros(len(eq)), 1.0],
        bounds=(0, None),
        method="highs",
        options=dict(
            primal_feasibility_tolerance=1e-10, dual_feasibility_tolerance=1e-10
        ),
    )
    if res.status == 2:
        return False, 0.0, None
    if not res.success:
        raise RuntimeError(res.message)
    w = res.x[:4]
    gap = float(np.einsum("ij,j->i", strict, w).min())
    if (
        w.min() < -1e-10
        or abs(w.sum() - 1) > 1e-9
        or np.max(abs(np.einsum("ij,j->i", eq, w)), initial=0) > 1e-9
        or abs(gap - res.x[4]) > 1e-9
    ):
        raise RuntimeError("inconsistent feasibility certificate")
    if max(gap, res.x[4]) > 1e-9 and min(gap, res.x[4]) <= 1e-8:
        raise RuntimeError("borderline LP, inspect")
    return (gap > 1e-8), max(0.0, gap), w


@lru_cache(maxsize=2048)
def cached(key):
    return fit(ROWS / 100.0, np.frombuffer(key, dtype=np.int8))


def classify(s):
    s = np.asarray(s)
    if s.shape != T.shape or not np.isin(s, [-1, 0, 1]).all():
        raise ValueError("bad sign matrix")
    flat = s.astype(np.int8).ravel()
    compact = flat[FIRST]
    consistent = np.array_equal(flat, compact[MAP])
    ok, _, _ = cached(compact.tobytes()) if consistent else (False, 0.0, None)
    return dict(ttb=np.array_equal(s, T), tallying=np.array_equal(s, A), wadd=ok)


def signs(p, tol=1e-10):
    p = np.asarray(p, float)
    if (
        p.shape != T.shape
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
        or not 0 <= tol < 0.5
    ):
        raise ValueError("invalid probability grid or tolerance")
    return np.where(abs(p - 0.5) <= tol, 0, np.sign(p - 0.5)).astype(np.int8)


def combine(status):
    """Per-parameter restriction must hold across all tested parameters/histories."""
    if len(status) == 0 or any(x not in (0, 1, None) for x in status):
        raise ValueError("invalid status")
    return 0 if 0 in status else None if None in status else 1


# Screens for the two models with costly internal simulation.
# Four cyclic rotations of the 1-vs-3 comparison
# Test reversed orientations and stronger/weaker last-cue contrasts.
def witnesses():
    for shift in range(4):
        v = np.roll(LEVELS[0], shift)
        r = next(k for k, z in enumerate(LEVELS) if (v == z).all())
        for d in ((1, -1, -1, -1), (1, 0, 0, -1), (1, -1, -1, 1)):
            diff = np.roll(d, shift)
            j = np.flatnonzero(np.all(DX == diff, axis=1))[0]
            yield r, int(j)
            yield r, int(j % 16 * 16 + j // 16)
        # Last contrast is 2-vs-2. Break the tie by changing only the weakest cue.
        yield r + 24, int(j)
        yield r + 48, int(j)


def disprove(rows, means, half_width):
    """CI bounds supplied by caller. Only constrain strictly resolved directions."""
    if (
        len(rows) != len(means)
        or not len(rows)
        or half_width <= 0
        or not np.isfinite(half_width)
    ):
        raise ValueError("invalid panel")
    m = np.asarray(means, dtype=float)
    if m.shape != (len(rows),) or not np.isfinite(m).all() or np.any((m < 0) | (m > 1)):
        raise ValueError("invalid probabilities")
    known = np.abs(m - 0.5) > half_width + 1e-10
    y = np.sign(m - 0.5)[known]
    res = {}
    for k, x in [("ttb", T), ("tallying", A)]:
        ref = np.array([x[r, j] for r, j in rows])[known]
        res[k] = 0 if np.any(ref != y) else None
    X = np.array([V[r] * DX[j] for r, j in rows])[known]
    res["wadd"] = 0 if len(y) and not fit(X, y)[0] else None
    return res


def radius(n_calls, n_inner, tests, alpha=0.001):
    # Mean of n_calls estimates, each an average of n_inner independent [0,1] terms.
    if min(n_calls, n_inner, tests) <= 0 or not 0 < alpha < 1:
        raise ValueError
    return float(np.sqrt(np.log(2 * tests / alpha) / (2 * n_calls * n_inner)))

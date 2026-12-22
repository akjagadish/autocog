"""Generic binary-choice simulator interface. Use trusted deterministic functions."""

from .patterns import V, PAIRS, T
import ast
import numpy as np
from scipy.stats import qmc


def draws(spec, seed, m=4):
    """Draw a scrambled Sobol block of 2**m parameter settings."""
    dimensions = []
    for k, z in sorted(spec.items()):
        if z == "validities":
            continue
        if z == "[(0.0, 1.0)] * n_features":
            dimensions.append((k, "vector", 4))
        else:
            span = ast.literal_eval(z)
            if type(span) is tuple:
                raise ValueError("ambiguous scalar tuple")
            if type(span) is set:
                span = tuple(sorted(span))
            if not isinstance(span, (list, tuple)) or not len(span):
                raise ValueError(z)
            if type(span) is list and (len(span) != 2 or span[1] < span[0]):
                raise ValueError(z)
            dimensions.append((k, span, 1))
    n = sum(x[2] for x in dimensions)
    for u in qmc.Sobol(max(n, 1), scramble=True, seed=seed).random_base2(m):
        if np.min(u) <= 0 or np.max(u) >= 1:
            raise ValueError("boundary draw")
        p = {}
        i = 0
        for k, span, dim in dimensions:
            if dim == 4:
                p[k] = u[i : i + dim].tolist()
            elif type(span) is tuple:
                p[k] = span[int(u[i] * len(span))]
            else:
                p[k] = float(span[0] + u[i] * (span[1] - span[0]))
            i += dim
        yield p


def probability(arr, n):
    q = np.asarray(arr, dtype=float)
    if (
        q.shape != (n, 2)
        or not np.isfinite(q).all()
        or q.min() < -1e-12
        or q.max() > 1 + 1e-12
        or np.max(abs(q.sum(axis=1) - 1)) > 1e-10
    ):
        raise ValueError("invalid choice probabilities")
    q = np.clip(q, 0, 1)
    return q[:, 0] / q.sum(axis=1)


def batch(predict, p, uses_v, prior=None):
    rows = []
    for v in V if uses_v else V[:1]:
        param = dict(p, validities=v.copy()) if uses_v else p.copy()

        # No mutable history, parameter array or result is shared across calls.
        def one(pair):
            local = {
                k: v.copy() if isinstance(v, (list, np.ndarray)) else v
                for k, v in param.items()
            }
            h = {"response": [] if prior is None else [prior]}
            return np.array(predict(local, pair.copy(), h), dtype=float, copy=True)

        out = probability([one(pair) for pair in PAIRS], len(PAIRS))
        rows.append(out)
    return np.broadcast_to(np.array(rows), T.shape).copy()

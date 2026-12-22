"""Integrate over the same parameter draw for all of one person's choices."""

import numpy as np
from scipy.special import gammaln, logsumexp

CLIP = 1e-12


def log_coefficient(C, N):
    return (gammaln(N + 1) - gammaln(C + 1) - gammaln(N - C + 1)).sum(axis=1)


def count_loglik(C, N, probabilities):
    """Conditional log likelihood without the data-only combinatorial term."""
    p = np.asarray(probabilities, dtype=float)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid model probability")
    p = np.clip(p, CLIP, 1 - CLIP)
    # Some BLAS builds set spurious floating-point flags on matrix products.
    # Check the actual values at the draw level before reducing over draws.
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        ll = C @ np.log(p).T + (N - C) @ np.log1p(-p).T
    if not np.isfinite(ll).all():
        raise ValueError("Nonfinite conditional likelihood")
    return ll


def integrate(batches):
    """Log of the arithmetic mean of likelihoods, including partial batches."""
    draws = 0
    total = -np.inf
    for ll in batches:
        draws += ll.shape[1]
        total = np.logaddexp(total, logsumexp(ll, axis=1))
    if not draws or not np.isfinite(total).all():
        raise ValueError("Empty or nonfinite likelihood")
    return total - np.log(draws)


def binomial(ex, predict, seed, draws=200_000, chunk=25_000):
    rng = np.random.default_rng(seed)
    C, N = ex["C"], ex["N"]
    ll = (
        count_loglik(C, N, predict(rng, min(chunk, draws - start), ex))
        for start in range(0, draws, chunk)
    )
    return integrate(ll) + log_coefficient(C, N)

"""Vectorized P(B) for the 14 human-study models, with the original draw order.

Each row is one parameter draw, shared over the columns (option pairs).
The two sets of models use their respective studies' declared ranges.
"""

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata


def ttb_sign(a, b, v):
    """+1 if TTB picks B, -1 if A, 0 if no cue discriminates. One value per pair."""
    order = np.argsort(-v, kind="stable")
    out = np.zeros(a.shape[0])
    for j in range(a.shape[0]):
        for k in order:
            if a[j, k] > b[j, k]:
                out[j] = -1
                break
            if b[j, k] > a[j, k]:
                out[j] = 1
                break
    return out


def p_ttb(rng, S, ex, box=None):
    box = box or dict(beta=(0.1, 20.0), eps=(0.0, 0.5))
    beta = rng.uniform(*box["beta"], S)[:, None]
    eps = rng.uniform(*box["eps"], S)[:, None]
    sg = ttb_sign(ex["a"], ex["b"], ex["v"])[None, :]
    core = np.where(sg > 0, expit(beta), np.where(sg < 0, 1 - expit(beta), 0.5))
    return (1 - eps) * core + eps / 2


def p_wadd(rng, S, ex, box=None):
    box = box or dict(beta=(0.1, 20.0), eps=(0.0, 0.5))
    beta = rng.uniform(*box["beta"], S)[:, None]
    eps = rng.uniform(*box["eps"], S)[:, None]
    w = rng.uniform(0.0, 1.0, (S, ex["v"].size)) * ex["v"][None, :]
    diff = w @ (ex["b"] - ex["a"]).T
    return (1 - eps) * expit(beta * diff) + eps / 2


def p_nsw(rng, S, ex, box=None):
    box = box or dict(gamma=(0.0, 10.0), beta=(0.1, 15.0), eps=(0.0, 0.5))
    gamma = rng.uniform(*box["gamma"], S)[:, None]
    beta = rng.uniform(*box["beta"], S)[:, None]
    eps = rng.uniform(*box["eps"], S)[:, None]
    w = ex["v"][None, :] ** gamma
    diff = w @ (ex["b"] - ex["a"]).T
    return (1 - eps) * expit(beta * diff) + eps / 2


def p_psm(rng, S, ex, box=None):
    box = box or dict(
        p_ttb=(0.0, 1.0), beta=(0.1, 25.0), eps=(0.0, 0.2), gamma=(0.1, 5.0)
    )
    pt = rng.uniform(*box["p_ttb"], S)[:, None]
    beta = rng.uniform(*box["beta"], S)[:, None]
    eps = rng.uniform(*box["eps"], S)[:, None]
    gamma = rng.uniform(*box["gamma"], S)[:, None]
    w = ex["v"][None, :] ** gamma
    diff = w @ (ex["b"] - ex["a"]).T
    sg = ttb_sign(ex["a"], ex["b"], ex["v"])[None, :]
    ttb = np.where(sg > 0, 1.0, np.where(sg < 0, 0.0, 0.5))
    core = pt * ttb + (1 - pt) * expit(beta * diff)
    return (1 - eps) * core + eps / 2


def b_pi_3(
    rng, S, ex
):  # Probabilistic Heuristic Selection: mixture of Take the Best and Tallying
    pt, eps = U(rng, 0.0, 0.9, S), U(rng, 0.0, 0.2, S)
    sg = ttb_sign(ex["a"], ex["b"], ex["v"])[None, :]
    ttb = np.where(sg > 0, 1.0, np.where(sg < 0, 0.0, 0.5))
    d = (ex["b"].sum(1) - ex["a"].sum(1))[None, :]
    tally = np.where(d > 0, 1.0, np.where(d < 0, 0.0, 0.5))
    return (1 - eps) * (pt * ttb + (1 - pt) * tally) + eps / 2


def b_pi_5(
    rng, S, ex
):  # Rank-Based Weighting with Exponential Decay (average ranks for ties)
    lam, beta, eps = U(rng, 0.0, 1.0, S), U(rng, 0.1, 10.0, S), U(rng, 0.0, 0.5, S)
    w = lam ** (rankdata(-ex["v"], method="average") - 1.0)[None, :]
    return (1 - eps) * expit(beta * (w @ (ex["b"] - ex["a"]).T)) + eps / 2


def b_pi_6(rng, S, ex):  # Threshold-Gated Compensatory Model
    thr, df, beta, eps = (
        U(rng, 0.0, 0.3, S),
        U(rng, 0.0, 1.0, S),
        U(rng, 0.1, 25.0, S),
        U(rng, 0.0, 0.5, S),
    )
    order = np.argsort(-ex["v"])
    sv = ex["v"][order]
    n_gaps = np.cumsum(
        (sv[:-1] - sv[1:])[None, :] > thr, axis=1
    )  # S x (F-1): gaps above the threshold up to each cue
    w_sorted = np.concatenate(
        [np.full((S, 1), sv[0]), sv[None, 1:] * df**n_gaps], axis=1
    )
    w = np.zeros_like(w_sorted)
    w[:, order] = w_sorted
    return (1 - eps) * expit(beta * (w @ (ex["b"] - ex["a"]).T)) + eps / 2


def U(rng, lo, hi, S):
    return rng.uniform(lo, hi, S)[:, None]


def lapse(core, eps):
    return (1 - eps) * core + eps / 2


def pi_1(rng, S, ex):  # Take the Best (seed)
    beta, eps = U(rng, 0.1, 20, S), U(rng, 0, 0.5, S)
    sg = ttb_sign(ex["a"], ex["b"], ex["v"])[None, :]
    return lapse(
        np.where(sg > 0, expit(beta), np.where(sg < 0, expit(-beta), 0.5)), eps
    )


def pi_2(rng, S, ex):  # Tallying (seed)
    beta, eps = U(rng, 0.1, 20, S), U(rng, 0, 0.5, S)
    d = ((ex["b"] > ex["a"]).sum(1) - (ex["a"] > ex["b"]).sum(1)).astype(float)[None, :]
    return lapse(expit(beta * d), eps)


def wadd_diff(ex):
    vn = ex["v"] / ex["v"].sum()
    return ((ex["b"] - ex["a"]) @ vn)[None, :]


def pi_3(rng, S, ex):  # WADD, validity weights (discovered in round 0)
    beta, eps = U(rng, 0.01, 20, S), U(rng, 0, 0.5, S)
    return lapse(expit(beta * wadd_diff(ex)), eps)


def pi_4(rng, S, ex):  # Dynamic Strategy Selection
    beta, eps = U(rng, 0.1, 20, S), U(rng, 0, 0.5, S)
    thr, steep = U(rng, 0, 10, S), U(rng, 0.1, 10, S)
    dt = ((ex["b"] > ex["a"]).sum(1) - (ex["a"] > ex["b"]).sum(1)).astype(float)[
        None, :
    ]
    md = np.abs(ex["a"] - ex["b"]).max(1)[None, :]
    w = expit(steep * (md - thr))
    return lapse(w * expit(beta * wadd_diff(ex)) + (1 - w) * expit(beta * dt), eps)


def pi_5(rng, S, ex):  # Diminishing Returns WADD, first version
    alpha, beta, eps = U(rng, 0.1, 1.0, S), U(rng, 0.1, 20, S), U(rng, 0, 0.5, S)
    vn = ex["v"] / ex["v"].sum()
    d = (
        (ex["b"][None] + 1.0) ** alpha[:, :, None]
        - (ex["a"][None] + 1.0) ** alpha[:, :, None]
    ) @ vn
    return lapse(expit(beta * d), eps)


def pi_6(rng, S, ex):  # Threshold-based Binarization
    thr, beta, eps = U(rng, 0, 10, S), U(rng, 0.1, 20, S), U(rng, 0, 0.5, S)
    vn = ex["v"] / ex["v"].sum()
    d = (
        (ex["b"][None] >= thr[:, :, None]).astype(float)
        - (ex["a"][None] >= thr[:, :, None]).astype(float)
    ) @ vn
    return lapse(expit(beta * d), eps)


def pi_7(rng, S, ex):  # Diminishing Returns WADD (winner)
    alpha, beta, eps, sh = (
        U(rng, 0.1, 1.0, S),
        U(rng, 0.1, 20, S),
        U(rng, 0, 0.5, S),
        U(rng, 0.1, 5.0, S),
    )
    vn = ex["v"] / ex["v"].sum()
    d = (
        (ex["b"][None] + sh[:, :, None]) ** alpha[:, :, None]
        - (ex["a"][None] + sh[:, :, None]) ** alpha[:, :, None]
    ) @ vn
    return lapse(expit(beta * d), eps)


PREDICTORS = {
    1: (p_ttb, p_wadd, b_pi_3, p_nsw, b_pi_5, b_pi_6, p_psm),
    2: (pi_1, pi_2, pi_3, pi_4, pi_5, pi_6, pi_7),
}

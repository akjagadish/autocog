"""Expected preference for three standard randomized rules on binary pairs."""

import numpy as np
from scipy.special import ndtr, expit
from scipy.integrate import quad_vec
from .probe import probability
from .patterns import V, DX, ORDER, T


def noisy_order(kind, scale, lapse, beta=None):
    # First discriminating cue of independent Gaussian or Gumbel perturbed priorities.
    if not (scale > 0 and 0 <= lapse <= 1 and kind in ("gaussian", "gumbel")):
        raise ValueError
    ans = np.zeros(T.shape)
    d = np.unique(DX, axis=0)
    mask, idx = np.unique(d != 0, axis=0, return_inverse=True)
    idx = idx.reshape(-1)
    for b in (0, 24, 48):
        v = V[b]
        if kind == "gumbel":
            z = np.where(mask, (v - v.max()) / scale, -np.inf)
            z[0] = 0
            a = np.exp(z - z.max(axis=1, keepdims=True))
            win = a / a.sum(axis=1, keepdims=True)
            win[0] = 0
        else:
            dv = (v[:, None] - v[None, :]) / scale
            np.fill_diagonal(dv, np.inf)

            def terms(z):
                f = ndtr(dv + z)
                return (
                    np.exp(-z * z / 2)
                    / np.sqrt(2 * np.pi)
                    * mask
                    * np.where(mask[:, None, :], f[None, :, :], 1.0).prod(axis=2)
                )

            win, err = quad_vec(terms, -12.0, 12.0, epsabs=1e-13, epsrel=1e-13)
            if err > 1e-11:
                raise RuntimeError("quadrature failed")
        if not np.allclose(win.sum(1), mask.any(1), rtol=0, atol=1e-11):
            raise RuntimeError("invalid order probabilities")
        for r in range(b, b + 24):
            # Map cue differences to the same sorted profile, preserving positions.
            sorted_diff = DX[:, ORDER[r]]
            target = (sorted_diff + 1).astype(int) @ np.array([27, 9, 3, 1])
            ans[r] = (win[idx] * d).sum(1)[target]
    gain = 0.5 if beta is None else expit(beta) - 0.5
    q = 0.5 + (1 - lapse) * gain * ans
    if not np.isfinite(q).all() or q.min() < -1e-12 or q.max() > 1 + 1e-12:
        raise ArithmeticError("probability bounds")
    return np.clip(q, 0, 1)


def stopped_sampling(gamma, threshold, max_samples, beta, lapse):
    # Repeated softmax cue sampling with replacement. Absorb at +/- threshold.
    if not (
        isinstance(threshold, int)
        and threshold >= 1
        and isinstance(max_samples, int)
        and max_samples >= 1
        and 0 <= lapse <= 1
        and beta >= 0
        and np.isfinite([gamma, beta, lapse]).all()
    ):
        raise ValueError("invalid sequential sampling specification")
    z = V / V.max(axis=1, keepdims=True) * gamma
    a = np.exp(z - z.max(axis=1, keepdims=True))
    a /= a.sum(axis=1, keepdims=True)
    probs = [np.einsum("ik,jk->ij", a, DX == step) for step in (-1, 0, 1)]
    state = {0: np.ones(T.shape)}
    for _ in range(max_samples):
        nxt = {}
        for n, p in state.items():
            if abs(n) >= threshold:
                nxt[n] = nxt.get(n, 0) + p
            else:
                for step, prob in zip((-1, 0, 1), probs):
                    nxt[n + step] = nxt.get(n + step, 0) + p * prob
        state = nxt
    result = sum(
        p * (float(n > 0) if abs(n) >= threshold else expit(beta * n))
        for n, p in state.items()
    )
    return (1 - lapse) * result + 0.5 * lapse


# Vectorize the 50-step recurrence of C076 across pairs and profiles.
def recurrence(p):
    z = p["tau"] * V
    z = z - z.max(axis=1, keepdims=True)
    weights = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
    weights = weights[:, None, :]
    options = np.zeros((*T.shape, 2))
    cues = weights.copy()
    wA = DX[None, :, :]
    wB = -wA
    for _ in range(50):
        A = np.sum(wA * cues, axis=2) - p["lam"] * options[:, :, 1]
        B = np.sum(wB * cues, axis=2) - p["lam"] * options[:, :, 0]
        net_C = (
            p["gamma"] * wA * options[:, :, :1] + p["gamma"] * wB * options[:, :, 1:]
        )
        net_O = np.stack([A, B], axis=2)
        delta = np.where(
            net_O > 0,
            0.1 * net_O * (1.0 - options) - p["kappa"] * options,
            0.1 * net_O * options - p["kappa"] * options,
        )
        options = np.clip(options + delta, 0, 1)
        delta = np.where(
            net_C > 0,
            0.1 * net_C * (1.0 - cues) - p["kappa"] * (cues - weights),
            0.1 * net_C * cues - p["kappa"] * (cues - weights),
        )
        cues = np.clip(cues + delta, 0, 1)
    out = np.exp(p["beta"] * (options - options.max(axis=2, keepdims=True)))
    out = (1 - p["epsilon"]) * (out / out.sum(axis=2, keepdims=True)) + p[
        "epsilon"
    ] * 0.5
    return probability(out.reshape(-1, 2), T.size).reshape(T.shape)

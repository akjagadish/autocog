"""The two measures: MSE (group level) and participant-level log marginal likelihood (LML).

Both take a model's predictions as given; how the predictions are made (parameter draws,
batching) is in simulate.py.

Notation, for one experiment:
    P[s, j]   probability that simulated participant s (parameters theta_s ~ p(theta))
              chooses B on pair j
    K[i, j]   number of trials of pair j that participant i saw
    c[i, j]   number of those trials on which participant i chose B
    p_hat[j]  = sum_i c[i, j] / sum_i K[i, j], the observed proportion of B choices
"""

import numpy as np
from scipy.special import gammaln, logsumexp

P_FLOOR = 1e-12      # P is kept within [P_FLOOR, 1 - P_FLOOR]


def predicted_proportion(P):
    """P_bar[j] = mean over simulated participants of P[s, j]."""
    return np.mean(P, axis=0)


def squared_errors(P_bar, p_hat):
    """(P_bar[j] - p_hat[j])^2 for each pair."""
    return (np.asarray(P_bar) - np.asarray(p_hat)) ** 2


def mse(P_bar, p_hat):
    """MSE within one experiment = mean over its pairs of (P_bar[j] - p_hat[j])^2. Lower is better."""
    return float(np.mean(squared_errors(P_bar, p_hat)))


def mse_over_experiments(mse_per_experiment):
    """MSE over a set of experiments = mean of the per-experiment MSEs, so every experiment
    has the same weight. Only experiments with at least two participants are included."""
    return float(np.mean(mse_per_experiment))


def lml(P_chunks, K, c):
    """log L_i for each participant i (higher is better):

        L_i = (1/S) sum_s prod_j Binomial(c[i, j]; K[i, j], P[s, j])

    the Monte Carlo estimate of the integral over the model's parameter distribution,
    with S = all draws in P_chunks. The draws are shared by all participants.

    P_chunks  an iterable of (s, J) arrays: the S draws, in chunks of any size
    K, c      (n_participants, J); pairs a participant did not see have K = c = 0

    Computed on the log scale: for each draw,
        log p(c_i | theta_s) = sum_j log C(K, c) + c log P[s, j] + (K - c) log(1 - P[s, j]),
    then log L_i = logsumexp over s - log S, accumulated chunk by chunk.
    """
    K, c = np.asarray(K, dtype=float), np.asarray(c, dtype=float)
    log_binom = (gammaln(K + 1) - gammaln(c + 1) - gammaln(K - c + 1)).sum(axis=1)       # (n_participants,)
    chunk_sums, S = [], 0
    for P in P_chunks:
        P = np.clip(P, P_FLOOR, 1 - P_FLOOR)
        log_lik = np.log(P) @ c.T + np.log1p(-P) @ (K - c).T                          # (s, n_participants)
        chunk_sums.append(logsumexp(log_lik, axis=0))
        S += len(P)
    return log_binom + logsumexp(np.stack(chunk_sums), axis=0) - np.log(S)


def mean_lml(log_L):
    """LML over a set of participants = mean of log L_i, in nats. Higher is better."""
    return float(np.mean(log_L))

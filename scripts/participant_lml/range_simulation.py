"""Simulate and rescore the choice counts used for SI Table S4.

Each dataset consists of ten experiments. The original and matching scoring
ranges are applied to exactly the same choices. Run only in a trusted checkout
as replay.load_run supplies archived Python prediction functions.
"""

import hashlib
import random

import numpy as np
from scipy.special import expit, logsumexp

from . import recovery, replay
from .likelihood import count_loglik, log_coefficient
from .models import lapse, ttb_sign

REPLICATES = 10
# Original scoring ranges, followed by the changes used to simulate choices.
ORIGINAL = dict(beta=(0.1, 20.0), epsilon=(0.0, 0.5), weights=(0.0, 1.0))
CONDITIONS = {
    "B0": {},
    "beta_low": dict(beta=(0.1, 10.05)),
    "beta_high": dict(beta=(10.05, 20.0)),
    "beta_wide": dict(beta=(0.1, 40.0)),
    "eps_low": dict(epsilon=(0.0, 0.25)),
    "eps_high": dict(epsilon=(0.25, 0.5)),
    "eps_wide": dict(epsilon=(0.0, 1.0)),
    "joint_wide": dict(beta=(0.1, 40.0), epsilon=(0.0, 1.0)),
    "w_low": dict(weights=(0.0, 0.5)),
    "w_high": dict(weights=(0.5, 1.0)),
}


def study_runs():
    return {
        run: spec
        for run, spec in recovery.study_runs()
        if spec[0] in recovery.CANONICAL and spec[1] < 1
    }


def conditions(strategy):
    return [
        name
        for name, changes in CONDITIONS.items()
        if "weights" not in changes or strategy == "wadd_sampling"
    ]


def duplicate(spec):
    """The zero-noise Tallying runs each retained a copy of their generator."""
    return "pi_3" if spec[:2] == ("tallying_sampling", 0.0) else None


def seed(*parts):
    """Use the archived analysis's separate streams for parameters, choices and scores."""
    key = "|".join(map(str, parts))
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16)


def generator(spec, ex, condition, rng, size):
    """Probability of B for every draw and pair, including added action noise."""
    strategy, noise, _ = spec
    box = ORIGINAL | CONDITIONS[condition]
    beta = rng.uniform(*box["beta"], (size, 1))
    epsilon = rng.uniform(*box["epsilon"], (size, 1))
    a, b, v = ex["a"], ex["b"], ex["v"]
    if strategy == "ttb_sampling":
        diff = ttb_sign(a, b, v)
    elif strategy == "tallying_sampling":
        diff = (b > a).sum(axis=1) - (a > b).sum(axis=1)
    elif strategy == "wadd_sampling":
        weights = rng.uniform(*box["weights"], (size, len(v)))
        # As in count_loglik, guard against spurious BLAS flags and
        # check the product itself before it enters the choice rule.
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            diff = (weights * v) @ (b - a).T
        if not np.isfinite(diff).all():
            raise ValueError("Nonfinite WADD score difference")
    else:
        raise ValueError(f"Unknown strategy {strategy}")
    p = lapse(expit(beta * diff), epsilon)
    return (1 - noise) * p + noise / 2


def simulate(run, spec, ex, index):
    """Reuse uniform numbers across conditions within a replicate."""
    N = ex["N"]
    mask = np.arange(N.max()) < N[:, :, None]
    counts = {}
    for rep in range(REPLICATES):
        choices = np.random.default_rng(seed("B-choices", run, index, rep)).random(
            mask.shape
        )
        for condition in conditions(spec[0]):
            params = np.random.default_rng(seed("B-params", run, index, rep))
            p = generator(spec, ex, condition, params, len(N))
            counts[condition, rep] = ((choices < p[:, :, None]) & mask).sum(axis=2)
    return counts


def combine_batches(batches):
    """Return dataset totals and Monte Carlo variances for one experiment.

    Input axes are equal-size batches, datasets and participants. Delete the
    same batch for every participant in a dataset for the jackknife estimate.
    """
    batches = np.asarray(batches)
    n = len(batches)
    if n < 2 or batches.ndim != 3 or not np.isfinite(batches).all():
        raise ValueError("Expected at least two finite batches")
    totals = (logsumexp(batches, axis=0) - np.log(n)).sum(axis=1)
    omitted = np.array(
        [
            (logsumexp(np.delete(batches, k, axis=0), axis=0) - np.log(n - 1)).sum(
                axis=1
            )
            for k in range(n)
        ]
    )
    return totals, (n - 1) * omitted.var(axis=0)


def batch_plan(entry):
    # Sampling models use the reduced draw budgets of the sensitivity study.
    # The shared plan records their larger Table S3 budgets.
    if entry["method"] == "counts":
        return 8, 25_000
    if entry["method"] == "sampling":
        return 20, {20_000: 100, 2_000: 20}[entry["draws_per_set"]]
    raise ValueError("Table S4 only uses history-independent models")


def sample_batch(model, ex, counts, rng, size):
    """Share a model's internal random draws across simulated datasets."""
    joined = dict(ex, C=np.vstack(counts), N=np.tile(ex["N"], (len(counts), 1)))
    cols, ctx = model.draws(rng, size, ex)
    ll = np.stack(
        [replay.sampling(model, model.par(cols, ctx, i), joined) for i in range(size)]
    )
    return (logsumexp(ll, axis=0) - np.log(size)).reshape(len(counts), -1)


def count_batch(probabilities, ex, counts):
    # Process one dataset at a time to bound the memory used by large draw sets.
    return np.array(
        [logsumexp(count_loglik(C, ex["N"], probabilities), axis=1) for C in counts]
    ) - np.log(len(probabilities))


def experiment_scores(
    entry, model, spec, index, ex, counts, *, matching=None, preview=False
):
    """Score all conditions under one model or rescore the generator in one condition."""
    blocks, size = (1, 2) if preview else batch_plan(entry)
    fast = replay.VECTORIZED.get(entry["model_id"].split("+")[0])
    batches = []
    for draw_set in (0, 1):
        if matching is None:
            s = seed("B-score", entry["run"], entry["model_id"], index, draw_set)
        else:
            s = seed("B-oracle", entry["run"], matching, index, draw_set)
        rng = np.random.default_rng(s)
        if entry["method"] == "sampling":
            np.random.seed(s)
            random.seed(s)
        for _ in range(blocks):
            if matching is not None:
                p = generator(spec, ex, matching, rng, size)
            elif entry["method"] == "sampling":
                batches.append(sample_batch(model, ex, counts, rng, size))
                continue
            elif fast:
                p = (1 - model.noise) * fast(rng, size, ex) + model.noise / 2
            else:
                p = model.probabilities(rng, size, ex)
            batches.append(count_batch(p, ex, counts))
    coefficients = np.array([log_coefficient(C, ex["N"]) for C in counts])
    return combine_batches(np.asarray(batches) + coefficients)


def score_run(run, spec, plan, *, preview=False):
    """Sum LML and independent Monte Carlo variances over ten experiments."""
    theories, exps = replay.load_run(spec, plan)
    gt = next(m for m in plan if m["role"] == "gt")
    if twin := duplicate(spec):
        copy = replay.Model(theories[twin], 0.0)
        original = replay.Model(theories[gt["model"]], 0.0)
        for ex in exps:
            # Same parameter tree and same predictions on 500 shared draws.
            if copy.theory["parameters"] != original.theory[
                "parameters"
            ] or not np.allclose(
                copy.probabilities(np.random.default_rng(9), 500, ex),
                original.probabilities(np.random.default_rng(9), 500, ex),
                rtol=0,
                atol=1e-12,
            ):
                raise ValueError(f"Expected an equivalent Tallying model in {run}")

    variants = conditions(spec[0])
    simulated = [simulate(run, spec, ex, i) for i, ex in enumerate(exps)]
    rows = []
    # The alternatives keep their original scores in both columns.
    for entry, matching in [(m, None) for m in plan] + [(gt, v) for v in variants]:
        model = replay.Model(
            theories[entry["model"]], spec[1] if entry["role"] == "gt" else 0.0
        )
        keys = [key for key in simulated[0] if matching is None or key[0] == matching]
        totals = np.zeros(len(keys))
        variances = np.zeros(len(keys))
        for i, ex in enumerate(exps):
            counts = [simulated[i][k] for k in keys]
            ll, var = experiment_scores(
                entry, model, spec, i, ex, counts, matching=matching, preview=preview
            )
            totals += ll
            variances += var
        for (v, rep), total, se in zip(keys, totals, np.sqrt(variances), strict=True):
            rows.append(
                dict(
                    run=run,
                    condition=v,
                    replicate=rep,
                    model=entry["model"],
                    scoring="matching" if matching else "original",
                    total_lml=f"{total:.10f}",
                    mc_se=f"{se:.10f}",
                )
            )
    return rows

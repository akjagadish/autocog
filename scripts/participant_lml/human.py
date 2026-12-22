"""Studies 1 and 2. Recompute SI Table S5 and paired percentile intervals."""

import numpy as np

from scripts.eval_human import model_proportions_for_theory
from src.theory import Theory
from .data import STUDIES, experiments, theories, write_csv
from .likelihood import binomial
from .models import PREDICTORS

NAMES = {
    1: [
        "Take-the-Best",
        "WADD",
        "Probabilistic Heuristic Selection",
        "Non-linear Subjective Weighting",
        "Rank-Based Weighting with Exponential Decay",
        "Threshold-Gated Compensatory Model",
        "Probabilistic Strategy Mixture",
    ],
    2: [
        "Take-the-Best",
        "Tallying",
        "WADD",
        "Dynamic Strategy Selection",
        "Diminishing Returns WADD (first version)",
        "Satisficing WADD",
        "Diminishing Returns WADD",
    ],
}
# Seeds, selected finalist, other finalist. Model numbers are local to each study.
PAPER = {1: (1, 2, 4, 7), 2: (1, 2, 7, 6)}
COMPARISONS = {1: [(2, 4), (7, 4)], 2: [(6, 7)]}


def human_lml(exps, predict):
    blocks = []
    for i, ex in enumerate(exps):
        a, b = (binomial(ex, predict, 1000 * seed + 17 * i) for seed in (11, 12))
        blocks.append(np.logaddexp(a, b) - np.log(2))
    # The archived human scoring stage stored three decimals per person.
    # The study means and paired differences use those scores, before table rounding.
    return np.array([round(float(v), 3) for v in np.concatenate(blocks)])


def experiment_mse(ex, theory):
    pred = model_proportions_for_theory(
        theory,
        stimulus_pairs=ex["pairs"],
        validities=ex["v"].tolist(),
        rating_max=ex["rating_max"],
        n_subjects=200,
        base_seed=0,
    )
    observed = ex["C"].sum(axis=0) / ex["N"].sum(axis=0)
    return np.mean((np.array([pred[k] for k in ex["pairs"]]) - observed) ** 2)


def paired(study, scores, rng):
    n = len(next(iter(scores.values())))
    if any(len(v) != n for v in scores.values()):
        raise ValueError("Each model must score the same participants")
    idx = rng.integers(0, n, (10_000, n))
    for a, b in COMPARISONS[study]:
        diff = scores[a] - scores[b]
        lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
        yield dict(
            study=study,
            first=f"pi_{a}",
            second=f"pi_{b}",
            n=n,
            first_minus_second=diff.mean(),
            lower_95=lo,
            upper_95=hi,
        )


def score_study(study):
    folder = STUDIES[study]
    exps, moved = experiments(folder, study2=study == 2)
    n = sum(len(e["people"]) for e in exps)
    trials = sum(e["N"].sum() for e in exps)
    if (len(exps), n, trials, moved) != {
        1: (10, 247, 23712, 0),
        2: (10, 218, 20544, 33),
    }[study]:
        raise ValueError(
            f"Unexpected Study {study} inputs: {len(exps)}, {n}, {trials}, {moved}"
        )
    stored = theories(folder)
    scores = {}
    rows = []
    for number, predict in enumerate(PREDICTORS[study], 1):
        label = f"pi_{number}"
        vals = human_lml(exps, predict)
        scores[number] = vals
        name = NAMES[study][number - 1]
        row = dict(study=study, model=label, name=name, n=n, mean_lml=vals.mean())
        if number in PAPER[study]:
            model = Theory.model_validate(stored[label])
            mse = np.mean([experiment_mse(e, model) for e in exps])
            row["mean_mse"] = mse
        rows.append(row)
        print(
            f"Study {study} {label}: {vals.mean():.5f} nats per participant", flush=True
        )
    return rows, scores


def run(out):
    rng = np.random.default_rng(7)
    all_models, table, paired_rows = [], [], []
    for study in STUDIES:
        rows, scores = score_study(study)
        all_models.extend(
            {k: v for k, v in row.items() if k != "mean_mse"} for row in rows
        )
        for num, role in zip(
            PAPER[study],
            ["seed", "seed", "selected finalist", "other finalist"],
            strict=True,
        ):
            table.append(dict(**rows[num - 1], role=role))
        paired_rows.extend(paired(study, scores, rng))
    write_csv(out / "human_models.csv", all_models)
    write_csv(out / "table_s5.csv", table)
    write_csv(out / "paired_differences.csv", paired_rows)

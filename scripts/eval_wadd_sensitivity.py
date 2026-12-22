# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "pandas>=2", "pydantic>=2.7", "pyyaml>=6"]
# ///
"""Compare seed WADD, fixed-weight WADD and the selected Study 1 model.

Replay the archived predictors on the ten Study 1 experiments and on
Hilbig & Moshagen (2014), Experiment 1. No model is refitted.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import eval_hilbig, eval_human, eval_human_trajectory  # noqa: E402

RUN = ROOT / "results/human_decision_making_binary/ttb+wadd"


def load_models():
    seed = eval_human.resolve_base_theories(RUN)["pi_2"]
    selected = eval_human.resolve_surfaced_theories(RUN)["pi_4"]
    if seed.parameters.get("weights") != "[(0.0, 1.0)] * n_features":
        raise ValueError("Expected the Study 1 WADD seed with random cue multipliers")
    # The seed computes scores from validities * weights. Fix each multiplier
    # at one without drawing it, preserving the seed's beta and lapse ranges.
    fixed = seed.model_copy(
        update={"parameters": {**seed.parameters, "weights": "[1.0] * n_features"}}
    )
    return {"seed_wadd": seed, "stated_wadd": fixed, "selected": selected}


def datasets():
    files = eval_human_trajectory.gather_experiments(RUN / "observations/self_exp")
    for path in files:
        data = eval_human.load_human_choices(path)
        validities, rating_max = eval_human.extract_human_design(data)
        yield path.stem, eval_human.compute_human_proportions(data), validities, rating_max

    external = eval_hilbig.compute_human_proportions(eval_hilbig.load_human_choices())
    yield "external", external, eval_hilbig.HUMAN_VALIDITIES, eval_hilbig.HUMAN_RATING_MAX


def score_pairs(models):
    frames = []
    for experiment, observed, validities, rating_max in datasets():
        pairs = list(zip(observed.option_a, observed.option_b))
        frame = pd.DataFrame(
            {
                "experiment": experiment,
                "option_a": observed.option_a.map(json.dumps),
                "option_b": observed.option_b.map(json.dumps),
                "p_b_observed": observed.p_b_pooled,
            }
        )
        for label, model in models.items():
            predictions = eval_hilbig.model_proportions_for_theory(
                model,
                stimulus_pairs=pairs,
                validities=validities,
                rating_max=rating_max,
                n_subjects=200,
                base_seed=0,
            )
            frame[f"{label}_p_b"] = [predictions[pair] for pair in pairs]
        frames.append(frame)
    points = pd.concat(frames, ignore_index=True)
    external = points.experiment == "external"
    if external.sum() != 24 or (~external).sum() != 70:
        raise ValueError("Expected 70 Study 1 experiment–pair combinations and 24 external pairs")
    columns = ["p_b_observed", *(f"{label}_p_b" for label in models)]
    probabilities = points[columns].to_numpy()
    if not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Expected finite choice probabilities in [0, 1]")
    return points


def summarize(points, labels):
    """Give each Study 1 experiment equal weight and each external pair equal weight."""
    experiments, study_summary, external_summary = [], [], []
    for label in labels:
        within = []
        for experiment, group in points.groupby("experiment", sort=False):
            observed = group.p_b_observed.to_numpy()
            predicted = group[f"{label}_p_b"].to_numpy()
            _, mse, r = eval_human_trajectory.summarize_fit(predicted, observed)
            row = dict(experiment=experiment, model=label, pairs=len(group), mse=mse, pearson_r=r)
            experiments.append(row)
            if experiment == "external":
                errors = (predicted - observed) ** 2
                external_summary.append(
                    dict(
                        dataset="External, 24 pairs",
                        model=label,
                        mse=mse,
                        mse_sem=errors.std(ddof=1) / np.sqrt(len(errors)),
                        pearson_r=r,
                        sem_unit="pair",
                    )
                )
            else:
                within.append(row)
        study = pd.DataFrame(within)
        study_summary.append(
            dict(
                dataset="Study 1, 10 experiments",
                model=label,
                mse=study.mse.mean(),
                mse_sem=study.mse.sem(),
                pearson_r=study.pearson_r.mean(),
                sem_unit="experiment",
            )
        )
    return pd.DataFrame(experiments), pd.DataFrame(study_summary + external_summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "build/wadd_sensitivity")
    out = parser.parse_args(argv).out_dir
    models = load_models()
    points = score_pairs(models)
    experiments, summary = summarize(points, models)
    out.mkdir(parents=True, exist_ok=True)
    points.to_csv(out / "pair_probabilities.csv", index=False)
    experiments.to_csv(out / "experiments.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

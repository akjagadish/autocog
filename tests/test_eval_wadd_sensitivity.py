"""Checks for the post hoc Study 1 comparison with fixed cue weights."""

import math
import random

import numpy as np
import pandas as pd
import pytest

from scripts import eval_wadd_sensitivity as analysis


@pytest.fixture(autouse=True)
def preserve_random_state():
    state = random.getstate()
    yield
    random.setstate(state)


def test_fixed_wadd_uses_validities_directly_and_preserves_seed():
    models = analysis.load_models()
    seed, fixed = models["seed_wadd"], models["stated_wadd"]
    assert seed.parameters["weights"] == "[(0.0, 1.0)] * n_features"
    assert fixed.predict_source == seed.predict_source
    validities = [0.9, 0.8, 0.7, 0.6]
    context = {"validities": validities, "n_features": len(validities)}
    random.seed(0)
    rng = random.Random(0)
    for _ in range(3):
        params = fixed.sample_parameters(context)
        # The fixed version draws only inverse temperature and lapse for each person.
        beta, lapse = rng.uniform(0.1, 20), rng.uniform(0, 0.5)
        assert params["weights"] == [1.0] * len(validities)
        a, b = [0, 1, 0, 1], [1, 0, 1, 0]
        expected = (1 - lapse) / (1 + math.exp(-beta * (0.9 + 0.7 - 0.8 - 0.6))) + lapse / 2
        assert fixed.predict(params, np.array([a, b]), {})[1] == pytest.approx(expected)


def test_published_comparisons(tmp_path):
    analysis.main(["--out-dir", str(tmp_path)])
    summary = pd.read_csv(tmp_path / "summary.csv").set_index(["sem_unit", "model"])
    pairs = pd.read_csv(tmp_path / "pair_probabilities.csv")
    study = pairs[pairs.experiment != "external"]
    external = pairs[pairs.experiment == "external"]
    assert (len(study), study.experiment.nunique(), len(external)) == (70, 10, 24)
    assert len(summary) == 6
    for model, (study_mse, external_mse) in {
        "seed_wadd": (0.0381344606335, 0.0536728484339),
        "stated_wadd": (0.0639962923330, 0.0164773892430),
        "selected": (0.0096935507346, 0.0376858313976),
    }.items():
        errors = (study[f"{model}_p_b"] - study.p_b_observed) ** 2
        # Each experiment counts once, even when it has fewer option pairs.
        within = errors.groupby(study.experiment).mean()
        between = (external[f"{model}_p_b"] - external.p_b_observed) ** 2
        for unit, scores, expected in (
            ("experiment", within, study_mse),
            ("pair", between, external_mse),
        ):
            row = summary.loc[unit, model]
            assert row.mse == pytest.approx(expected, abs=1e-12)
            assert row.mse == pytest.approx(scores.mean(), abs=1e-12)
            assert row.mse_sem == pytest.approx(scores.sem(), abs=1e-12)

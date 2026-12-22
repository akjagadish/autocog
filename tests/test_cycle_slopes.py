"""Regression checks for the per-experiment cycle analysis."""

import numpy as np
import pandas as pd
import pytest

from scripts import stats


@pytest.fixture
def scores(monkeypatch):
    monkeypatch.setattr(stats, "ROWS", [])
    return pd.read_csv(stats.CS1 / "analysis/eval_run_self/per_experiment_summary_all.csv")


def test_study1_cycle_trend(scores):
    # Reference values from ten separate R lm fits followed by t.test.
    stats.experiment_slopes(scores, study="C. Study 1", line="273", src="test")
    mse, correlation = stats.ROWS
    assert mse["n"] == correlation["n"] == 10
    assert mse["value"] == "-0.01391, t(9)=-2.02, p=0.0745"
    assert correlation["value"] == "0.08587, t(9)=2.49, p=0.0342"


@pytest.mark.parametrize("fault", ["missing", "duplicate", "mse", "pearson_r", "missing_experiment"])
def test_invalid_study1_scores_fail_before_reporting(scores, fault):
    active = stats.nonseed_scores(scores)
    first = active.iloc[0].experiment
    pair = active[(active.experiment == first) & (active.cutoff_round == 2)]
    i, j = pair.index
    if fault == "missing":
        scores = scores.drop(i)
    elif fault == "duplicate":
        # Preserve the count but replace one model with a duplicate of the other.
        scores.loc[i] = scores.loc[j]
    elif fault in ("mse", "pearson_r"):
        scores.loc[i, fault] = np.inf
    else:
        scores = scores[scores.experiment != first]
    with pytest.raises(ValueError, match="Study 1"):
        stats.experiment_slopes(scores, study="C. Study 1", line="273", src="test")
    assert stats.ROWS == []

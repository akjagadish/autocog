"""Regression tests for the SI participant-level fit analyses."""

import csv

import numpy as np
import pytest

from scripts.participant_lml import data, human, likelihood, recovery, replay
from scripts.participant_lml.run import ARCHIVE


def read_rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def test_integrate_joint_likelihood_across_pairs_and_partial_batches():
    # Two B choices from one person. The third draw is in a smaller batch.
    p = iter([[0.1, 0.1], [0.9, 0.9], [0.2, 0.5]])
    ex = {"C": np.array([[1, 1]]), "N": np.array([[1, 1]])}
    result = likelihood.binomial(
        ex, lambda rng, n, e: [next(p) for _ in range(n)], 0, draws=3, chunk=2
    )
    np.testing.assert_allclose(result, np.log([(0.01 + 0.81 + 0.10) / 3]))


def test_counts_and_sequence_differ_by_the_binomial_coefficient():
    ex = {"C": np.array([[1], [0]]), "N": np.array([[2], [2]])}
    result = likelihood.binomial(ex, lambda rng, n, e: np.full((n, 1), 0.5), 0, draws=2)
    np.testing.assert_allclose(np.exp(result), [0.5, 0.25])
    np.testing.assert_allclose(
        np.exp(result - likelihood.log_coefficient(ex["C"], ex["N"])), [0.25, 0.25]
    )


def test_observed_experiment_assignments():
    for study, expected in [(1, (247, 23712, 0)), (2, (218, 20544, 33))]:
        exps, moved = data.experiments(data.STUDIES[study], study2=study == 2)
        assert len(exps) == 10
        assert (
            sum(len(e["people"]) for e in exps),
            sum(e["N"].sum() for e in exps),
            moved,
        ) == expected


def test_reassignment_requires_one_matching_design():
    pair = ((0,), (1,))
    with pytest.raises(ValueError, match="one matching"):
        data.assign_round([[pair], [pair]], [[[(pair, 0)]], []], match_design=True)


def test_bootstrap_preserves_within_person_pairing():
    shared = np.array([-20.0, 0.0, -10.0, -100.0])
    rows = list(
        human.paired(
            1, {2: shared + 2, 4: shared, 7: shared - 3}, np.random.default_rng(7)
        )
    )
    for row, expected in zip(rows, [2, -3], strict=True):
        assert (
            row["lower_95"] == row["first_minus_second"] == row["upper_95"] == expected
        )


@pytest.mark.parametrize("cached", [True, False])
def test_sequence_conditions_on_past_responses_only(cached):
    pair = ((0,), (1,))
    people = [[(pair, 1), (pair, 1)], [(pair, 0), (pair, 1)]]

    class Repeat:
        def probability(self, params, state, history):
            choices = history["response"]
            return (0.9 if choices[-1] else 0.1) if choices else 0.5

    np.testing.assert_allclose(
        np.exp(replay.sequence(Repeat(), {}, people, cached)), [0.45, 0.05]
    )


def test_recovery_summary_and_overlapping_roles(tmp_path):
    scores = read_rows(ARCHIVE / "recovery_scores.csv")
    recovery.report(scores, tmp_path)
    for name in ["table_s3.csv", "recovery_runs.csv"]:
        assert read_rows(tmp_path / name) == read_rows(ARCHIVE / name)
    rows = read_rows(tmp_path / "recovery_runs.csv")
    assert len(rows) == 75
    assert sum(r["scale"] == "sequence" for r in rows) == 8
    (tied,) = [r for r in rows if r["final_above_seeds"] == "0"]
    assert tied["run"] == "recovery-take_the_worst-0-1"
    assert tied["best_final"] == tied["best_seed"] == "pi_2"
    overall = read_rows(tmp_path / "table_s3.csv")[-1]
    assert overall["final_above_seeds"] == "74"
    assert overall["generator_minus_seed"] == "3.88"
    assert overall["generator_minus_final"] == "0.51"
    with pytest.raises(ValueError, match="Missing"):
        recovery.report(scores[1:], tmp_path)
    with pytest.raises(ValueError, match="Duplicate"):
        recovery.report(scores + scores[:1], tmp_path)


def test_replay_alternating_generator_from_trials():
    run = "recovery-alternating-0-1"
    plan = recovery.read_plan()[run]
    rows = replay.replay_run(dict(recovery.study_runs())[run], plan, limit=1)
    observed = next(r["mean_lml"] for r in rows if r["model"] == "GT alternating")
    # Only the first choice is uncertain under the generating rule.
    assert observed == pytest.approx(-np.log(2), abs=1e-6)


def test_reported_human_model_means_and_intervals():
    rows = read_rows(ARCHIVE / "table_s5.csv")
    assert [int(r["n"]) for r in rows] == [247] * 4 + [218] * 4
    assert [round(float(r["mean_lml"]), 2) for r in rows] == [
        -38.77,
        -15.07,
        -17.19,
        -17.12,
        -31.30,
        -32.00,
        -21.01,
        -20.99,
    ]
    intervals = read_rows(ARCHIVE / "paired_differences.csv")
    observed = [
        [float(r[k]) for k in ("first_minus_second", "lower_95", "upper_95")]
        for r in intervals
    ]
    np.testing.assert_allclose(
        observed,
        [[2.11, 1.40, 2.89], [0.06, -0.56, 0.73], [0.02, -0.72, 0.75]],
        atol=0.005,
        rtol=0,
    )

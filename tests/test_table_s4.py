"""Checks for the simulation, uncertainty calculation and two rankings of SI Table S4."""

import csv

import numpy as np
import pytest

from scripts.participant_lml import range_simulation as sim
from scripts.participant_lml import recovery, replay, table_s4


def read_rows(name):
    with (table_s4.ARCHIVE / name).open() as f:
        return list(csv.DictReader(f))


def test_strict_first_requires_both_thresholds():
    assert table_s4.rank((1, 0), (0, 0))[2] == 0
    assert table_s4.rank((10, 3), (0, 4)) == (10, 5, 0)
    assert table_s4.rank((10.01, 3), (0, 4))[2] == 1
    assert table_s4.rank((-11, 3), (0, 4))[2] == 0


def test_jackknife_drops_same_batch_for_each_person():
    # The two participants share a draw set. The two leave-one-out totals
    # are log(0.08) and log(0.18). Their full likelihood is 0.4 * 0.35.
    batches = np.log([[[0.2, 0.4]], [[0.6, 0.3]]])
    totals, var = sim.combine_batches(batches)
    np.testing.assert_allclose(totals, [np.log(0.4 * 0.35)])
    np.testing.assert_allclose(var, [(np.log(0.08) - np.log(0.18)) ** 2 / 4])
    with pytest.raises(ValueError):
        sim.combine_batches(batches[:1])


def test_generator_keeps_action_noise_separate_from_lapses():
    # For an identical replicate, added noise pulls probabilities toward 1/2.
    ex = dict(a=np.array([[1, 0]]), b=np.array([[0, 1]]), v=np.array([0.9, 0.6]))

    def predict(noise, condition):
        return sim.generator(
            ("ttb_sampling", noise, 1), ex, condition, np.random.default_rng(42), 100
        )

    p = predict(0, "eps_wide")
    np.testing.assert_allclose(predict(0.75, "eps_wide"), 0.25 * p + 0.375)
    assert np.all(p >= predict(0, "B0"))
    assert np.any(p > predict(0, "B0"))


def test_simulation_and_matching_score_from_archived_design():
    key = "recovery-wadd_sampling-0.5-2"
    spec = sim.study_runs()[key]
    plan = recovery.read_plan()[key]
    models, experiments = replay.load_run(spec, plan)
    ex = experiments[0]
    data = sim.simulate(key, spec, ex, 0)
    assert len(data) == 100
    assert all(np.all((0 <= c) & (c <= ex["N"])) for c in data.values())
    generator = next(m for m in plan if m["role"] == "gt")
    model = replay.Model(models[generator["model"]], spec[1])
    totals, variance = sim.experiment_scores(
        generator,
        model,
        spec,
        0,
        ex,
        [data["w_high", 0]],
        matching="w_high",
    )
    # Archived experiment-level estimates from two sets of 200,000 draws.
    np.testing.assert_allclose(totals, [-386.59598634760016], atol=1e-8, rtol=0)
    np.testing.assert_allclose(variance, [4.94858864320516e-05], atol=1e-10, rtol=0)
    assert not np.array_equal(data["w_high", 0], data["B0", 0])
    assert np.array_equal(
        data["w_high", 0], sim.simulate(key, spec, ex, 0)["w_high", 0]
    )


def test_detect_invalid_and_missing_scores():
    rows = read_rows("range_scores.csv")
    with pytest.raises(ValueError, match="Duplicate"):
        table_s4.compare(rows[:1] * 2)
    with pytest.raises(ValueError, match="Invalid score"):
        table_s4.compare([dict(rows[0], mc_se=-1)])
    with pytest.raises(ValueError, match="Missing"):
        table_s4.compare(rows[1:])


def test_all_s4_comparisons_and_tallying_duplicates():
    rows = table_s4.compare(read_rows("range_scores.csv"))
    assert len(rows) == 3900
    duplicates = [r for r in rows if r["excluded"]]
    assert {r["run"] for r in duplicates} == {
        f"recovery-tallying_sampling-0-{n}" for n in range(1, 6)
    }
    assert len(duplicates) == 400
    assert all(
        r["excluded"] == "pi_3" and r["best_alternative"] != "pi_3" for r in duplicates
    )
    table = list(table_s4.summarize(rows))
    assert [r["datasets"] for r in table] == [450] * 8 + [150] * 2
    assert [r["original_first"] for r in table] == [
        450,
        450,
        410,
        448,
        437,
        440,
        386,
        391,
        150,
        140,
    ]
    assert [r["matching_first"] for r in table] == [
        450,
        450,
        410,
        448,
        450,
        450,
        450,
        450,
        150,
        150,
    ]
    assert [{k: str(value) for k, value in row.items()} for row in table] == read_rows(
        "table_s4.csv"
    )

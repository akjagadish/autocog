"""Validation of Figure S5 against the archived predictors and run-level counts."""

import csv

import numpy as np
import pytest
import yaml

from scripts.figure_s5 import expectation, patterns, probe, run, score


def read(name):
    with (run.ARCHIVE / name).open() as f:
        return list(csv.DictReader(f))


def test_grid_and_ties():
    assert patterns.PAIRS.shape == (256, 2, 4)
    assert len(np.unique(patterns.V, axis=0)) == 72
    assert np.count_nonzero(np.all(patterns.DX == 0, axis=1)) == 16
    assert patterns.T.size == 18_432
    assert not patterns.signs(0.5 + 1e-12 * patterns.T).any()
    np.testing.assert_array_equal(patterns.signs(0.5 + 1e-7 * patterns.T), patterns.T)


@pytest.mark.parametrize("rule", patterns.RULES)
def test_reference_generators_match_their_own_rule(rule):
    path = (
        score.BASE.parents[1]
        / "theories/heuristic_decision_making"
        / f"{rule}_sampling.yaml"
    )
    d = yaml.safe_load(path.read_text())
    fn = score.predictor(rule, d["predict"])
    spec = d["parameters"]
    p = next(probe.draws(spec, score.SEEDS[0]))
    grid = probe.batch(fn, p, "validities" in spec)
    hits = patterns.classify(patterns.signs(grid))
    assert [name for name in patterns.RULES if hits[name]] == [rule]


def test_wadd_one_weight_vector_across_profiles():
    # One fixed profile admits a WADD representation of Take-the-Best.
    # The full set of cue permutations rules it out.
    assert patterns.fit(patterns.DESIGN[:256] / 100, patterns.T[0])[0]
    assert not patterns.classify(patterns.T)["wadd"]
    assert patterns.classify(patterns.W)["wadd"]
    assert not patterns.classify(np.zeros_like(patterns.T))["wadd"]
    bad = patterns.W.copy()
    bad[0, 0] = 1  # Identical options must tie.
    assert not patterns.classify(bad)["wadd"]


def test_simulation_can_reject_but_cannot_confirm():
    rows = list(patterns.witnesses())
    assert len(rows) == len(set(rows)) == 32
    width = patterns.radius(256, 50, 128)
    uncertain = patterns.disprove(rows, np.full(len(rows), 0.5), width)
    assert all(v is None for v in uncertain.values())
    opposite = [0.5 - 0.4 * patterns.T[r, j] for r, j in rows]
    assert patterns.disprove(rows, opposite, width)["ttb"] == 0


def test_model_manifest_and_batched_recurrence():
    tasks = {r["id"]: score.source(r) for r in score.candidates()}
    assert len(tasks) == 120
    key, code, spec = tasks["C076"]
    fn = score.predictor(key, code)
    p = next(probe.draws(spec, score.SEEDS[0]))
    grid = expectation.recurrence(p)
    cells = [(i, (31 * i + 3) % 256) for i in range(72)]
    direct = [
        fn(
            dict(p, validities=patterns.V[r]),
            patterns.PAIRS[j].copy(),
            {"response": []},
        )
        for r, j in cells
    ]
    np.testing.assert_allclose(
        probe.probability(direct, len(cells)),
        [grid[r, j] for r, j in cells],
        rtol=0,
        atol=1e-14,
    )
    with pytest.raises(ValueError, match="Model changed"):
        score.source(dict(score.candidates()[0], sha256="changed"))


def test_assigned_rule_and_run_counts():
    data = read("finalists.csv")
    runs, summary = run.aggregate(data)
    assert len(runs) == 60
    assert sum(row["first_match"] and row["second_match"] for row in runs) > 0
    assert [r["matches"] for r in summary] == [
        5,
        5,
        2,
        12,
        4,
        3,
        2,
        9,
        3,
        3,
        1,
        7,
        0,
        1,
        1,
        2,
    ]
    for rows, name in [(runs, "runs.csv"), (summary, "summary.csv")]:
        assert [{k: str(v) for k, v in row.items()} for row in rows] == read(name)
    # The two unresolved WADD screens were assigned Take-the-Best.
    assert {row["id"] for row in data if row["wadd"] == "?"} == {"C026", "C100"}
    by_id = {r["id"]: r for r in data}
    matched = [
        by_id[x["id"]]
        for x in score.candidates()
        if x["rule"] == "wadd"
        and float(x["noise"]) < 1
        and by_id[x["id"]]["wadd"] == "1"
    ]
    assert len(matched) == 5 and all(row["distinct_patterns"] == "1" for row in matched)


def test_incomplete_classifications_fail():
    rows = read("finalists.csv")
    with pytest.raises(ValueError, match="120 finalists"):
        run.aggregate(rows[:-1])
    with pytest.raises(ValueError, match="120 finalists"):
        run.aggregate(rows[:-1] + rows[:1])
    first = score.candidates()[0]
    next(r for r in rows if r["id"] == first["id"])[first["rule"]] = "?"
    with pytest.raises(ValueError, match="Unresolved assigned rule"):
        run.aggregate(rows)


def test_draw_panel(tmp_path):
    pytest.importorskip("reportlab")
    from scripts.figure_s5.plot import plot

    out = tmp_path / "FigureS5.pdf"
    plot(out, read("summary.csv"))
    assert out.read_bytes().startswith(b"%PDF")

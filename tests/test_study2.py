"""Regression checks for the archived cardinal discovery run (Figure 5)."""

import csv
import json
import shutil
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import pytest

from scripts import eval_hilbig, eval_human, eval_human_trajectory, eval_run_self, stats, study2
from scripts import plot_human_dataset_figures as figures


def _write_trials(path, subjects):
    rows = [
        dict(subject_id=subject, option_a_ratings=[a], option_b_ratings=[b], response=1)
        for subject, a, b, n in subjects for _ in range(n)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _design(a, b):
    return dict(trial_a_ratings=[[a]], trial_b_ratings=[[b]])


def test_file_local_ids_do_not_merge_after_regrouping(tmp_path):
    files = [tmp_path / name for name in ("a", "b")]
    _write_trials(files[0], [(1, 1, 2, 96)])
    _write_trials(files[1], [(1, 1, 2, 96), (2, 3, 4, 96)])
    first, second = study2.regroup_round([_design(1, 2), _design(3, 4)], files)
    assert sorted(Counter(t["subject_id"] for t in first).values()) == [96, 96]
    assert len(second) == 96


@pytest.mark.parametrize("a,b,n,other", [
    (2, 1, 96, (3, 4)),  # reversed A/B
    (1, 2, 95, (3, 4)),  # incomplete
    (1, 2, 96, (1, 2)),  # ambiguous
])
def test_invalid_session_fails_closed(tmp_path, a, b, n, other):
    files = [tmp_path / name for name in ("a", "b")]
    _write_trials(files[0], [(0, a, b, n)])
    _write_trials(files[1], [(1, 3, 4, 96)])
    with pytest.raises(ValueError, match="session matches"):
        study2.regroup_round([_design(1, 2), _design(*other)], files)


def _raw_sessions(path):
    sessions = defaultdict(list)
    for line in path.read_text().splitlines():
        row = json.loads(line)
        sessions[int(row["subject_id"])].append((
            tuple(row["option_a_ratings"]), tuple(row["option_b_ratings"]), row["response"],
        ))
    return sessions


def _array(s, cast=int):
    return tuple(map(cast, s.strip("[]").split()))


def test_regrouping_matches_original_slots_and_preserves_every_choice(tmp_path):
    """The independent reference uses only recruitment slots, never pair matching."""
    paths = eval_run_self.prepare_experiments(study2.RUN, tmp_path)
    obs = study2.RUN / "observations"
    rounds = json.loads((obs / "state.json").read_text())["rounds"]
    expected, exported = defaultdict(Counter), {}
    original_moves, remaining_moves = Counter(), Counter()
    for i, path in enumerate(paths):
        cycle, side = divmod(i, 2)
        base = obs / "data" / path.stem
        with base.with_name(base.name + "_participants.csv").open() as f:
            slots = {int(r["subject_id"]): int(r["slot_key"]) for r in csv.DictReader(f)}
        # Cycle 2's participant index refers to the pre-regrouping files.
        original = base.with_name(base.name + ("_og.jsonl" if cycle == 1 else ".jsonl"))
        for subject, trials in _raw_sessions(original).items():
            assigned = slots[subject] // 25
            original_moves[cycle] += assigned != side
            expected[2 * cycle + assigned][tuple(sorted(trials))] += 1

        design = rounds[cycle]["observations"][side]["experiment"]
        sessions = defaultdict(list)
        with path.open() as f:
            for row in csv.DictReader(f):
                assert _array(row["validities"], float) == tuple(design["validities"])
                sessions[row["participant"]].append((
                    _array(row["stimulus_0"]), _array(row["stimulus_1"]), int(row["choice"]),
                ))
        actual = Counter(tuple(sorted(trials)) for trials in sessions.values())
        exported[i] = actual
        current = Counter(tuple(sorted(t)) for t in _raw_sessions(base.with_suffix(".jsonl")).values())
        remaining_moves[cycle] += (current - actual).total()

    assert exported == expected
    assert [original_moves[c] for c in range(5)] == [0, 12, 11, 10, 12]
    assert [remaining_moves[c] for c in range(5)] == [0, 0, 11, 10, 12]
    assert sum(s.total() for s in expected.values()) == 218
    assert sum(len(t) * n for s in expected.values() for t, n in s.items()) == 20544


def test_final_models_match_figure_and_saved_tables(tmp_path):
    paths = study2.prepare(tmp_path)
    out = study2.RUN / "analysis" / "eval_run_self"
    saved = pd.read_csv(out / "per_experiment_summary_all.csv")
    for role, theories in (
        ("seed", eval_human.resolve_base_theories(study2.RUN)),
        ("surfaced", eval_human.resolve_surfaced_theories(study2.RUN, round_idx=4)),
    ):
        rows, points = eval_human_trajectory.eval_cutoff(
            5, theories, role, paths, n_subjects=200, seed=0, target="p_b_pooled",
        )
        scores = pd.DataFrame(rows)
        final = saved[(saved.cutoff_round == 5) & (saved.role == role)]
        keys = ["model", "experiment"]
        pd.testing.assert_frame_equal(scores.set_index(keys).sort_index(),
                                      final.set_index(keys).sort_index(), atol=1e-12, rtol=0)
        if role == "surfaced":
            mse = scores.groupby("model").mse.mean()
            assert mse["pi_7"] == pytest.approx(0.01551495019)
            assert mse["pi_6"] == pytest.approx(0.01651576597)
            for model, count in (("pi_7", 10), ("pi_6", 39)):
                p = [row["p_b_model"] for row in points if row["model"] == model]
                assert len(p) == 84
                assert sum(0.45 <= value <= 0.55 for value in p) == count


def test_paired_tests_use_experiments(monkeypatch):
    monkeypatch.setattr(stats, "ROWS", [])
    data = study2.RUN / "analysis" / "eval_run_self" / "per_experiment_summary_all.csv"
    stats.study2_comparisons(pd.read_csv(data))
    assert all(row["n"] == 10 for row in stats.ROWS)
    values = {row["quantity"]: row["value"] for row in stats.ROWS}
    assert "t(9)=-10.17" in values["MSE, finalists minus seeds"]
    assert "p=0.847" in values["MSE, DR minus Satisficing"]
    assert "p=0.262" in values["Pearson r, DR minus Satisficing"]
    assert "p=0.0193" in values["Mean within-experiment MSE slope"]
    assert "p=0.0288" in values["Mean within-experiment Pearson r slope"]


def test_correlation_denominators():
    result = study2.RUN / "analysis/eval_run_self"
    scores = pd.read_csv(result / "per_experiment_summary_all.csv")
    traj = eval_human_trajectory.aggregate_trajectory(scores)
    final = traj[(traj.cutoff_round == 5) & (traj.metric == "pearson_r")]
    assert final.set_index("model").n_experiments.to_dict() == {
        "pi_1": 7, "pi_2": 9, "pi_6": 10, "pi_7": 10,
    }


def test_constant_probabilities_have_no_correlation():
    _, _, r = eval_human.summarize_fit(np.full(7, 0.1), np.arange(7))
    assert np.isnan(r)


def test_default_human_evaluations_rebuild_inputs(monkeypatch, tmp_path):
    paths = [tmp_path / f"{i}.txt" for i in range(10)]
    monkeypatch.setattr(study2, "prepare", lambda: paths)
    assert eval_human._gather_human_paths(eval_human.HUMAN_DATA_DEFAULT) == paths
    assert eval_human_trajectory.gather_experiments(eval_human.HUMAN_DATA_DEFAULT) == paths


def test_discovery_refresh_skips_external_data(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(eval_run_self, "main", calls.append)
    monkeypatch.setattr(eval_hilbig, "main", lambda _: pytest.fail("Hilbig refresh"))
    monkeypatch.setattr(figures, "build_name_map", lambda _: pytest.fail("Hilbig step"))
    figures.build_figures("cardinal", study2.RUN, tmp_path, refresh=True, discovery_only=True)
    assert len(calls) == 1 and calls[0][calls[0].index("--which") + 1] == "both"
    assert {p.stem for p in tmp_path.glob("*.png")} == {
        "mse_over_cycles", "pearson_r_over_cycles",
        "calibration_final_pi_6", "calibration_final_pi_7",
    }


def test_binary_run_retains_its_original_conversion(tmp_path):
    binary = study2.RUN.parents[1] / "human_decision_making_binary" / "ttb+wadd"
    paths = eval_run_self.prepare_experiments(binary, tmp_path)
    assert len(paths) == 10
    for path in paths:
        assert path.read_text() == (binary / "observations" / "self_exp" / path.name).read_text()


@pytest.fixture
def copied_run(tmp_path):
    run = tmp_path / "renamed"
    obs = run / "observations"
    (obs / "data").mkdir(parents=True)
    shutil.copy(study2.RUN / "observations/state.json", obs)
    for path in (study2.RUN / "observations/data").glob("round_???_obs_??.jsonl"):
        shutil.copy(path, obs / "data")
    return run


@pytest.mark.parametrize("with_metadata", [True, False])
def test_copied_run_uses_its_own_observations(copied_run, with_metadata):
    if with_metadata:
        shutil.copy(study2.RUN / "run_meta.json", copied_run)
    paths = eval_run_self.prepare_experiments(copied_run)
    assert len(paths) == 10 and all(p.is_relative_to(copied_run / "analysis/.cache") for p in paths)
    dfs = [eval_human.load_human_choices(p) for p in paths]
    assert sum(map(len, dfs)) == 20544
    assert sum(len(eval_human.compute_human_proportions(d)) for d in dfs) == 84
    # A bad response in this copy cannot silently fall back to the original.
    path = copied_run / "observations/data/round_000_obs_00.jsonl"
    path.write_text("\n".join(path.read_text().splitlines()[1:]))
    with pytest.raises(ValueError, match="session matches"):
        eval_run_self.prepare_experiments(copied_run)


def test_run_id_with_changed_design_fails_closed(copied_run):
    shutil.copy(study2.RUN / "run_meta.json", copied_run)
    path = copied_run / "observations/state.json"
    data = json.loads(path.read_text())
    data["rounds"][0]["observations"][0]["experiment"]["validities"][0] = 0.123
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="designs disagree"):
        eval_run_self.prepare_experiments(copied_run)


@pytest.mark.parametrize("folder", ["observations/self_exp", "prolific_exp"])
def test_archive_destinations_are_protected(copied_run, folder):
    dest = copied_run / folder
    dest.mkdir()
    original = dest / "round_004_obs_01.txt"
    original.write_text("historical")
    link = copied_run / "alias"
    link.symlink_to(dest, target_is_directory=True)
    for target in (dest, link):
        with pytest.raises(ValueError, match="historical"):
            eval_run_self.prepare_experiments(copied_run, target)
    out = copied_run / "exports"
    out.mkdir()
    (out / original.name).symlink_to(original)
    with pytest.raises(ValueError, match="linked export"):
        eval_run_self.prepare_experiments(copied_run, out)
    assert original.read_text() == "historical"
    assert list(dest.iterdir()) == [original]
    assert len(list(out.iterdir())) == 1


@pytest.mark.parametrize("n_skip,strict,expected", [
    (10, False, 1), (10, True, 1), (1, True, 1), (1, False, 0), (0, True, 0),
])
def test_skipped_datasets_propagate_failure(monkeypatch, tmp_path, n_skip, strict, expected):
    paths = [tmp_path / f"{i}.txt" for i in range(10)]
    monkeypatch.setattr(eval_human, "_gather_human_paths", lambda _: paths)

    def simulate(path, *args, **kwargs):
        if int(path.stem) < n_skip:
            raise ValueError("synthetic design mismatch")

    monkeypatch.setattr(eval_human, "_eval_one", simulate)
    args = ["--run-dir", str(study2.RUN), "--human-data", str(tmp_path),
            "--out", str(tmp_path / "test")]
    if strict:
        args.extend(["--require-datasets", "10"])
    assert eval_human.main(args) == expected


def test_plot_rejects_incomplete_temporary_evaluation(tmp_path):
    base = study2.RUN / "analysis/eval_run_self"
    shutil.copy(base / "trajectory_all.csv", tmp_path)
    df = pd.read_csv(base / "calibration_points_all.csv")
    df.iloc[1:].to_csv(tmp_path / "calibration_points_all.csv", index=False)
    with pytest.raises(ValueError, match="Incomplete Study 2"):
        figures.build_figures("cardinal", study2.RUN, tmp_path / "figures",
                              evaluation_dir=tmp_path, discovery_only=True)
    assert not list(tmp_path.rglob("*.png"))

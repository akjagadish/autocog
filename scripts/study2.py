"""Reconstruct the archived cardinal run for evaluation only (Figure 5C–F)."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.jsonl_to_hilbig_exp import read_trials, write_experiment  # noqa: E402

RUN = _REPO_ROOT / "results" / "human_decision_making_cardinal" / "ttb+tallying"
# Both historical text exports are retained as records of the original analysis.
EXPERIMENTS = RUN / "analysis" / ".cache" / "study2"
RUN_ID = "hdm_full_prolific_run"


def _designs(run_dir: Path) -> list:
    rounds = json.loads((run_dir / "observations/state.json").read_text())["rounds"]
    # Ignore prose, timestamps and other metadata that can change in a copy.
    keys = ("trial_a_ratings", "trial_b_ratings", "validities", "rating_max")
    return [[tuple(o["experiment"].get(k) for k in keys) for o in r["observations"]]
            for r in rounds]


def is_archive(run_dir: Path) -> bool:
    """Recognize the archived run even when only observations/ was copied."""
    if run_dir.resolve() == RUN:
        return True
    meta = run_dir / "run_meta.json"
    run_id = json.loads(meta.read_text()).get("run_id") if meta.is_file() else None
    if run_id and run_id != RUN_ID:
        return False
    if not (run_dir / "observations/state.json").is_file():
        if run_id == RUN_ID:
            raise ValueError("Missing Study 2 design state")
        return False
    matches = _designs(run_dir) == _designs(RUN)
    if run_id == RUN_ID and not matches:
        raise ValueError("Study 2 run ID and saved designs disagree")
    return matches


def check_destination(run_dir: Path, out_dir: Path) -> None:
    """Check every destination before opening any file for writing."""
    protected = {(root / sub).resolve() for root in (RUN, run_dir)
                 for sub in ("observations/self_exp", "prolific_exp")}
    if out_dir.resolve() in protected:
        raise ValueError("Cannot overwrite historical Study 2 exports")
    for path in out_dir.glob("round_*_obs_*.txt"):
        if path.is_symlink() or path.stat().st_nlink > 1:
            raise ValueError(f"Refusing to overwrite linked export {path.name}")


def regroup_round(designs: list[dict], files: list[Path]) -> list[list[dict]]:
    """Match each complete session to exactly one of the two designs in its cycle."""
    if len(designs) != 2 or len(files) != 2:
        raise ValueError("Expected two Study 2 experiments per cycle")
    expected = []
    for design in designs:
        pairs = list(zip(map(tuple, design["trial_a_ratings"]),
                         map(tuple, design["trial_b_ratings"]), strict=True))
        if not pairs or len(set(pairs)) != len(pairs):
            raise ValueError("Expected distinct ordered option pairs in each design")
        # The experiment repeated every pair equally often, up to a 96-trial budget.
        expected.append(Counter({pair: 96 // len(pairs) for pair in pairs}))

    grouped = [[], []]
    next_id = 0
    for path in files:
        # The same subject_id can occur in both files. Never merge those sessions.
        sessions = defaultdict(list)
        for row in read_trials(path):
            sessions[int(row["subject_id"])].append(row)
        for trials in sessions.values():
            seen = Counter((tuple(t["option_a_ratings"]), tuple(t["option_b_ratings"]))
                           for t in trials)
            matches = [i for i, pairs in enumerate(expected) if seen == pairs]
            if len(matches) != 1:
                raise ValueError(f"{path.name}: session matches {len(matches)} designs")
            if any(t["response"] not in (0, 1) for t in trials):
                raise ValueError(f"{path.name}: expected binary responses")
            grouped[matches[0]].extend(dict(t, subject_id=next_id) for t in trials)
            next_id += 1
    if not all(grouped):
        raise ValueError(f"{files[0].name}: an experiment has no matching sessions")
    return grouped


def prepare(out_dir: Path | None = None, *, run_dir: Path = RUN) -> list[Path]:
    """Build fresh, local text inputs from the retained trials and matched validities."""
    out_dir = out_dir or run_dir / "analysis/.cache/study2"
    check_destination(run_dir, out_dir)
    obs = run_dir / "observations"
    rounds = json.loads((obs / "state.json").read_text())["rounds"]
    exports = []
    for n, rnd in enumerate(rounds):
        designs = [item["experiment"] for item in rnd["observations"]]
        # Cycle 2 is already regrouped. Its *_og backups must never be counted twice.
        files = [obs / "data" / f"round_{n:03d}_obs_{m:02d}.jsonl" for m in range(2)]
        grouped = regroup_round(designs, files)
        for path, design, trials in zip(files, designs, grouped, strict=True):
            exports.append((out_dir / (path.stem + ".txt"), trials, design["validities"]))

    counts = [len({t["subject_id"] for t in trials}) for _, trials, _ in exports]
    if counts != [25, 24, 24, 25, 24, 18, 22, 17, 24, 15]:
        raise ValueError(f"Unexpected Study 2 session counts: {counts}")
    for path, trials, validities in exports:
        write_experiment(trials, path, validities)
    return [path for path, _, _ in exports]

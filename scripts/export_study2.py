"""Export the corrected Figure 5C–F choices and a session-level correction log.

From the repository root, run python -m scripts.export_study2.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from scripts import study2
from scripts.jsonl_to_hilbig_exp import read_trials

DEST = study2.RUN / "analysis" / "corrected"
TRIAL_FIELDS = ("session", "cycle", "experiment", "trial", "option_a", "option_b",
                "validities", "rating_max", "choice")
LOG_FIELDS = ("session", "cycle", "original_experiment", "corrected_experiment",
              "trials", "correction_stage")


def _sessions(rows):
    """Keep trial order. Source subject numbers are local to a single file."""
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["subject_id"]].append((
            tuple(row["option_a_ratings"]), tuple(row["option_b_ratings"]), row["response"]
        ))
    return [tuple(trials) for trials in grouped.values()]


def _locations(files):
    # Join the two archive versions by the complete sequence, never by subject ID.
    locations = {}
    for side, path in enumerate(files):
        for history in _sessions(read_trials(path)):
            if history in locations:
                raise ValueError(f"Ambiguous session history in {path.name}")
            locations[history] = side
    return locations


def _vector(values):
    return json.dumps(values, separators=(",", ":"), allow_nan=False)


def export(out_dir: Path = DEST) -> None:
    obs = study2.RUN / "observations"
    rounds = json.loads((obs / "state.json").read_text())["rounds"]
    trials, moves = [], []
    session = 0
    for cycle, rnd in enumerate(rounds, start=1):
        designs = [o["experiment"] for o in rnd["observations"]]
        names = [f"round_{cycle - 1:03}_obs_{side:02}" for side in range(2)]
        files = [obs / "data" / f"{name}.jsonl" for name in names]
        current = _locations(files)
        # Cycle 2 was corrected before the archived evaluation. Its backups
        # provide the initial assignments only, never additional data rows.
        original = (_locations([p.with_stem(p.stem + "_og") for p in files])
                    if cycle == 2 else current.copy())
        matched = study2.regroup_round(designs, files)
        for side, rows in enumerate(matched):
            design = designs[side]
            validities = _vector(design["validities"])
            # Assign stable export-only numbers independent of recruitment order.
            for history in sorted(_sessions(rows)):
                session += 1
                before, archived = original.pop(history), current.pop(history)
                if before != side:
                    stage = "archive" if archived == side else "evaluation"
                    moves.append((session, cycle, names[before], names[side], len(history), stage))
                for number, (a, b, choice) in enumerate(history, start=1):
                    trials.append((session, cycle, names[side], number, _vector(a), _vector(b),
                                   validities, design["rating_max"], choice))
        if original or current:
            raise ValueError(f"Unmatched sessions in cycle {cycle}")

    if (session, len(trials), len(moves)) != (218, 20544, 45):
        raise ValueError("Unexpected Study 2 session, trial or correction count")
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, header, data in (("trials.csv", TRIAL_FIELDS, trials),
                               ("correction_log.csv", LOG_FIELDS, moves)):
        with (out_dir / name).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header)
            writer.writerows(data)


if __name__ == "__main__":
    export()

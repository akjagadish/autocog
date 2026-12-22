# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "scipy>=1.11", "pandas>=2", "pydantic>=2.7", "pyyaml>=6"]
# ///
"""Reproduce the participant-level LML analyses for SI Tables S3 and S5."""

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.participant_lml import human, recovery, replay
from scripts.participant_lml.data import ROOT, write_csv

ARCHIVE = ROOT / "results/participant_lml"


def rescore(task):
    key, spec, plan, limit, directory = task
    print(f"Scoring {key}", flush=True)
    rows = replay.replay_run(spec, plan, limit)
    write_csv(directory / f"{key}.csv", rows)
    return rows


def run_recovery(args):
    out = args.out_dir
    if not args.replay:
        with (ARCHIVE / "recovery_scores.csv").open() as f:
            recovery.report(csv.DictReader(f), out)
        return

    plan = recovery.read_plan()
    preview = args.draws_per_set is not None
    folder = out / ("preview" if preview else "replay")
    tasks = [
        (key, spec, plan[key], args.draws_per_set, folder)
        for key, spec in recovery.study_runs()
        if args.run in (None, key)
    ]
    if args.jobs == 1:
        runs = [rescore(t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            runs = list(pool.map(rescore, tasks))
    if preview or args.run:
        print(f"Wrote individual runs to {folder}. No pooled table generated.")
        return
    scores = [row for run in runs for row in run]
    write_csv(out / "recovery_scores.csv", scores)
    recovery.report(scores, out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analysis", choices=("all", "human", "recovery"), default="all")
    p.add_argument("--out-dir", type=Path, default=ROOT / "build/participant_lml")
    p.add_argument(
        "--replay",
        action="store_true",
        help="Rescore simulated trials instead of using saved model means (slow).",
    )
    p.add_argument(
        "--run", help="With --replay, score one run ID from recovery_plan.csv."
    )
    p.add_argument(
        "--draws-per-set",
        type=int,
        help="With --replay, cap the draws for a quick test. Writes preview files only for recovery.",
    )
    p.add_argument(
        "--jobs", type=int, default=1, help="Number of parallel workers for --replay."
    )
    args = p.parse_args()
    if args.replay and args.analysis == "human":
        p.error("--replay requires a recovery analysis")
    if not args.replay and (
        args.run or args.draws_per_set is not None or args.jobs != 1
    ):
        p.error("--run, --draws-per-set and --jobs require --replay")
    if args.run is not None and args.run not in dict(recovery.study_runs()):
        p.error("Unknown run. See recovery_plan.csv for available IDs.")
    if args.jobs < 1 or (args.draws_per_set is not None and args.draws_per_set < 1):
        p.error("Draw counts and worker counts must be positive")
    if args.out_dir.resolve() == ARCHIVE.resolve():
        p.error("Choose an output directory separate from the published results")
    if args.analysis in ("all", "human"):
        human.run(args.out_dir)
    if args.analysis in ("all", "recovery"):
        run_recovery(args)
    print(f"Output directory: {args.out_dir}")


if __name__ == "__main__":
    main()

# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "scipy>=1.11", "pyyaml>=6"]
# ///
"""Reproduce SI Table S4 from aggregate scores or simulate the choices again."""

import argparse
import csv
import math
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.participant_lml import range_simulation as sim
from scripts.participant_lml.data import ROOT, write_csv
from scripts.participant_lml.recovery import read_plan

ARCHIVE = ROOT / "results/participant_lml"
LABELS = {
    "B0": "Original ranges",
    "beta_low": "Inverse temperature [0.1, 10.05]",
    "beta_high": "Inverse temperature [10.05, 20]",
    "beta_wide": "Inverse temperature [0.1, 40]",
    "eps_low": "Lapse probability [0, 0.25]",
    "eps_high": "Lapse probability [0.25, 0.5]",
    "eps_wide": "Lapse probability [0, 1]",
    "joint_wide": "Inverse temperature [0.1, 40] and lapse probability [0, 1]",
    "w_low": "WADD cue weights [0, 0.5]",
    "w_high": "WADD cue weights [0.5, 1]",
}


def rank(generator, alternative):
    """A strict lead must exceed one nat and twice the Monte Carlo SE."""
    gap = generator[0] - alternative[0]
    se = math.hypot(generator[1], alternative[1])
    return gap, se, int(gap > max(1.0, 2 * se))


def compare(rows):
    datasets = defaultdict(dict)
    for row in rows:
        key = (row["run"], row["condition"], int(row["replicate"]))
        model = (row["model"], row["scoring"])
        ll, se = float(row["total_lml"]), float(row["mc_se"])
        if not (math.isfinite(ll) and math.isfinite(se) and se >= 0):
            raise ValueError(f"Invalid score for {key} {model}")
        if model in datasets[key]:
            raise ValueError(f"Duplicate score for {key} {model}")
        datasets[key][model] = (ll, se)

    plan = read_plan()
    comparisons = []
    for run, spec in sim.study_runs().items():
        gt = next(m["model"] for m in plan[run] if m["role"] == "gt")
        excluded = sim.duplicate(spec)
        expected = {(m["model"], "original") for m in plan[run]} | {(gt, "matching")}
        alternatives = [
            m["model"] for m in plan[run] if m["model"] not in (gt, excluded)
        ]
        for v in sim.conditions(spec[0]):
            for rep in range(sim.REPLICATES):
                key = (run, v, rep)
                scores = datasets.pop(key, {})
                if scores.keys() != expected:
                    raise ValueError(f"Missing or unexpected models for {key}")
                best = max(alternatives, key=lambda label: scores[label, "original"][0])
                result = dict(
                    run=run,
                    condition=v,
                    replicate=rep,
                    excluded=excluded or "",
                    best_alternative=best,
                )
                for mode in ("original", "matching"):
                    gap, se, first = rank(scores[gt, mode], scores[best, "original"])
                    result[mode + "_gap"] = gap
                    result[mode + "_gap_se"] = se
                    result[mode + "_first"] = first
                comparisons.append(result)
    if datasets:
        raise ValueError(f"Unexpected dataset {next(iter(datasets))}")
    return comparisons


def summarize(comparisons):
    for v in sim.CONDITIONS:
        rows = [r for r in comparisons if r["condition"] == v]
        yield dict(
            condition=v,
            simulated_ranges=LABELS[v],
            datasets=len(rows),
            original_first=sum(r["original_first"] for r in rows),
            matching_first=sum(r["matching_first"] for r in rows),
        )


def rescore(task):
    run, spec, plan, folder, preview = task
    print(f"Scoring {run}", flush=True)
    scores = sim.score_run(run, spec, plan, preview=preview)
    write_csv(folder / f"{run}.csv", scores)
    return scores


def replay(args):
    plan = read_plan()
    folder = args.out_dir / ("range_preview" if args.preview else "range_replay")
    tasks = [
        (key, spec, plan[key], folder, args.preview)
        for key, spec in sim.study_runs().items()
        if args.run is None or args.run == key
    ]
    if args.jobs == 1:
        results = list(map(rescore, tasks))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            results = list(pool.map(rescore, tasks))
    if args.preview or args.run:
        print(f"Individual runs saved in {folder}. No pooled table generated.")
        return None
    return [row for run in results for row in run]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "build/participant_lml")
    parser.add_argument(
        "--replay", action="store_true", help="Simulate and score all 45 runs (slow)."
    )
    parser.add_argument("--run", help="With --replay, process a single run ID.")
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Test --replay with two draws per set and skip the summary.",
    )
    parser.add_argument(
        "--jobs", type=int, default=1, help="Parallel workers for --replay."
    )
    args = parser.parse_args()
    if args.out_dir.resolve() == ARCHIVE.resolve():
        parser.error("Choose a directory separate from the archived scores")
    if not args.replay and (args.run is not None or args.preview or args.jobs != 1):
        parser.error("--run, --preview and --jobs require --replay")
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.run is not None and args.run not in sim.study_runs():
        parser.error(
            "Select a Take-the-Best, Tallying or WADD run with action noise below 1"
        )
    if args.replay:
        scores = replay(args)
        if scores is None:
            return
        comparisons = compare(scores)
        write_csv(args.out_dir / "range_scores.csv", scores)
    else:
        with (ARCHIVE / "range_scores.csv").open() as f:
            comparisons = compare(csv.DictReader(f))
    write_csv(args.out_dir / "range_comparisons.csv", comparisons)
    table = list(summarize(comparisons))
    write_csv(args.out_dir / "table_s4.csv", table)
    print(
        f"Table S4: {len(comparisons)} datasets in {len(table)} conditions. Results in {args.out_dir}"
    )


if __name__ == "__main__":
    main()

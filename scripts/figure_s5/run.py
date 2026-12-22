# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "scipy>=1.11", "reportlab>=4"]
# ///
"""Rebuild SI Figure S5 from the saved classifications or archived predictors."""

import argparse
import csv
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.figure_s5 import score
from scripts.figure_s5.patterns import NOISE_LEVELS, RULES

ARCHIVE = score.RECOVERY / "analysis/behavioral"
DEFAULT = score.BASE.parents[1] / "build/figure_s5"


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def aggregate(finalists):
    """Join rule labels after scoring. Count a run once if either finalist matches."""
    by_id = {f["id"]: f for f in finalists}
    manifest = score.candidates()
    ids = {r["id"] for r in manifest}
    if (
        len(ids) != 120
        or len(manifest) != 120
        or len(finalists) != 120
        or by_id.keys() != ids
    ):
        raise ValueError("Expected exactly one result for each of the 120 finalists")
    groups = defaultdict(list)
    for row in manifest:
        key = (row["rule"], float(row["noise"]), int(row["rep"]))
        item = by_id[row["id"]]
        if any(str(item[k]) not in ("0", "1", "?") for k in RULES):
            raise ValueError(f"Invalid classification for {row['id']}")
        hit = str(item[row["rule"]])
        if hit == "?":
            raise ValueError(f"Unresolved assigned rule for {row['id']}")
        groups[key].append((row["id"], int(hit)))
    keys = list(product(RULES, NOISE_LEVELS, range(1, 6)))
    if groups.keys() != set(keys) or any(len(pair) != 2 for pair in groups.values()):
        raise ValueError("Expected two finalists in each of 60 runs")
    runs = []
    for rule, noise, rep in keys:
        (left, a), (right, b) = groups[rule, noise, rep]
        runs.append(
            dict(
                rule=rule,
                noise=noise,
                rep=rep,
                first=left,
                second=right,
                first_match=a,
                second_match=b,
                either=max(a, b),
            )
        )
    summary = []
    for noise, rule in product(NOISE_LEVELS, (*RULES, "all")):
        group = [r for r in runs if r["noise"] == noise and rule in ("all", r["rule"])]
        summary.append(
            dict(
                rule=rule,
                noise=noise,
                runs=len(group),
                matches=sum(r["either"] for r in group),
            )
        )
    return runs, summary


def main():
    from scripts.figure_s5.plot import plot

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Score all 120 archived predictors (slow).",
    )
    parser.add_argument(
        "--jobs", type=int, default=1, help="Number of workers for --recompute."
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT)
    parser.add_argument(
        "--fonts",
        type=Path,
        help="Optional directory containing Arial.ttf and Arial Bold.ttf.",
    )
    args = parser.parse_args()
    if args.jobs < 1 or (args.jobs != 1 and not args.recompute):
        parser.error("Use a positive worker count with --recompute")
    if args.out_dir.resolve() == ARCHIVE.resolve():
        parser.error("Choose a directory separate from the archived results")
    if args.recompute:
        finalists = score.evaluate(args.jobs)
    else:
        with (ARCHIVE / "finalists.csv").open() as f:
            finalists = list(csv.DictReader(f))
    runs, summary = aggregate(finalists)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.recompute:
        write(args.out_dir / "finalists.csv", finalists)
    write(args.out_dir / "runs.csv", runs)
    write(args.out_dir / "summary.csv", summary)
    plot(args.out_dir / "FigureS5.pdf", summary, args.fonts)
    for r in summary:
        if r["rule"] == "all":
            print(
                f"{r['noise']:.0%} replacement: {r['matches']}/{r['runs']} runs with a match"
            )
    print(args.out_dir / "FigureS5.pdf")


if __name__ == "__main__":
    main()

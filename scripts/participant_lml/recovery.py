"""Compare seeds, final models and the generator within each recovery run."""

import csv
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import median

from .data import write_csv

CANONICAL = {
    "ttb_sampling": "Take-the-Best",
    "tallying_sampling": "Tallying",
    "wadd_sampling": "WADD",
}
OTHERS = {
    "alternating": "Alternating",
    "perseveration": "Perseveration",
    "take_the_worst": "Take-the-Worst",
    "single_cue": "Single-Cue",
    "anti_majority": "Anti-Majority",
}
PLAN = Path(__file__).with_name("recovery_plan.csv")


def study_runs():
    """The paper pools the 15 runs with 100% replacement into Random."""
    for strategy in (*CANONICAL, *OTHERS):
        levels = [0.0, 0.5, 0.75, 1.0] if strategy in CANONICAL else [0.0]
        for noise in levels:
            for i in range(1, 6 if strategy in CANONICAL else 4):
                yield f"recovery-{strategy}-{noise:g}-{i}", (strategy, noise, i)


def read_plan():
    plan = defaultdict(list)
    with PLAN.open() as f:
        for m in csv.DictReader(f):
            m["draws_per_set"] = int(m["draws_per_set"])
            plan[m["run"]].append(m)
    if set(plan) != set(dict(study_runs())):
        raise ValueError("Expected the 75 recovery runs")
    for run, rows in plan.items():
        counts = [
            sum(role in m["role"].split("+") for m in rows)
            for role in ("seed", "final", "gt")
        ]
        if counts != [2, 2, 1] or len({m["model"] for m in rows}) != len(rows):
            raise ValueError(f"Invalid model roles in {run}")
    return plan


def sequence_scale(models):
    return any(m["method"].startswith("history") for m in models)


def compare(plan, scores):
    lookup = {}
    for row in scores:
        key = row["run"], row["model"]
        value = float(row["mean_lml"])
        if key in lookup or not isfinite(value):
            raise ValueError(f"Duplicate or invalid LML for {key}")
        lookup[key] = value
    expected = {(run, m["model"]) for run, models in plan.items() for m in models}
    if lookup.keys() != expected:
        raise ValueError(f"Missing or unexpected scores: {set(lookup) ^ expected}")
    rows = []
    for run, (strategy, noise, _) in study_runs():
        models = plan[run]

        def best(role):
            return max(
                (lookup[run, m["model"]], m["model"])
                for m in models
                if role in m["role"].split("+")
            )

        seed, slabel = best("seed")
        final, flabel = best("final")
        generator, _ = best("gt")
        rows.append(
            dict(
                run=run,
                strategy=strategy,
                noise=noise,
                scale="sequence" if sequence_scale(models) else "binomial",
                best_seed=slabel,
                best_final=flabel,
                final_above_seeds=int(final > seed),
                generator_minus_seed=generator - seed,
                generator_minus_final=generator - final,
            )
        )
    return rows


def summarize(rows):
    def group(label, noise, subset):
        def gap(field):
            value = median(row[field] for row in subset)
            return f"{value:.2f}" if abs(value) >= 0.005 else "0.00"

        return dict(
            strategy=label,
            noise=noise,
            runs=len(subset),
            final_above_seeds=sum(r["final_above_seeds"] for r in subset),
            generator_minus_seed=gap("generator_minus_seed"),
            generator_minus_final=gap("generator_minus_final"),
        )

    for strategy, label in {**CANONICAL, **OTHERS}.items():
        for noise in [0.0, 0.5, 0.75] if strategy in CANONICAL else [0.0]:
            subset = [
                r for r in rows if r["strategy"] == strategy and r["noise"] == noise
            ]
            yield group(label, noise, subset)
    yield group("Strategies with noise < 1", "", [r for r in rows if r["noise"] < 1])
    yield group("Random", 1.0, [r for r in rows if r["noise"] == 1])
    yield group("All runs", "", rows)


def report(scores, out):
    rows = compare(read_plan(), scores)
    summary = list(summarize(rows))
    write_csv(out / "recovery_runs.csv", rows)
    write_csv(out / "table_s3.csv", summary)
    print("Table S3:", summary[-1])

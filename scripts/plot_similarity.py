# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=1.26", "matplotlib==3.10.8"]
# ///
"""Plot similarity to the ground-truth rule against action noise.

Reproduce Figure 3B with the archived description + code ratings:

    uv run --script scripts/plot_similarity.py --figure3b

Each dot represents a model. The two models from each run share data and
search history, so the mean and SEM use the 15 run averages at each level.
The paper command checks the 270 ratings and writes a table and a bar plot.

For exploratory plots, omit --figure3b. The script then reads the per-cell
judge_similarity_desc.csv and judge_similarity_joint.csv under
<root>/<family>_sampling/noise=<x>/ and draws three figures per mode:

  similarity_vs_noise_<mode>  - faint per-family mean lines, overlaid with a
                                bold BLACK pooled mean ± SEM line.
  similarity_swarm_<mode>     - every individual theory score as a faint
                                jittered point (pooled across families), with
                                the same pooled mean ± SEM line on top.
  similarity_bar_swarm_<mode> - the pooled mean ± SEM as bars per noise level,
                                with the same jittered points behind the bars.

Usage:
    python scripts/plot_similarity.py [--root <dir>] [--out-dir <dir>]
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from scripts.figure_style import (  # noqa: E402
    FAMILY_COLOR, FONTSIZE, GRAY, INK, NEUTRAL_HARMONY, save_figure, style_axes,
)

DEFAULT_ROOT = (
    ROOT / "results" / "recovery"
)
FAMILIES: tuple[str, ...] = ("ttb", "tallying", "wadd")
PAPER_NOISE = (0.0, 0.5, 0.75)
MODE_FILES: dict[str, str] = {
    "description": "judge_similarity_desc.csv",
    "joint": "judge_similarity_joint.csv",
}
MODE_LABEL: dict[str, str] = {"description": "description", "joint": "description + code"}
# Acronyms stay capitalized; 'tallying' is a word, so title-case it.
FAMILY_LABEL: dict[str, str] = {"ttb": "TTB", "wadd": "WADD", "tallying": "Tallying"}
FAMILY_ALPHA = 0.40  # faint family lines behind the bold black pooled line


@dataclass(frozen=True)
class CellStat:
    mean: float
    sem: float
    n: int


def summarize(scores: list[float]) -> CellStat:
    """Mean and standard error of the mean over a cell's similarity scores.

    For n == 1 (no SEM) or identical scores (zero variance) the SEM collapses
    to 0 rather than producing a NaN or a spurious tiny float.
    """
    n = len(scores)
    if n == 0:
        raise ValueError("summarize requires at least one score")
    mean = statistics.mean(scores)
    if n == 1 or max(scores) == min(scores):
        return CellStat(mean=mean, sem=0.0, n=n)
    sd = statistics.stdev(scores)  # sample std, ddof=1
    return CellStat(mean=mean, sem=sd / math.sqrt(n), n=n)


@dataclass(frozen=True)
class CellScores:
    models: list[float]  # CSV order preserves the seeded jitter of the dots
    run_means: list[float]


Cells = dict[tuple[str, float, str], CellScores]


def read_scores(csv_path: Path, *, paper: bool = False) -> CellScores:
    """Group slots by run within a single family, noise level and judge mode."""
    models = []
    runs: dict[str, dict[str, float]] = {}
    with csv_path.open(newline="") as f:
        for row in csv.DictReader(f):
            if not paper and not row.get("similarity"):
                continue
            run = row.get("run_dir") or row["run"]
            slot = row["slot"]
            score = float(row["similarity"])
            if not run or not slot or not 0 <= score <= 1:
                raise ValueError(f"{csv_path}: invalid score or missing run/slot")
            slots = runs.setdefault(run, {})
            if slot in slots:
                raise ValueError(f"{csv_path}: duplicate slot {slot} in {run}")
            if paper:
                votes = [float(v) for v in row["similarity_votes"].split(";")]
                # judge_similarity.py archives both votes and model means to
                # three decimals. Use the archived mean plotted in the paper.
                if (row["input_mode"] != "joint" or len(votes) != 3
                        or not all(0 <= v <= 1 for v in votes)
                        or abs(statistics.mean(votes) - score) > 0.0005 + 1e-12):
                    raise ValueError(f"{csv_path}: invalid joint ratings in {run}, slot {slot}")
            slots[slot] = score
            models.append(score)
    if paper and (len(runs) != 5 or any(set(slots) != {"1", "2"} for slots in runs.values())):
        raise ValueError(f"{csv_path}: expected five runs with slots 1 and 2")
    return CellScores(models, [statistics.mean(slots.values()) for slots in runs.values()])


def figure3b_scores(root: Path) -> Cells:
    """Read exactly the nine cells in the paper. Missing cells are errors."""
    return {
        (family, noise, "joint"): read_scores(
            root / f"{family}_sampling" / f"noise={noise}" / MODE_FILES["joint"], paper=True
        )
        for family in FAMILIES
        for noise in PAPER_NOISE
    }


def _parse_noise(noise_dir: Path) -> float:
    return float(noise_dir.name.replace("noise=", ""))


def collect_scores(root: Path, families: list[str]) -> Cells:
    """Walk root/<family>_sampling/noise=*/ and return model and run scores
    for each (family, noise, mode) cell. Cells with no CSV
    (or a stray non-numeric noise=* dir) are simply absent from the result."""
    out: Cells = {}
    for family in families:
        family_dir = root / f"{family}_sampling"
        if not family_dir.is_dir():
            continue
        for noise_dir in sorted(family_dir.glob("noise=*")):
            if not noise_dir.is_dir():
                continue
            try:
                noise = _parse_noise(noise_dir)
            except ValueError:
                continue  # stray non-numeric noise=* dir: skip like a missing cell

            for mode, fname in MODE_FILES.items():
                csv_path = noise_dir / fname
                if not csv_path.exists():
                    continue
                scores = read_scores(csv_path)
                if scores.models:
                    out[(family, noise, mode)] = scores
    return out


def collect(
    root: Path, families: list[str]
) -> dict[tuple[str, float, str], CellStat]:
    """Per-(family, noise, mode) summary statistics."""
    return {k: summarize(v.run_means) for k, v in collect_scores(root, families).items()}


def filter_max_noise(scores: Cells, max_noise: float | None) -> Cells:
    """Keep only cells with noise <= max_noise (all cells when max_noise None)."""
    if max_noise is None:
        return scores
    return {k: v for k, v in scores.items() if k[1] <= max_noise}


def pool_raw_by_noise(scores: Cells, mode: str) -> dict[float, list[float]]:
    """For one mode, concatenate every family's raw per-theory scores at each
    noise level (each theory weighted equally, not each family)."""
    by_noise: dict[float, list[float]] = {}
    for (_family, noise, m), vals in scores.items():
        if m != mode:
            continue
        by_noise.setdefault(noise, []).extend(vals.models)
    return by_noise


def pool_across_families(scores: Cells, mode: str) -> dict[float, CellStat]:
    """Pool run means. Run numbers repeat across families."""
    runs: dict[float, list[float]] = {}
    for (_, noise, m), cell in scores.items():
        if m == mode:
            runs.setdefault(noise, []).extend(cell.run_means)
    return {noise: summarize(vals) for noise, vals in runs.items()}


def _jitter(n: int, rng, width: float = 0.012):
    """`n` reproducible horizontal offsets uniform in [-width, width]."""
    return rng.uniform(-width, width, size=n)


FIGSIZE = (7, 4)  # match the recovery (MSE / Pearson-r) figures' aspect
XLABEL = r"action noise ($\epsilon$)"
YLABEL = "similarity to ground-truth rule"
# A little headroom past [0, 1] so markers at the bounds aren't clipped.
YLIM = (-0.03, 1.05)
# Bars are anchored at 0, so they keep a flush bottom (only top headroom).
BAR_YLIM = (0.0, 1.05)


def _overlay_pooled_mean_sem(ax, scores, mode: str) -> None:
    """Bold black pooled mean across all families with SEM error bars."""
    pooled = sorted(pool_across_families(scores, mode).items())
    if not pooled:
        return
    xs = [noise for noise, _ in pooled]
    means = [s.mean for _, s in pooled]
    yerr = [s.sem for _, s in pooled]
    ax.errorbar(
        xs, means, yerr=yerr, color=INK, linewidth=2.5, marker="o",
        markersize=6, capsize=0, zorder=5,
    )


def _finish(fig, ax, *, legend: bool = True, ylim: tuple[float, float] = YLIM) -> None:
    ax.set_ylim(*ylim)
    if legend:
        ax.legend(loc="lower left", fontsize=FONTSIZE - 2, frameon=False)
    style_axes(ax, xlabel=XLABEL, ylabel=YLABEL)
    fig.tight_layout()


def make_figure(scores: Cells, mode: str):
    """Faint per-family mean lines + bold black pooled mean ± SEM."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=FIGSIZE)
    for family in FAMILIES:
        points = sorted(
            (noise, summarize(vals.run_means))
            for (fam, noise, m), vals in scores.items()
            if fam == family and m == mode
        )
        if not points:
            continue
        xs = [noise for noise, _ in points]
        means = [s.mean for _, s in points]
        ax.plot(
            xs, means, color=FAMILY_COLOR[family], alpha=FAMILY_ALPHA,
            linewidth=2, marker="o", markersize=4, label=FAMILY_LABEL[family],
        )
    _overlay_pooled_mean_sem(ax, scores, mode)
    _finish(fig, ax)
    return fig


def make_swarm_figure(scores: Cells, mode: str, seed: int = 0):
    """Every individual theory score as a faint jittered point (one neutral
    color, pooled across families/models), with the pooled mean ± SEM on top."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=FIGSIZE)
    rng = np.random.default_rng(seed)
    for noise, vals in sorted(pool_raw_by_noise(scores, mode).items()):
        x = noise + _jitter(len(vals), rng)
        ax.scatter(x, vals, color=GRAY, alpha=0.35, s=18, linewidths=0, zorder=1)
    _overlay_pooled_mean_sem(ax, scores, mode)
    _finish(fig, ax, legend=False)
    return fig


def make_bar_swarm_figure(scores: Cells, mode: str, seed: int = 0):
    """Pooled mean ± SEM as bars at each noise level, with every individual
    theory score as a faint jittered point behind the bars."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=FIGSIZE)
    rng = np.random.default_rng(seed)
    by_noise = sorted(pool_raw_by_noise(scores, mode).items())
    positions = list(range(len(by_noise)))
    for pos, (_noise, vals) in zip(positions, by_noise):
        x = pos + _jitter(len(vals), rng, width=0.12)
        ax.scatter(x, vals, color=GRAY, alpha=0.35, s=18, linewidths=0, zorder=1)
    pooled = pool_across_families(scores, mode)
    stats = [pooled[noise] for noise, _ in by_noise]
    ax.bar(
        positions, [s.mean for s in stats], yerr=[s.sem for s in stats],
        width=0.6, color=NEUTRAL_HARMONY["sage"], alpha=0.70, edgecolor=INK,
        linewidth=1.2, capsize=0, zorder=2,
        error_kw={"ecolor": INK, "elinewidth": 1.5},
    )
    ax.set_xticks(positions)
    ax.set_xticklabels([f"{noise:g}" for noise, _ in by_noise])
    _finish(fig, ax, legend=False, ylim=BAR_YLIM)
    return fig


def write_figure3b(root: Path, out_dir: Path) -> None:
    """Save the manuscript panel and the run-level summary used in stats.py."""
    import matplotlib.pyplot as plt

    scores = figure3b_scores(root)
    stats = pool_across_families(scores, "joint")
    points = pool_raw_by_noise(scores, "joint")
    fig = make_bar_swarm_figure(scores, "joint")
    base = out_dir / "similarity_bar_swarm_joint"
    paths = save_figure(fig, base)
    pdf = base.with_suffix(".pdf")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    table = out_dir / "figure3b.csv"
    with table.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["noise", "n_models", "n_runs", "mean", "sem"])
        for noise, stat in sorted(stats.items()):
            writer.writerow([noise, len(points[noise]), stat.n, stat.mean, stat.sem])
    for path in [*paths, pdf, table]:
        print(f"wrote {path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT,
                        help="Parent dir of <family>_sampling/noise=*/ cells.")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="Output directory. Defaults to <root>/analysis/llmasjudge/.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--figure3b", action="store_true",
                       help="Use the three reported noise levels, joint ratings and run-level SEMs.")
    group.add_argument("--max-noise", type=float, default=None,
                       help="Drop noise levels above this value in exploratory plots.")
    args = parser.parse_args(argv)

    root = args.root.resolve()
    out_dir = args.out_dir or (root / "analysis" / "llmasjudge")
    if args.figure3b:
        write_figure3b(root, out_dir)
        return

    scores = filter_max_noise(
        collect_scores(root, families=list(FAMILIES)), args.max_noise
    )
    if not scores:
        parser.error(f"no judge_similarity_*.csv found under {root}")

    out_dir.mkdir(parents=True, exist_ok=True)
    for mode in MODE_FILES:
        if not any(m == mode for (_f, _n, m) in scores):
            continue
        for builder, stem in (
            (make_figure, "similarity_vs_noise"),
            (make_swarm_figure, "similarity_swarm"),
            (make_bar_swarm_figure, "similarity_bar_swarm"),
        ):
            fig = builder(scores, mode)
            paths = save_figure(fig, out_dir / f"{stem}_{mode}")
            for p in paths:
                print(f"wrote {p}")


if __name__ == "__main__":
    main()

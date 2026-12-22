"""Evaluate base + surfaced models from an autocog run against humans on
Hilbig (2014) Exp 1, in stimulus choice-proportion space.

For each unique (option_a, option_b) pair the human dataset contains, we
compute two empirical proportions of "choose B":

  p_b_pooled            — pool every trial across all participants.
  p_b_within_subj_mean  — average each participant's per-pair P(B), then
                          mean across participants.

The two diverge whenever participants are unbalanced (different numbers
of trials on the same pair, different per-pair preferences). We report
both because the right one to compare against depends on the question
being asked.

Each base / surfaced theory from `--run-dir` is replayed on the same
unique stimulus pairs:

  - validities are pinned to the human-task vector ([0.9, 0.8, 0.7, 0.6])
    regardless of what the autocog run was tuned on, because that is the
    cue ordering subjects were told.
  - rating_max=1 because the human ratings are binary; theories whose
    sample_parameters declare `rating_max` get pinned too so any
    parameter that scales with rating_max stays consistent with the
    inputs they're being fed.
  - n_features must match (4) — replaying e.g. a 3-feature surfaced
    theory on 4-feature stimuli is meaningless. The script aborts with
    a clear message rather than silently truncating.

For each replayed theory we compute its predicted P(B) per stimulus
pair (mean across `--n-subjects` parameter draws), then summarise the
fit to humans via MAE, MSE, and Pearson r over the per-stimulus
vectors. With `--all-explored`, every unique theory the run ever
entertained across all rounds is replayed (deduped by label) and
partitioned into base / intermediate / surfaced by its final fate,
instead of just round-0 base + last-round surfaced. With
`--include-canonical`, every YAML in
`theories/heuristic_decision_making/` (TTB / WADD / Tallying / EW)
is replayed alongside as a fixed-baseline reference under the role
`canonical`. With `--extra-yaml PATH [PATH ...]`, additional YAML
files and/or directories of YAMLs are loaded as theories under the
role `extra` — useful for comparing against ad-hoc baselines or
theories from other runs. Outputs (under `--out`, default
`<run-dir>/analysis/eval_hilbig/`):

  eval_hilbig_per_stimulus.csv   — long-format (model, role, stimulus, p_b_human, p_b_model)
  eval_hilbig_summary.csv        — per-model MAE/MSE/Pearson r vs humans
  eval_hilbig_scatter.png        — per-model human-vs-model P(B) scatter
  eval_hilbig_bars.png           — bar chart of MAE per model
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd


_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts import study2  # noqa: E402
from src.theory import Theory  # noqa: E402

HUMAN_DATA_DEFAULT: Path = study2.EXPERIMENTS
CANONICAL_YAML_DIR: Path = _REPO_ROOT / "theories" / "heuristic_decision_making"

# Mirrors `scripts.recovery_battery.INT_PARAM_KEYS`. Inlined so this script
# stays importable when recovery_battery's heavier deps (e.g. `domains.*`)
# aren't installed — the rest of recovery_battery's surface isn't needed here.
_INT_PARAM_KEYS: tuple[str, ...] = (
    "n_categories",
    "n_simulations",
    "max_search_steps",
    "seed",
)


# ---------------------------------------------------------------------------
# Inlined hilibig_battery / recovery_battery helpers (Theory parameter
# sampling, autocog run-dir traversal). Inlined to keep this script
# self-contained in environments where the wider battery deps don't
# install cleanly. Behavior matches `scripts.hilibig_battery` 1:1.
# ---------------------------------------------------------------------------


def _sample_hilibig_params(
    theory: Theory,
    *,
    validities: list[float],
    n_features: int,
    rating_max: int | None = None,
    seed_override: int | None = None,
) -> dict[str, Any]:
    """Sample one subject's parameters; pin `validities` and (if declared)
    `rating_max` to the task constants subjects were told."""
    context: dict[str, Any] = {
        "n_features": int(n_features),
        "n_labels": 2,
        "validities": list(validities),
    }
    if rating_max is not None:
        context["rating_max"] = int(rating_max)

    raw = theory.sample_parameters(context)
    p: dict[str, Any] = dict(raw)
    for k in _INT_PARAM_KEYS:
        if k in p and p[k] is not None:
            p[k] = int(p[k])
    if seed_override is not None and "seed" in p:
        p["seed"] = int(seed_override)
    if "validities" in p:
        p["validities"] = list(validities)
    if rating_max is not None and "rating_max" in p:
        p["rating_max"] = int(rating_max)
    return p


def _round_dirs(run_dir: Path) -> list[Path]:
    rounds = run_dir / "rounds"
    if not rounds.is_dir():
        raise FileNotFoundError(f"Missing {rounds!s}")
    out: list[tuple[int, Path]] = []
    for d in rounds.iterdir():
        if not (d.is_dir() and d.name.startswith("round_")):
            continue
        if not (d / "theories.json").is_file():
            continue
        try:
            idx = int(d.name.removeprefix("round_"))
        except ValueError:
            continue
        out.append((idx, d))
    if not out:
        raise FileNotFoundError(f"No round_NNN/theories.json under {rounds!s}")
    out.sort(key=lambda t: t[0])
    return [p for _, p in out]


def resolve_base_theories(run_dir: Path) -> dict[str, Theory]:
    """Theories the run started with, keyed by their stable label."""
    first = _round_dirs(run_dir)[0]
    data = json.loads((first / "theories.json").read_text())
    out: dict[str, Theory] = {}
    for s in data.get("starting_theories", []):
        out[s["label"]] = Theory.model_validate(s["theory"])
    return out


def resolve_surfaced_theories(
    run_dir: Path, round_idx: int | None = None,
) -> dict[str, Theory]:
    """Un-killed survivors + replacement at `round_idx`. `round_idx=None`
    (default) resolves the run's last round, preserving prior behavior;
    an explicit index reads `rounds/round_{round_idx:03d}/theories.json`.
    Insertion order is survivors-first, replacement-last."""
    if round_idx is None:
        rd = _round_dirs(run_dir)[-1]
    else:
        rd = run_dir / "rounds" / f"round_{round_idx:03d}"
        if not (rd / "theories.json").is_file():
            raise FileNotFoundError(f"No theories.json at {rd!s}")
    data = json.loads((rd / "theories.json").read_text())
    out: dict[str, Theory] = {}
    for s in data.get("starting_theories", []):
        if not s.get("killed", False):
            out[s["label"]] = Theory.model_validate(s["theory"])
    repl = data.get("replacement")
    if repl is not None:
        out[repl["label"]] = Theory.model_validate(repl["theory"])
    return out


def resolve_all_explored_theories(
    run_dir: Path,
) -> tuple[dict[str, Theory], dict[str, Theory], dict[str, Theory]]:
    """Every theory the run ever entertained, deduped by label and
    partitioned by their final fate:

      base         — present in round 0 and *did not* survive to the end
      intermediate — proposed mid-run as a replacement but later killed
      surfaced     — un-killed in the last round, or the last replacement

    A theory present from round 0 that survives to the end is tagged
    `surfaced` rather than `base`: the fact it weathered every round is
    the more informative label. Each label therefore appears in exactly
    one of the three returned dicts.
    """
    rounds = _round_dirs(run_dir)
    all_theories: dict[str, Theory] = {}
    for r in rounds:
        data = json.loads((r / "theories.json").read_text())
        for s in data.get("starting_theories", []):
            all_theories.setdefault(
                s["label"], Theory.model_validate(s["theory"]),
            )
        repl = data.get("replacement")
        if repl is not None:
            all_theories.setdefault(
                repl["label"], Theory.model_validate(repl["theory"]),
            )

    first_data = json.loads((rounds[0] / "theories.json").read_text())
    last_data = json.loads((rounds[-1] / "theories.json").read_text())
    base_labels = {s["label"] for s in first_data.get("starting_theories", [])}
    surfaced_labels: set[str] = set()
    for s in last_data.get("starting_theories", []):
        if not s.get("killed", False):
            surfaced_labels.add(s["label"])
    repl = last_data.get("replacement")
    if repl is not None:
        surfaced_labels.add(repl["label"])

    base_only: dict[str, Theory] = {}
    intermediate: dict[str, Theory] = {}
    surfaced: dict[str, Theory] = {}
    for label, th in all_theories.items():
        if label in surfaced_labels:
            surfaced[label] = th
        elif label in base_labels:
            base_only[label] = th
        else:
            intermediate[label] = th
    return base_only, intermediate, surfaced


def load_canonical_theories(
    yaml_dir: Path = CANONICAL_YAML_DIR,
) -> dict[str, Theory]:
    """Load every `*.yaml` under `yaml_dir` as a `Theory`, keyed by file stem.

    NOTE: this globs the whole directory, which holds both the canonical
    heuristics (`ttb`, `wadd`, `tallying`, `ew`, and their `*_sampling`
    variants) AND the non-canonical stress-test baselines (`alternating`,
    `perseveration`, `coin_flip`, ...). Only the canonical ones are a
    "paper-faithful reference baseline"; callers wanting just those should
    select by name rather than take everything this returns. Reached only
    via `--include-canonical`, which is off by default."""
    if not yaml_dir.is_dir():
        raise FileNotFoundError(f"No canonical YAML dir at {yaml_dir!s}")
    out: dict[str, Theory] = {}
    for path in sorted(yaml_dir.glob("*.yaml")):
        out[path.stem] = Theory.from_yaml(path)
    return out


def load_yaml_theories(paths: list[Path]) -> dict[str, Theory]:
    """Load theories from a mix of YAML files and/or directories. Files
    are loaded individually; directories contribute every `*.yaml` they
    contain. Each theory is keyed by its filename stem. Duplicate stems
    across the inputs are an error — the caller would silently lose one
    of the colliding theories otherwise."""
    out: dict[str, Theory] = {}
    for p in paths:
        if p.is_dir():
            yaml_files = sorted(p.glob("*.yaml"))
            if not yaml_files:
                raise FileNotFoundError(f"No *.yaml files under {p!s}")
        elif p.is_file():
            yaml_files = [p]
        else:
            raise FileNotFoundError(f"Path does not exist: {p!s}")
        for yp in yaml_files:
            stem = yp.stem
            if stem in out:
                raise ValueError(
                    f"Duplicate theory label {stem!r} from {yp!s}; "
                    f"already loaded from a previous --extra-yaml input."
                )
            out[stem] = Theory.from_yaml(yp)
    return out


def _last_round_design(run_dir: Path) -> dict[str, Any] | None:
    """Pull (validities, rating_max) from the run's last round, if present.
    Returns None when the run-dir has no observations/state.json."""
    state_path = run_dir / "observations" / "state.json"
    if not state_path.is_file():
        return None
    state = json.loads(state_path.read_text())
    rounds = state.get("rounds") or []
    if not rounds:
        return None
    last = rounds[-1]
    obs_list = last.get("observations") or []
    for obs in obs_list:
        exp = obs.get("experiment")
        if isinstance(exp, dict) and "validities" in exp:
            return {
                "validities": [float(v) for v in exp["validities"]],
                "rating_max": int(exp.get("rating_max", 1)),
            }
    return None


# ---------------------------------------------------------------------------
# Human data: parse exp1.txt and aggregate stimulus-level choice proportions.
# ---------------------------------------------------------------------------


def _parse_array_string(s: str) -> tuple[int, ...]:
    """Parse `'[0 1 1 1]'` (numpy str-formatted array) into `(0, 1, 1, 1)`."""
    cleaned = s.strip().strip("[]").strip()
    if not cleaned:
        return ()
    return tuple(int(x) for x in cleaned.split())


def _parse_float_array(s: str) -> tuple[float, ...]:
    """Float counterpart to `_parse_array_string` for the validities col."""
    cleaned = s.strip().strip("[]").strip()
    if not cleaned:
        return ()
    return tuple(float(x) for x in cleaned.split())


def load_human_choices(path: Path = HUMAN_DATA_DEFAULT) -> pd.DataFrame:
    """Return a DataFrame with `participant`, `trial`, `choice` (0=A / 1=B),
    `option_a` and `option_b` (each a tuple of ints), and `validities`
    (tuple of floats)."""
    df = pd.read_csv(path)
    out = pd.DataFrame({
        "participant": df["participant"].astype(int),
        "trial": df["trial"].astype(int),
        "choice": df["choice"].astype(int),
        "option_a": df["stimulus_0"].map(_parse_array_string),
        "option_b": df["stimulus_1"].map(_parse_array_string),
        "validities": df["validities"].map(_parse_float_array),
    })
    return out


def extract_human_design(df: pd.DataFrame) -> tuple[list[float], int]:
    """Pull (validities, rating_max) from a loaded choices df.

    The Prolific HDM run wrote the per-trial validity vector and used a
    1–rating_max rating scale; both differ from the original Hilbig 2014
    design (binary ratings, [0.9 0.8 0.7 0.6]). We don't hardcode either
    so the same script runs across both designs.

    All rows must share the same validity vector. `rating_max` is the
    largest value seen across both stimulus options — for binary
    Hilbig-style data this is 1, for the Prolific 1–5 scale this is 5
    (assuming any participant saw a `5`, which holds in practice)."""
    unique_v = df["validities"].drop_duplicates()
    if len(unique_v) != 1:
        raise SystemExit(
            f"[eval_hilbig] dataset has {len(unique_v)} distinct validity "
            f"vectors; expected exactly one."
        )
    validities = list(unique_v.iloc[0])
    max_a = max(max(t) for t in df["option_a"])
    max_b = max(max(t) for t in df["option_b"])
    return validities, int(max(max_a, max_b))


def compute_human_proportions(df: pd.DataFrame) -> pd.DataFrame:
    """Per (option_a, option_b) pair, both pooled and within-participant
    "choose B" proportions. Returned columns:

        option_a, option_b
        n_trials             — total trials across all participants
        n_choose_b           — total choose-B responses
        n_participants       — distinct participants who saw the pair
        p_b_pooled           — n_choose_b / n_trials
        p_b_within_subj_mean — mean over participants of their per-pair P(B)
    """
    rows = []
    for (a, b), g in df.groupby(["option_a", "option_b"], sort=True):

        per_subj = g.groupby("participant")["choice"].mean()
        n_subj = int(per_subj.size)
        sem = (
            float(per_subj.std(ddof=1) / np.sqrt(n_subj))
            if n_subj > 1 else 0.0
        )
        rows.append({
            "option_a": a,
            "option_b": b,
            "n_trials": int(len(g)),
            "n_choose_b": int(g["choice"].sum()),
            "n_participants": n_subj,
            "p_b_pooled": float(g["choice"].mean()),
            "p_b_within_subj_mean": float(per_subj.mean()),
            "p_b_sem": sem,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Model replay: predict P(B) per stimulus pair, averaged across subjects.
# ---------------------------------------------------------------------------


def _empty_history() -> dict[str, list[Any]]:
    """Both legacy and current history-key conventions, both empty.
    Stateless heuristics ignore this; surfaced theories that read
    history get well-defined empty inputs."""
    return {
        "stimulus": [], "label": [],
        "previous_stimuli": [], "previous_labels": [],
    }


def _predict_p_b(
    theory: Theory,
    params: dict[str, Any],
    option_a: tuple[int, ...],
    option_b: tuple[int, ...],
) -> float:
    stim = np.asarray([list(option_a), list(option_b)], dtype=float)
    p = np.asarray(theory.predict(params, stim, _empty_history()), dtype=float)
    if p.shape != (2,):
        raise ValueError(
            f"Theory.predict returned shape {p.shape}; expected (2,)."
        )
    return float(p[1])


def model_proportions_for_theory(
    theory: Theory,
    *,
    stimulus_pairs: list[tuple[tuple[int, ...], tuple[int, ...]]],
    validities: list[float],
    rating_max: int,
    n_subjects: int,
    base_seed: int,
) -> dict[tuple[tuple[int, ...], tuple[int, ...]], float]:
    """Across `n_subjects` parameter draws, return mean predicted P(B)
    per unique stimulus pair. Determinism: stdlib `random` is seeded
    once before sampling all subjects, mirroring `hilibig_battery.py`."""
    n_features = len(validities)
    random.seed(base_seed)

    probs = np.empty((n_subjects, len(stimulus_pairs)), dtype=float)
    for s in range(n_subjects):
        params = _sample_hilibig_params(
            theory,
            validities=validities,
            rating_max=rating_max,
            n_features=n_features,
            seed_override=base_seed + s,
        )
        for j, (a, b) in enumerate(stimulus_pairs):
            probs[s, j] = _predict_p_b(theory, params, a, b)

    means = probs.mean(axis=0)
    return {pair: float(m) for pair, m in zip(stimulus_pairs, means)}


# ---------------------------------------------------------------------------
# Top-level evaluation: combine humans + base + surfaced into per-stimulus
# and per-model summary tables.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _ModelSpec:
    label: str
    role: str          # "base" | "intermediate" | "surfaced" | "canonical" | "extra"
    theory: Theory


def summarize_fit(
    model_mean: np.ndarray, human_pb: np.ndarray,
) -> tuple[float, float, float]:
    """MAE / MSE / Pearson r of model vs human P(B). r is NaN if either
    vector is constant."""
    diff = model_mean - human_pb
    mae = float(np.mean(np.abs(diff)))
    mse = float(np.mean(diff * diff))
    # A constant vector can have a tiny nonzero floating-point standard deviation.
    if np.ptp(model_mean) > 1e-12 and np.ptp(human_pb) > 1e-12:
        r = float(np.corrcoef(model_mean, human_pb)[0, 1])
    else:
        r = float("nan")
    return mae, mse, r


def evaluate_models(
    *,
    base: dict[str, Theory],
    surfaced: dict[str, Theory],
    human_props: pd.DataFrame,
    validities: list[float],
    rating_max: int,
    n_subjects: int,
    base_seed: int,
    target_col: str = "p_b_pooled",
    intermediate: dict[str, Theory] | None = None,
    canonical: dict[str, Theory] | None = None,
    extra: dict[str, Theory] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replay every model on the human stimulus pairs, return
    (per_stimulus_df, summary_df). `target_col` selects which human
    aggregate to compare against (`p_b_pooled` or `p_b_within_subj_mean`).
    `intermediate` is an optional dict of theories that were explored
    mid-run but later killed (populated by `--all-explored`) — included
    with role='intermediate'. `canonical` is an optional dict of
    paper-faithful baseline theories (e.g. TTB / WADD / Tallying / EW) —
    included with role='canonical'. `extra` is an optional dict of
    additional user-supplied theories (loaded via `--extra-yaml`) —
    included with role='extra'."""
    if target_col not in {"p_b_pooled", "p_b_within_subj_mean"}:
        raise ValueError(f"target_col {target_col!r} not supported.")

    pairs = list(zip(human_props["option_a"], human_props["option_b"]))
    human_p = human_props[target_col].to_numpy(dtype=float)

    plan: list[_ModelSpec] = []
    for label, th in base.items():
        plan.append(_ModelSpec(label=label, role="base", theory=th))
    for label, th in (intermediate or {}).items():
        plan.append(_ModelSpec(label=label, role="intermediate", theory=th))
    for label, th in surfaced.items():
        plan.append(_ModelSpec(label=label, role="surfaced", theory=th))
    for label, th in (canonical or {}).items():
        plan.append(_ModelSpec(label=label, role="canonical", theory=th))
    for label, th in (extra or {}).items():
        plan.append(_ModelSpec(label=label, role="extra", theory=th))

    per_stim_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for m in plan:
        # Every model uses the SAME base_seed for parameter sampling so
        # the same theory (e.g. a seed that survives untouched and shows
        # up in both `base` and `surfaced`) produces identical
        # predictions in both rows — no fabricated Monte-Carlo gap. The
        # tradeoff: the s-th "subject" across two different theories
        # shares the seed_override, but stdlib `random.seed(base_seed)`
        # at the start of `model_proportions_for_theory` resets the RNG
        # state per call, so each theory sees its own prior-faithful
        # parameter draws.
        preds = model_proportions_for_theory(
            m.theory,
            stimulus_pairs=pairs,
            validities=validities,
            rating_max=rating_max,
            n_subjects=n_subjects,
            base_seed=base_seed,
        )
        model_p = np.asarray([preds[p] for p in pairs], dtype=float)

        for (a, b), p_h, p_m, n_h in zip(
            pairs, human_p, model_p, human_props["n_trials"].to_numpy(),
        ):
            per_stim_rows.append({
                "model": m.label, "role": m.role,
                "option_a": str(list(a)), "option_b": str(list(b)),
                "p_b_human": float(p_h), "p_b_model": float(p_m),
                "n_trials_human": int(n_h),
            })

        mae, mse, r = summarize_fit(model_p, human_p)
        summary_rows.append({
            "model": m.label, "role": m.role,
            "n_stimuli": len(pairs),
            "mae": mae, "mse": mse, "pearson_r": r,
        })

    per_stim_df = pd.DataFrame(per_stim_rows)
    summary_df = pd.DataFrame(summary_rows)
    return per_stim_df, summary_df


# ---------------------------------------------------------------------------
# Plots.
# ---------------------------------------------------------------------------


def plot_scatter(
    per_stim_df: pd.DataFrame, path: Path, *,
    title: str | None = None,
    color_map: dict[str, Any] | None = None,
) -> None:
    """One subplot per model: human P(B) on x, model P(B) on y, plus y=x.
    `color_map` (model label → matplotlib color) is shared with `plot_bars`
    so the same model gets the same color in both figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = per_stim_df["model"].drop_duplicates().tolist()
    n = len(models)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(
        rows, cols, figsize=(4 * cols, 4 * rows), squeeze=False,
    )
    cmap = matplotlib.colormaps["tab10"]
    if color_map is None:
        color_map = {m: cmap(i % 10) for i, m in enumerate(models)}

    for i, m in enumerate(models):
        ax = axes[i // cols][i % cols]
        sub = per_stim_df[per_stim_df["model"] == m]
        ax.scatter(
            sub["p_b_human"], sub["p_b_model"],
            color=color_map.get(m, cmap(i % 10)), alpha=0.75,
            edgecolor="black", linewidth=0.4, s=42,
        )
        ax.plot([0, 1], [0, 1], color="0.6", linestyle=":", linewidth=0.8)
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel(r"Human $\hat{p}(B)$")
        ax.set_ylabel(r"Model $\hat{p}(B)$")
        role = sub["role"].iloc[0]
        ax.set_title(f"{m}  [{role}]", fontsize=10)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for j in range(n, rows * cols):
        axes[j // cols][j % cols].axis("off")

    if title:
        fig.suptitle(title, fontsize=11)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    else:
        fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_bars(
    summary_df: pd.DataFrame, path: Path, *,
    metric: str = "mae", title: str | None = None,
    color_map: dict[str, Any] | None = None,
) -> None:
    """Bar chart: per-model `metric` (default MAE) vs humans.
    `color_map` (model label → matplotlib color) is shared with
    `plot_scatter` so the same model gets the same color in both figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = summary_df.sort_values(metric).reset_index(drop=True)
    cmap = matplotlib.colormaps["tab10"]
    if color_map is None:
        color_map = {m: cmap(i % 10) for i, m in enumerate(df["model"])}
    fig, ax = plt.subplots(figsize=(max(6.0, 0.85 * len(df) + 2.0), 4.6))
    x = np.arange(len(df))
    ax.bar(
        x, df[metric].to_numpy(),
        color=[color_map.get(m, cmap(i % 10)) for i, m in enumerate(df["model"])],
        edgecolor="black", linewidth=0.4,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{m}\n[{r}]" for m, r in zip(df["model"], df["role"])],
        rotation=30, ha="right", fontsize=9,
    )
    ax.set_ylabel(r"$MSE_{\hat{p}(B)}$" if metric == "mse" else metric.upper())
    ax.set_title(title or f"{metric.upper()} of model vs human P(B)")
    ax.grid(axis="y", linestyle=":", linewidth=0.4, alpha=0.5)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Run-design compatibility check.
# ---------------------------------------------------------------------------


def _check_design_compatibility(
    run_dir: Path, *,
    human_validities: list[float],
    human_rating_max: int,
) -> None:
    """Soft-warn when the run's last-round design differs from the human
    task's. Validities/rating_max get pinned to the human values when
    sampling theory parameters, so a mismatch is tolerated — but worth
    flagging because surfaced theories may have been tuned on a
    slightly different design."""
    design = _last_round_design(run_dir)
    if design is None:
        print(
            f"[eval_hilbig] WARNING: could not read run design from "
            f"{run_dir} (no observations/state.json or empty rounds). "
            f"Proceeding without compatibility check.",
            file=sys.stderr,
        )
        return

    if (
        list(design["validities"]) != human_validities
        or int(design["rating_max"]) != human_rating_max
    ):
        print(
            f"[eval_hilbig] NOTE: autocog run validities="
            f"{design['validities']} rating_max={design['rating_max']} "
            f"differ from human task (validities={human_validities}, "
            f"rating_max={human_rating_max}). Replaying with human "
            f"values pinned; surfaced theories may have been tuned on "
            f"a slightly different design.",
            file=sys.stderr,
        )


# ---------------------------------------------------------------------------
# CLI.
# ---------------------------------------------------------------------------


def _gather_human_paths(path: Path) -> list[Path]:
    """Resolve `--human-data` to a list of dataset files. A directory
    expands to every `*.txt` under it (sorted); a file becomes a
    single-item list."""
    if path.resolve() == study2.EXPERIMENTS:
        return study2.prepare()
    if path.is_dir():
        files = sorted(path.glob("*.txt"))
        if not files:
            raise FileNotFoundError(f"No *.txt files under {path!s}")
        return files
    if path.is_file():
        return [path]
    raise FileNotFoundError(f"--human-data not found: {path!s}")


def _eval_one(
    human_data: Path,
    out_dir: Path,
    *,
    base: dict[str, Theory],
    surfaced: dict[str, Theory],
    intermediate: dict[str, Theory],
    canonical: dict[str, Theory],
    extra: dict[str, Theory],
    n_subjects: int,
    seed: int,
    target: str,
    run_dir: Path,
    check_design: bool = False,
) -> None:
    """Evaluate all theories on one human-data file; write CSVs + plots
    under `out_dir`. Validities and rating_max are extracted from the
    dataset itself so the script works for both Hilbig 2014 (binary,
    fixed validities) and Prolific HDM (1–5 ratings, different
    validities). `out_dir` is created lazily (only after model
    evaluation succeeds) so failed-design datasets don't leave behind
    empty directories."""
    df_human = load_human_choices(human_data)
    validities, rating_max = extract_human_design(df_human)
    n_features = len(df_human["option_a"].iloc[0])
    if n_features != len(validities):
        raise SystemExit(
            f"[eval_hilbig] {human_data} stimulus has {n_features} "
            f"features but validities has {len(validities)}; "
            f"data is malformed."
        )
    if check_design:
        _check_design_compatibility(
            run_dir,
            human_validities=validities,
            human_rating_max=rating_max,
        )

    human_props = compute_human_proportions(df_human)
    print(
        f"[eval_hilbig] {human_data.name}: n_participants="
        f"{df_human['participant'].nunique()} "
        f"n_unique_stimuli={len(human_props)} "
        f"validities={validities} rating_max={rating_max} "
        f"target={target}"
    )

    per_stim_df, summary_df = evaluate_models(
        base=base, surfaced=surfaced,
        human_props=human_props,
        validities=validities,
        rating_max=rating_max,
        n_subjects=n_subjects,
        base_seed=seed,
        target_col=target,
        intermediate=intermediate,
        canonical=canonical,
        extra=extra,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    per_stim_csv = out_dir / "eval_hilbig_per_stimulus.csv"
    summary_csv = out_dir / "eval_hilbig_summary.csv"
    per_stim_df.to_csv(per_stim_csv, index=False)
    summary_df.to_csv(summary_csv, index=False)

    try:
        import matplotlib
        cmap = matplotlib.colormaps["tab10"]
        color_map = {
            m: cmap(i % 10) for i, m in enumerate(summary_df["model"])
        }
        plot_scatter(
            per_stim_df, out_dir / "eval_hilbig_scatter.png",
            title=(
                f"Model vs human P(B) — run: {run_dir.name} — "
                f"{human_data.stem} — target={target}"
            ),
            color_map=color_map,
        )
        plot_bars(
            summary_df, out_dir / "eval_hilbig_bars.png", metric="mae",
            title=(
                f"MAE vs humans ({target}) — run: {run_dir.name} — "
                f"{human_data.stem}"
            ),
            color_map=color_map,
        )
        plot_msg = f"and PNGs under {out_dir}/"
    except ImportError as e:
        print(
            f"[eval_hilbig] WARNING: skipping PNG plots ({e}). "
            f"Install matplotlib to enable.",
            file=sys.stderr,
        )
        plot_msg = "(plots skipped — matplotlib missing)"

    print(summary_df.to_string(index=False))
    print(f"[eval_hilbig] wrote {per_stim_csv}, {summary_csv} {plot_msg}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=(
            "Evaluate base + surfaced models from an autocog run vs human "
            "stimulus choice proportions on Hilbig (2014) Exp 1."
        ),
    )
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--require-datasets", type=int,
                   help="Fail unless this many datasets are supplied and all are scored.")
    p.add_argument(
        "--human-data", type=Path,
        help=(
            "Human-data file or directory. A directory expands to every "
            "*.txt under it; each dataset gets its own output subdir "
            "named by file stem."
        ),
    )
    p.add_argument("--n-subjects", type=int, default=200)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--target", choices=["p_b_pooled", "p_b_within_subj_mean"],
        default="p_b_pooled",
        help="Which human aggregate to score models against.",
    )
    p.add_argument(
        "--out", type=Path, default=None,
        help="Output directory. Default: <run-dir>/analysis/eval_hilbig/.",
    )
    p.add_argument(
        "--include-canonical", action="store_true",
        help=(
            "Also evaluate every YAML theory under "
            "theories/heuristic_decision_making/ (TTB / WADD / Tallying "
            "/ EW) as a fixed-baseline reference, alongside the run's "
            "base / surfaced models."
        ),
    )
    p.add_argument(
        "--canonical-dir", type=Path, default=CANONICAL_YAML_DIR,
        help=f"Override canonical YAML dir. Default: {CANONICAL_YAML_DIR}",
    )
    p.add_argument(
        "--extra-yaml", type=Path, nargs="+", default=None, metavar="PATH",
        help=(
            "One or more YAML files and/or directories of YAMLs to "
            "include alongside the run's base/surfaced models. Files are "
            "loaded individually; directories load every *.yaml under "
            "them. Each theory is labelled by its filename stem and "
            "tagged with role='extra'."
        ),
    )
    p.add_argument(
        "--all-explored", action="store_true",
        help=(
            "Evaluate every unique theory the run ever entertained "
            "(across all rounds), not just round-0 base / final-round "
            "surfaced models. Theories are deduped by label and "
            "partitioned into role='base' (round-0 starts that didn't "
            "survive), role='intermediate' (proposed mid-run then "
            "killed), and role='surfaced' (un-killed in the last round)."
        ),
    )
    args = p.parse_args(argv)

    out_root = args.out or (args.run_dir / "analysis" / "eval_hilbig")
    out_root.mkdir(parents=True, exist_ok=True)

    intermediate: dict[str, Theory] = {}
    if args.all_explored:
        base, intermediate, surfaced = resolve_all_explored_theories(
            args.run_dir,
        )
    else:
        base = resolve_base_theories(args.run_dir)
        surfaced = resolve_surfaced_theories(args.run_dir)
    canonical: dict[str, Theory] = {}
    if args.include_canonical:
        canonical = load_canonical_theories(args.canonical_dir)
    extra: dict[str, Theory] = {}
    if args.extra_yaml:
        extra = load_yaml_theories(args.extra_yaml)
    print(
        f"[eval_hilbig] base={list(base)} "
        f"intermediate={list(intermediate)} surfaced={list(surfaced)} "
        f"canonical={list(canonical)} extra={list(extra)} "
        f"n_subjects={args.n_subjects} seed={args.seed}"
    )

    if args.human_data is None and study2.is_archive(args.run_dir):
        human_paths = study2.prepare(run_dir=args.run_dir)
        args.human_data = human_paths[0].parent
    else:
        args.human_data = args.human_data or HUMAN_DATA_DEFAULT
        human_paths = _gather_human_paths(args.human_data)
    if args.require_datasets is not None and len(human_paths) != args.require_datasets:
        p.error(f"Expected {args.require_datasets} datasets, found {len(human_paths)}")
    print(
        f"[eval_hilbig] {len(human_paths)} human dataset(s) under "
        f"{args.human_data}"
    )

    failures: list[tuple[str, str]] = []
    for idx, hp in enumerate(human_paths):
        out_dir = out_root if len(human_paths) == 1 else out_root / hp.stem
        try:
            _eval_one(
                hp, out_dir,
                base=base, surfaced=surfaced,
                intermediate=intermediate, canonical=canonical, extra=extra,
                n_subjects=args.n_subjects, seed=args.seed,
                target=args.target, run_dir=args.run_dir,
                check_design=(idx == 0),
            )
        except ValueError as e:
            # Theory/data design mismatch (e.g. 5-feature surfaced theory
            # on a 4-feature dataset). Keep going so the rest of the
            # datasets still get evaluated — incompatibility is a property
            # of (run, dataset), not a bug in this script.
            print(
                f"[eval_hilbig] SKIPPED {hp.name}: {e}",
                file=sys.stderr,
            )
            failures.append((hp.name, str(e)))
    if failures:
        print(
            f"[eval_hilbig] {len(failures)}/{len(human_paths)} dataset(s) "
            f"skipped due to theory/data design mismatch:",
            file=sys.stderr,
        )
        for name, err in failures:
            print(f"  - {name}: {err}", file=sys.stderr)
    if len(failures) == len(human_paths) or (failures and args.require_datasets is not None):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

[![arXiv Badge](https://img.shields.io/badge/arXiv-B31B1B?logo=arxiv&logoColor=fff&style=for-the-badge)](https://arxiv.org/abs/2606.26448) 


# AutoCog

This repository contains the code for the project Closing the Loop to Discover Psychological Theories with an Automated Cognitive Scientist

<p align="center">
  <img src="AutoCog.png" />
</p>

**Automated cognitive scientist — an adversarial theory-debate framework.** The
researcher provides two seed theories (and their executable model
instantiations). Each theory is owned by an LLM agent that steelmans the
opponent, proposes an experiment plus a computable metric where its own model
should win, validates the design on simulated data, runs it on (real or
simulated) humans, and interprets the results. An arbiter then picks a winner
and guides synthesis of a new theory. Repeat for N rounds.

> This is **research code**. The priority is accuracy and readability over
> performance.

---

## 1. Get the code (with submodule)

`vendor/sweetbean` is a git submodule, needed only for the online (Firebase +
Prolific) experiments. Clone with it, or initialise after the fact:

```bash
git clone --recurse-submodules <repo-url>
# or, in an existing clone:
git submodule update --init --recursive
```

## 2. Environment

Python `>=3.11`. The project is managed with **`uv`**:

```bash
uv sync                              # core deps from pyproject.toml + uv.lock
uv pip install -r requirements.txt   # adds anthropic, openai, torch, autora* (git)
```

`uv sync` alone is **not enough** — `requirements.txt` carries the LLM SDKs and
the AutoRA stack (and pulls in `matplotlib`/`scikit-learn` transitively). The
`git+https` deps in `requirements.txt` (`auto-prompt`, `sweetbean`, `autora*`)
track their `@main` branch; re-run that command to pull newer upstream commits.

Everything is run **from the repository root** — that is what puts `src.*` and
`scripts.*` on the import path.

> **Note on `pip install -e .`:** it does *not* give you an importable
> `autocog` package. The framework lives in `src/` and is imported as `src.*`.
> The package declaration in `pyproject.toml` is aspirational, not
> load-bearing.

## 3. Secrets (API keys)

LLM calls read keys from a `.env` file at the repo root (loaded via
`python-dotenv`). It is git-ignored, so it never ships with the repo — create
it yourself:

```bash
GEMINI_API_KEY=...      # default provider (google-genai also accepts GOOGLE_API_KEY)
ANTHROPIC_API_KEY=...   # provider=anthropic
OPENAI_API_KEY=...      # provider=openai
OPENROUTER_API_KEY=...  # provider=openrouter (open-weight models, e.g. deepseek/deepseek-v4-pro-0813, z-ai/glm-5.3)
# AI_SANDBOX_KEY=...    # only for provider=princeton (Princeton AI Sandbox)
```

Supported providers: `gemini` (default), `anthropic`, `openai`, `princeton`,
`openrouter`, `mock` (see [src/llm.py](src/llm.py)).

> **`--llm_provider mock` is NOT an offline dry run.** `MockClient` is a
> unit-test fixture that replays a caller-supplied list of canned responses;
> `make_client` constructs it with an *empty* list, so it raises
> `MockClient exhausted canned responses` on the first LLM call. Separately,
> `AutoCog.from_yaml` builds its client eagerly from `configs/default.yaml`
> before the CLI provider is applied, so a keyless run fails there first.
> **Running the discovery loop requires a real API key.** The mock provider is
> useful only inside the test suite, which supplies its own canned responses.
> Everything under [§7](#7-regenerating-the-analyses) runs offline, because it
> reads the committed `results/` tree instead of calling an LLM.

## 4. Run the tests

Tests live in `tests/` and add the repo root to `sys.path` via
[tests/conftest.py](tests/conftest.py), so run `pytest` **from the repo root**:

```bash
uv run pytest -q                              # full suite
uv run pytest -q tests/test_jsd.py            # one file
uv run pytest -q -k recovery                  # by keyword
```

Most tests are offline unit tests; a few integration tests
(`test_anthropic_client.py`, …) need API keys and network.

[tests/test_entry_points_importable.py](tests/test_entry_points_importable.py)
is the "is this repo runnable" guard. It imports every `main*.py` and
`scripts/**.py` in a **subprocess**, reproducing `python scripts/foo.py`
exactly — the script's own directory on `sys.path[0]`, not the repo root — so a
script that forgets its `sys.path` bootstrap cannot pass by accident. Entry
points that genuinely cannot import in a plain checkout are listed in that
file's `UNAVAILABLE` map, each pinned to the reason it fails, so the exclusion
list cannot silently rot.

## 5. Run the framework

Entry points are the root `main*.py` scripts (argparse-driven, run from root):

| Script | Domain / purpose |
| --- | --- |
| `main_decision_making_binary.py` | decision making, binary cues — the main pipeline |
| `main_ablation_binary.py` | same, plus the Stage-0 ablations & controls |
| `main_heuristic_decision_making.py` | heuristic decision making (graded / cardinal cues) |
| `main_*_online.py` | live online variants (Firebase + Prolific) |

These all consume tokens — there is no free dry-run mode (see the note in
[§3](#3-secrets-api-keys)). Start with `--n_rounds 1` to check the wiring
cheaply before committing to a full five-cycle run.

```bash
# Smallest real run: one cycle. Default provider gemini / gemini-3.1-pro-preview.
uv run python main_decision_making_binary.py \
  --ground_truth ttb_sampling --n_rounds 1

# One ablation condition, one cycle
uv run python main_ablation_binary.py \
  --condition baseline --ground_truth ttb_sampling --n_rounds 1

# The full five-cycle run used in the paper
uv run python main_ablation_binary.py \
  --condition baseline --ground_truth ttb_sampling --n_rounds 5
```

To check that every *analysis* still runs without spending anything:

```bash
bash scripts/smoke_analyses.sh          # all groups, ~2 min
bash scripts/smoke_analyses.sh fig3     # one group
```

Key `main_ablation_binary.py` flags:
`--condition {baseline,jsd_metric,neutral_proposer,blind_design}`,
`--ground_truth` (canonical `*_sampling` theories + non-canonical stress-test
baselines), `--n_rounds`, `--gt_epsilon`/`--gt_seed` (ground-truth action
noise), `--design_seed` (blind_design), `--run_id`, `--out_path`. Run any
script with `-h` for the full list.

### Batch wrappers (`scripts/run_*.sh`)

`run_ablation_smoke.sh`, `run_blind_design.sh`, `run_online_*.sh`, etc. sweep
ground truths × seeds, write one log per run under `logs/`, and call a
summary/scoring script at the end (e.g. `score_blind_design.sh` →
`scripts/recovery_correlation.py`).

> **Gotcha for fresh clones / cloud agents:** these scripts begin with
> `source /Users/aj9225/Local/autograd/.autograd-gecco/bin/activate`, a
> machine-specific venv path. Edit that line to `source .venv/bin/activate` (or
> your venv) before running them anywhere else. Most accept `LLM_PROVIDER=mock`
> for a free harness check.

## 6. Repository map

```text
main*.py                 entry points (run from repo root)
src/                     the framework (imported as src.*)
  autocog.py               AutoCog orchestrator (the debate loop)
  theory.py, theory_generator.py, improver.py, arbiter.py
  llm.py                   provider clients (gemini/anthropic/openai/princeton/openrouter/mock)
  controls.py, ablations.py, jsd.py   control / ablation variants & the JSD metric
  experiment.py, observation.py, metric.py, feedback.py
  decision_making_binary_features/  heuristic_decision_making/
  prompts/                 prompt templates
theories/heuristic_decision_making/   seed + ground-truth theory YAMLs
configs/                 LLM/run configs (default.yaml, mock.yaml, jsd_threshold.json)
scripts/                 analysis & plotting (plot_*.py, recovery_*.py, eval_*.py)
  preregistration/         the preregistered follow-up study (build / run / analyse)
  run_*.sh / score_*.sh    batch sweep + scoring wrappers
  smoke_analyses.sh        runs every reported analysis (see §7)
tests/                   pytest suite (conftest puts the repo root on sys.path)
results/                 committed run outputs (see below)
logs/                    per-run logs (git-ignored)
vendor/sweetbean         git submodule
```

### The `results/` tree

Run outputs are **committed**, so the paper's figures can be regenerated
without re-running the (expensive, non-deterministic) LLM loop:

```text
results/recovery/                        synthetic ground-truth recovery, binary cues
                                           <family>/noise=<eps>/dmb_ground_truth_*_run<N>/
  analysis/                                derived tables + figures (recovery_long.csv,
                                           per_model/, llmasjudge/) that stats.py reads
results/human_decision_making_binary/    closed-loop run with humans, binary  (ttb+wadd)
results/human_decision_making_cardinal/  closed-loop run with humans, cardinal (ttb+tallying)
results/controls/                        ablations & controls (ablation_stage0, proposer_comparison,
                                           condition_blind_design, seed_gt_control, random, …)
results/preregistration/                 preregistered follow-up study data + figures
results/research_teams/                  anonymized comparison table for Figure 6
results/hilbig2014/                      Hilbig & Moshagen (2014) human dataset (exp1.txt)
results/stats/                           every number quoted in the paper, in one
                                           table (output of scripts/stats.py)
```

Inside a run directory, `pi_1` and `pi_2` are the two theory slots and
`theory_generator_pi_N` the generated replacements. **Those names are on-disk
data** — the analysis scripts glob for them — so they were deliberately left
unchanged when the `AutoPi` class was renamed to `AutoCog`.

## 7. Regenerating the analyses

To reproduce **participant-level log marginal likelihood (SI Tables S3 and S5)**,
run the following command from the repository root. No API key is required.

```bash
uv run --script scripts/participant_lml/run.py
```

This command scores both human studies from the archived choices, computes the
three paired bootstrap intervals and rebuilds the recovery comparisons from
[saved model means](results/participant_lml/recovery_scores.csv). It writes
the tables to `build/participant_lml/`. See the [analysis instructions](scripts/participant_lml/README.md)
to rescore all 75 simulated runs from their original trials or compare your
output with the [published tables](results/participant_lml/).

To reproduce **SI Table S4** from the [aggregate simulation scores](results/participant_lml/range_scores.csv),
run the parameter-range sensitivity analysis separately.

```bash
uv run --script scripts/participant_lml/table_s4.py
```

The command writes the [table](results/participant_lml/table_s4.csv) and
both comparisons for each of 3,900 simulated datasets to `build/participant_lml/`.
The [simulation instructions](scripts/participant_lml/README.md#parameter-range-sensitivity-si-table-s4)
describe how to regenerate the choices and rescore the models.

To reproduce **Figure 3B** from the archived ratings, run this command from
the repository root. It requires no API key.

```bash
uv run --script scripts/plot_similarity.py --figure3b
```

The [summary table](results/recovery/analysis/llmasjudge/figure3b.csv) and
[panel](results/recovery/analysis/llmasjudge/similarity_bar_swarm_joint.pdf)
are in `results/recovery/analysis/llmasjudge/`. The script also writes PNG and
SVG copies. Use `--out-dir` to write to another directory.

The judge saw each model's description and code. The script checks the three
ratings against the model score saved to three decimal places in
`judge_similarity_joint.csv`. At each action noise level (0, 0.5 and 0.75),
the dots show all 30 model scores. The two final models from each run share
data and search history, so we average their scores first. The bars show the
mean and the error bars show one SEM across 15 runs, five each for Take-the-Best,
Tallying and WADD. The paper excludes the fully random condition (noise 1.0).

To reproduce **SI Figure S5**, run the following command from the repository
root. It groups the [saved classifications](results/recovery/analysis/behavioral/finalists.csv)
by run and draws the [preference comparison](results/recovery/analysis/behavioral/FigureS5.pdf).

```bash
uv run --script scripts/figure_s5/run.py
```

Add `--recompute --jobs 4` to evaluate all 120 archived predictors again.
The [analysis instructions](scripts/figure_s5/README.md) explain the tests
for preferences and ties, the fully randomized control and the output files.

To recreate **Figure 6** from the [anonymized results table](results/research_teams/results_table.csv),
run this command from the repository root.

```bash
uv run --script scripts/plot_research_teams.py
```

The script writes the PDF and two PNGs to `paper_figures/`. Only the
[full analysis](scripts/research_teams/README.md) requires the participant
data and the teams’ final models.

To reproduce the **Study 1 fixed-weight WADD comparison** reported alongside
Figure 4, run the following command from the repository root.

```bash
uv run --script scripts/eval_wadd_sensitivity.py
```

This post hoc analysis compares the WADD seed (`seed_wadd`, `pi_2`), WADD with
the stated cue validities as weights (`stated_wadd`) and the selected Non-linear
Subjective Weighting Model (`selected`, `pi_4`). The fixed version sets every
cue multiplier to one and keeps the seed's inverse temperature and lapse
ranges. The script averages predictions over 200 simulated participants
per model and experiment (random seed 0). It fits no parameters.

For Study 1, the script calculates MSE across option pairs in each experiment
and averages the ten MSEs. For Hilbig & Moshagen (2014), Experiment 1, it
averages squared errors across 24 pairs. The SEM uses the same units in each
case. The [summary, experiment scores and pair predictions](results/human_decision_making_binary/ttb+wadd/analysis/wadd_sensitivity/)
are archived together. The command writes a fresh copy to `build/wadd_sensitivity/`.

The following commands use the committed `results/` tree. They run without
repeating the LLM loop.

```bash
# Figure 3A — recovery of the canonical strategies (Pearson r / MSE / autocorr).
# The defaults are the reported configuration: results/recovery, the three
# canonical *_sampling families, at epsilon in {0.0, 0.5, 0.75}.
uv run python scripts/recovery_correlation.py

# Figure 3A — per-family recovery panels
uv run python scripts/plot_recovery_per_model.py \
  --families ttb_sampling wadd_sampling tallying_sampling --noises 0.0 0.5 0.75

# Figures 4-5 — theory lineage + leaderboard for the human runs
uv run python scripts/plot_autocog_convergence.py

# Figure 4G-J — generalisation to Hilbig & Moshagen (2014)
uv run python scripts/eval_hilbig.py --run-dir results/human_decision_making_binary/ttb+wadd

# Summary statistics and exploratory cycle trends -> results/stats/
uv run --no-sync python scripts/stats.py
uv run --no-sync python -m pytest -q tests/test_cycle_slopes.py tests/test_study2.py tests/test_export_study2.py
```

`scripts/stats.py` collects summary statistics (value, SEM, n, source) in
`results/stats/stats_results.csv` plus a rendered `stats_summary.{png,pdf}`. It
reads the derived tables under `results/recovery/analysis/`, so run
`recovery_correlation.py` and `plot_recovery_per_model.py` first if those are
stale.

`results/recovery/` also holds `noise=1.0` runs. That is not a reported noise
level — it is the source of the synthetic `random` family baseline, which
`recovery_correlation.py` pulls in on its own.

Most scripts write into an `analysis/` subdirectory of the tree they read;
pass `-h` for the flags.

### Exploratory cycle trends in Studies 1 and 2

The SI reports the change in mean squared error (MSE) across cycles under
“Human experiments.” For each of the ten experiments in a study, we fit an
ordinary least squares regression of MSE on cycle (1–5). Each retained
non-seed model contributes one score per cycle in which it appears. This gives
nine scores per experiment, one in cycle 1 and two in each of cycles 2–5.

We compared the mean of the ten slopes with zero using a two-sided one-sample
*t*-test. Eight of the ten Study 1 slopes were negative.
The mean slope was −0.01391 per cycle, *t*(9) = −2.02,
*p* = 0.0745. In Study 2, nine slopes were negative. The mean was −0.00637
per cycle, *t*(9) = −2.84, *p* = 0.0193.

Each study followed a single run. The test assumes independent slopes, but
AutoCog designed experiments in pairs and used earlier observations to revise
the models. We therefore treat both tests as exploratory.

The [statistics table](results/stats/stats_results.csv) also reports slopes
for Pearson correlation. We retain the original mixed models as secondary
comparisons. Their experiment-specific intercepts do not account for the
identical scores a retained model receives across cycles on a given experiment.
Figures 4C–D and 5C–D show model means and standard errors across experiments.

### Study 2 discovery data (Figure 5C–F)

Download the [corrected trial data](results/human_decision_making_cardinal/ttb+tallying/analysis/corrected/trials.csv)
and [session correction log](results/human_decision_making_cardinal/ttb+tallying/analysis/corrected/correction_log.csv).
The [data README](results/human_decision_making_cardinal/ttb+tallying/analysis/corrected/README.md)
describes the 218 retained sessions, explains the 45 reassignments and shows
how to reproduce both CSVs with Python’s standard library.

After the environment setup in section 2, run these commands from the repository root.

```bash
uv run --no-sync python scripts/plot_human_dataset_figures.py \
    --dataset hdm_full_prolific_run_full --refresh --discovery-only
uv run --no-sync python scripts/stats.py
uv run --no-sync python -m pytest -q tests/test_study2.py
```

The original export grouped responses by position after collection. This assigned
45 of 218 retained sessions to the other experiment in the same cycle. The archived
files already correct 12 in cycle 2. The remaining 33 come from cycles 3–5.

`scripts/study2.py` matches each session to a single experiment using its ordered
option pairs and their repetition counts. It then uses that experiment's cue
validities from `observations/state.json`. The regression test checks all 20,544
choices against a separate reconstruction from recruitment slots. The analysis
reads the ten current JSONL files once each and writes local inputs under
`analysis/.cache/study2/`. The evaluator checks the saved designs when you copy the
run, even if you copy only `observations/`. It reads the copy's own responses.
The historical exports in `observations/self_exp/` and `prolific_exp/` remain available
for comparison. Use a separate directory for `--exp-out`.

The first command replays the saved models with 200 simulated participants per
experiment and seed 0. It refreshes both evaluation tables in `analysis/eval_run_self/`
and the four discovery panels in `analysis/figures/`. The final mean MSE across
the ten experiments is 0.0155 for Diminishing Returns and 0.0165 for Satisficing
(paired test, *p* = 0.847). Each calibration panel has 84 experiment–pair combinations.
Pearson correlations exclude experiments with constant predictions. Seven
experiments contribute to the TTB mean, nine to Tallying and ten to each finalist.

We estimated the change in MSE across cycles separately for each experiment.
Excluding the seeds left one model in cycle 1 and two in each later cycle. Models
that persisted across cycles had identical scores each time. We therefore tested
the ten experiment slopes against zero (mean −0.00637 per cycle, *t*(9) = −2.84,
two-sided *p* = 0.019). The statistics table also retains the earlier random-intercept
models for comparison. They do not account for repeated scores from the same model.
The trend describes the saved sequence. It cannot tell us which models a new
discovery run would select with corrected assignments.

The Figure 5 smoke check requires all ten datasets to succeed and draws its panels
from the temporary evaluation tables generated during that run.

### Checking that every analysis still runs

```bash
bash scripts/smoke_analyses.sh            # every group, ~4 min
bash scripts/smoke_analyses.sh fig3       # fig1 | fig3 | fig4 | fig5 | fig6 | si | loop
KEEP=1 bash scripts/smoke_analyses.sh     # keep the outputs to eyeball
```

One analysis per reported result, at deliberately tiny sample sizes: it checks
that each script can still find its inputs and run to completion, **not** that
it reproduces the paper's numbers. Exit status is non-zero if any analysis
fails, and anything that cannot run here is reported as an explicit `SKIP` with
its reason (missing credentials or uncommitted raw data) so a gap never reads as
coverage.

**It does not modify `results/`.** That tree is the paper's record. Every
analysis writes into a temp directory where it accepts an output flag; a few
hardcode a path inside `results/`, so the script snapshots git's view of
`results/` up front and reverts exactly what the run touched on exit. It
reverts only paths that changed *during* the run, leaving pre-existing local
edits alone.

## 8. Scope

AutoCog covers **multi-attribute decision making**. The category-learning
domain (GCM / RULEX / SUSTAIN on the Shepard I–VI structures) and the Centaur
simulated-participant backend belonged to the earlier `autopi` prototype and
are deliberately **not** part of this repository;
[tests/test_no_category_learning.py](tests/test_no_category_learning.py) keeps
them from creeping back in.

The LLM-as-judge analysis is **mechanism similarity only** — a continuous
score in [0, 1] from `scripts/judge_similarity.py`, plotted by
`scripts/plot_similarity.py`. The earlier binary family/algorithm-match rubric
(`judge_runs.py` and its plots) is not reported in the paper and has been
removed. Historical `judge_results*.csv` files still sit under `results/`.

## 9. Conventions

- **Run from the repo root** so `src.*` and the seed YAMLs resolve.
- **Don't commit on the maintainer's behalf** — propose changes for review (see
  [.claude/CLAUDE.md](.claude/CLAUDE.md)).
- **TDD with analytical tests**: prefer tests against a known closed-form value
  over ordering/sanity bounds.
- Python style: `snake_case` functions, `PascalCase` classes,
  `UPPER_SNAKE_CASE` constants. Plotting entry points are named `plot_*.py`.
- **Check the logs** under `logs/` after any batch run before trusting results.

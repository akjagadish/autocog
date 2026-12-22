# Figure 6 — Research teams and AutoCog

[The registered analysis](https://osf.io/3f2me/) compares Diminishing Returns
WADD with three reference models and five research teams’ final models.
Each comparison scores both models on the same held-out choices. Reference
comparisons use all five teams’ data. Each team comparison uses the other
four teams’ data. The test sets differ, so the row order carries no rank.

## Recreate Figure 6 from the table

Run this command from the repository root. The plotter needs only the
[anonymized CSV](../../results/research_teams/results_table.csv) and its
plotting dependencies, which `uv` installs automatically.

```bash
uv run --script scripts/plot_research_teams.py
```

With Python 3.11 or later, you can also run the script directly.

```bash
python -m pip install reportlab==5.0.0 pymupdf==1.26.7
python scripts/plot_research_teams.py
```

Both commands write `Figure6.pdf`, `Figure6.png` and `Figure6_600dpi.png` to
`paper_figures/`. For the paper’s typography, use `--font-dir` with a folder
containing `Arial.ttf` and `Arial Bold.ttf`. The script checks the macOS system
fonts by default and falls back to Helvetica when Arial is unavailable.

The CSV preserves the registered table’s unrounded differences, 95% bootstrap
intervals and outcomes. The first three rows are reference models. The next
five share a generic label. Their positions give Team 1 through Team 5 in both
panels, so preserve the row order. The table omits the two intermediate LML
estimates and the notes column.

## Check the code without study inputs

From the repository root, use a Python 3.12 environment with the NumPy and
SciPy versions from the analysis run.

```bash
cd scripts/research_teams
python -m pip install numpy==1.26.4 scipy==1.13.1
python check_attachments.py
python check_comparison.py
python check_reference_models.py ../..
```

The first two commands after installation check the registered simulation and
metrics, data loader, exclusion rules, paired bootstrap and output tables on
synthetic examples. The last compares the three Python reference models with
the prediction functions in the repository’s theory YAML files.

## Run the analysis with the study inputs

The participant records and five team model files are separate from this
repository. Keep the private package under `private/teams_data_and_models/`.
Each source folder contains `model/final_model.py` and a directory for each
experiment under `data/round_*/experiments/`. Each experiment requires
`meta.json`, `participant_report.csv` and `data.csv`.

Copy `config.example.json` to `config.json`. Replace the five placeholder
folder names in `team_data` and `team_models`. Each `team_data` value must
match the `team_id` in the trials and the model’s `OWN_DATA`. Use the original
files, source identifiers and experiment IDs. These determine random draws
and the order of the anonymous rows. The loader excludes surplus sessions
and skips the AutoCog run’s own choices.

Run these commands from `scripts/research_teams/` in the same environment.
Use only trusted model files because the simulator imports them as Python.

```bash
python load_data.py --config config.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python comparison.py \
  --config config.json --out runs/figure6 --jobs 4 --registration-approved
python -m pip install reportlab==5.0.0 pymupdf==1.26.7
python ../plot_research_teams.py runs/figure6/public/results_table.csv \
  --out-dir runs/figure6/figure
```

An explicit CSV path selects the new analysis output. Keep the run directory
private. Its `internal/` folder contains source identifiers, participant
scores and the run log.

## How the table maps to the panels

- **A** uses 20,000 draws for mean squared error (MSE). The analysis
  averages squared errors over pairs within each eligible experiment,
  then over experiments with at least two participants.
- **B** uses two independent sets of 2,000,000 draws for log marginal
  likelihood (LML). The analysis combines both likelihood estimates for
  each participant and averages log likelihoods over participants. Models
  with only discrete or fixed parameters use exact enumeration for both panels.
- **Differences** in the CSV equal the comparison model’s score minus
  Diminishing Returns WADD’s score. Panel A retains that sign. Panel B
  negates the LML difference and reverses the interval endpoints to show loss.
- **Intervals** use 10,000 paired bootstrap resamples with fixed predictions.
  Within an experiment of size *n*, each resample draws *n* − 1 participants
  with replacement and weights each draw by *n*/(*n* − 1). Participants from
  one-person experiments form one group per source for the same resampling
  procedure. The run log calls this rule `revised`. The older rule named
  `registered` appears in the synthetic checks only.

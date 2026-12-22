# Participant-level log marginal likelihood

Run these commands from the repository root. They use the archived AutoCog
experiments and require no API key. For the parameter-range sensitivity
analysis, see [SI Table S4](#parameter-range-sensitivity-si-table-s4) below.

## Post hoc fit (SI Tables S3 and S5)

The following command evaluates the choices used to develop the models.

```bash
uv run --script scripts/participant_lml/run.py
```

The default command recomputes the human results from choices and rebuilds
the recovery table from [saved simulation scores](../../results/participant_lml/recovery_scores.csv).
Use `--analysis human` or `--analysis recovery` to run either part alone.
The program writes aggregate CSV files to `build/participant_lml/` or the
directory specified with `--out-dir`. Compare them with the
[reference files](../../results/participant_lml/).

| Output | Contents |
| --- | --- |
| `table_s5.csv` | Mean squared error (MSE) and mean log marginal likelihood (LML) for both seeds and both finalists in each human study |
| `human_models.csv` | Mean LML for all seven models per study |
| `paired_differences.csv` | Mean within-participant differences (first minus second) and 95% bootstrap intervals |
| `table_s3.csv` | Recovery counts and median differences by strategy and action noise |
| `recovery_runs.csv` | The two comparisons for each of 75 runs |

## Human studies

[Study 1](../../results/human_decision_making_binary/ttb+wadd/) has 247 sessions
and [Study 2](../../results/human_decision_making_cardinal/ttb+tallying/) has 218.
The reader groups choices by participant within each observation file. In
Study 2, it matches each session to the experiment in the same cycle with the
same set of ordered option pairs. This reassigns 33 sessions and retains all
20,544 trials. The reader leaves the source files unchanged.

The score for one participant is the log of the mean likelihood across
parameter draws. Each draw applies to **all** the participant's choices.
For each option pair, the conditional likelihood is binomial with a fixed
probability of choosing B. None of the 14 human-study models uses previous
choices. The analysis therefore cannot establish whether participants relied
on choice history.

[models.py](models.py) implements the models and their parameter ranges.
[human.py](human.py) combines two independent sets of 200,000 draws on the
likelihood scale. It retains three decimals per participant, as in the original
scoring files. It computes the paired differences before rounding the study
means for display. Each bootstrap sample resamples participants with replacement
within one study and uses the same indices for both models. The intervals are
the 2.5th and 97.5th percentiles of 10,000 paired means (seed 7, Study 1
followed by Study 2).

MSE uses the [existing prediction routine](../eval_human.py) with 200 draws
and seed 0. It compares predicted and observed choice proportions for each
pair and weights the ten experiments equally. Mean LML weights participants
equally. Higher LML and lower MSE indicate better fit.

## Recomputing the recovery scores from trials

The full replay runs the archived model code. Use a trusted checkout.
To check the setup on one run with a small number of draws, use

```bash
uv run --script scripts/participant_lml/run.py --analysis recovery --replay \
  --run recovery-alternating-0-1 --draws-per-set 2
```

The draw cap produces a test file under `preview/`. Omit the cap to run at
the published draw counts. A single run writes its model means under `replay/`.
Only a complete, uncapped replay produces `recovery_scores.csv` and the pooled
table. The original scoring jobs took about 149 CPU hours in total. The
following command uses four workers, each processing one run at a time.

```bash
uv run --script scripts/participant_lml/run.py --analysis recovery --replay --jobs 4
```

[recovery_plan.csv](recovery_plan.csv) identifies the two seeds, two finalists
and generating model for each [archived run](../../results/recovery/). One
Take-the-Worst run retained a seed as a finalist, giving 374 distinct
run/model combinations. [replay.py](replay.py) checks each model's source and
parameter ranges against its archived ID. It applies the run's action noise
to the generator. The plan gives the number of draws in each of two sets.

* `counts` uses binomial likelihoods. `sampling` draws fresh internal model
  randomness for every presentation.
* `history` conditions on earlier choices in the participant's recorded
  sequence. `history_cached` reuses predictions for histories that agree on
  every entry the specific model reads.
* In the eight runs with a history-dependent model, the scorer removes the
  binomial coefficient from count scores so all models use the sequence
  likelihood. The other 67 runs use binomial likelihoods.

The scorer clips choice probabilities to [1e-12, 1 − 1e-12]. It retains six
decimals for each simulated participant's log likelihood in each set and
combines the two sets on the likelihood scale. Small numerical differences
can arise across systems.

[recovery.py](recovery.py) compares mean LML in nats per participant within
each run. In 74 of 75 runs the better finalist exceeded both seeds. The
median of the generating model's advantage across runs was 3.88 nats over
the better seed and 0.51 nats over the better finalist. The Random row pools
the 15 runs with action noise 1.

## Parameter-range sensitivity (SI Table S4)

To reproduce both columns of [Table S4](../../results/participant_lml/table_s4.csv),
run

```bash
uv run --script scripts/participant_lml/table_s4.py
```

The command reads [range_scores.csv](../../results/participant_lml/range_scores.csv)
and writes two files to `build/participant_lml/` or the directory given by
`--out-dir`.

* `table_s4.csv` gives the number of datasets in each condition and the number
  in which the generating model ranked first under each scoring rule.
* `range_comparisons.csv` identifies the best distinct alternative for each
  dataset and reports both LML differences (generator minus alternative),
  their Monte Carlo standard errors and the two first-place indicators.

### What changes between columns

For each of the 45 Figure 3A runs, we simulated ten new datasets per
condition. We kept the experimental designs, sample sizes, action noise and
candidate models fixed. Each dataset contains ten experiments with 25
simulated participants each. Eight conditions cover all 45 runs. The two
cue-weight conditions apply only to the 15 WADD runs. This gives 3,900
datasets in total.

[range_simulation.py](range_simulation.py) draws one parameter vector per
participant. The original uniform ranges are [0.1, 20] for inverse temperature,
[0, 0.5] for lapse probability and [0, 1] for each WADD cue weight.
Each row of Table S4 specifies which ranges changed for simulation. Within
each replicate, conditions share the same underlying random numbers.
Action noise acts separately on the resulting probabilities.

The score file contains six rows per dataset. Each row reports the sum of
participant LMLs in nats (`total_lml`) and its Monte Carlo standard error
(`mc_se`). Five rows use the original ranges to score the generator, both
seeds and both finalists. The sixth rescores the generator with the ranges
used for simulation. Both comparisons use the same choices and the same
highest-scoring distinct alternative. In the original-range condition the
two generator estimates use independent draws from the same distribution.

We excluded `pi_3` as a duplicate of the generator in the five Tallying runs
with zero action noise. The simulation code checks the parameter ranges and
compares predictions at 500 shared draws per experiment. A first-place
finish requires a lead **greater than one nat and greater than twice the
Monte Carlo standard error of the difference**. The code combines the two
models' Monte Carlo standard errors in quadrature.

For example, with lapse probabilities drawn from [0, 1], the generating
model ranked first in 386 of 450 datasets under the original scoring ranges
and in all 450 with matching ranges. For inverse temperatures drawn from
[10.05, 20], the count was 410 of 450 in both columns.

### Regenerate the choices and model scores

The replay executes the archived prediction functions. Use a trusted
checkout. For a quick check of one run, use

```bash
uv run --script scripts/participant_lml/table_s4.py --replay --preview --run recovery-wadd_sampling-0.5-2
```

The preview uses two draws per set and writes only to `range_preview/`.
Omit `--preview` for the published draw counts. A single run writes scores
under `range_replay/`. To regenerate the complete score file, comparisons
and table with four workers, run

```bash
uv run --script scripts/participant_lml/table_s4.py --replay --jobs 4
```

The original scoring jobs took about 119 CPU hours in total. For most
models we used two sets of 200,000 draws, each split into eight batches.
For the three models with internal sampling we used two sets of 2,000 or
400 draws, each split into 20 batches. The program averages likelihoods
across equal-sized batches before taking logs. It estimates Monte Carlo
variance by leaving out one batch at a time for all participants in an
experiment, then adds the variances across independent experiments.

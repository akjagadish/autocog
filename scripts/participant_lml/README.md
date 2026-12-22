# Participant-level log marginal likelihood

Run these commands from the repository root. They use the archived AutoCog
experiments and require no API key. The analysis evaluates the choices that
the models were developed on. It measures post hoc fit.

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

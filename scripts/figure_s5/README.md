# Figure S5. Preference matches by generating rule

This exploratory analysis compares the preferences of the two finalists in
each AutoCog run with the rule assigned to that run. The calculation uses
the models' predicted choice probabilities. It requires no LLM ratings,
human choice records or API keys.

## Reproduce the figure

From the repository root, run

```bash
uv run --script scripts/figure_s5/run.py
```

This reads the [120 saved classifications](../../results/recovery/analysis/behavioral/finalists.csv),
recalculates the run counts and draws the panel. To compute the classifications
from the original model code as well, run

```bash
uv run --script scripts/figure_s5/run.py --recompute --jobs 4
```

The second command executes archived Python predictors. Use a trusted checkout.
The program checks each predictor, policy and parameter specification against
the fingerprint in [candidates.csv](candidates.csv) before evaluation. The
file maps each candidate ID to its rule, action noise, replicate and model
label in the final round of the [recovery runs](../../results/recovery/).
The scoring workers receive only the ID, predictor and parameter specification.
[run.py](run.py) joins the assigned rules after scoring.

Outputs go to `build/figure_s5/`. Use `--out-dir` to choose another directory.
The [reference files](../../results/recovery/analysis/behavioral/) include

| File | Contents |
| --- | --- |
| `finalists.csv` | One row per model, written by `--recompute`. Each rule column gives 1 for a match, 0 for a rejection and ? for an unresolved screen. |
| `runs.csv` | Both candidate IDs, their matches to the assigned rule and the indicator for at least one match. IDs appear in candidate order. |
| `summary.csv` | Counts for each rule and the total at each replacement level. |
| `FigureS5.pdf` | The vector panel at the size used in the SI. |

[plot.py](plot.py) uses Arial from the macOS supplemental fonts directory
when available. On other systems it uses ReportLab's bundled Vera fonts.
To use the original typeface, pass `--fonts` with a directory containing
`Arial.ttf` and `Arial Bold.ttf`.

## Behavioral criteria

[patterns.py](patterns.py) enumerates all 256 ordered pairs of options
with four binary cues, including identical pairs. Each pair is tested
under 72 validity profiles, the permutations of 0.90, 0.80, 0.70 and
one of 0.55, 0.60 or 0.65. This gives 18,432 comparisons. A predicted
probability of choosing A within 1e-10 of 0.5 counts as a tie.

* **Take-the-Best** chooses the option favored by the most valid cue that
  distinguishes the options. Identical options tie.
* **Tallying** chooses the option with more favorable cues. Equal counts tie.
* **Weighted Additive (WADD)** requires one set of nonnegative cue multipliers
  per parameter setting, shared across all pairs, validity profiles and
  tested histories. Each multiplier scales the corresponding validity.
  A linear program requires exact ties and maximizes the smallest signed
  gap for strict preferences with the multipliers normalized to sum to one.
  The code checks the solution and rejects a grid consisting entirely of ties.

[score.py](score.py) evaluates each model against all three rules. For 118
models, a match requires agreement on the entire grid at all 32 settings.
[probe.py](probe.py) draws two scrambled Sobol blocks of 16 settings using
seeds 20261220 and 90017. For the two models that use previous choices, the
test covers an empty history and a previous choice of A or B.

[expectation.py](expectation.py) computes expected probabilities for four
models with internal sampling. The code checks these expectations against
repeated calls to the archived predictors. It also evaluates the 50 updates
of model C076 in batches. For C120 the scorer normalizes the probability
vector as its archived choice policy does.

The remaining two models, C026 and C100, use a simulation screen. At the
first setting of each Sobol block we test 32 diagnostic comparisons with
256 calls per comparison. Simultaneous Hoeffding bounds account for the
50 or 100 inner samples per call and all 128 comparisons across these models.
The screen can rule out a match. It leaves the result unresolved when there
is no clear contradiction. Both models ruled out Take-the-Best, their
assigned rule. Their WADD results remain unresolved.

## Reading the panel

One circle represents one run. A filled circle means at least one finalist
matched the assigned rule. Matches appear first in each cell. At 0%, 50%,
75% and 100% random replacement, the totals are 12/15, 9/15, 7/15 and 2/15.
At 100% all choices were random, although the seed models still depended
on the assigned rule.

Different algorithms can produce the same preferences. In the 45 runs at
the three noise levels in Figure 3B, five finalists from WADD runs met
the WADD criterion. Each produced a single preference pattern across its
tested parameter settings, recorded as `distinct_patterns = 1`.

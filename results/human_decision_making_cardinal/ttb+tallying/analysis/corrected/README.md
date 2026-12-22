# Study 2 trial data for Figure 5C–F

[trials.csv](trials.csv) contains the 20,544 choices from 218 retained sessions
in the ten Study 2 discovery experiments. Use this file to evaluate the saved
models with the corrected experiment assignments. The separate preregistered
follow-up is outside this dataset.

[correction_log.csv](correction_log.csv) lists the 45 sessions whose original
experiment assignments changed. Join it to the trial data on `session`.
The other 173 sessions kept their original assignments.

## What changed

AutoCog ran two experiments per cycle. After collection, the original processing
code grouped the returned sessions by position. This placed some sessions in the
other experiment from the same cycle. The experiment determines which cue
validities apply to each choice.

We matched each complete session to the experiment whose ordered A/B pairs and
repetition counts it contained. Each session matched exactly one design. We
checked these assignments independently against recruitment slots. We kept
the recorded choices, trial order within each session and exclusions unchanged.

| Cycle | Retained sessions | Retained trials | Sessions reassigned | Trials reassigned | When corrected |
| --- | ---: | ---: | ---: | ---: | --- |
| 1 | 49 | 4,704 | 0 | 0 | — |
| 2 | 49 | 4,554 | 12 | 1,116 | In the archive |
| 3 | 42 | 3,888 | 11 | 1,020 | During evaluation |
| 4 | 39 | 3,744 | 10 | 960 | During evaluation |
| 5 | 39 | 3,654 | 12 | 1,116 | During evaluation |
| **Total** | **218** | **20,544** | **45** | **4,212** | |

The archived cycle 2 files already reflect 12 reassignments. We use their
`_og.jsonl` backups only to recover the initial assignments for the log.
The evaluation code corrects the remaining 33 sessions in cycles 3–5.

The saved search used the evidence available during discovery. We rescored
the models it produced. These scores cannot tell us which models AutoCog
would have proposed had it received the corrected assignments during the search.

## Reading the files

Each row of `trials.csv` records one choice. The three vector columns contain
JSON arrays. Entries at the same position refer to the same cue.

| Column | Meaning |
| --- | --- |
| `session` | Export-specific number from 1 to 218. It groups trials within one session and has no meaning outside these files. |
| `cycle` | Discovery cycle, 1 through 5. |
| `experiment` | Corrected design name. In `round_001_obs_00`, the zero-based indices denote the first experiment in cycle 2. |
| `trial` | Position in the recorded session, starting at 1. A session contains 90 or 96 trials. |
| `option_a`, `option_b` | Ratings of options A and B in cue order. |
| `validities` | Cue validities from the matched design in [state.json](../../observations/state.json). |
| `rating_max` | Upper bound of the design’s rating scale, 5 or 10. |
| `choice` | 0 for option A and 1 for option B. |

Each row of `correction_log.csv` gives the `session`, `cycle`,
`original_experiment`, `corrected_experiment` and number of affected `trials`.
The `correction_stage` is `archive` for the 12 earlier corrections and
`evaluation` for the 33 additional corrections. Neither CSV includes recruitment
IDs, source subject numbers, timestamps or demographics.

## Reproduce and check

From the repository root, use Python 3.11 or later. These commands need only
the standard library and the files in this repository.

```bash
python -m scripts.export_study2
python -m unittest discover -s tests -p test_export_study2.py -v
```

The [exporter](../../../../../scripts/export_study2.py) and the Figure 5
evaluation use the same [session matching code](../../../../../scripts/study2.py).
The exporter rebuilds the two CSVs here. The evaluation creates its own
temporary inputs from the archived observations. Both preserve the original
discovery records.

To recover the observed proportion choosing B for each point in Figure 5E–F,
group by `experiment`, `option_a` and `option_b` and average `choice`. Keep A
and B in their recorded order. This gives 84 combinations. Each pair occurs
equally often for every session in its experiment. The tests compare these
proportions to the final-cycle rows for both models in
[calibration_points_all.csv](../eval_run_self/calibration_points_all.csv).
For Figure 5C–D, compute model fit within each experiment and average across
the ten experiments with equal weight.

See the [Figure 5 instructions](../../../../../README.md#study-2-discovery-data-figure-5cf)
to regenerate the evaluation tables and panels.

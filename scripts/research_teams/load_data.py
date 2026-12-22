"""Read the data package into Experiment objects, with the inclusion rules of the registration
(https://osf.io/3f2me/, Data collection procedures).

Layout of the package:
    <team folder>/data/round_XX/experiments/<experiment folder>/
        meta.json                experiment_id and the design summary
        data.csv                 one row per trial of the sessions that the platform kept
        participant_report.csv   one row per session, kept or not, with the quality measures

Which sessions are in the analysis. The registration says: "The analysis includes participants
who provided consent, completed the task, and passed the platform's automated quality checks."
The platform marks these sessions as kept and writes only them to data.csv, so data.csv is
the source of the choices. This file checks the mark against the registered rules with the
numbers in participant_report.csv and stops if they do not agree:
  - every kept session has all trials of its design and breaks none of the five rules;
  - every session that is not kept breaks one of the five rules or has the platform's mark
    "surplus" (a session above the number of participants that the team asked for; the
    registered text does not name this case, see README.md).

Figure 6 uses include_surplus=false and reads choices only from data.csv.
The optional surplus path reads trials_all.csv for sensitivity checks.
The loader verifies that its kept sessions agree with data.csv.

The choice data of the AutoCog run are not read: every comparison leaves them out, because
the run produced Diminishing Returns WADD.

Counts only (no model is loaded, nothing is scored):
    python load_data.py --config config.json
"""
import argparse
import collections
import csv
import json
from pathlib import Path

import numpy as np

from comparison import Experiment, counts_from_trials

SURPLUS = "surplus"


def _true(value):
    return str(value).strip().lower() == "true"


def rules_broken(row):
    """Data collection procedures: "Participants were excluded for pressing the same key on at
    least 95% of trials, strictly alternating responses on at least 95% of trials, having a mean
    response time below 1.2 seconds, spending more than 60 seconds away from the task tab, or
    triggering the platform's bot-detection checks." row: one row of participant_report.csv."""
    broken = []
    if float(row["dominant_response_rate"]) >= 0.95:
        broken.append("same key on at least 95% of trials")
    if float(row["strict_alternation_rate"]) >= 0.95:
        broken.append("strict alternation on at least 95% of trials")
    if float(row["mean_rt_ms"]) < 1200:
        broken.append("mean response time below 1.2 s")
    if float(row["total_blur_duration_ms"]) > 60_000:
        broken.append("more than 60 s away from the task tab")
    if _true(row["is_suspicious_browser"]) or _true(row["honeypot_filled"]) or _true(row["bot_flag"]):
        broken.append("bot-detection check")
    return broken


def surplus_trials(folder, report, kept_trials, usable, n_design_trials, validities, name, source, stop):
    """Rows of trials_all.csv of the surplus sessions in `usable` (result ids), in the columns of
    data.csv, with the participant code "surplus|<result id>". Stops if trials_all.csv does not
    agree with participant_report.csv, with data.csv (for the kept sessions) or with the design."""
    path = Path(folder) / "trials_all.csv"
    if not path.exists():
        stop("include_surplus is set, but the experiment has no trials_all.csv")
    by_session = collections.defaultdict(list)
    with open(path, newline="") as f:
        for t in csv.DictReader(f):
            by_session[t["result_id"]].append(t)
    ids = [r["result_id"] for r in report]
    if len(set(ids)) != len(ids) or set(ids) != set(by_session):
        stop("the sessions of trials_all.csv are not the sessions of participant_report.csv")

    def row(t, subject):
        return (subject, t["option_a_ratings"], t["option_b_ratings"], t["response"], t["validities"])

    kept_all = collections.Counter(row(t, r["subject_id"]) for r in report if _true(r["kept"]) for t in by_session[r["result_id"]])
    if kept_all != collections.Counter(row(t, t["subject_id"]) for t in kept_trials):
        stop("the kept sessions of trials_all.csv are not the rows of data.csv")
    kept_pairs = {(t["option_a_ratings"], t["option_b_ratings"]) for t in kept_trials}
    out = []
    for result_id in usable:
        rows = by_session[result_id]
        pairs = {(t["option_a_ratings"], t["option_b_ratings"]) for t in rows}
        if len(rows) != n_design_trials:
            stop("a surplus session does not have all trials in trials_all.csv")
        if any(t["experiment_id"] != name or t["team_id"] != source or _true(t["kept"]) or t["drop_reason"] != SURPLUS for t in rows):
            stop("trials_all.csv has rows of another experiment or team, or its marks differ from the report")
        if kept_pairs and pairs != kept_pairs:
            stop("a surplus session does not have the pairs of the kept sessions")
        out += [{"team_id": source, "experiment_id": name, "subject_id": f"{SURPLUS}|{result_id}", "option_a_ratings": t["option_a_ratings"],
                 "option_b_ratings": t["option_b_ratings"], "response": t["response"], "validities": t["validities"]} for t in rows]
    return out


def load_team_experiment(folder, source, counts, include_surplus=False):
    """One experiment folder -> Experiment, or None if no session is in the analysis. counts: a
    Counter that gets the numbers of sessions for the run log. include_surplus: see the top."""
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    design = meta["summary"]
    name = meta["experiment_id"]
    n_design_trials = int(design["n_unique_pairs"]) * (int(design["max_trials"]) // int(design["n_unique_pairs"]))

    def stop(message):
        raise ValueError(f"{source}, experiment {name}: {message}")

    with open(folder / "participant_report.csv", newline="") as f:
        report = list(csv.DictReader(f))
    kept, usable = set(), []
    for row in report:
        broken = rules_broken(row)
        complete = int(float(row["n_trials"])) == n_design_trials
        counts["sessions"] += 1
        if _true(row["kept"]):
            if broken or not complete:
                stop(f"a kept session does not meet the registered rules ({broken or 'not all trials'})")
            kept.add(row["subject_id"])
            counts["sessions kept (in the analysis)"] += 1
        elif row["drop_reason"] == SURPLUS:
            counts["sessions not kept: surplus"] += 1
            counts["sessions not kept: surplus, and they meet the registered rules"] += int(complete and not broken)
            if include_surplus and complete and not broken:
                usable.append(row["result_id"])
        elif broken or not complete:
            counts["sessions not kept: a registered rule"] += 1
            for b in broken or ["not all trials"]:
                counts[f"   rule: {b}"] += 1
        else:
            stop(f"a session is not kept (reason {row['drop_reason']!r}) but meets the registered rules")

    with open(folder / "data.csv", newline="") as f:
        trials = list(csv.DictReader(f))
    if {t["subject_id"] for t in trials} != kept:
        stop("the participants in data.csv are not the kept sessions of participant_report.csv")
    validities = np.array(design["validities"], dtype=float)
    n_kept = len(kept)
    if include_surplus:
        trials = trials + surplus_trials(folder, report, trials, usable, n_design_trials, validities, name, source, stop)
        counts["sessions with the mark surplus in the analysis"] += len(usable)
    if not trials:
        counts["experiments without a kept session (not in the analysis)"] += 1
        return None
    counts["experiments in the analysis without a kept session (surplus sessions only)"] += int(n_kept == 0)
    if any(t["experiment_id"] != name or t["team_id"] != source for t in trials):
        stop("data.csv has rows of another experiment or team")
    if any(t["response"] not in ("a", "b") for t in trials):
        stop("a response is not 'a' or 'b'")
    if any(not np.array_equal(np.array(json.loads(t["validities"]), dtype=float), validities) for t in trials):
        stop("the validities in data.csv are not those of the design")

    codes, A, B, K, c = counts_from_trials(
        [t["subject_id"] for t in trials],
        [json.loads(t["option_a_ratings"]) for t in trials],
        [json.loads(t["option_b_ratings"]) for t in trials],
        [t["response"] == "b" for t in trials])
    if not np.all(K.sum(axis=1) == n_design_trials):
        stop("a participant of the analysis does not have all trials")
    counts["experiments in the analysis"] += 1
    counts["experiments in the analysis with one participant (LML only)"] += int(len(codes) == 1)
    counts["experiments in the analysis with two or more participants (MSE and LML)"] += int(len(codes) >= 2)
    counts["experiments whose number of pairs in the data is not n_unique_pairs of the design"] += int(len(A) != int(design["n_unique_pairs"]))
    return Experiment(name, source, A, B, validities, K, c)


def load(config, base="."):
    """config: {"data": folder of the package, "team_data": {team folder: data source}, ...}.
    The data source of a team is the value of OWN_DATA in that team's model file.
    Returns (experiments, counts). The experiment's name, which is part of the random seeds, is
    the platform's experiment_id."""
    root = Path(base) / config["data"]
    include_surplus = bool(config.get("include_surplus", False))
    experiments, counts = [], {}
    for team_folder, source in config["team_data"].items():
        c = collections.Counter()
        folders = sorted((root / team_folder / "data").glob("round_*/experiments/*"))
        if not folders:
            raise ValueError(f"no experiment folder for {team_folder}")
        for folder in folders:
            e = load_team_experiment(folder, source, c, include_surplus)
            if e is not None:
                experiments.append(e)
        c["participants in the analysis"] = sum(e.n for e in experiments if e.source == source)
        counts[source] = dict(c)
    total = collections.Counter()
    for c in counts.values():
        total.update(c)
    total["surplus sessions that meet the registered rules are in the analysis (1 = yes, 0 = no)"] = int(include_surplus)
    counts["all team data"] = dict(total)
    return experiments, counts


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Counts of the data package. No model is loaded and nothing is scored.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--per-source", action="store_true", help="also print the counts of each data source (internal: they identify the teams)")
    args = ap.parse_args()
    config = json.loads(Path(args.config).read_text())
    experiments, counts = load(config, Path(args.config).resolve().parent)
    for source, c in counts.items():
        if source == "all team data" or args.per_source:
            print(source)
            for key in sorted(c):
                print(f"  {c[key]:6d}  {key.strip()}" if not key.startswith("   ") else f"  {c[key]:6d}     {key.strip()}")
    sizes = collections.Counter(len(e.A) for e in experiments)
    print(f"pairs per experiment: {min(sizes)} to {max(sizes)}; experts: "
          f"{min(e.A.shape[1] for e in experiments)} to {max(e.A.shape[1] for e in experiments)}; "
          f"trials of a pair per participant: {int(min(e.K.min() for e in experiments))} to {int(max(e.K.max() for e in experiments))}")

"""Read the experiments used during model development, in their original order."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
STUDIES = {
    1: ROOT / "results/human_decision_making_binary/ttb+wadd",
    2: ROOT / "results/human_decision_making_cardinal/ttb+tallying",
}


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def theories(folder):
    """Use each model's first appearance in this run."""
    models = {}
    for path in sorted((folder / "rounds").glob("round_*/theories.json")):
        step = json.loads(path.read_text())
        for item in [*step["starting_theories"], step["replacement"]]:
            if item:
                models.setdefault(item["label"], item["theory"])
    return models


def _sessions(path):
    # Files have their own subject numbering. Preserve first appearance for
    # the paired bootstrap and preserve trial order within each session.
    sessions = {}
    with path.open() as f:
        for line in f:
            record = json.loads(line)
            pair = tuple(record["option_a_ratings"]), tuple(record["option_b_ratings"])
            response = record["response"]
            if response not in (0, 1):
                raise ValueError(f"Invalid response in {path.name}")
            sessions.setdefault(record["subject_id"], []).append((pair, int(response)))
    return list(sessions.values())


def assign_round(designs, batches, *, match_design):
    """In Study 2 the observed option pairs uniquely identify the experiment within a cycle."""
    groups = [[] for _ in designs]
    moved = 0
    for source, sessions in enumerate(batches):
        for session in sessions:
            observed = {pair for pair, _ in session}
            target = source
            if match_design:
                matches = [
                    i for i, pairs in enumerate(designs) if observed == set(pairs)
                ]
                if len(matches) != 1:
                    raise ValueError(
                        "Expected one matching design in this Study 2 cycle"
                    )
                target = matches[0]
            elif not observed.issubset(designs[source]):
                raise ValueError("A recorded pair is absent from its design")
            groups[target].append(session)
            moved += target != source
    return groups, moved


def experiments(folder, *, study2=False):
    base = folder / "observations"
    state = json.loads((base / "state.json").read_text())
    result, moved = [], 0
    for cycle, step in enumerate(state["rounds"]):
        designs, batches = [], []
        for i, obs in enumerate(step["observations"]):
            e = obs["experiment"]
            pairs = list(
                dict.fromkeys(
                    (tuple(a), tuple(b))
                    for a, b in zip(
                        e["trial_a_ratings"], e["trial_b_ratings"], strict=True
                    )
                )
            )
            designs.append(sorted(pairs) if study2 else pairs)
            batches.append(
                _sessions(base / "data" / f"round_{cycle:03d}_obs_{i:02d}.jsonl")
            )
        groups, count = assign_round(designs, batches, match_design=study2)
        moved += count
        for obs, pairs, people in zip(
            step["observations"], designs, groups, strict=True
        ):
            idx = {pair: j for j, pair in enumerate(pairs)}
            C = np.zeros((len(people), len(pairs)), dtype=int)
            N = np.zeros_like(C)
            for i, session in enumerate(people):
                for pair, response in session:
                    C[i, idx[pair]] += response
                    N[i, idx[pair]] += 1
            if not people or not N.any(axis=0).all():
                raise ValueError(
                    f"Empty session group or unobserved pair in cycle {cycle}"
                )
            a, b = np.array(pairs, dtype=float).transpose(1, 0, 2)
            result.append(
                dict(
                    a=a,
                    b=b,
                    v=np.asarray(obs["experiment"]["validities"], float),
                    C=C,
                    N=N,
                    J=len(pairs),
                    people=people,
                    pairs=pairs,
                    rating_max=int(max(a.max(), b.max())),
                )
            )
    return result, moved

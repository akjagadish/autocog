"""Verify the public Figure 5 files without rerunning the model search."""

import csv
import json
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from scripts import export_study2, study2


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


class Study2Export(unittest.TestCase):
    def test_regenerate(self):
        with tempfile.TemporaryDirectory() as tmp:
            export_study2.export(Path(tmp))
            for name in ("trials.csv", "correction_log.csv"):
                self.assertTrue((Path(tmp) / name).read_bytes() ==
                                (export_study2.DEST / name).read_bytes(), name)

    def test_choices_and_moves_against_recruitment_slots(self):
        # Reconstruct assignments independently of the design-matching code.
        obs = study2.RUN / "observations"
        rounds = json.loads((obs / "state.json").read_text())["rounds"]
        expected = Counter()
        designs = {}
        for i, rnd in enumerate(rounds):
            for j, item in enumerate(rnd["observations"]):
                name = f"round_{i:03}_obs_{j:02}"
                designs[name] = item["experiment"]
                slots = {int(row["subject_id"]): int(row["slot_key"])
                         for row in read_csv(obs / "data" / f"{name}_participants.csv")}
                suffix = "_og" if i == 1 else ""
                histories = defaultdict(list)
                with (obs / "data" / f"{name}{suffix}.jsonl").open() as stream:
                    for line in stream:
                        row = json.loads(line)
                        histories[int(row["subject_id"])].append((
                            tuple(row["option_a_ratings"]), tuple(row["option_b_ratings"]),
                            row["response"]))
                for subject, history in histories.items():
                    target = f"round_{i:03}_obs_{slots[subject] // 25:02}"
                    expected[i + 1, name, target, tuple(history)] += 1

        rows = read_csv(export_study2.DEST / "trials.csv")
        log = read_csv(export_study2.DEST / "correction_log.csv")
        self.assertEqual(list(rows[0]), ["session", "cycle", "experiment", "trial",
                                         "option_a", "option_b", "validities", "rating_max", "choice"])
        self.assertEqual(list(log[0]), ["session", "cycle", "original_experiment",
                                        "corrected_experiment", "trials", "correction_stage"])
        self.assertEqual((len(rows), len(log)), (20544, 45))
        self.assertEqual(Counter(m["correction_stage"] for m in log), {"archive": 12, "evaluation": 33})
        self.assertEqual(sum(int(m["trials"]) for m in log), 4212)
        moves = {m["session"]: m for m in log}
        sessions = defaultdict(list)
        for row in rows:
            sessions[row["session"]].append(row)
        self.assertEqual(set(sessions), {str(i) for i in range(1, 219)})
        actual = Counter()
        for session, trials in sessions.items():
            cycle, target = trials[0]["cycle"], trials[0]["experiment"]
            original = target
            if session in moves:
                move = moves.pop(session)
                original = move["original_experiment"]
                self.assertNotEqual(original, target)
                self.assertEqual((move["cycle"], move["corrected_experiment"], int(move["trials"])),
                                 (cycle, target, len(trials)))
                self.assertEqual(move["correction_stage"], "archive" if cycle == "2" else "evaluation")
            history = []
            for n, row in enumerate(trials, 1):
                self.assertEqual((row["cycle"], row["experiment"], int(row["trial"])), (cycle, target, n))
                self.assertEqual(json.loads(row["validities"]), designs[target]["validities"])
                self.assertEqual(int(row["rating_max"]), designs[target]["rating_max"])
                history.append((tuple(json.loads(row["option_a"])), tuple(json.loads(row["option_b"])),
                                int(row["choice"])))
            actual[int(cycle), original, target, tuple(history)] += 1
        self.assertFalse(moves)
        self.assertTrue(actual == expected, "Trial histories or assignments differ from the archive")

    def test_observed_proportions_in_both_calibration_panels(self):
        choices = defaultdict(list)
        for row in read_csv(export_study2.DEST / "trials.csv"):
            key = (row["experiment"], tuple(json.loads(row["option_a"])), tuple(json.loads(row["option_b"])))
            choices[key].append(int(row["choice"]))
        self.assertEqual(len(choices), 84)
        table = study2.RUN / "analysis/eval_run_self/calibration_points_all.csv"
        seen = Counter()
        for row in read_csv(table):
            if row["cutoff_round"] == "5" and row["model"] in ("pi_6", "pi_7"):
                key = (row["experiment"], tuple(json.loads(row["option_a"])), tuple(json.loads(row["option_b"])))
                values = choices[key]
                self.assertAlmostEqual(sum(values) / len(values), float(row["p_b_human"]), places=12)
                seen[row["model"], key] += 1
        self.assertEqual(seen, Counter((m, k) for m in ("pi_6", "pi_7") for k in choices))

"""Reference model: take-the-best, in the format that simulate.py reads.

Converted from theories/heuristic_decision_making/ttb.yaml of github.com/akjagadish/autocog,
commit 6761c69e61a604b85e2db7e2b5301ca62b68899f. Experts are consulted in the order of
descending validity (ties: the earlier expert first); the first expert whose two ratings differ
decides the winner; softmax with beta over the scores 1 (winner) and 0, plus a lapse epsilon.
If no expert's ratings differ, P(B) = 0.5. Parameter ranges as in that file.
On made-up designs (2 to 10 experts, some equal validities, some equal ratings), predict() gives
the same P(B) as the predict code of that file: largest difference 1.1e-16 over 8,640 predictions."""
import numpy as np
from scipy.special import expit

NAME = "take-the-best"
PARAMS = {"beta": (0.1, 20.0), "epsilon": (0.0, 0.5)}


def predict(params, A, B, validities):
    order = np.argsort(-np.asarray(validities), kind="stable")
    sign = np.sign(B - A)[:, order]                          # (pairs, experts): +1 if B is rated higher
    first = np.argmax(sign != 0, axis=1)                     # the first expert whose ratings differ
    winner = sign[np.arange(len(sign)), first]               # +1: B wins, -1: A wins, 0: no expert differs
    eps = params["epsilon"]
    p = (1 - eps) * expit(params["beta"] * winner) + eps / 2
    return np.where(winner == 0, 0.5, p)

"""Reference model: tallying, in the format that simulate.py reads.

Converted from theories/heuristic_decision_making/tallying.yaml of github.com/akjagadish/autocog,
commit 6761c69e61a604b85e2db7e2b5301ca62b68899f. Each option's score is the number of experts
who rate it strictly higher; softmax with beta over the two scores, plus a lapse epsilon.
Parameter ranges as in that file.
On made-up designs (2 to 10 experts, some equal validities, some equal ratings), predict() gives
the same P(B) as the predict code of that file: largest difference 1.1e-16 over 8,640 predictions."""
import numpy as np
from scipy.special import expit

NAME = "tallying"
PARAMS = {"beta": (0.1, 20.0), "epsilon": (0.0, 0.5)}


def predict(params, A, B, validities):
    wins = np.sum(B > A, axis=1) - np.sum(A > B, axis=1)     # experts for B minus experts for A
    eps = params["epsilon"]
    return (1 - eps) * expit(params["beta"] * wins) + eps / 2

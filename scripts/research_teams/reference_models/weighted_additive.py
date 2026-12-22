"""Reference model: weighted-additive (WADD), in the format that simulate.py reads.

Converted from theories/heuristic_decision_making/wadd.yaml of github.com/akjagadish/autocog,
commit 6761c69e61a604b85e2db7e2b5301ca62b68899f. Each option's score is the sum over experts of
rating x validity x weight, with one weight per expert; softmax with beta over the two scores,
plus a lapse epsilon. Parameter ranges as in that file (each weight uniform on 0 to 1).
On made-up designs (2 to 10 experts, some equal validities, some equal ratings), predict() gives
the same P(B) as the predict code of that file: largest difference 9.9e-15 over 8,640 predictions."""
import numpy as np
from scipy.special import expit

NAME = "weighted-additive"
PARAMS = {"beta": (0.1, 20.0), "epsilon": (0.0, 0.5), "weights": ("per_expert", 0.0, 1.0)}


def predict(params, A, B, validities):
    d = np.sum((B - A) * validities * params["weights"], axis=-1)   # score of B minus score of A
    eps = params["epsilon"]
    return (1 - eps) * expit(params["beta"] * d) + eps / 2

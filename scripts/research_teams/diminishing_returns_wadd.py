"""AutoCog's model: Diminishing Returns WADD, the winning theory of the AutoCog run on this
task (cardinal study, pi_7), with the ranges the theory declares. Ratings pass through a
concave utility u(x) = (x + shift)^alpha - shift^alpha before a normalized-validity WADD."""
import numpy as np
from scipy.special import expit

NAME = "AI: Diminishing Returns WADD (cardinal study, winner)"
OWN_DATA = "ai_study"
PARAMS = {"alpha": (0.1, 1.0), "beta": (0.1, 20.0), "epsilon": (0.0, 0.5), "shift": (0.1, 5.0)}


def predict(params, A, B, validities):
    sh, al = params["shift"][..., None], params["alpha"][..., None]      # act on each expert's rating
    u = lambda x: np.power(x + sh, al) - np.power(sh, al)
    d = (u(B) - u(A)) @ (validities / validities.sum())
    eps = params["epsilon"]
    return (1 - eps) * expit(params["beta"] * d) + eps / 2

"""Check the registered metrics and simulation code on synthetic data."""

import math
import sys
import tempfile
import textwrap
import warnings
import zlib
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import binom

from comparison import M, S

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(("PASS  " if ok else "FAIL  ") + name + (f"   [{detail}]" if detail else ""))


def model_file(tmp, stem, body):
    p = Path(tmp) / f"{stem}.py"
    p.write_text(textwrap.dedent(body))
    return p


# ------------------------------------------------------------------ metrics.py
def brute_lml(P, K, c):
    """log of the mean over draws of prod_j Binomial(c; K, P), computed directly."""
    out = []
    for i in range(K.shape[0]):
        lik = np.prod(binom.pmf(c[i], K[i], P), axis=1)        # (S,)
        out.append(math.log(lik.mean()))
    return np.array(out)


def test_metrics():
    rng = np.random.default_rng(1)
    P = rng.uniform(0.05, 0.95, (300, 6))
    K = rng.integers(0, 4, (5, 6)).astype(float)                # some pairs unseen (K = 0)
    c = np.minimum(K, rng.integers(0, 4, (5, 6))).astype(float)

    check("predicted_proportion is the mean over simulated participants",
          np.allclose(M.predicted_proportion(P), P.mean(axis=0)))
    check("mse is the mean squared error over pairs",
          math.isclose(M.mse([0.5, 0.7], [0.4, 0.9]), (0.01 + 0.04) / 2))
    check("mse_over_experiments weights experiments equally",
          math.isclose(M.mse_over_experiments([0.01, 0.03]), 0.02))
    # two experiments of different size: the per-experiment mean differs from the pooled mean
    e1, e2 = np.array([0.04] * 2), np.array([0.01] * 8)
    pooled = float(np.concatenate([e1, e2]).mean())
    per_exp = M.mse_over_experiments([e1.mean(), e2.mean()])
    check("per-experiment MSE differs from the pooled MSE when sizes differ",
          not math.isclose(pooled, per_exp), f"pooled {pooled:.4f}, per experiment {per_exp:.4f}")

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        got = M.lml([P], K, c)
    check("lml matches a direct computation of the marginal likelihood",
          np.allclose(got, brute_lml(P, K, c), atol=1e-9), f"max diff {np.abs(got - brute_lml(P, K, c)).max():.2e}")
    check("lml raises no numerical warnings", len(w) == 0,
          "; ".join(sorted({str(x.message) for x in w})) or "none")
    check("lml does not depend on how the draws are chunked",
          np.allclose(M.lml([P[:100], P[100:250], P[250:]], K, c), got, atol=1e-10))
    a, b = M.lml([P[:150]], K, c), M.lml([P[150:]], K, c)
    check("two halves combine to the full estimate (logaddexp - log 2)",
          np.allclose(np.logaddexp(a, b) - math.log(2), got, atol=1e-10))
    check("mean_lml is the mean over participants", math.isclose(M.mean_lml(got), float(np.mean(got))))

    # the worked example in the definition document
    K1, c1 = np.array([[2.0]]), np.array([[2.0]])
    ex1 = M.lml([np.array([[0.9], [0.1]])], K1, c1)[0]
    ex2 = M.lml([np.array([[0.5]])], K1, c1)[0]
    check("worked example of the definition: log L = -0.89 and -1.39",
          round(ex1, 2) == -0.89 and round(ex2, 2) == -1.39, f"{ex1:.4f}, {ex2:.4f}")
    # a choice the model gives probability 0
    z = M.lml([np.array([[0.0]])], np.array([[1.0]]), np.array([[1.0]]))[0]
    check("probability 0 costs log(1e-12), about -27.6", math.isclose(z, math.log(1e-12)), f"{z:.3f}")
    one = M.lml([np.array([[1.0]])], np.array([[1.0]]), np.array([[0.0]]))[0]
    check("probability 1 for the option not chosen costs the same", math.isclose(one, math.log(1e-12), rel_tol=1e-3), f"{one:.3f}")
    unseen = M.lml([P[:, :1]], np.array([[0.0]]), np.array([[0.0]]))[0]
    check("a participant with no trials has log L = 0", abs(unseen) < 1e-12, f"{unseen:.2e}")


# ------------------------------------------------------------------ simulate.py
CONT = """
    import numpy as np
    NAME = "cont"
    OWN_DATA = "synthetic"
    PARAMS = {"beta": (0.1, 5.0), "bias": (-0.5, 0.5)}
    def predict(params, A, B, validities):
        d = (np.asarray(B) - np.asarray(A)) @ np.asarray(validities)
        return 1 / (1 + np.exp(-(params["beta"] * d / 10 + params["bias"])))
"""
PEREXP = """
    import numpy as np
    NAME = "perexp"
    PARAMS = {"w": ("per_expert", 0.0, 1.0), "beta": 3.0}
    def predict(params, A, B, validities):
        d = np.asarray(B) - np.asarray(A)
        return 1 / (1 + np.exp(-params["beta"] * np.sum(params["w"] * d, axis=-1) / 10))
"""
EXACT = """
    import numpy as np
    NAME = "exact"
    PARAMS = {"beta": [1.0, 5.0], "eps": 0.1}
    def predict(params, A, B, validities):
        d = (np.asarray(B) - np.asarray(A)) @ np.asarray(validities)
        p = 1 / (1 + np.exp(-params["beta"] * d / 10))
        return (1 - params["eps"]) * p + params["eps"] / 2
"""
NONVEC = """
    import math
    import numpy as np
    NAME = "nonvec"
    PARAMS = {"beta": (0.1, 5.0)}
    def predict(params, A, B, validities):
        b = float(np.asarray(params["beta"]).reshape(-1)[0]) if np.size(params["beta"]) == 1 else None
        if b is None:
            raise ValueError("one draw at a time")
        d = (np.asarray(B) - np.asarray(A)) @ np.asarray(validities)
        return np.array([1 / (1 + math.exp(-b * x / 10)) for x in d])
"""
NANMODEL = """
    import numpy as np
    NAME = "nanmodel"
    PARAMS = {"beta": (0.1, 5.0)}
    def predict(params, A, B, validities):
        d = (np.asarray(B) - np.asarray(A)) @ np.asarray(validities)
        return np.where(d == 0, np.nan, 0.7) + 0 * params["beta"]
"""
BADSHAPE = """
    import numpy as np
    NAME = "badshape"
    PARAMS = {"beta": (0.1, 5.0)}
    def predict(params, A, B, validities):
        return np.array([0.5, 0.5, 0.5])
"""
NONAME = """
    PARAMS = {"beta": (0.1, 5.0)}
    def predict(params, A, B, validities):
        return 0.5
"""
BADPARAM = """
    NAME = "badparam"
    PARAMS = {"beta": (0.1, 2.0, 5.0)}
    def predict(params, A, B, validities):
        return 0.5
"""


def design(rng, J, k):
    val = np.round(rng.uniform(0.5, 1.0, k), 2)
    A = rng.integers(0, 11, (J, k)).astype(float)
    B = rng.integers(0, 11, (J, k)).astype(float)
    return A, B, val


def raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


def test_simulate(tmp):
    rng = np.random.default_rng(2)
    A, B, val = design(rng, 12, 4)
    B[:2] = A[:2]                                               # ties

    cont = S.load_model(model_file(tmp, "cont", CONT))
    check("load_model reads NAME, OWN_DATA, PARAMS and a 12-character source hash",
          cont.name == "cont" and cont.own_data == "synthetic" and len(cont.source_hash) == 12
          and cont.params == {"beta": (0.1, 5.0), "bias": (-0.5, 0.5)})
    S.check_model(cont)
    check("a broadcasting model is run with all draws at once", cont.mode == "columns" and not cont.exact)

    chunks = list(S.simulate(cont, "expA", A, B, val, 50, "mse", chunk=20))
    check("simulate yields chunks of the asked size with one row per draw",
          [c.shape for c in chunks] == [(20, 12), (20, 12), (10, 12)])
    P = np.vstack(chunks)
    check("predictions are probabilities", np.all((P >= 0) & (P <= 1)) and np.all(np.isfinite(P)))
    again = np.vstack(list(S.simulate(cont, "expA", A, B, val, 50, "mse", chunk=20)))
    check("same experiment, model and tag give the same draws", np.array_equal(P, again))
    other = np.vstack(list(S.simulate(cont, "expA", A, B, val, 50, "0", chunk=20)))
    check("a different tag gives different draws", not np.allclose(P, other))
    check("seed is crc32('experiment|NAME|tag') + 1",
          S.seed("expA", "cont", "mse") == (zlib.crc32(b"expA|cont|mse") + 1) % (2**32))
    r = np.random.default_rng(S.seed("expA", "cont", "mse"))
    th = S.draw(cont, 2000, 4, r)
    check("draws stay inside the stated ranges",
          th["beta"].min() >= 0.1 and th["beta"].max() <= 5.0 and th["bias"].min() >= -0.5 and th["bias"].max() <= 0.5)
    check("all draws at once equals one draw at a time",
          np.allclose(S.call(cont, {k: v[:8] for k, v in th.items()}, A, B, val, "columns"),
                      S.call(cont, {k: v[:8] for k, v in th.items()}, A, B, val, "scalar")))
    whole = np.vstack(list(S.simulate(cont, "expA", A, B, val, 50, "mse", chunk=50)))
    check("NOTE: draws depend on the chunk size when a model has two or more parameters",
          True, "same draws" if np.array_equal(P, whole) else "different draws for chunk=20 and chunk=50")

    pe = S.load_model(model_file(tmp, "perexp", PEREXP)); S.check_model(pe)
    Ppe = np.vstack(list(S.simulate(pe, "expA", A, B, val, 30, "mse")))
    check("per-expert parameters work and broadcast", pe.mode == "columns" and Ppe.shape == (30, 12))

    ex = S.load_model(model_file(tmp, "exact", EXACT)); S.check_model(ex)
    Pex = list(S.simulate(ex, "expA", A, B, val, 999, "mse"))
    check("a model with only fixed or listed values is evaluated on every combination once",
          ex.exact and len(Pex) == 1 and Pex[0].shape == (2, 12))

    nv = S.load_model(model_file(tmp, "nonvec", NONVEC)); S.check_model(nv)
    Pnv = np.vstack(list(S.simulate(nv, "expA", A, B, val, 15, "mse")))
    check("a model that cannot take all draws at once falls back to one draw at a time",
          nv.mode in ("one", "scalar") and Pnv.shape == (15, 12), f"mode {nv.mode}")

    nm = S.load_model(model_file(tmp, "nanmodel", NANMODEL)); S.check_model(nm)
    cnt = [0]
    Pnm = np.vstack(list(S.simulate(nm, "expA", A, B, val, 10, "mse", nan_count=cnt)))
    check("undefined predictions become 0.5 and are counted",
          np.all(Pnm[:, :2] == 0.5) and cnt[0] == 20 and np.all(np.isfinite(Pnm)), f"count {cnt[0]}")

    bad = S.load_model(model_file(tmp, "badshape", BADSHAPE))
    check("a model that returns the wrong number of predictions is rejected", raises(lambda: S.check_model(bad), ValueError))
    check("a model file without NAME is rejected", raises(lambda: S.load_model(model_file(tmp, "noname", NONAME)), ValueError))
    check("a malformed parameter range is rejected", raises(lambda: S.load_model(model_file(tmp, "badparam", BADPARAM)), ValueError))

    # a model used without check_model: does simulate still protect against a non-broadcasting predict?
    nv2 = S.load_model(model_file(tmp, "nonvec2", NONVEC.replace('"nonvec"', '"nonvec2"')))
    check("NOTE: simulate without check_model fails loudly for a non-broadcasting model",
          raises(lambda: list(S.simulate(nv2, "expA", A, B, val, 5, "mse"))), "the driver must call check_model first")
    return cont, ex


# ------------------------------------------------------------------ end to end
def test_end_to_end(tmp, cont, ex):
    """A small driver of the registered procedure on synthetic data with a known answer."""
    rng = np.random.default_rng(3)
    wrong = S.load_model(model_file(tmp, "wrong", CONT.replace('"cont"', '"wrong"').replace("(0.1, 5.0)", "(-5.0, -0.1)")))
    S.check_model(wrong)
    exps = {}
    for name, J, n_part in [("e1", 8, 30), ("e2", 20, 25), ("e3", 5, 1)]:
        A, B, val = design(rng, J, 3)
        th = S.draw(cont, n_part, 3, rng)
        Ptrue = S.call(cont, th, A, B, val, "columns")           # (n_part, J)
        K = np.full((n_part, J), 4.0)
        c = rng.binomial(4, Ptrue).astype(float)
        exps[name] = (A, B, val, K, c)

    def score(m, half=20_000):
        mses, logL = [], []
        for name, (A, B, val, K, c) in exps.items():
            Pm = np.vstack(list(S.simulate(m, name, A, B, val, 200, "mse")))
            if K.shape[0] >= 2:                                   # the "at least two participants" rule
                mses.append(M.mse(M.predicted_proportion(Pm), c.sum(0) / K.sum(0)))
            h = [M.lml(S.simulate(m, name, A, B, val, half, tag), K, c) for tag in ("0", "1")]
            logL.append((np.logaddexp(h[0], h[1]) - math.log(2), h[0], h[1]))
        full = np.concatenate([x[0] for x in logL])
        halves = (np.concatenate([x[1] for x in logL]), np.concatenate([x[2] for x in logL]))
        return M.mse_over_experiments(mses), full, halves, len(mses)

    mt, lt, ht, n_mse = score(cont)
    mw, lw, hw, _ = score(wrong)
    check("only experiments with two or more participants enter the MSE", n_mse == 2)
    check("every participant enters the LML", lt.shape == (56,))
    check("the generating model has the lower MSE", mt < mw, f"{mt:.4f} vs {mw:.4f}")
    check("the generating model has the higher mean LML", M.mean_lml(lt) > M.mean_lml(lw),
          f"{M.mean_lml(lt):.3f} vs {M.mean_lml(lw):.3f} nats per participant")
    gap = abs(M.mean_lml(ht[0]) - M.mean_lml(ht[1]))
    check("the two halves of the LML draws agree closely", gap < 0.05, f"difference {gap:.4f} nats per participant")
    # exact model: LML against a direct enumeration
    A, B, val, K, c = exps["e1"]
    direct = brute_lml(S.call(ex, S.grid(ex), A, B, val), K, c)
    got = M.lml(S.simulate(ex, "e1", A, B, val, 123, "0"), K, c)
    check("LML of an exact model equals direct enumeration", np.allclose(got, direct, atol=1e-9))
    # paired bootstrap over participants within experiments, predictions fixed
    d = lt - lw
    sizes = [exps[n][3].shape[0] for n in exps]
    idx0 = np.cumsum([0] + sizes)
    boot = []
    for _ in range(2000):
        pick = np.concatenate([idx0[i] + rng.integers(0, sizes[i], sizes[i]) for i in range(len(sizes))])
        boot.append(d[pick].mean())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    check("a paired participant bootstrap of the LML difference runs and excludes 0 here", lo > 0, f"95% interval {lo:.3f} to {hi:.3f}")


if __name__ == "__main__":
    print(f"NumPy {np.__version__}, synthetic data only\n")
    test_metrics()
    with tempfile.TemporaryDirectory() as tmp:
        cont, ex = test_simulate(tmp)
        test_end_to_end(tmp, cont, ex)
    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    sys.exit(1 if failed else 0)

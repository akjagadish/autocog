"""Known-answer checks of comparison.py, the script of the registered comparison.

Made-up data and made-up models only. Nothing here reads the teams' data, the teams' models
or AutoCog's data, so running it computes no result of the registered comparison.

Use:  python check_comparison.py
"""
import csv
import json
import math
import subprocess
import sys
import tempfile
import textwrap
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import binom

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import comparison as C  # noqa: E402

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(("PASS  " if ok else "FAIL  ") + name + (f"   [{detail}]" if detail else ""))


def raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


# ----------------------------------------------------------------------------- made-up models
def model_file(tmp, stem, body):
    p = Path(tmp) / f"{stem}.py"
    p.write_text(textwrap.dedent(body))
    return p


def const_model(tmp, stem, p, own=None):
    """Every simulated participant chooses B with probability p (p may be a list of values)."""
    return model_file(tmp, stem, f"""
        import numpy as np
        NAME = "made-up {stem}"
        OWN_DATA = {own!r}
        PARAMS = {{"p": {p!r}}}
        def predict(params, A, B, validities):
            return params["p"] + 0 * (np.asarray(B) - np.asarray(A)).sum(axis=-1)
    """)


def logit_model(tmp, stem, lo, hi, own=None):
    return model_file(tmp, stem, f"""
        import numpy as np
        NAME = "made-up {stem}"
        OWN_DATA = {own!r}
        PARAMS = {{"beta": ({lo}, {hi})}}
        def predict(params, A, B, validities):
            d = (np.asarray(B) - np.asarray(A)) @ np.asarray(validities)
            return 1 / (1 + np.exp(-params["beta"] * d / 10))
    """)


NONVEC = """
    import math
    import numpy as np
    NAME = "made-up nonvec"
    OWN_DATA = {own!r}
    PARAMS = {{"beta": (0.1, 5.0)}}
    def predict(params, A, B, validities):
        if np.size(params["beta"]) != 1:
            raise ValueError("one draw at a time")
        b = float(np.asarray(params["beta"]).reshape(-1)[0])
        d = (np.asarray(B) - np.asarray(A)) @ np.asarray(validities)
        return np.array([1 / (1 + math.exp(-b * x / 10)) for x in d])
"""
NANMODEL = """
    import numpy as np
    NAME = "made-up nan"
    PARAMS = {"beta": (0.1, 5.0)}
    def predict(params, A, B, validities):
        d = (np.asarray(B) - np.asarray(A)) @ np.asarray(validities)
        return np.where(d == 0, np.nan, 0.7) + 0 * params["beta"]
"""


def experiment(name, source, K, c, A=None, B=None, validities=None):
    K, c = np.atleast_2d(np.asarray(K, dtype=float)), np.atleast_2d(np.asarray(c, dtype=float))
    J = K.shape[1]
    A = np.arange(J)[:, None] * np.ones((1, 2)) if A is None else np.asarray(A, dtype=float)
    B = A + 1 if B is None else np.asarray(B, dtype=float)
    validities = np.array([0.9, 0.6]) if validities is None else np.asarray(validities, dtype=float)
    return C.Experiment(name, source, A, B, validities, K, c)


def hand_scores(model_name, experiments, P_bar, log_L):
    """Scores written by hand: P_bar[e.name] (J,), log_L[e.name] (n,), both halves equal."""
    return {(model_name, e.name): C.Score(np.asarray(P_bar[e.name], dtype=float),
                                          (np.asarray(log_L[e.name], dtype=float),) * 2, 0) for e in experiments}


def direct_log_L(P, K, c):
    """log of the mean over draws of prod_j Binomial(c; K, P), computed directly."""
    return np.array([math.log(np.prod(binom.pmf(c[i], K[i], P), axis=1).mean()) for i in range(K.shape[0])])


# ----------------------------------------------------------------------------- settings and registered files
def test_settings():
    check("20,000 simulated participants for the MSE, tag 'mse'", C.N_MSE == 20_000 and C.TAG_MSE == "mse")
    check("LML: two halves of 2,000,000 draws (4,000,000 in all), tags '0' and '1'",
          C.N_LML_HALF == 2_000_000 and C.TAGS_LML == ("0", "1") and 2 * C.N_LML_HALF == 4_000_000)
    check("CHUNK of simulate.py is 20,000", C.S.CHUNK == 20_000)
    check("10,000 bootstrap resamples, 95% percentile interval, fixed seed",
          C.N_BOOT == 10_000 and C.INTERVAL == (2.5, 97.5) and isinstance(C.BOOT_SEED, int))
    check("MSE needs at least two participants; 3 reference and 5 team models give 8 comparisons",
          C.MIN_PARTICIPANTS_MSE == 2 and C.N_REFERENCE + C.N_TEAM == 8)
    check("metrics.py and simulate.py have the SHA-256 of the registered files",
          all(C.sha256(HERE / "registered" / n) == h for n, h in C.REGISTERED_SHA256.items()))


# ----------------------------------------------------------------------------- trials -> pairs, K, c
def test_counts():
    X, Y = ([1, 2], [3, 4]), ([3, 4], [1, 2])                    # Y is X with A and B exchanged: a different pair
    trials = [("p1", X, 1), ("p2", Y, 0), ("p1", X, 0), ("p1", Y, 1), ("p2", X, 1), ("p2", Y, 0)]
    codes, A, B, K, c = C.counts_from_trials([t[0] for t in trials], [t[1][0] for t in trials],
                                             [t[1][1] for t in trials], [t[2] for t in trials])
    check("trials become pairs, K and c (known answer)",
          list(codes) == ["p1", "p2"] and A.tolist() == [[1, 2], [3, 4]] and B.tolist() == [[3, 4], [1, 2]]
          and K.tolist() == [[2, 1], [1, 2]] and c.tolist() == [[1, 1], [1, 0]])
    check("a choice that is not 0 or 1 is rejected", raises(lambda: C.counts_from_trials(["p"], [[1]], [[2]], [2])))
    e = experiment("e", "s", K, c, A, B)
    check("p_hat is sum of c over sum of K for each pair", np.allclose(e.p_hat, [2 / 3, 1 / 3]))
    bad = [experiment("a", "s", [[1]], [[2]]),                                    # c > K
           experiment("a", "s", [[1, 0], [0, 0]], [[1, 0], [0, 0]]),              # a participant without trials
           experiment("a", "s", [[1, 1]], [[1, 0]], A=[[1, 2], [1, 2]], B=[[3, 4], [3, 4]])]   # the same pair twice
    check("data that do not have the expected form are rejected", all(raises(lambda b=b: C.check_experiments([b])) for b in bad))
    check("two experiments with one name are rejected",
          raises(lambda: C.check_experiments([experiment("a", "s", [[1]], [[1]]), experiment("a", "t", [[1]], [[0]])])))


# ----------------------------------------------------------------------------- the exclusion rule
def test_exclusion():
    sources = ["ai", "t1", "t2", "t3", "t4", "t5"]
    exps = [experiment(f"{s}_{n}", s, [[1]], [[1]]) for s in sources for n in (1, 2)]
    target, team3, ref = (SimpleNamespace(name="target", own_data="ai"), SimpleNamespace(name="team3", own_data="t3"),
                          SimpleNamespace(name="ref", own_data=None))
    got = sorted({e.source for e in C.data_for_comparison(exps, target, team3)})
    check("target and a team model: the data of the AutoCog run and of that team are left out",
          got == ["t1", "t2", "t4", "t5"] and len(C.data_for_comparison(exps, target, team3)) == 8)
    got = sorted({e.source for e in C.data_for_comparison(exps, target, ref)})
    check("target and a reference model: only the data of the AutoCog run are left out", got == ["t1", "t2", "t3", "t4", "t5"])
    check("the rule does not depend on the order of the two models",
          C.data_for_comparison(exps, team3, target) == C.data_for_comparison(exps, target, team3))


# ----------------------------------------------------------------------------- one model on one experiment
def test_score(tmp):
    rng = np.random.default_rng(5)
    A, B = rng.integers(0, 11, (5, 3)).astype(float), rng.integers(0, 11, (5, 3)).astype(float)
    val = np.array([0.9, 0.7, 0.55])
    K = rng.integers(1, 4, (3, 5)).astype(float)
    c = np.minimum(K, rng.integers(0, 4, (3, 5))).astype(float)
    e = C.Experiment("made-up e", "s", A, B, val, K, c)
    m = C.load_checked_model(logit_model(tmp, "logit", 0.5, 4.0))

    calls, real = [], C.S.simulate

    def recorder(model, name, A_, B_, val_, n, tag, **kw):
        sizes = []
        calls.append({"n": n, "tag": tag, "kw": sorted(kw), "sizes": sizes})
        for P in real(model, name, A_, B_, val_, n, tag, **kw):
            sizes.append(len(P))
            yield P

    C.S.simulate = recorder
    try:
        s = C.score(m, e)
    finally:
        C.S.simulate = real
    check("score() makes three sets of draws: 20,000 with tag 'mse', 2,000,000 with '0', 2,000,000 with '1'",
          [(x["n"], x["tag"]) for x in calls] == [(20_000, "mse"), (2_000_000, "0"), (2_000_000, "1")])
    check("the draws come in chunks of 20,000 and the chunk size is not passed (CHUNK stays the default)",
          [x["sizes"] for x in calls] == [[20_000], [20_000] * 100, [20_000] * 100] and all("chunk" not in x["kw"] for x in calls))

    # the same numbers computed directly from the seed rule in the registration
    d = (B - A) @ val

    def direct_P(tag, n):
        r = np.random.default_rng(zlib.crc32(f"made-up e|made-up logit|{tag}".encode()) + 1)
        beta = np.concatenate([r.uniform(0.5, 4.0, 20_000) for _ in range(n // 20_000)])
        return 1 / (1 + np.exp(-beta[:, None] * d / 10))

    check("P_bar is the mean over 20,000 draws with seed crc32('experiment|model name|mse') + 1",
          np.allclose(s.P_bar, direct_P("mse", 20_000).mean(axis=0), rtol=0, atol=1e-12))
    P0, P1 = direct_P("0", 2_000_000), direct_P("1", 2_000_000)
    L0, L1 = direct_log_L(P0, K, c), direct_log_L(P1, K, c)
    check("each LML half is the direct marginal likelihood over its 2,000,000 draws (tags '0' and '1')",
          np.allclose(s.log_L_halves[0], L0, rtol=0, atol=1e-10) and np.allclose(s.log_L_halves[1], L1, rtol=0, atol=1e-10))
    check("the two halves are different draws", not np.allclose(s.log_L_halves[0], s.log_L_halves[1], atol=1e-12))
    check("the reported log L_i is the estimate from all 4,000,000 draws: log((L1 + L2) / 2)",
          np.allclose(s.log_L, np.log((np.exp(L0) + np.exp(L1)) / 2), rtol=0, atol=1e-10)
          and np.allclose(s.log_L, direct_log_L(np.vstack([P0, P1]), K, c), rtol=0, atol=1e-10))
    by_hand = C.Score(np.array([0.5]), (np.log([0.1, 0.02]), np.log([0.3, 0.02])), 0)
    check("known answer: halves with L = 0.1 and 0.3 give L = 0.2 (the mean of the likelihoods, not of their logs)",
          np.allclose(by_hand.log_L, np.log([0.2, 0.02]), rtol=0, atol=1e-12))
    e2 = experiment("two halves", "s", [[1], [1]], [[1], [0]])
    sc = {"two halves": by_hand}
    check("known answer: the LML from all draws and from each half are three different means",
          math.isclose(C.lml_value(sc, [e2]), (math.log(0.2) + math.log(0.02)) / 2)
          and math.isclose(C.lml_value(sc, [e2], 0), (math.log(0.1) + math.log(0.02)) / 2)
          and math.isclose(C.lml_value(sc, [e2], 1), (math.log(0.3) + math.log(0.02)) / 2))

    # exact models: the worked example of the definition document
    one = C.Experiment("one pair twice", "s", np.array([[1.0, 2.0]]), np.array([[3.0, 4.0]]), np.array([0.9, 0.6]),
                       np.array([[2.0]]), np.array([[2.0]]))
    s_mix = C.score(C.load_checked_model(const_model(tmp, "mix", [0.9, 0.1])), one)
    s_half = C.score(C.load_checked_model(const_model(tmp, "half", 0.5)), one)
    check("exact model, worked example of the definition: log L = log 0.41 and log 0.25, the same mean prediction",
          math.isclose(s_mix.log_L[0], math.log(0.41)) and math.isclose(s_half.log_L[0], math.log(0.25))
          and np.allclose(s_mix.P_bar, 0.5) and np.allclose(s_half.P_bar, 0.5))
    check("exact model: the full estimate and the two halves are the same",
          np.array_equal(s_mix.log_L_halves[0], s_mix.log_L_halves[1]) and np.allclose(s_mix.log_L, s_mix.log_L_halves[0], atol=1e-12))

    # undefined predictions
    tie = C.Experiment("with a tie", "s", np.array([[1.0, 2.0], [5.0, 5.0]]), np.array([[3.0, 4.0], [5.0, 5.0]]),
                       np.array([0.9, 0.6]), np.array([[2.0, 2.0]]), np.array([[1.0, 1.0]]))
    s_nan = C.score(C.load_checked_model(model_file(tmp, "nanmodel", NANMODEL)), tie)
    check("an undefined prediction counts as 0.5 and is counted",
          math.isclose(s_nan.P_bar[1], 0.5) and math.isclose(s_nan.P_bar[0], 0.7) and s_nan.n_undefined == C.N_MSE + 2 * C.N_LML_HALF == 4_020_000,
          f"count {s_nan.n_undefined}")

    # check_model() before simulate(): a model that cannot take all draws at once
    nv = C.load_checked_model(model_file(tmp, "nonvec", NONVEC.format(own=None)))
    check("load_checked_model() calls check_model(): a model that does not broadcast is run one draw at a time",
          nv.mode in ("one", "scalar"), f"mode {nv.mode}")


# ----------------------------------------------------------------------------- MSE, LML and their differences (known answers)
def known_case(tmp):
    """Three made-up experiments and two exact models with hand-computed values."""
    e1 = experiment("e1", "t1", [[2, 2], [2, 2]], [[2, 1], [1, 1]])      # p_hat = 0.75, 0.50
    e2 = experiment("e2", "t1", [[4]], [[3]])                            # one participant: LML only
    e3 = experiment("e3", "t2", [[2], [2], [2]], [[2], [0], [1]])        # p_hat = 0.50
    exps = [e1, e2, e3]
    m7 = C.load_checked_model(const_model(tmp, "p07", 0.7))
    m5 = C.load_checked_model(const_model(tmp, "p05", 0.5))
    scores = {(m.name, e.name): C.score(m, e) for m in (m7, m5) for e in exps}
    return exps, m7, m5, scores


def test_values(tmp):
    exps, m7, m5, scores = known_case(tmp)
    s7 = {e.name: scores[m7.name, e.name] for e in exps}
    s5 = {e.name: scores[m5.name, e.name] for e in exps}
    # MSE: e1 (0.05^2 + 0.20^2) / 2 = 0.02125 and e3 0.20^2 = 0.04 for p = 0.7; e1 0.03125 and e3 0 for p = 0.5
    check("MSE: mean over pairs within an experiment, then mean over experiments (known answer)",
          math.isclose(C.mse_value(s7, exps), (0.02125 + 0.04) / 2) and math.isclose(C.mse_value(s5, exps), (0.03125 + 0.0) / 2),
          f"{C.mse_value(s7, exps):.6f}, {C.mse_value(s5, exps):.6f}")
    with_e2 = np.mean([0.02125, (0.7 - 0.75) ** 2, 0.04])
    check("the experiment with one participant does not enter the MSE", not math.isclose(C.mse_value(s7, exps), with_e2))
    check("with no experiment of two or more participants the MSE is not defined (error)", raises(lambda: C.mse_value(s7, [exps[1]])))

    def lml_direct(p):
        logs = [binom.logpmf(e.c[i], e.K[i], p).sum() for e in exps for i in range(e.n)]
        return float(np.mean(logs)), len(logs)

    (l7, n7), (l5, _) = lml_direct(0.7), lml_direct(0.5)
    check("LML: mean of log L_i over all participants of all experiments, also of the one-participant experiment (known answer)",
          n7 == 6 and math.isclose(C.lml_value(s7, exps), l7) and math.isclose(C.lml_value(s5, exps), l5), f"{l7:.4f}, {l5:.4f}")

    target, other = SimpleNamespace(name=m7.name, own_data=None), SimpleNamespace(name=m5.name, own_data=None)
    # data source t1 has one experiment with one participant (e2), a group of one: the revised rule has no
    # resampling for it and stops; the checks below are about values and sizes, so they use the earlier rule
    check("revised rule: a data source with only one one-participant experiment stops the comparison with an error",
          raises(lambda: C.compare(target, other, exps, scores, n_boot=50)))
    r = C.compare(target, other, exps, scores, n_boot=500, rule=C.RULE_REGISTERED)
    check("each difference is the other model's value minus the target's value",
          math.isclose(r["mse"]["difference"], 0.015625 - 0.030625) and math.isclose(r["lml"]["difference"], l5 - l7)
          and math.isclose(r["mse"]["target"], 0.030625) and math.isclose(r["lml"]["other"]["all"], l5))
    check("the result gives the sizes of the test data",
          (r["n_experiments"], r["n_experiments_in_mse"], r["n_participants"]) == (3, 2, 6))
    # with a data source: the target's own data (t2) are left out
    r2 = C.compare(SimpleNamespace(name=m7.name, own_data="t2"), other, exps, scores, n_boot=500, rule=C.RULE_REGISTERED)
    check("compare() scores both models only on the data that the rule keeps",
          r2["data_sources_left_out"] == ["t2"] and r2["n_experiments"] == 2 and math.isclose(r2["mse"]["difference"], 0.03125 - 0.02125))


# ----------------------------------------------------------------------------- bootstrap
def slow_bootstrap(test, s_t, s_o, n_boot, seed):
    """The earlier bootstrap written as a plain loop with the registered functions:
    resample participants, compute p_hat again, keep P_bar and log L_i fixed."""
    W = {e.name: C.resample_counts(e, n_boot, seed) for e in test}
    mse_d, lml_d = [], []
    for b in range(n_boot):
        mse_t, mse_o, log_t, log_o = [], [], [], []
        for e in test:
            idx = np.repeat(np.arange(e.n), W[e.name][b].astype(int))
            log_t.append(s_t[e.name].log_L[idx])
            log_o.append(s_o[e.name].log_L[idx])
            if e.n >= 2:
                K, c = e.K[idx].sum(axis=0), e.c[idx].sum(axis=0)
                seen = K > 0
                mse_t.append(C.M.mse(s_t[e.name].P_bar[seen], c[seen] / K[seen]))
                mse_o.append(C.M.mse(s_o[e.name].P_bar[seen], c[seen] / K[seen]))
        mse_d.append(C.M.mse_over_experiments(mse_o) - C.M.mse_over_experiments(mse_t))
        lml_d.append(C.M.mean_lml(np.concatenate(log_o)) - C.M.mean_lml(np.concatenate(log_t)))
    return np.array(mse_d), np.array(lml_d)


def slow_revised_bootstrap(test, s_t, s_o, n_boot, seed):
    """The revised rule written as a plain loop that does not use resample_weights():
    n - 1 draws from an experiment with n >= 2 participants (the experiment keeps the weight n in
    the LML mean), and the G one-participant experiments of a data source drawn as one group in the
    same way: G - 1 draws, each with the weight G / (G - 1)."""
    import zlib
    N = sum(e.n for e in test)
    picks = {e.name: np.random.default_rng([seed, zlib.crc32(e.name.encode())]).integers(0, e.n, size=(n_boot, e.n - 1))
             for e in test if e.n >= 2}
    groups = {}
    for e in sorted(test, key=lambda e: e.name):
        if e.n == 1:
            groups.setdefault(e.source, []).append(e)
    gpicks = {src: np.random.default_rng([seed, zlib.crc32(f"one participant|{src}".encode())]).integers(0, len(g), size=(n_boot, len(g) - 1))
              for src, g in groups.items()}
    mse_d, lml_d = [], []
    for b in range(n_boot):
        mse_t, mse_o, total = [], [], 0.0
        for e in test:
            if e.n < 2:
                continue
            idx = picks[e.name][b]
            total += e.n * np.mean(s_o[e.name].log_L[idx] - s_t[e.name].log_L[idx])
            K, c = e.K[idx].sum(axis=0), e.c[idx].sum(axis=0)
            seen = K > 0
            mse_t.append(C.M.mse(s_t[e.name].P_bar[seen], c[seen] / K[seen]))
            mse_o.append(C.M.mse(s_o[e.name].P_bar[seen], c[seen] / K[seen]))
        for src, g in groups.items():
            for u in gpicks[src][b]:
                total += len(g) / (len(g) - 1) * float(s_o[g[u].name].log_L[0] - s_t[g[u].name].log_L[0])
        mse_d.append(C.M.mse_over_experiments(mse_o) - C.M.mse_over_experiments(mse_t))
        lml_d.append(total / N)
    return np.array(mse_d), np.array(lml_d)


def test_revised_rule(mixed, s_t, s_o):
    """The resampling rule for Figure 6: n - 1 draws with replacement within an experiment, each with
    the weight n/(n - 1), and the participants who are alone in their experiment drawn as one group
    for each data source in the same way (G - 1 draws, weight G/(G - 1)); a group of one stops."""
    check("the default rule of the script is the revised rule; an unknown rule is rejected",
          C.BOOT_RULE == C.RULE_REVISED and raises(lambda: C.resample_weights(mixed, 10, 1, "other")))
    e = experiment("boot e", "s", np.ones((7, 3)), np.zeros((7, 3)))
    W = C.resample_weights([e], 2000, 1)["boot e"]
    counts = W * 6 / 7
    check("revised rule: an experiment with n participants gives n - 1 draws with replacement",
          np.allclose(counts, np.round(counts)) and np.allclose(counts.sum(axis=1), 6) and counts.max() > 1 and counts.min() == 0)
    check("revised rule: the weights of an experiment add up to n in every resample, so it keeps its share of the mean LML",
          np.allclose(W.sum(axis=1), 7) and abs(W.mean() - 1) < 0.01)

    # known answer for the variance: values x in one experiment; the variance of the resample mean is
    # s^2 / n with the revised rule and (n - 1) / n of it with the earlier rule
    x = np.array([0.0, 1.0, 4.0, 9.0])
    ex = experiment("var", "s", np.ones((4, 1)), np.zeros((4, 1)))
    zero, sx = {"var": C.Score(np.array([0.5]), (np.zeros(4),) * 2, 0)}, {"var": C.Score(np.array([0.5]), (x,) * 2, 0)}
    v_rev = C.bootstrap_differences([ex], zero, sx, 40_000, 3)[1].var()
    v_reg = C.bootstrap_differences([ex], zero, sx, 40_000, 3, rule=C.RULE_REGISTERED)[1].var()
    unbiased = x.var(ddof=1) / 4
    check("known answer: the variance of the resample mean is s^2/n with the revised rule and (n-1)/n of it with the earlier rule",
          abs(v_rev / unbiased - 1) < 0.03 and abs(v_reg / unbiased - 0.75) < 0.03, f"ratios {v_rev / unbiased:.3f}, {v_reg / unbiased:.3f}")

    # one-participant experiments: two data sources with 5 and 3 of them, and one experiment with 4 participants
    solo = [experiment(f"a{i}", "A", [[2]], [[1]]) for i in range(5)] + [experiment(f"b{i}", "B", [[2]], [[1]]) for i in range(3)]
    big = experiment("big", "A", np.ones((4, 1)), np.zeros((4, 1)))
    data = solo[3:] + [big] + solo[:3]                                  # not in the order of the names
    W = C.resample_weights(data, 3000, 5)
    A, B = np.hstack([W[f"a{i}"] for i in range(5)]), np.hstack([W[f"b{i}"] for i in range(3)])
    cA, cB = A * 4 / 5, B * 2 / 3                                       # draw counts: weight G/(G - 1) per draw
    check("revised rule: the participants who are alone are drawn as one group for each data source, G - 1 draws with replacement",
          A.shape == (3000, 5) and np.allclose(cA, np.round(cA)) and np.allclose(cB, np.round(cB))
          and np.allclose(cA.sum(axis=1), 4) and np.allclose(cB.sum(axis=1), 2) and cA.max() > 1 and cA.min() == 0
          and cB.max() > 1 and cB.min() == 0)
    check("revised rule: each draw from a group has the weight G/(G - 1), so the weights of a group add up to G in every resample",
          np.allclose(A.sum(axis=1), 5) and np.allclose(B.sum(axis=1), 3) and abs(A.mean() - 1) < 0.02 and abs(B.mean() - 1) < 0.02)
    check("revised rule: the groups of two data sources are never mixed, and an experiment with more participants is not in a group",
          np.allclose(W["big"].sum(axis=1), 4) and abs(np.corrcoef(A[:, 0], B[:, 0])[0, 1]) < 0.06)
    W2 = C.resample_weights(list(reversed(data)), 3000, 5)
    W3 = C.resample_weights([e for e in data if e.source == "A"], 3000, 5)
    check("revised rule: the resamples do not depend on the order of the experiments or on the other data sources, only on the seed",
          all(np.array_equal(W[k], W2[k]) for k in W) and all(np.array_equal(W[k], W3[k]) for k in W3)
          and not np.array_equal(W["a0"], C.resample_weights(data, 3000, 6)["a0"]))
    target, other = SimpleNamespace(name="t", own_data=None), SimpleNamespace(name="o", own_data=None)
    hs = {**hand_scores("t", data, {e.name: [0.5] for e in data}, {e.name: np.zeros(e.n) for e in data}),
          **hand_scores("o", data, {e.name: [0.5] for e in data}, {e.name: np.arange(e.n) + len(e.name) for e in data})}
    check("revised rule: a group of one participant has no rule (0 draws), so resample_weights() and compare() stop with an error",
          raises(lambda: C.resample_weights([solo[0], big], 200, 5)) and raises(lambda: C.compare(target, other, [solo[0], big], hs, n_boot=200))
          and np.all(C.resample_weights([solo[0], big], 200, 5, C.RULE_REGISTERED)["a0"] == 1))
    check("compare() counts the participants that are the same in every resample: 0 with the revised rule, 8 with the earlier rule",
          C.compare(target, other, data, hs, n_boot=200)["n_participants_the_same_in_every_resample"] == 0
          and C.compare(target, other, data, hs, n_boot=200, rule=C.RULE_REGISTERED)["n_participants_the_same_in_every_resample"] == 8)

    # compare() uses the rule that it is given: participants who are alone differ, the others are identical
    alone = {**hand_scores("t", data, {e.name: [0.5] for e in data}, {e.name: np.zeros(e.n) for e in data}),
             **hand_scores("o", data, {e.name: [0.5] for e in data}, {e.name: np.full(e.n, float(i)) for i, e in enumerate(data)})}
    lo_reg, hi_reg = C.compare(target, other, data, alone, n_boot=2000, rule=C.RULE_REGISTERED)["lml"]["interval"]
    lo_rev, hi_rev = C.compare(target, other, data, alone, n_boot=2000)["lml"]["interval"]
    check("compare() uses its rule: when only the participants who are alone differ, the earlier interval has zero width and the revised one does not",
          math.isclose(lo_reg, hi_reg) and hi_rev - lo_rev > 0.5, f"earlier width {hi_reg - lo_reg:.3f}, revised width {hi_rev - lo_rev:.3f}")

    # the fast code against a plain loop that does not use resample_weights()
    two_sources = [experiment(e.name, "s" if i < 2 else "u", e.K, e.c) for i, e in enumerate(mixed)]
    extra = [experiment("c1", "s", [[2, 1, 3]], [[1, 0, 2]]), experiment("c2", "u", [[1, 1, 1]], [[1, 0, 1]]), experiment("c3", "s", [[2, 2, 2]], [[0, 1, 2]]),
             experiment("c4", "u", [[1, 2, 1]], [[0, 1, 1]])]                  # two one-participant experiments in source u
    rng = np.random.default_rng(12)
    st = {**s_t, **{e.name: C.Score(rng.uniform(0.1, 0.9, 3), (rng.normal(-5, 1, 1),) * 2, 0) for e in extra}}
    so = {**s_o, **{e.name: C.Score(rng.uniform(0.1, 0.9, 3), (rng.normal(-5, 1, 1),) * 2, 0) for e in extra}}
    data = two_sources + extra
    mse_b, lml_b, left_out = C.bootstrap_differences(data, st, so, 400, 7)
    mse_s, lml_s = slow_revised_bootstrap(data, st, so, 400, 7)
    check("revised rule: bootstrap = a plain loop (n - 1 draws, groups of single participants with G - 1 draws, P_bar and log L_i fixed)",
          np.allclose(mse_b, mse_s, atol=1e-12) and np.allclose(lml_b, lml_s, atol=1e-12) and left_out > 0,
          f"max diff {max(np.abs(mse_b - mse_s).max(), np.abs(lml_b - lml_s).max()):.1e}")
    big_b = C.bootstrap_differences(data, st, so, 40_000, 7)
    point = sum((so[e.name].log_L - st[e.name].log_L).sum() for e in data) / sum(e.n for e in data)
    check("revised rule: the mean of the resampled LML differences is the LML difference of the data (no shift from the n - 1 draws)",
          abs(big_b[1].mean() - point) < 4 * big_b[1].std() / 200, f"{big_b[1].mean():.4f} against {point:.4f}")


def test_bootstrap(tmp):
    e = experiment("boot e", "s", np.ones((7, 3)), np.zeros((7, 3)))
    W = C.resample_counts(e, 2000, 1)
    check("a resample draws n participants of the experiment with replacement",
          W.shape == (2000, 7) and np.all(W.sum(axis=1) == 7) and W.max() > 1 and W.min() == 0 and abs(W.mean() - 1) < 1e-12)
    check("the resamples are fixed by the seed and the experiment's name",
          np.array_equal(W, C.resample_counts(e, 2000, 1)) and not np.array_equal(W, C.resample_counts(e, 2000, 2))
          and not np.array_equal(W, C.resample_counts(experiment("other name", "s", np.ones((7, 3)), np.zeros((7, 3))), 2000, 1)))
    check("earlier rule: an experiment with one participant always gives that participant",
          np.all(C.resample_counts(experiment("solo", "s", [[3]], [[1]]), 500, 1) == 1)
          and np.all(C.resample_weights([experiment("solo", "s", [[3]], [[1]])], 500, 1, C.RULE_REGISTERED)["solo"] == 1))

    # the fast bootstrap against the plain loop, on made-up data in which one pair was not seen by everyone
    rng = np.random.default_rng(11)
    test = []
    for name, n, J in [("b1", 6, 4), ("b2", 1, 3), ("b3", 2, 2), ("b4", 9, 5)]:
        K = rng.integers(1, 4, (n, J)).astype(float)
        if name == "b3":
            K[1, 0] = 0                                     # participant 1 of b3 did not see pair 0
        c = np.minimum(K, rng.integers(0, 4, (n, J))).astype(float)
        test.append(experiment(name, "s", K, c))
    s_t = {e.name: C.Score(rng.uniform(0.1, 0.9, e.A.shape[0]), (rng.normal(-5, 1, e.n), rng.normal(-5, 1, e.n)), 0) for e in test}
    s_o = {e.name: C.Score(rng.uniform(0.1, 0.9, e.A.shape[0]), (rng.normal(-5, 1, e.n), rng.normal(-5, 1, e.n)), 0) for e in test}
    mse_b, lml_b, left_out = C.bootstrap_differences(test, s_t, s_o, 400, 7, rule=C.RULE_REGISTERED)
    mse_s, lml_s = slow_bootstrap(test, s_t, s_o, 400, 7)
    check("earlier rule: bootstrap = a plain loop with the registered functions: same resamples for both models, P_bar and log L_i fixed",
          np.allclose(mse_b, mse_s, atol=1e-12) and np.allclose(lml_b, lml_s, atol=1e-12),
          f"max diff {max(np.abs(mse_b - mse_s).max(), np.abs(lml_b - lml_s).max()):.1e}")
    W3 = C.resample_counts(test[2], 400, 7)
    check("a pair that no participant of a resample saw is left out of that resample for both models, and counted",
          left_out == int((W3[:, 0] == 0).sum()) and left_out > 0, f"{left_out} of 400 resamples")
    mse_default, lml_default, _ = C.bootstrap_differences(test, s_t, s_o, rule=C.RULE_REGISTERED)   # b2 alone: no revised group
    check("by default the bootstrap has 10,000 resamples", len(mse_default) == 10_000 and len(lml_default) == 10_000)

    test_revised_rule(test, s_t, s_o)

    # known answer: two participants whose LML differences are 0 and 1
    two = experiment("two", "s", [[2], [2]], [[1], [1]])
    target, other = SimpleNamespace(name="t", own_data=None), SimpleNamespace(name="o", own_data=None)
    scores = {**hand_scores("t", [two], {"two": [0.5]}, {"two": [-3.0, -3.0]}),
              **hand_scores("o", [two], {"two": [0.5]}, {"two": [-3.0, -2.0]})}
    r = C.compare(target, other, [two], scores, rule=C.RULE_REGISTERED)
    means = C.bootstrap_differences([two], {"two": scores["t", "two"]}, {"two": scores["o", "two"]}, rule=C.RULE_REGISTERED)[1]
    freq = [float(np.mean(np.isclose(means, v))) for v in (0.0, 0.5, 1.0)]
    check("earlier rule, known answer: the resample means are 0, 0.5 and 1 with frequencies 1/4, 1/2 and 1/4",
          np.allclose(freq, [0.25, 0.5, 0.25], atol=0.02) and math.isclose(sum(freq), 1.0), f"{freq}")
    check("known answer: the 95% percentile interval is 0 to 1, it includes 0, and the difference is not clear",
          r["lml"]["interval"] == (0.0, 1.0) and math.isclose(r["lml"]["difference"], 0.5) and r["lml"]["outcome"] == C.NOT_CLEAR)
    check("the same seed gives the same interval again",
          C.compare(target, other, [two], scores, rule=C.RULE_REGISTERED)["lml"]["interval"] == r["lml"]["interval"])
    r_rev = C.compare(target, other, [two], scores)
    means = C.bootstrap_differences([two], {"two": scores["t", "two"]}, {"two": scores["o", "two"]})[1]
    freq = [float(np.mean(np.isclose(means, v))) for v in (0.0, 1.0)]
    check("revised rule, known answer: two participants give one draw, so the resample means are 0 and 1 with frequency 1/2 each",
          np.allclose(freq, [0.5, 0.5], atol=0.02) and math.isclose(sum(freq), 1.0) and r_rev["lml"]["interval"] == (0.0, 1.0)
          and r_rev["bootstrap_rule"] == C.RULE_REVISED and r["bootstrap_rule"] == C.RULE_REGISTERED, f"{freq}")

    # known answer: all participants have the same data, so every resample gives the same value
    same = experiment("same", "s", np.full((5, 2), 4.0), np.tile([3.0, 1.0], (5, 1)))
    scores = {**hand_scores("t", [same], {"same": [0.7, 0.3]}, {"same": [-2.0] * 5}),
              **hand_scores("o", [same], {"same": [0.5, 0.5]}, {"same": [-2.5] * 5})}
    r = C.compare(target, other, [same], scores)
    d_mse = (0.25 ** 2 + 0.25 ** 2) / 2 - (0.05 ** 2 + 0.05 ** 2) / 2
    check("known answer: identical participants give an interval of zero width at the difference",
          np.allclose(r["mse"]["interval"], d_mse, atol=1e-12) and np.allclose(r["lml"]["interval"], -0.5, atol=1e-12)
          and r["mse"]["outcome"] == C.FAVOURS_TARGET and r["lml"]["outcome"] == C.FAVOURS_TARGET and r["notes"] == [])


# ----------------------------------------------------------------------------- the rules for the outcome
def test_rules():
    check("an interval that includes 0 is not clear (MSE and LML)",
          C.outcome((-0.1, 0.2), True) == C.NOT_CLEAR and C.outcome((-0.1, 0.2), False) == C.NOT_CLEAR)
    check("an interval that ends at 0 includes 0", C.outcome((0.0, 0.2), True) == C.NOT_CLEAR and C.outcome((-0.2, 0.0), False) == C.NOT_CLEAR)
    check("MSE: a positive difference favours the target, a negative one the other model",
          C.outcome((0.01, 0.2), True) == C.FAVOURS_TARGET and C.outcome((-0.2, -0.01), True) == C.FAVOURS_OTHER)
    check("LML: a negative difference favours the target, a positive one the other model",
          C.outcome((-0.2, -0.01), False, (-0.1, -0.05)) == C.FAVOURS_TARGET and C.outcome((0.01, 0.2), False, (0.1, 0.05)) == C.FAVOURS_OTHER)
    check("LML: halves with opposite signs are not clear, also when the interval excludes 0",
          C.outcome((-0.2, -0.01), False, (-0.1, 0.05)) == C.NOT_CLEAR and C.outcome((0.01, 0.2), False, (0.05, -0.1)) == C.NOT_CLEAR)
    check("LML: a half of exactly 0 is not an opposite sign", C.outcome((-0.2, -0.01), False, (0.0, -0.05)) == C.FAVOURS_TARGET)
    check("MSE and LML disagree when both differences have the same sign",
          C.directions_disagree(0.01, 0.3) and C.directions_disagree(-0.01, -0.3)
          and not C.directions_disagree(0.01, -0.3) and not C.directions_disagree(-0.01, 0.3) and not C.directions_disagree(0.0, 0.3))

    # a made-up comparison in which the MSE favours the target and the LML favours the other model, both clearly
    e = experiment("dis", "s", np.full((40, 1), 10.0), [[10]] * 20 + [[0]] * 20)             # p_hat = 0.5
    target, other = SimpleNamespace(name="t", own_data=None), SimpleNamespace(name="o", own_data=None)
    scores = {**hand_scores("t", [e], {"dis": [0.5]}, {"dis": [-6.9] * 40}), **hand_scores("o", [e], {"dis": [0.95]}, {"dis": [-1.9] * 40})}
    r = C.compare(target, other, [e], scores)
    check("MSE and LML disagree on the direction: both are reported and the note says that neither model is called better",
          r["mse"]["outcome"] == C.FAVOURS_TARGET and r["lml"]["outcome"] == C.FAVOURS_OTHER
          and r["notes"] == ["MSE and LML disagree on the direction; neither model is called better"],
          f"MSE {r['mse']['difference']:+.3f}, LML {r['lml']['difference']:+.3f}")
    # halves with opposite signs in a full comparison
    two = experiment("halves", "s", [[2], [2]], [[1], [1]])
    scores = {("t", "halves"): C.Score(np.array([0.5]), (np.array([-3.0, -3.0]), np.array([-3.0, -3.0])), 0),
              ("o", "halves"): C.Score(np.array([0.5]), (np.array([-1.0, -1.0]), np.array([-3.1, -3.1])), 0)}
    r = C.compare(target, other, [two], scores)
    check("compare(): the LML difference of each half is reported, and opposite signs give 'not clear'",
          math.isclose(r["lml"]["difference_halves"][0], 2.0) and math.isclose(r["lml"]["difference_halves"][1], -0.1)
          and r["lml"]["halves_have_opposite_signs"]
          and math.isclose(r["lml"]["difference"], math.log((math.exp(-1.0) + math.exp(-3.1)) / 2) + 3.0)
          and r["lml"]["interval"][0] > 0 and r["lml"]["outcome"] == C.NOT_CLEAR,
          f"halves {r['lml']['difference_halves'][0]:+.2f}, {r['lml']['difference_halves'][1]:+.2f}; interval from {r['lml']['interval'][0]:+.2f}")


# ----------------------------------------------------------------------------- the whole run on made-up data
def made_up_study(tmp):
    """Six made-up data sources (an 'AutoCog run' and five 'teams') and nine made-up models.
    The choices come from the target's own population, so the answer is known."""
    rng = np.random.default_rng(2026)
    sources = ["made-up ai run"] + [f"made-up team {t}" for t in "VWXYZ"]
    target_path = logit_model(tmp, "target", 1.0, 4.0, own=sources[0])
    truth = C.load_checked_model(target_path)
    experiments = []
    for s_i, source in enumerate(sources):
        for x, (n, J) in enumerate([(12, 6), (1, 4), (1, 3), (2, 5)]):     # two one-participant experiments: a group of 2
            k = 3
            val = np.round(rng.uniform(0.5, 1.0, k), 2)
            A = rng.integers(0, 11, (J, k)).astype(float)
            B = A + rng.integers(1, 6, (J, k)) * rng.choice([-1, 1], (J, 1))
            P = C.S.call(truth, C.S.draw(truth, n, k, rng), A, B, val, "columns")      # (n, J)
            K = np.full((n, J), 4.0)
            experiments.append(C.Experiment(f"mu{s_i}{x}", source, A, B, val, K, rng.binomial(4, P).astype(float)))
    references = [const_model(tmp, "chance", 0.5), const_model(tmp, "mix", [0.2, 0.8]),
                  model_file(tmp, "fixedlogit", """
                      import numpy as np
                      NAME = "made-up fixed logit"
                      PARAMS = {"beta": [1.5, 2.5, 3.5]}
                      def predict(params, A, B, validities):
                          d = (np.asarray(B) - np.asarray(A)) @ np.asarray(validities)
                          return 1 / (1 + np.exp(-params["beta"] * d / 10))
                  """)]
    teams = [logit_model(tmp, "teamV", 1.0, 4.0, own=sources[1]),              # the same population as the target
             logit_model(tmp, "teamW", -4.0, -1.0, own=sources[2]),            # the wrong direction
             const_model(tmp, "teamX", 0.5, own=sources[3]),
             const_model(tmp, "teamY", [0.3, 0.7], own=sources[4]),
             model_file(tmp, "teamZ", NONVEC.format(own=sources[5]))]
    return sources, experiments, target_path, references, teams


def test_run(tmp):
    sources, experiments, target_path, references, teams = made_up_study(tmp)
    # fewer LML draws only for this test, because one made-up model runs one draw at a time
    registered_half, C.N_LML_HALF = C.N_LML_HALF, 20_000
    order, real_check, real_sim = [], C.S.check_model, C.S.simulate

    def check_recorder(m, *a, **kw):
        order.append(("check", m.name, None))
        return real_check(m, *a, **kw)

    def sim_recorder(m, name, *a, **kw):
        order.append(("simulate", m.name, name))
        return real_sim(m, name, *a, **kw)

    C.S.check_model, C.S.simulate = check_recorder, sim_recorder
    C._MODELS.clear()
    try:
        out = Path(tmp) / "run1"
        results = C.run(experiments, target_path, references, teams, out, jobs=1)
        again = C.run(experiments, target_path, references, teams, out, jobs=1)         # reads the stored scores
    finally:
        C.S.check_model, C.S.simulate, C.N_LML_HALF = real_check, real_sim, registered_half
        C._MODELS.clear()

    source_of = {e.name: e.source for e in experiments}
    own = {"made-up target": sources[0], **{f"made-up team{t}": f"made-up team {t}" for t in "VWXY"}, "made-up nonvec": sources[5]}
    sims = [(m, x) for kind, m, x in order if kind == "simulate"]
    check("eight comparisons: three reference models, then five team models",
          len(results) == 8 and [r["kind"] for r in results] == ["reference"] * 3 + ["team"] * 5)
    check("check_model() runs for every model before its first simulate()",
          all(order.index(("check", m, None)) < min(i for i, o in enumerate(order) if o[0] == "simulate" and o[1] == m)
              for m in {m for m, _ in sims}) and len({m for m, _ in sims}) == 9)
    check("no model is simulated on the data of the AutoCog run, which every comparison leaves out",
          all(source_of[x] != sources[0] for _, x in sims))
    check("no team model is simulated on the data that its team collected",
          all(source_of[x] != own[m] for m, x in sims if m in own))
    check("each (model, experiment) pair is scored once, and a second run reads the stored scores",
          len(sims) == 3 * len({(m, x) for m, x in sims}) and json.dumps(results) == json.dumps(again))
    ref_r, team_r = results[:3], results[3:]
    check("reference comparisons use the data of the five teams: 20 experiments, 10 in the MSE, 80 participants",
          all((r["n_experiments"], r["n_experiments_in_mse"], r["n_participants"], r["data_sources_left_out"])
              == (20, 10, 80, [sources[0]]) for r in ref_r))
    check("team comparisons use the data of the four other teams: 16 experiments, 8 in the MSE, 64 participants",
          all((r["n_experiments"], r["n_experiments_in_mse"], r["n_participants"]) == (16, 8, 64)
              and r["data_sources_left_out"] == sorted([sources[0], own[r["other"]]]) for r in team_r))
    by = {r["other"]: r for r in results}
    for name in ("made-up chance", "made-up teamW"):
        r = by[name]
        check(f"known answer: against '{name}', both measures favour the target (the model that made the data)",
              r["mse"]["outcome"] == C.FAVOURS_TARGET and r["lml"]["outcome"] == C.FAVOURS_TARGET
              and r["mse"]["difference"] > 0 > r["lml"]["difference"] and r["notes"] == [],
              f"MSE {r['mse']['difference']:+.4f} [{r['mse']['interval'][0]:+.4f}, {r['mse']['interval'][1]:+.4f}], "
              f"LML {r['lml']['difference']:+.2f} [{r['lml']['interval'][0]:+.2f}, {r['lml']['interval'][1]:+.2f}]")
    r = by["made-up teamV"]
    check("known answer: against a model with the same population, neither difference is clear",
          r["mse"]["outcome"] == C.NOT_CLEAR and r["lml"]["outcome"] == C.NOT_CLEAR,
          f"MSE {r['mse']['difference']:+.5f}, LML {r['lml']['difference']:+.4f}")
    hashes = [C.load_checked_model(p).source_hash for p in teams]
    name_of = {C.load_checked_model(p).source_hash: C.load_checked_model(p).name for p in teams}
    check("the team rows are in the order of the model files' hashes, which is not an order of the results",
          [r["other"] for r in team_r] == [name_of[h] for h in sorted(hashes)])

    # outputs
    table = (out / "public/results_table.md").read_text()
    rows = list(csv.DictReader(open(out / "public/results_table.csv")))
    public = table + (out / "public/results_table.csv").read_text()
    check("public table: eight rows, the five team rows have the same label",
          len(rows) == 8 and sum(r["comparison"] == "Diminishing Returns WADD and a researcher-team model" for r in rows) == 5
          and table.count("\n| Diminishing Returns WADD and ") == 8)
    check("public table: no team model name, no data source and no size of a team comparison's test data",
          not any(s in public for s in list(own)[1:] + sources)
          and "researcher-team" in public and " 16 " not in table and " 64 " not in table and "made-up chance" in public)
    check("public table: differences, intervals, both LML halves and outcomes are those of the results",
          all(math.isclose(float(row["mse_difference"]), r["mse"]["difference"]) and math.isclose(float(row["lml_interval_high"]), r["lml"]["interval"][1])
              and math.isclose(float(row["lml_difference_half_2"]), r["lml"]["difference_halves"][1])
              and row["mse_outcome"] == r["mse"]["outcome"] and row["lml_outcome"] == r["lml"]["outcome"] for row, r in zip(rows, results)))
    log = json.loads((out / "internal/run_log.json").read_text())
    seeds = list(csv.DictReader(open(out / "internal/seeds.csv")))
    drawn = [s for s in seeds if s["seed"].isdigit()]
    check("run log: versions, checksums of the script and the registered files, settings and the bootstrap seed",
          log["versions"]["numpy"] == np.__version__ and log["files_sha256"]["registered/simulate.py"] == C.REGISTERED_SHA256["simulate.py"]
          and log["files_sha256"]["comparison.py"] == C.sha256(HERE / "comparison.py") and log["settings"]["boot_seed"] == C.BOOT_SEED
          and log["settings"]["n_boot"] == 10_000 and log["settings"]["chunk"] == 20_000 and len(log["models"]) == 9)
    check("seed list: every seed is crc32('experiment|model name|tag') + 1; exact models have no seed",
          len(drawn) > 0 and all(int(s["seed"]) == zlib.crc32(f"{s['experiment']}|{s['model']}|{s['tag']}".encode()) + 1 for s in drawn)
          and {s["tag"] for s in seeds} == {"mse", "0", "1"} and any(not s["seed"].isdigit() for s in seeds))
    return experiments, target_path, references, teams, results


def test_roles(tmp, experiments, target_path, references, teams):
    T = C.load_checked_model(target_path)
    R = [C.load_checked_model(p) for p in references]
    Tm = [C.load_checked_model(p) for p in teams]
    C.check_roles(T, R, Tm, experiments)
    stray = C.load_checked_model(const_model(tmp, "stray", 0.4, own="a source that is not in the data"))
    owned_ref = C.load_checked_model(const_model(tmp, "ownedref", 0.4, own=Tm[0].own_data))
    check("a team model whose OWN_DATA is not a data source is rejected", raises(lambda: C.check_roles(T, R, Tm[:4] + [stray], experiments)))
    check("a reference model with OWN_DATA is rejected", raises(lambda: C.check_roles(T, R[:2] + [owned_ref], Tm, experiments)))
    check("two models with one name are rejected", raises(lambda: C.check_roles(T, [R[0], R[1], R[0]], Tm, experiments)))
    check("a number of models other than three reference and five team models is rejected",
          raises(lambda: C.check_roles(T, R, Tm[:4], experiments)) and raises(lambda: C.check_roles(T, R[:2], Tm, experiments)))
    extra = experiments + [experiment("extra", "a seventh source", [[1]], [[1]])]
    check("data from a source that produced none of the models are rejected", raises(lambda: C.check_roles(T, R, Tm, extra)))


def test_parallel(tmp, experiments, target_path, references, teams, results):
    """Two processes, the registered number of draws, without the model that runs one draw at a time."""
    teams_fast = teams[:4] + [const_model(tmp, "teamZfast", 0.6, own="made-up team Z")]
    serial = C.run(experiments, target_path, references, teams_fast, Path(tmp) / "run_serial", jobs=1)
    parallel = C.run(experiments, target_path, references, teams_fast, Path(tmp) / "run_parallel", jobs=2)
    check("two processes give exactly the results of one process (registered number of draws)",
          json.dumps(serial) == json.dumps(parallel))
    r = {x["other"]: x for x in serial}["made-up chance"]
    check("known answer at the registered number of draws: both measures favour the model that made the data",
          r["mse"]["outcome"] == C.FAVOURS_TARGET and r["lml"]["outcome"] == C.FAVOURS_TARGET)
    gap = max(abs(x["lml"]["difference_halves"][0] - x["lml"]["difference_halves"][1]) for x in serial)
    check("the two LML halves agree closely on made-up data", gap < 0.05, f"largest gap {gap:.4f} nats per participant")


def test_guard(tmp):
    out = Path(tmp) / "guard_out"
    p = subprocess.run([sys.executable, str(HERE / "comparison.py"), "--config", str(Path(tmp) / "none.json"), "--out", str(out)],
                       capture_output=True, text=True)
    check("without --registration-approved the script stops before it reads any data or model",
          p.returncode != 0 and "Stop" in p.stderr and not out.exists(), p.stderr.strip()[:80])


# ----------------------------------------------------------------------------- the data loader, on made-up files
REPORT_COLUMNS = ["result_id", "subject_id", "n_trials", "evaluated", "included", "kept", "drop_reason", "dominant_response_rate",
                  "strict_alternation_rate", "mean_rt_ms", "is_suspicious_browser", "honeypot_filled", "bot_flag",
                  "focus_loss_count", "total_blur_duration_ms"]
DATA_COLUMNS = ["team_id", "experiment_id", "subject_id", "option_a_ratings", "option_b_ratings", "response", "validities"]
ALL_COLUMNS = ["team_id", "experiment_id", "result_id", "subject_id", "kept", "drop_reason"] + DATA_COLUMNS[3:]


def session(subject, responses=None, kept=True, reason="", **measures):
    row = {"result_id": f"R{subject}", "subject_id": subject, "n_trials": 4, "evaluated": "true", "included": "true", "kept": str(kept).lower(),
           "drop_reason": reason, "dominant_response_rate": 0.6, "strict_alternation_rate": 0.5, "mean_rt_ms": 2500.0,
           "is_suspicious_browser": "false", "honeypot_filled": "false", "bot_flag": "false", "focus_loss_count": 0,
           "total_blur_duration_ms": 0}
    row.update(measures)
    return row, responses


def write_experiment(root, team, exp_id, sessions, validities=(0.9, 0.6), max_trials=4, data_validities=None, extra_rows=(),
                     all_trials=None):
    """A made-up experiment in the layout of the data package: two pairs, each shown twice.
    all_trials: {subject: responses}. If given, trials_all.csv is written: the kept sessions with
    their responses of data.csv (or those of all_trials), the other sessions with those of all_trials."""
    pairs = [([1, 2], [3, 4]), ([5, 5], [0, 9])]
    folder = Path(root) / team / "data" / "round_01" / "experiments" / f"exp_1_{exp_id}"
    folder.mkdir(parents=True)
    (folder / "meta.json").write_text(json.dumps({"experiment_id": exp_id, "summary": {
        "n_experts": 2, "validities": list(validities), "max_trials": max_trials, "n_unique_pairs": 2}}))
    with open(folder / "participant_report.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REPORT_COLUMNS)
        w.writeheader()
        w.writerows(row for row, _ in sessions)
    with open(folder / "data.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=DATA_COLUMNS)
        w.writeheader()
        for row, responses in sessions:
            for t, r in enumerate(responses or []):                      # trial order: pair 0, pair 1, pair 0, pair 1
                a, b = pairs[t % 2]
                w.writerow({"team_id": team, "experiment_id": exp_id, "subject_id": row["subject_id"], "option_a_ratings": json.dumps(a),
                            "option_b_ratings": json.dumps(b), "response": r, "validities": json.dumps(list(data_validities or validities))})
        w.writerows(extra_rows)
    if all_trials is not None:
        marks = {row["subject_id"]: row for row, _ in sessions}
        answers = {**{row["subject_id"]: r for row, r in sessions if r}, **all_trials}
        with open(folder / "trials_all.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=ALL_COLUMNS)
            w.writeheader()
            for subject, responses in answers.items():
                m = marks.get(subject, {"kept": "false", "drop_reason": "surplus"})
                for t, r in enumerate(responses):
                    a, b = pairs[t % 2]
                    w.writerow({"team_id": team, "experiment_id": exp_id, "result_id": f"R{subject}", "subject_id": subject,
                                "kept": m["kept"], "drop_reason": m["drop_reason"], "option_a_ratings": json.dumps(a),
                                "option_b_ratings": json.dumps(b), "response": r, "validities": json.dumps(list(validities))})
    return folder


def test_loader(tmp):
    import collections
    import load_data as L
    ok = dict(dominant_response_rate=0.9499, strict_alternation_rate=0.9499, mean_rt_ms=1200.0, total_blur_duration_ms=60000,
              is_suspicious_browser="false", honeypot_filled="false", bot_flag="false")
    limits = [("dominant_response_rate", 0.95), ("strict_alternation_rate", 0.95), ("mean_rt_ms", 1199.9),
              ("total_blur_duration_ms", 60001), ("is_suspicious_browser", "true"), ("honeypot_filled", "true"), ("bot_flag", "True")]
    check("the five registered exclusion rules and their limits (95%, 95%, 1.2 s, 60 s, bot checks)",
          L.rules_broken(ok) == [] and all(len(L.rules_broken({**ok, k: v})) == 1 for k, v in limits))

    root = Path(tmp) / "package"
    sessions = [session("0", "babb"), session("1", "aaab"),
                session("2", kept=False, reason="surplus"),                                   # meets the rules, above the asked number
                session("3", kept=False, reason="high_blur", total_blur_duration_ms=61000),
                session("4", kept=False, reason="single_key", dominant_response_rate=0.97),
                session("5", kept=False, reason="surplus", mean_rt_ms=900.0)]
    write_experiment(root, "teamA", "aaa111", sessions)
    write_experiment(root, "teamA", "aaa222", [session("0", "abab")], max_trials=5)           # 5 allows two whole repeats of two pairs
    write_experiment(root, "teamA", "aaa333", [session("0", kept=False, reason="surplus")])   # no kept session
    write_experiment(root, "teamB", "bbb111", [session("7", "bbbb"), session("9", "aabb")])
    config = {"data": "package", "team_data": {"teamA": "teamA", "teamB": "teamB"}}
    exps, counts = L.load(config, tmp)
    e = exps[0]
    check("loader, known answer: pairs, K and c of the kept sessions; the experiment's name is its experiment_id",
          [x.name for x in exps] == ["aaa111", "aaa222", "bbb111"] and [x.source for x in exps] == ["teamA", "teamA", "teamB"]
          and e.A.tolist() == [[1, 2], [5, 5]] and e.B.tolist() == [[3, 4], [0, 9]] and e.validities.tolist() == [0.9, 0.6]
          and e.K.tolist() == [[2, 2], [2, 2]] and e.c.tolist() == [[2, 1], [0, 1]]
          and exps[1].c.tolist() == [[0, 2]] and exps[2].c.tolist() == [[2, 2], [1, 1]])
    a = counts["teamA"]
    check("loader: only kept sessions are in the analysis; sessions that are not kept are counted by reason",
          a["sessions"] == 8 and a["sessions kept (in the analysis)"] == 3 and a["sessions not kept: surplus"] == 3
          and a["sessions not kept: surplus, and they meet the registered rules"] == 2 and a["sessions not kept: a registered rule"] == 2
          and a["   rule: more than 60 s away from the task tab"] == 1 and a["   rule: same key on at least 95% of trials"] == 1
          and a["participants in the analysis"] == 3 and counts["all team data"]["participants in the analysis"] == 5)
    check("loader: an experiment without a kept session is not in the analysis; experiments are counted by size",
          a["experiments without a kept session (not in the analysis)"] == 1 and a["experiments in the analysis"] == 2
          and a["experiments in the analysis with one participant (LML only)"] == 1
          and a["experiments in the analysis with two or more participants (MSE and LML)"] == 1)
    C.check_experiments(exps)

    def stops(name, sessions, **kw):
        folder = write_experiment(Path(tmp) / f"bad_{name}", "teamX", name, sessions, **kw)
        return raises(lambda: L.load_team_experiment(folder, "teamX", collections.Counter()))

    row = {"team_id": "teamX", "experiment_id": "stray", "subject_id": "8", "option_a_ratings": "[1, 2]", "option_b_ratings": "[3, 4]",
           "response": "a", "validities": "[0.9, 0.6]"}
    check("loader stops if the kept mark and the registered rules do not agree",
          stops("fast", [session("0", "abab", mean_rt_ms=1100.0)])                             # kept, but breaks a rule
          and stops("short", [session("0", "aba", n_trials=3)])                                # kept, but not all trials
          and stops("unknown", [session("0", "abab"), session("1", kept=False, reason="other")]))   # not kept, no registered reason
    check("loader stops if data.csv does not fit the report or the design",
          stops("stray", [session("0", "abab")], extra_rows=[row])                             # a participant who is not a kept session
          and stops("surplus_in_data", [session("0", "abab"), session("8", "abab", kept=False, reason="surplus")])   # all trials, but not kept
          and stops("validity", [session("0", "abab")], data_validities=(0.9, 0.7))
          and stops("response", [session("0", "abcb")])
          and stops("fewrows", [session("0", "aba")]))                                         # report says 4 trials, data has 3
    test_loader_surplus(tmp)
    return root


def test_loader_surplus(tmp):
    """Config key "include_surplus": surplus sessions that meet the registered rules are in the analysis."""
    import collections
    import load_data as L
    root = Path(tmp) / "surplus" / "package"
    sessions = [session("0", "babb"), session("1", "aaab"),
                session("2", kept=False, reason="surplus"),                                   # meets the rules: in the analysis
                session("3", kept=False, reason="high_blur", total_blur_duration_ms=61000),
                session("5", kept=False, reason="surplus", mean_rt_ms=900.0)]                 # surplus, but breaks a rule
    others = {"2": "abab", "3": "aaaa", "5": "bbbb"}
    write_experiment(root, "teamA", "sss111", sessions, all_trials=others)
    write_experiment(root, "teamA", "sss333", [session("0", kept=False, reason="surplus")], all_trials={"0": "abba"})   # no kept session
    write_experiment(root, "teamB", "ttt111", [session("7", "bbbb"), session("9", "aabb")], all_trials={})
    config = {"data": "package", "team_data": {"teamA": "teamA", "teamB": "teamB"}, "include_surplus": True}
    exps, counts = L.load(config, Path(tmp) / "surplus")
    a = counts["teamA"]
    check("loader with surplus sessions, known answer: the kept participants and then the surplus one; a surplus-only experiment is in",
          [x.name for x in exps] == ["sss111", "sss333", "ttt111"] and exps[0].K.tolist() == [[2, 2]] * 3
          and exps[0].c.tolist() == [[2, 1], [0, 1], [0, 2]] and exps[1].c.tolist() == [[1, 1]] and exps[2].c.tolist() == [[2, 2], [1, 1]])
    check("loader with surplus sessions: a surplus session that breaks a rule and a session that a rule excluded are not in the analysis",
          a["sessions"] == 6 and a["sessions kept (in the analysis)"] == 2 and a["sessions with the mark surplus in the analysis"] == 2
          and a["sessions not kept: surplus"] == 3 and a["participants in the analysis"] == 4
          and a["experiments in the analysis without a kept session (surplus sessions only)"] == 1
          and counts["all team data"]["surplus sessions that meet the registered rules are in the analysis (1 = yes, 0 = no)"] == 1)
    plain, plain_counts = L.load({k: v for k, v in config.items() if k != "include_surplus"}, Path(tmp) / "surplus")
    check("loader without the key: only the kept sessions, as before",
          [x.name for x in plain] == ["sss111", "ttt111"] and plain[0].c.tolist() == [[2, 1], [0, 1]]
          and plain_counts["teamA"]["participants in the analysis"] == 2
          and plain_counts["all team data"]["surplus sessions that meet the registered rules are in the analysis (1 = yes, 0 = no)"] == 0)
    C.check_experiments(exps)

    def stops(name, sessions, **kw):
        folder = write_experiment(Path(tmp) / "surplus" / f"bad_{name}", "teamX", name, sessions, **kw)
        return raises(lambda: L.load_team_experiment(folder, "teamX", collections.Counter(), include_surplus=True))

    two = [session("0", "abab"), session("2", kept=False, reason="surplus")]
    check("loader with surplus sessions stops if trials_all.csv is missing or does not fit the report, data.csv or the design",
          not stops("fine", two, all_trials={"2": "abba"})                                    # the good case does not stop
          and stops("nofile", two)                                                            # no trials_all.csv
          and stops("kept_differs", two, all_trials={"0": "abbb", "2": "abba"})               # a kept session differs from data.csv
          and stops("short", two, all_trials={"2": "abb"})                                    # the report says 4 trials
          and stops("extra", two, all_trials={"2": "abba", "8": "abab"})                      # a session that is not in the report
          and stops("missing", two, all_trials={})                                            # the surplus session has no rows
          and stops("response", two, all_trials={"2": "abca"}))


def test_cli(tmp):
    """The command line on a made-up package: config, loader, eight comparisons, outputs."""
    root = Path(tmp) / "cli" / "package"
    rng = np.random.default_rng(8)
    teams = [f"made-up-{t}" for t in "VWXYZ"]
    for t in teams:
        for x in range(3):                      # 6 participants, then two experiments with one participant (a group of 2)
            n = 1 if x else 6
            write_experiment(root, t, f"{t}-{x}", [session(str(i), "".join(rng.choice(["a", "b"], 4))) for i in range(n)])
    models = Path(tmp) / "cli" / "models"
    models.mkdir()
    const_model(models, "cli_target", [0.4, 0.6], own="made-up ai run")
    for i, p in enumerate([0.5, 0.3, [0.1, 0.9]]):
        const_model(models, f"cli_ref{i}", p)
    for i, t in enumerate(teams):
        const_model(models, f"cli_team{i}", [0.2 + 0.1 * i, 0.7], own=t)
    config = {"data": "package", "team_data": {t: t for t in teams}, "data_not_read": ["made-up ai run"],
              "target_model": "models/cli_target.py", "reference_models": [f"models/cli_ref{i}.py" for i in range(3)],
              "team_models": [f"models/cli_team{i}.py" for i in range(5)]}
    cfg = Path(tmp) / "cli" / "config.json"
    cfg.write_text(json.dumps(config))
    out = Path(tmp) / "cli" / "out"
    p = subprocess.run([sys.executable, str(HERE / "comparison.py"), "--config", str(cfg), "--out", str(out), "--registration-approved"],
                       capture_output=True, text=True)
    done = p.returncode == 0 and (out / "public/results_table.md").exists()
    check("command line on a made-up package: the run finishes and writes the public table", done, p.stderr.strip()[-200:])
    if done:
        log = json.loads((out / "internal/run_log.json").read_text())
        res = json.loads((out / "internal/results_internal.json").read_text())["results"]
        check("command line: the AutoCog run's data are named as not read, and the loader's counts are in the run log",
              log["data"]["sources_not_read"] == ["made-up ai run"] and log["data"]["counts_of_the_loader"]["all team data"]["sessions"] == 40
              and log["data"]["experiments"] == 15 and log["data"]["participants"] == 40 and "load_data.py" in log["files_sha256"])
        check("command line: reference comparisons use 15 experiments (5 in the MSE, 40 participants), team comparisons 12 (4, 32)",
              [(r["n_experiments"], r["n_experiments_in_mse"], r["n_participants"]) for r in res] == [(15, 5, 40)] * 3 + [(12, 4, 32)] * 5)
    T = C.load_checked_model(models / "cli_target.py")
    R = [C.load_checked_model(models / f"cli_ref{i}.py") for i in range(3)]
    Tm = [C.load_checked_model(models / f"cli_team{i}.py") for i in range(5)]
    import load_data as L
    exps, _ = L.load(config, cfg.parent)
    C.check_roles(T, R, Tm, exps, ["made-up ai run"])
    check("only the target's own data can stay unread: without that note, or with a team's data unread, the run stops",
          raises(lambda: C.check_roles(T, R, Tm, exps)) and raises(lambda: C.check_roles(T, R, Tm, exps, [teams[0]])))


if __name__ == "__main__":
    print(f"python {sys.version.split()[0]}, numpy {np.__version__}; made-up data only\n")
    test_settings()
    test_counts()
    test_exclusion()
    test_rules()
    with tempfile.TemporaryDirectory() as tmp:
        test_score(tmp)
        test_values(tmp)
        test_bootstrap(tmp)
        study = test_run(tmp)
        test_roles(tmp, *study[:4])
        test_parallel(tmp, *study)
        test_guard(tmp)
        test_loader(tmp)
        test_cli(tmp)
    failed = [r for r in RESULTS if not r[1]]
    print(f"\n{len(RESULTS) - len(failed)} of {len(RESULTS)} checks passed")
    sys.exit(1 if failed else 0)

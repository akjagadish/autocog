"""Compare Diminishing Returns WADD with three reference models and five team models.

Figure 6 uses the procedure registered at https://osf.io/3f2me/. The script checks
the two registered Python files against their SHA-256 digests before loading them.
See README.md for the input layout, run command and output files.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
REGISTRATION = "https://osf.io/3f2me/"
TARGET_LABEL = "Diminishing Returns WADD"

# ----------------------------------------------------------------------------- registered settings
N_MSE = 20_000              # Indices: "the mean over 20,000 simulated participants"
N_LML_HALF = 2_000_000      # Two independent halves, 4,000,000 draws in total.
TAG_MSE = "mse"             # definition, Random draws: the tag is "mse" for the MSE draws
TAGS_LML = ("0", "1")       # definition, Random draws: "0" or "1" for the two halves of the LML draws
MIN_PARTICIPANTS_MSE = 2    # Indices: "Only experiments with at least two participants are included."
N_BOOT = 10_000             # Inference criteria: "10,000 bootstrap resamples"
INTERVAL = (2.5, 97.5)      # Inference criteria: "a 95% percentile interval"
N_REFERENCE, N_TEAM = 3, 5  # Statistical models: "each reference model and ... each team's final model (8 comparisons)"

# Not in the registered text: the seed of the bootstrap. It is fixed here and written to the run log.
BOOT_SEED = 20261127

# The run log uses the original configuration names. "revised" implements
# the final registration (3f2me). "registered" is the earlier, superseded
# resampling scheme retained for the synthetic comparison checks.
RULE_REGISTERED, RULE_REVISED = "registered", "revised"
BOOT_RULE = RULE_REVISED
BOOT_RULE_TEXT = {      # the sentences of the public table that describe the rule
    RULE_REGISTERED: "",
    RULE_REVISED: "From an experiment with n \u2265 2 participants, each bootstrap resample draws n \u2212 1 participants with "
                  "replacement and gives each draw the weight n/(n \u2212 1) (Rao & Wu, 1988, JASA, Section 2.5). A "
                  "one-participant experiment has no variation of its own to resample, so in each team that has such "
                  "experiments, their participants form one group. That group is resampled by the same rule: if it has "
                  "G participants, each resample draws G \u2212 1 of them with replacement and gives each draw the weight "
                  "G/(G \u2212 1). For the LML, each resample takes the weighted mean over its participants. For the MSE, "
                  "each resample uses the weighted choice proportions of the experiments that have two or more "
                  "participants in the original data. The intervals describe the uncertainty from the sampling of "
                  "participants for these experiments only. ",
}

REGISTERED_SHA256 = {       # SHA-256 of the files attached to the registration
    "metrics.py": "222abedd2fe2497857f6f4ab546114a4467e100b99a598546bcc23dd36e33f26",
    "simulate.py": "50453f6fce4b5428c1a5f4bef67e8238fa63439da51fed09f738e38a7a170b1b",
}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_registered(name):
    """Import registered/<name>.py, but only if it is the file attached to the registration."""
    path = HERE / "registered" / f"{name}.py"
    if sha256(path) != REGISTERED_SHA256[path.name]:
        raise RuntimeError(f"{path} is not the file attached to the registration (SHA-256 differs)")
    spec = importlib.util.spec_from_file_location(f"registered_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod            # dataclasses need the module registered while it loads
    spec.loader.exec_module(mod)
    return mod


M = load_registered("metrics")              # the two measures
S = load_registered("simulate")             # the model predictions
if S.CHUNK != 20_000:                       # the random draws depend on the chunk size
    raise RuntimeError("simulate.CHUNK must stay 20,000")


def load_checked_model(path):
    """Load a model file and call check_model(), which must run before simulate()."""
    m = S.load_model(path)
    S.check_model(m)
    return m


# ----------------------------------------------------------------------------- data of one experiment
@dataclass(frozen=True, eq=False)
class Experiment:
    """Measured variables of one experiment (the notation of the registration).

    name        identifier of the experiment; it is part of the random seeds
    source      data source: the team or AutoCog run that collected the experiment. It has the
                same value as OWN_DATA in the model file of the model that this source produced.
    A, B        (J, k) ratings of option A and of option B on pair j by expert 1..k
    validities  (k,) the experts' displayed accuracies
    K, c        (n, J) K[i, j] = number of trials of pair j that participant i saw,
                c[i, j] = number of those trials on which participant i chose B
    Only participants who meet the inclusion rules are in K and c (see load_data.py).
    """
    name: str
    source: str
    A: np.ndarray
    B: np.ndarray
    validities: np.ndarray
    K: np.ndarray
    c: np.ndarray

    @property
    def n(self):
        return self.K.shape[0]

    @property
    def p_hat(self):
        """p_hat[j] = sum_i c[i, j] / sum_i K[i, j], "the observed proportion of B choices on pair j
        over all participants of the experiment" (Measured variables)."""
        return self.c.sum(axis=0) / self.K.sum(axis=0)

    def sha(self):
        h = hashlib.sha256(self.name.encode())
        for x in (self.A, self.B, self.validities, self.K, self.c):
            x = np.ascontiguousarray(x, dtype=float)
            h.update(str(x.shape).encode() + x.tobytes())
        return h.hexdigest()[:16]


def counts_from_trials(participant, A, B, chose_b):
    """Trials of one experiment -> (participant codes, A, B, K, c).

    participant (T,) code of the participant of each trial;  A, B (T, k) ratings on each trial;
    chose_b (T,) 1 if the participant chose B, else 0.
    "A pair is one combination of ratings of A and B within an experiment." (Measured variables)
    """
    A, B, chose_b = np.asarray(A, dtype=float), np.asarray(B, dtype=float), np.asarray(chose_b, dtype=float)
    if not np.all((chose_b == 0) | (chose_b == 1)):
        raise ValueError("chose_b must be 0 or 1 on every trial")
    k = A.shape[1]
    pairs, j = np.unique(np.hstack([A, B]), axis=0, return_inverse=True)
    codes, i = np.unique(np.asarray(participant), return_inverse=True)
    j, i = np.ravel(j), np.ravel(i)
    K = np.zeros((len(codes), len(pairs)))
    c = np.zeros_like(K)
    np.add.at(K, (i, j), 1)
    np.add.at(c, (i, j), chose_b)
    return codes, pairs[:, :k], pairs[:, k:], K, c


def check_experiments(experiments):
    names = [e.name for e in experiments]
    if len(set(names)) != len(names):
        raise ValueError("experiment names must be unique")
    for e in experiments:
        J, k = e.A.shape
        ok = (e.B.shape == (J, k) and e.validities.shape == (k,) and e.K.shape == e.c.shape == (e.n, J)
              and e.n >= 1 and np.all(e.K == np.round(e.K)) and np.all(e.c == np.round(e.c))
              and np.all((0 <= e.c) & (e.c <= e.K))
              and np.all(e.K.sum(axis=1) > 0)                   # every participant has trials
              and np.all(e.K.sum(axis=0) > 0)                   # every pair was seen
              and len(np.unique(np.hstack([e.A, e.B]), axis=0)) == J)   # pairs are distinct
        if not ok:
            raise ValueError(f"experiment {e.name!r}: the data do not have the expected form")


# ----------------------------------------------------------------------------- test data of one comparison
def data_for_comparison(experiments, model_a, model_b):
    """Statistical models: "the combined data minus the data collected by the team or AutoCog run
    that produced either model". A reference model has no data source (OWN_DATA is None)."""
    left_out = {m.own_data for m in (model_a, model_b)} - {None}
    return [e for e in experiments if e.source not in left_out]


# ----------------------------------------------------------------------------- one model on one experiment
@dataclass(frozen=True, eq=False)
class Score:
    """Predictions and per-participant likelihoods of one model on one experiment.
    They are computed once and "stay fixed" in the bootstrap (Inference criteria)."""
    P_bar: np.ndarray           # (J,) mean prediction over the simulated participants
    log_L_halves: tuple         # two (n,) arrays: log L_i from each half of the LML draws
    n_undefined: int            # number of undefined predictions that simulate() set to 0.5

    @property
    def log_L(self):
        """Definition, Draws and halves: the reported value is the estimate from all draws (both halves),
        log L_i = logaddexp(log L_i(1), log L_i(2)) - log 2."""
        return np.logaddexp(self.log_L_halves[0], self.log_L_halves[1]) - np.log(2)


def score(model, e):
    """Indices. MSE draws: 20,000 simulated participants with tag "mse". LML draws: two halves of
    N_LML_HALF with tags "0" and "1". simulate() evaluates a model with only fixed or listed
    parameters exactly (it ignores the number of draws) and counts undefined predictions as 0.5."""
    undefined = [0]

    def simulate(n, tag):
        return S.simulate(model, e.name, e.A, e.B, e.validities, n, tag, nan_count=undefined)

    P_bar = M.predicted_proportion(np.vstack(list(simulate(N_MSE, TAG_MSE))))
    halves = tuple(M.lml(simulate(N_LML_HALF, tag), e.K, e.c) for tag in TAGS_LML)
    return Score(P_bar, halves, undefined[0])


def mse_value(scores, experiments):
    """Indices: "the mean over pairs of (P_bar_j - p_hat_j)^2 within each experiment, and then the
    mean of these values over experiments ... Only experiments with at least two participants"."""
    per_experiment = [M.mse(scores[e.name].P_bar, e.p_hat) for e in experiments if e.n >= MIN_PARTICIPANTS_MSE]
    if not per_experiment:
        raise ValueError("no experiment with at least two participants: the MSE is not defined")
    return M.mse_over_experiments(per_experiment)


def lml_value(scores, experiments, half=None):
    """Indices: "the mean of log L_i across participants, in nats". All participants of all
    experiments enter. half=None: all draws; half=0 or 1: one half of the draws."""
    log_L = [scores[e.name].log_L if half is None else scores[e.name].log_L_halves[half] for e in experiments]
    return M.mean_lml(np.concatenate(log_L))


# ----------------------------------------------------------------------------- bootstrap
def _counts(rng, n_units, n_draws, n_boot):
    """C[b, u] = how many times unit u is among n_draws draws with replacement from n_units units."""
    picks = rng.integers(0, n_units, size=(n_boot, n_draws))
    C = np.zeros((n_boot, n_units))
    np.add.at(C, (np.arange(n_boot)[:, None], picks), 1)
    return C


def resample_counts(e, n_boot=N_BOOT, seed=BOOT_SEED, draws=None):
    """W[b, i] = how many times participant i of experiment e is in resample b.
    Inference criteria: "bootstrap resamples of online participants within each experiment". One
    resample draws participants with replacement from the n participants of the experiment: n of
    them by default (the earlier rule), or `draws` of them. The random numbers depend only on
    the seed and the experiment's name, so every model, both measures and every comparison use
    the same resamples of an experiment."""
    rng = np.random.default_rng([seed, zlib.crc32(e.name.encode())])
    return _counts(rng, e.n, e.n if draws is None else draws, n_boot)


def single_groups(test):
    """Revised rule: "A one-participant experiment has no variation of its own to resample, so in each
    team that has such experiments, their participants form one group." Returns {data source: its
    experiments with one participant, in the order of their names}."""
    groups = {}
    for e in sorted(test, key=lambda e: e.name):
        if e.n == 1:
            groups.setdefault(e.source, []).append(e)
    return groups


def resample_weights(test, n_boot=N_BOOT, seed=BOOT_SEED, rule=None):
    """{experiment name: W}, W[b, i] = weight of participant i of that experiment in resample b.

    "registered" (earlier rule): W is the count of participant i among n draws from the n participants.
    "revised" (Figure 6, see BOOT_RULE_TEXT):
      - n >= 2: "each resample draws n − 1 participants with replacement and gives each draw the
        weight n/(n − 1)". W is the count among n - 1 draws, times n / (n - 1), so the weights of
        an experiment add up to n in each resample and the experiment keeps its share of the mean
        LML. The factor has no effect on p_hat, which is a ratio within the experiment.
      - n = 1: "in each team that has such experiments, their participants form one group. That group
        is resampled by the same rule": the group of a data source has G participants, a resample
        draws G - 1 of them with replacement, and each draw has the weight G / (G - 1). Not in the
        text: the seed of a group, default_rng([seed, crc32("one
        participant|" + source)]). A group with G = 1 has no rule in the text (0 draws), so this
        function stops with an error.
    A comparison leaves out whole data sources, so an experiment or a group has the same resamples
    in every comparison and for both models and both measures."""
    rule = BOOT_RULE if rule is None else rule
    if rule == RULE_REGISTERED:
        return {e.name: resample_counts(e, n_boot, seed) for e in test}
    if rule != RULE_REVISED:
        raise ValueError(f"unknown bootstrap rule {rule!r}")
    W = {e.name: resample_counts(e, n_boot, seed, draws=e.n - 1) * (e.n / (e.n - 1)) for e in test if e.n >= 2}
    for source, group in single_groups(test).items():
        G = len(group)
        if G < 2:
            raise ValueError(f"data source {source!r} has one experiment with one participant in this test set; the "
                             "revised rule has no resampling for a group of one participant")
        rng = np.random.default_rng([seed, zlib.crc32(f"one participant|{source}".encode())])
        counts = _counts(rng, G, G - 1, n_boot) * (G / (G - 1))
        for g, e in enumerate(group):
            W[e.name] = counts[:, g:g + 1]
    return W


def bootstrap_differences(test, scores_target, scores_other, n_boot=N_BOOT, seed=BOOT_SEED, rule=None):
    """The MSE difference and the LML difference (other - target) on each resample.

    Inference criteria: "Both models of a comparison use the same resamples. Model predictions and
    per-participant likelihoods stay fixed; only the observed data are resampled."
    MSE: p_hat is computed again from the resampled participants; P_bar is fixed.
    LML: the fixed log L_i of the resampled participants are averaged, with the weights of
    resample_weights(). The weights of a resample add up to the number of participants.
    Not in the registered text: if no participant of a resample saw a pair, p_hat of that pair is
    not defined, and the pair is left out of that resample's mean for both models. The number of
    such cases is returned."""
    weights = resample_weights(test, n_boot, seed, rule)
    lml_sum, mse_diffs, n_left_out = np.zeros(n_boot), [], 0
    for e in test:
        W = weights.pop(e.name)
        lml_sum += W @ (scores_other[e.name].log_L - scores_target[e.name].log_L)
        if e.n >= MIN_PARTICIPANTS_MSE:
            K_b, c_b = W @ e.K, W @ e.c                                 # (n_boot, J)
            p_hat_b = np.divide(c_b, K_b, out=np.full_like(c_b, np.nan), where=K_b > 0)
            n_left_out += int(np.isnan(p_hat_b).sum())
            mse_b = [np.nanmean((s[e.name].P_bar - p_hat_b) ** 2, axis=1) for s in (scores_other, scores_target)]
            mse_diffs.append(mse_b[0] - mse_b[1])
    return np.mean(mse_diffs, axis=0), lml_sum / sum(e.n for e in test), n_left_out


def percentile_interval(values):
    lo, hi = np.percentile(values, INTERVAL)
    return float(lo), float(hi)


# ----------------------------------------------------------------------------- rules for the outcome
NOT_CLEAR = "not clear"
FAVOURS_TARGET = f"favours {TARGET_LABEL}"
FAVOURS_OTHER = "favours the other model"


def outcome(interval, positive_favours_target, half_differences=None):
    """Inference criteria: "When an interval includes 0, we report the difference as not clear."
    Indices: "If the two halves give opposite signs for the difference in LML of a comparison, we
    report that difference as not clear."
    Statistical models: "a positive MSE difference or a negative LML difference favours
    Diminishing Returns WADD"."""
    lo, hi = interval
    if lo <= 0 <= hi:
        return NOT_CLEAR
    if half_differences is not None and half_differences[0] * half_differences[1] < 0:
        return NOT_CLEAR
    return FAVOURS_TARGET if (lo > 0) == positive_favours_target else FAVOURS_OTHER


def directions_disagree(mse_difference, lml_difference):
    """Inference criteria: "When MSE and LML disagree on the direction of a difference, we report
    both and call neither model better." A positive MSE difference favours the target and a
    positive LML difference favours the other model, so two differences with the same sign
    disagree. The signs of the reported differences are used, also when an outcome is not clear."""
    return bool(mse_difference * lml_difference > 0)


def compare(target, other, experiments, scores, n_boot=N_BOOT, seed=BOOT_SEED, rule=None):
    """One comparison. Statistical models: "Each difference is the other model's value minus that
    of Diminishing Returns WADD". scores[model name, experiment name] is a Score."""
    rule = BOOT_RULE if rule is None else rule
    test = data_for_comparison(experiments, target, other)
    s_t = {e.name: scores[target.name, e.name] for e in test}
    s_o = {e.name: scores[other.name, e.name] for e in test}

    mse = {"target": mse_value(s_t, test), "other": mse_value(s_o, test)}
    lml = {who: {"all": lml_value(s, test), "half_0": lml_value(s, test, 0), "half_1": lml_value(s, test, 1)}
           for who, s in (("target", s_t), ("other", s_o))}
    mse["difference"] = mse["other"] - mse["target"]
    lml["difference"] = lml["other"]["all"] - lml["target"]["all"]
    lml["difference_halves"] = [lml["other"][h] - lml["target"][h] for h in ("half_0", "half_1")]

    mse_b, lml_b, n_left_out = bootstrap_differences(test, s_t, s_o, n_boot, seed, rule)
    mse["interval"], lml["interval"] = percentile_interval(mse_b), percentile_interval(lml_b)
    mse["outcome"] = outcome(mse["interval"], positive_favours_target=True)
    lml["outcome"] = outcome(lml["interval"], positive_favours_target=False, half_differences=lml["difference_halves"])
    lml["halves_have_opposite_signs"] = bool(lml["difference_halves"][0] * lml["difference_halves"][1] < 0)

    notes = []
    if directions_disagree(mse["difference"], lml["difference"]):
        notes.append("MSE and LML disagree on the direction; neither model is called better")
    for name, m in (("MSE", mse), ("LML", lml)):
        if not m["interval"][0] <= m["difference"] <= m["interval"][1]:
            notes.append(f"the {name} difference is outside its interval")
    # internal only (not a note): this number can show which team's data a comparison left out
    n_fixed = sum(e.n == 1 for e in test) if rule == RULE_REGISTERED else 0      # revised rule: a group of one stops resample_weights()
    return {
        "other": other.name,
        "bootstrap_rule": rule,
        "n_participants_the_same_in_every_resample": n_fixed,
        "data_sources_left_out": sorted({m.own_data for m in (target, other)} - {None}),
        "n_experiments": len(test),
        "n_experiments_in_mse": sum(e.n >= MIN_PARTICIPANTS_MSE for e in test),
        "n_participants": sum(e.n for e in test),
        "mse": mse, "lml": lml, "notes": notes,
        "bootstrap_pairs_left_out": n_left_out,
    }


# ----------------------------------------------------------------------------- all models on all experiments
_MODELS = {}                    # per process: model file -> checked model


def _checked(path):
    if path not in _MODELS:
        _MODELS[path] = load_checked_model(path)
    return _MODELS[path]


def _score_task(task):
    """Score one model on one experiment, or read the stored result of the same model file on the
    same data. The stored file is the fixed record that the bootstrap uses."""
    model_path, e, folder = task
    m = _checked(model_path)
    stored = Path(folder) / f"{m.source_hash}_{e.sha()}_{N_MSE}_{N_LML_HALF}.npz"
    if stored.exists():
        z = np.load(stored)
        s = Score(z["P_bar"], (z["log_L_half_0"], z["log_L_half_1"]), int(z["n_undefined"]))
    else:
        s = score(m, e)
        tmp = stored.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, P_bar=s.P_bar, log_L_half_0=s.log_L_halves[0], log_L_half_1=s.log_L_halves[1],
                 n_undefined=s.n_undefined, model=m.name, experiment=e.name)
        os.replace(tmp, stored)
    return m.name, e.name, s


def score_all(tasks, jobs=1):
    scores, t0 = {}, time.time()
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as pool:
            results = pool.map(_score_task, tasks, chunksize=1)
            for n, (model_name, experiment_name, s) in enumerate(results, 1):
                scores[model_name, experiment_name] = s
                if n % 25 == 0 or n == len(tasks):
                    print(f"  scored {n} of {len(tasks)} (model, experiment) pairs, {time.time() - t0:.0f} s", flush=True)
    else:
        for n, task in enumerate(tasks, 1):
            model_name, experiment_name, s = _score_task(task)
            scores[model_name, experiment_name] = s
    return scores


def check_roles(target, references, teams, experiments, sources_not_read=()):
    """The nine models and six data sources of the registration. sources_not_read: data sources
    whose choice data the loader did not read. This is allowed only for the target's own data,
    which every comparison leaves out."""
    if len(references) != N_REFERENCE or len(teams) != N_TEAM:
        raise ValueError("the registration has three reference models and five team models")
    names = [m.name for m in [target] + references + teams]
    if len(set(names)) != len(names):
        raise ValueError("model names must be unique (the name is part of the random seeds)")
    if any(m.own_data is not None for m in references):
        raise ValueError("a reference model must not have OWN_DATA")
    own = [m.own_data for m in [target] + teams]
    if not set(sources_not_read) <= {target.own_data}:
        raise ValueError("only the data that the target's producer collected can stay unread")
    sources = {e.source for e in experiments} | set(sources_not_read)
    if None in own or len(set(own)) != len(own) or set(own) != sources:
        raise ValueError(f"OWN_DATA of the target and of the five team models {sorted(map(str, own))} must be "
                         f"the six data sources of the experiments {sorted(sources)}")


def run(experiments, target_path, reference_paths, team_paths, out, jobs=1, n_boot=N_BOOT, seed=BOOT_SEED,
        sources_not_read=(), data_counts=None):
    """The eight comparisons. Files with team codes go to <out>/internal (not for publication);
    the table without team labels goes to <out>/public."""
    out = Path(out)
    for sub in ("internal/scores", "public"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    check_experiments(experiments)
    paths = {"target": [str(Path(target_path).resolve())],
             "reference": [str(Path(p).resolve()) for p in reference_paths],
             "team": [str(Path(p).resolve()) for p in team_paths]}
    target = _checked(paths["target"][0])
    references = [_checked(p) for p in paths["reference"]]
    teams = sorted((_checked(p) for p in paths["team"]), key=lambda m: m.source_hash)   # an order that is not a ranking
    check_roles(target, references, teams, experiments, sources_not_read)
    others = [("reference", m) for m in references] + [("team", m) for m in teams]

    # every (model, experiment) pair that a comparison needs, each scored once
    tasks = {}
    for _, other in others:
        for e in data_for_comparison(experiments, target, other):
            for m in (target, other):
                tasks[m.name, e.name] = (str(m.path), e, str(out / "internal/scores"))
    print(f"{len(tasks)} (model, experiment) pairs to score with {jobs} process(es)", flush=True)
    scores = score_all(list(tasks.values()), jobs)

    results = []
    for kind, other in others:
        r = compare(target, other, experiments, scores, n_boot, seed)
        r["kind"] = kind
        results.append(r)

    write_outputs(out, experiments, target, others, tasks, scores, results, n_boot, seed, jobs,
                  {"sources_not_read": list(sources_not_read), "counts_of_the_loader": data_counts})
    return results


# ----------------------------------------------------------------------------- outputs
def _blas():
    try:
        return np.show_config(mode="dicts")["Build Dependencies"]["blas"]["name"]
    except Exception:
        return "unknown"


def public_rows(results):
    """Rows of the public table. A team model has no name, label or test-set size here."""
    rows = []
    for r in results:
        mse, lml = r["mse"], r["lml"]
        rows.append({
            "comparison": f"{TARGET_LABEL} and " + (r["other"] if r["kind"] == "reference" else "a researcher-team model"),
            "mse_difference": mse["difference"], "mse_interval_low": mse["interval"][0], "mse_interval_high": mse["interval"][1],
            "mse_outcome": mse["outcome"],
            "lml_difference": lml["difference"], "lml_interval_low": lml["interval"][0], "lml_interval_high": lml["interval"][1],
            "lml_difference_half_1": lml["difference_halves"][0], "lml_difference_half_2": lml["difference_halves"][1],
            "lml_outcome": lml["outcome"],
            "notes": "; ".join(r["notes"]),
        })
    return rows


def write_outputs(out, experiments, target, others, tasks, scores, results, n_boot, seed, jobs, data_notes):
    internal, public = out / "internal", out / "public"
    rows = public_rows(results)
    with open(public / "results_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    ref = next(r for r in results if r["kind"] == "reference")
    lines = [
        f"# Results of the registered comparison ({REGISTRATION})", "",
        f"Each difference is the other model's value minus that of {TARGET_LABEL}. A positive MSE difference or a "
        f"negative LML difference favours {TARGET_LABEL}. LML is the mean log marginal likelihood per participant, in nats. "
        f"Intervals are 95% percentile intervals from {n_boot:,} bootstrap resamples of participants within each experiment "
        f"(seed {seed}). " + BOOT_RULE_TEXT[results[0]["bootstrap_rule"]] +
        "The two half columns give the LML difference from each half of the draws.", "",
        f"The comparisons with a reference model use the data of the five teams: {ref['n_experiments']} experiments "
        f"({ref['n_experiments_in_mse']} with at least two participants, which enter the MSE) and {ref['n_participants']} "
        "participants. Each comparison with a researcher-team model also leaves out the data that this team collected. "
        "The rows are not in an order of the results, and the differences of different rows must not be compared in size.", "",
        "| Comparison | MSE difference [95% interval] | MSE outcome | LML difference [95% interval] | LML difference, half 1 | LML difference, half 2 | LML outcome | Notes |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['comparison']} | {r['mse_difference']:+.5f} [{r['mse_interval_low']:+.5f}, {r['mse_interval_high']:+.5f}] | {r['mse_outcome']} "
            f"| {r['lml_difference']:+.3f} [{r['lml_interval_low']:+.3f}, {r['lml_interval_high']:+.3f}] "
            f"| {r['lml_difference_half_1']:+.3f} | {r['lml_difference_half_2']:+.3f} | {r['lml_outcome']} | {r['notes']} |")
    (public / "results_table.md").write_text("\n".join(lines) + "\n")

    # internal files: they name the models and the data source that each comparison left out
    (internal / "results_internal.json").write_text(json.dumps(
        {"NOT_FOR_PUBLICATION": "names the team data that each comparison left out", "results": results}, indent=1))
    with open(internal / "experiments.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "source", "participants", "pairs", "experts", "in_mse", "data_sha"])
        for e in experiments:
            w.writerow([e.name, e.source, e.n, e.A.shape[0], e.A.shape[1], int(e.n >= MIN_PARTICIPANTS_MSE), e.sha()])
    models = [target] + [m for _, m in others]
    with open(internal / "seeds.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["experiment", "model", "tag", "seed", "undefined_predictions_of_model_on_experiment"])
        for (model_name, experiment_name) in tasks:
            m = next(x for x in models if x.name == model_name)
            for tag in (TAG_MSE,) + TAGS_LML:
                w.writerow([experiment_name, model_name, tag, "exact, no random draws" if m.exact else S.seed(experiment_name, model_name, tag),
                            scores[model_name, experiment_name].n_undefined])
    log = {
        "registration": REGISTRATION,
        "finished": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "command": sys.argv,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
                     "blas": _blas(), "platform": platform.platform(),
                     "thread_settings": {v: os.environ.get(v) for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}},
        "files_sha256": {"comparison.py": sha256(__file__), "load_data.py": sha256(HERE / "load_data.py"),
                         **{f"registered/{n}": sha256(HERE / "registered" / n) for n in REGISTERED_SHA256}},
        "settings": {"n_mse": N_MSE, "tag_mse": TAG_MSE, "n_lml_half": N_LML_HALF, "tags_lml": TAGS_LML, "chunk": S.CHUNK,
                     "seed_of_draws": "crc32('experiment|model name|tag') + 1, see internal/seeds.csv",
                     "min_participants_mse": MIN_PARTICIPANTS_MSE, "n_boot": n_boot, "boot_seed": seed,
                     "boot_rule": results[0]["bootstrap_rule"],
                     "boot_seed_of_experiment": "numpy default_rng([boot_seed, crc32(experiment name)])",
                     "boot_seed_of_group_of_one_participant_experiments": "numpy default_rng([boot_seed, crc32('one participant|' + data source)]) (revised rule only)",
                     "interval_percentiles": INTERVAL, "processes": jobs},
        "models": [{"role": "target" if m is target else kind, "name": m.name, "own_data": m.own_data, "file": str(m.path),
                    "file_sha256_12": m.source_hash, "exact": m.exact, "how_predict_is_called": m.mode}
                   for kind, m in [("target", target)] + others],
        "data": {"experiments": len(experiments), "participants": sum(e.n for e in experiments),
                 "sources": sorted({e.source for e in experiments}), **data_notes},
        "undefined_predictions_set_to_0.5": sum(s.n_undefined for s in scores.values()),
        "bootstrap_pairs_left_out": sum(r["bootstrap_pairs_left_out"] for r in results),
    }
    (internal / "run_log.json").write_text(json.dumps(log, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, help="JSON file: data folder, data sources and model files (config.json)")
    ap.add_argument("--out", required=True, help="folder for the outputs")
    ap.add_argument("--jobs", type=int, default=1, help="number of processes (the results do not depend on it)")
    ap.add_argument("--registration-approved", action="store_true",
                    help="confirm that OSF approved the registration; the script does not score a model without it")
    args = ap.parse_args()
    if not args.registration_approved:
        sys.exit(f"Stop: no model is scored on the data before {REGISTRATION} is approved. "
                 "After the approval, run again with --registration-approved.")
    import load_data
    base = Path(args.config).resolve().parent                # paths in the config are relative to its folder
    config = json.loads(Path(args.config).read_text())
    experiments, counts = load_data.load(config, base)
    run(experiments, base / config["target_model"], [base / p for p in config["reference_models"]],
        [base / p for p in config["team_models"]], args.out, args.jobs,
        sources_not_read=config["data_not_read"], data_counts=counts)
    print(f"done: {args.out}/public/results_table.md")


if __name__ == "__main__":
    main()

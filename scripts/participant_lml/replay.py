"""Recompute simulated model scores from AutoCog's archived runs.

This executes model code in the repository. Use only trusted checkouts.
The IDs and random seeds follow the original simulation analysis.
"""

import hashlib
import json
import random
from statistics import mean

import numpy as np
import yaml

from src.sample_parameters import resolve_parameters
from .data import ROOT, experiments, theories
from .likelihood import binomial, CLIP, integrate, log_coefficient
from .models import pi_1, pi_2, p_wadd
from .recovery import sequence_scale

# IDs identify the archived source and parameter ranges together.
VECTORIZED = {"c44197db73d0": pi_1, "5818e46948ae": pi_2, "b86c19533f19": p_wadd}
INT_KEYS = ("n_categories", "n_simulations", "max_search_steps", "seed")
EMPTY_HISTORY = {
    "stimulus": [],
    "label": [],
    "previous_stimuli": [],
    "previous_labels": [],
}


def load_run(spec, plan):
    strategy, noise, number = spec
    folder = (
        ROOT
        / "results/recovery"
        / strategy
        / f"noise={noise}"
        / f"dmb_ground_truth_{strategy}_noise={noise}_gemini-3.1-pro-preview_run{number}"
    )
    models = theories(folder)
    gt = yaml.safe_load(
        (ROOT / "theories/heuristic_decision_making" / f"{strategy}.yaml").read_text()
    )
    models["GT " + strategy] = dict(
        predict_source=gt["predict"], parameters=gt.get("parameters") or {}
    )
    for m in plan:
        theory = models[m["model"]]
        source = theory["predict_source"].strip() + json.dumps(
            theory["parameters"], sort_keys=True
        )
        model_id = hashlib.sha1(source.encode()).hexdigest()[:12]
        if m["role"] == "gt" and noise:
            model_id += f"+eps{noise:g}"
        if m["model_id"] != model_id:
            raise ValueError(f"Model changed: {m['run']} {m['model']}")
    exps, _ = experiments(folder)
    count = 40 if strategy in ("anti_majority", "single_cue") else 10
    if len(exps) != count or any(len(ex["people"]) != 25 for ex in exps):
        raise ValueError(f"Unexpected recovery input size: {folder.name}")
    return models, exps


class Model:
    def __init__(self, theory, noise):
        ns = {"np": np}
        exec(theory["predict_source"], ns)
        self.predict = ns["predict"]
        self.theory = theory
        self.noise = noise

    def context(self, ex):
        c = {
            "n_features": len(ex["v"]),
            "n_labels": 2,
            "validities": [float(x) for x in ex["v"]],
        }
        if ex.get("rating_max") is not None:
            c["rating_max"] = int(ex["rating_max"])
        return c

    def draws(self, rng, n, ex):
        """n parameter dicts as AutoCog would draw them (numpy RNG), in a column form: leaf -> array of n."""
        ctx = self.context(ex)
        tree = resolve_parameters(self.theory["parameters"], ctx)

        def col(v):
            if isinstance(v, tuple) and len(v) == 2:
                lo, hi = sorted((float(v[0]), float(v[1])))
                return ("a", np.full(n, lo) if lo == hi else rng.uniform(lo, hi, n))
            if isinstance(v, dict):
                if (
                    set(v) == {"interval"}
                    and isinstance(v["interval"], list)
                    and len(v["interval"]) == 2
                ):
                    lo, hi = sorted((float(v["interval"][0]), float(v["interval"][1])))
                    return ("a", np.full(n, lo) if lo == hi else rng.uniform(lo, hi, n))
                if set(v) == {"choices"} and isinstance(v["choices"], list):
                    ch = v["choices"]
                    return ("c", [ch[i] for i in rng.integers(0, len(ch), n)])
                return ("d", {k: col(x) for k, x in v.items()})
            if isinstance(v, list):
                return ("l", [col(x) for x in v])
            return ("k", v)

        return {k: col(v) for k, v in tree.items()}, ctx

    @staticmethod
    def _pick(c, s):
        t, v = c
        if t == "a":
            return float(v[s])
        if t == "c":
            return v[s]
        if t == "d":
            return {k: Model._pick(x, s) for k, x in v.items()}
        if t == "l":
            return [Model._pick(x, s) for x in v]
        return v

    def par(self, cols, ctx, s):
        p = {k: self._pick(c, s) for k, c in cols.items()}
        for k in INT_KEYS:
            if k in p and p[k] is not None:
                p[k] = int(p[k])
        if "validities" in p:
            p["validities"] = list(ctx["validities"])
        if "rating_max" in ctx and "rating_max" in p:
            p["rating_max"] = int(ctx["rating_max"])
        return p

    def probability(self, params, state, history):
        p = np.asarray(self.predict(params, state, history), float)
        if p.shape != (2,) or not np.all((p >= -1e-9) & (p <= 1 + 1e-9)):
            raise ValueError("Invalid prediction")
        return (1 - self.noise) * p[1] + self.noise / 2

    def probabilities(self, rng, n, ex):
        cols, ctx = self.draws(rng, n, ex)
        stims = np.stack([ex["a"], ex["b"]], axis=1)
        values = np.empty((n, ex["J"]))
        for i in range(n):
            par = self.par(cols, ctx, i)
            for j, stim in enumerate(stims):
                values[i, j] = self.probability(par, stim, EMPTY_HISTORY)
        return values


def sequence(model, params, people, use_cache):
    """Condition each trial on this participant's own earlier choices."""
    cache = {}
    out = np.zeros(len(people))
    for i, session in enumerate(people):
        a, b, y = [], [], []
        history = {"option_a_ratings": a, "option_b_ratings": b, "response": y}
        for t, (pair, response) in enumerate(session):
            # Only the seven audited models marked history_cached use this
            # shortcut. None reads intermediate entries of the history.
            if use_cache:
                key = (pair, t, session[0], session[t - 1]) if t else (pair, t)
                if key not in cache:
                    cache[key] = model.probability(params, pair, history)
                p = cache[key]
            else:
                p = model.probability(params, pair, history)
            p = min(max(p, CLIP), 1 - CLIP)
            out[i] += np.log(p) if response else np.log1p(-p)
            a.append(list(pair[0]))
            b.append(list(pair[1]))
            y.append(response)
    return out


def sampling(model, params, ex):
    """Integrate internal randomness with one independent prediction per presentation."""
    C, N = ex["C"], ex["N"]
    ll = np.zeros(len(C))
    for j, pair in enumerate(ex["pairs"]):
        stim = np.asarray(pair, float)
        p = np.clip(
            [
                model.probability(params, stim, EMPTY_HISTORY)
                for _ in range(N[:, j].max())
            ],
            CLIP,
            1 - CLIP,
        )
        # Given c B choices in n presentations, the first c draws contribute
        # p, the remaining n-c contribute 1-p. Calls are independent.
        b = np.r_[0, np.cumsum(np.log(p))]
        a = np.r_[0, np.cumsum(np.log1p(-p))]
        ll += b[C[:, j]] + (a[N[:, j]] - a[C[:, j]])
    return ll


def draw_set(m, model, ex, seed, draws):
    method = m["method"]
    if method == "counts":
        fast = VECTORIZED.get(m["model_id"].split("+")[0])

        def predict(rng, n, e):
            if fast is None:
                return model.probabilities(rng, n, e)
            return (1 - model.noise) * fast(rng, n, e) + model.noise / 2

        return binomial(ex, predict, seed, draws)
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    random.seed(seed)
    if method == "sampling":
        chunk = 100 if m["draws_per_set"] == 2000 else 1000
    elif method in ("history", "history_cached"):
        chunk = 5000
    else:
        raise ValueError(f"Unknown method: {method}")

    def batches():
        for start in range(0, draws, chunk):
            n = min(chunk, draws - start)
            cols, ctx = model.draws(rng, n, ex)
            ll = np.empty((len(ex["people"]), n))
            for j in range(n):
                par = model.par(cols, ctx, j)
                if method == "sampling":
                    ll[:, j] = sampling(model, par, ex)
                else:
                    ll[:, j] = sequence(
                        model, par, ex["people"], method == "history_cached"
                    )
            yield ll

    result = integrate(batches())
    if method == "sampling":
        result += log_coefficient(ex["C"], ex["N"])
    return result


def experiment_scores(m, model, ex, i, on_sequence, limit=None):
    """Combine the two independent sets on the likelihood scale for each person."""
    sets = []
    draws = m["draws_per_set"]
    if limit is not None:
        draws = min(draws, limit)
    for rep in (0, 1):
        key = f"{m['run']}|{m['model_id']}|{i}|{rep}"
        seed = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16)
        sets.append(np.round(draw_set(m, model, ex, seed, draws), 6))
    values = np.logaddexp(*sets) - np.log(2)
    if on_sequence and m["method"] in ("counts", "sampling"):
        values -= np.round(log_coefficient(ex["C"], ex["N"]), 6)
    return values


def replay_run(spec, plan, limit=None):
    models, exps = load_run(spec, plan)
    rows = []
    for m in plan:
        noise = spec[1] if m["role"] == "gt" else 0.0
        model = Model(models[m["model"]], noise)
        values = [
            experiment_scores(m, model, ex, i, sequence_scale(plan), limit)
            for i, ex in enumerate(exps)
        ]
        rows.append(
            dict(
                run=m["run"],
                model=m["model"],
                mean_lml=mean(np.concatenate(values).tolist()),
            )
        )
    return rows

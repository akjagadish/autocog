"""Score each finalist under all three criteria before joining its assigned rule.

Run only in a trusted checkout. The source and parameter ranges are checked
against the original model fingerprints before execution.
"""

import ast
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .expectation import noisy_order, recurrence, stopped_sampling
from .patterns import (
    PAIRS,
    RULES,
    V,
    classify,
    combine,
    disprove,
    radius,
    signs,
    witnesses,
)
from .probe import batch, draws, probability

BASE = Path(__file__).resolve().parent
RECOVERY = BASE.parents[1] / "results/recovery"
SEEDS = (20261220, 90017)
# Number of independent inner samples per archived predictor call.
SCREEN = {"C026": 50, "C100": 100}
INTEGRATED = {"C008": 1000, "C027": 1000, "C064": 200, "C070": 200}
HISTORY = {"C029", "C092"}


def candidates():
    with (BASE / "candidates.csv").open() as f:
        return list(csv.DictReader(f))


def source(row):
    """Read the two surviving labels from the archived final round."""
    family = row["rule"] + "_sampling"
    noise = row["noise"]
    folder = (
        RECOVERY
        / family
        / f"noise={noise}"
        / f"dmb_ground_truth_{family}_noise={noise}_gemini-3.1-pro-preview_run{row['rep']}"
    )
    data = json.loads((folder / "rounds/round_004/theories.json").read_text())
    pair = [t for t in data["starting_theories"] if not t.get("killed", False)]
    if data["replacement"]:
        pair.append(data["replacement"])
    survivors = {t["label"]: t["theory"] for t in pair}
    if len(survivors) != 2 or row["label"] not in survivors:
        raise ValueError(f"Unexpected finalists in {folder.name}")
    t = survivors[row["label"]]
    fingerprint = (
        t["predict_source"]
        + t["policy_source"]
        + json.dumps(t["parameters"], sort_keys=True)
    )
    if hashlib.sha256(fingerprint.encode()).hexdigest() != row["sha256"]:
        raise ValueError(f"Model changed: {row['id']}")
    return row["id"], t["predict_source"], t["parameters"]


def predictor(i, code):
    """Check which models require history or special handling of random draws."""
    tree = ast.parse(code)
    nodes = list(ast.walk(tree))
    random = any(isinstance(n, ast.Attribute) and n.attr == "random" for n in nodes)
    history = any(isinstance(n, ast.Name) and n.id == "history" for n in nodes)
    if random != (i in SCREEN or i in INTEGRATED) or history != (i in HISTORY):
        raise ValueError(f"Unexpected sampling or history dependence in {i}")
    for node in nodes:
        if isinstance(node, ast.ImportFrom) or (
            isinstance(node, ast.Import) and ast.unparse(node) != "import numpy as np"
        ):
            raise ValueError(f"Unexpected import in {i}")
    namespace = {"np": np}
    exec(compile(tree, f"<{i}>", "exec"), namespace)
    return namespace["predict"]


def expected(i, p):
    if i == "C008":
        return noisy_order("gumbel", p["tau"] + 1e-6, p["epsilon"])
    if i == "C027":
        return stopped_sampling(
            p["gamma"], p["theta"], p["max_samples"], p["beta"], p["epsilon"]
        )
    if i in ("C064", "C070"):
        return noisy_order("gaussian", p["sigma"], p["epsilon"], p.get("beta"))
    raise ValueError(i)


def simulate(i, fn, p, block, grid=None):
    """Use repeated calls to rule out incompatible preferences or check an expectation."""
    if grid is None:
        models, calls, rows = SCREEN, 256, list(witnesses())
    else:
        models, calls = INTEGRATED, 64
        rows = [(0, 135), (5, 19), (32, 123), (45, 165), (56, 150), (69, 153)]
    width = radius(calls, models[i], len(models) * len(SEEDS) * len(rows))
    means = []
    for j, (r, c) in enumerate(rows):
        np.random.seed([411, int(i[1:]), block, j])
        param = dict(p, validities=V[r].copy())
        values = [fn(param, PAIRS[c].copy(), {"response": []}) for _ in range(calls)]
        means.append(probability(values, calls).mean())
    if grid is None:
        return disprove(rows, means, width)
    if max(abs(grid[r, c] - m) for (r, c), m in zip(rows, means, strict=True)) > width:
        raise ValueError(f"Integrated prediction disagrees with simulation for {i}")


def normalized(fn):
    """C120's archived policy normalizes its mixture before sampling."""

    def predict(params, pair, history):
        q = fn(params, pair, history)
        deficit = (
            (1 - params["epsilon"])
            * 1e-9
            / (sum(params[k] for k in ("w_wadd", "w_tally", "w_ttb")) + 1e-9)
        )
        if abs((1 - q.sum()) - deficit) > 1e-14 or q.sum() <= 0:
            raise ValueError("Unexpected C120 normalization")
        return q / q.sum()

    return predict


def score(task):
    i, code, spec = task
    fn = predictor(i, code)
    if i == "C120":
        fn = normalized(fn)
    results = []
    patterns = set()
    for block, seed in enumerate(SEEDS):
        for j, p in enumerate(draws(spec, seed)):
            if i in SCREEN:
                results.append(simulate(i, fn, p, block))
                break
            histories = set()
            for prior in [None, 0, 1] if i in HISTORY else [None]:
                if i in INTEGRATED:
                    grid = expected(i, p)
                    if j == 0:
                        simulate(i, fn, p, block, grid)
                elif i == "C076":
                    grid = recurrence(p)
                else:
                    grid = batch(fn, p, "validities" in spec, prior)
                ordinal = signs(grid)
                results.append(classify(ordinal))
                histories.add(ordinal.tobytes())
            # A fixed vector of WADD multipliers at this parameter setting
            # must explain the choices across all three histories.
            if len(histories) > 1:
                results[-1]["wadd"] = False
            patterns.update(histories)
    method = (
        "refutation" if i in SCREEN else "expected" if i in INTEGRATED else "direct"
    )
    match = {rule: combine([r[rule] for r in results]) for rule in RULES}
    return dict(
        id=i,
        method=method,
        distinct_patterns=len(patterns) or "",
        **{k: ("?" if val is None else val) for k, val in match.items()},
    )


def evaluate(jobs):
    """Keep run labels separate from the inputs passed to the scoring workers."""
    tasks = [source(row) for row in candidates()]
    if jobs == 1:
        return list(map(score, tasks))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(score, tasks))

"""Do the three reference model files give the same predictions as the AutoCog repository code?

Made-up designs only. For each model, the predict code of the repository's theory file is run
one pair and one parameter draw at a time, and compared with the model file in
reference_models/, called through simulate.py in all three ways (all draws at once, one draw
at a time, plain numbers).

Use:  python check_reference_models.py /path/to/autocog   (a clone of github.com/akjagadish/autocog)
"""
import re
import sys
from pathlib import Path

import numpy as np

import comparison as C

HERE = Path(__file__).resolve().parent
PAIRS = {"take_the_best": ("ttb", "ttb_sampling"), "tallying": ("tallying", "tallying_sampling"),
         "weighted_additive": ("wadd", "wadd_sampling")}
EMPTY_HISTORY = {"stimulus": [], "label": [], "previous_stimuli": [], "previous_labels": []}


def yaml_block(path, key):
    """The text of a top-level 'key: |' block of a theory file."""
    m = re.search(rf"^{key}:\s*\|[^\n]*\n(.*?)\n(?=\S)", path.read_text() + "\nend:", re.S | re.M)
    return "\n".join(line[2:] if line.startswith("  ") else line for line in m.group(1).split("\n"))


def repo_predict(path):
    namespace = {"np": np}
    exec(yaml_block(path, "predict"), namespace)
    return namespace["predict"]


if __name__ == "__main__":
    repo = Path(sys.argv[1]) / "theories" / "heuristic_decision_making"
    rng = np.random.default_rng(0)
    failed = 0
    for stem, (plain, sampling) in PAIRS.items():
        m = C.load_checked_model(HERE / "reference_models" / f"{stem}.py")
        ref = repo_predict(repo / f"{plain}.yaml")
        same_code = yaml_block(repo / f"{plain}.yaml", "predict") == yaml_block(repo / f"{sampling}.yaml", "predict")
        ranges = re.findall(r'^\s+(beta|epsilon|weights):\s*"([^"]+)"', (repo / f"{plain}.yaml").read_text(), re.M)
        worst, n = 0.0, 0
        for _ in range(60):
            k = int(rng.integers(2, 11))
            val = np.round(rng.uniform(0.5, 1.0, k), 2)
            if rng.random() < 0.5:
                val[rng.integers(0, k)] = val[0]                       # equal validities
            A = rng.integers(0, 11, (24, k)).astype(float)
            B = rng.integers(0, 11, (24, k)).astype(float)
            B[:4] = A[:4]                                              # pairs with equal options
            B[4:8, : k // 2] = A[4:8, : k // 2]                        # pairs with some equal ratings
            th = C.S.draw(m, 6, k, rng)
            expected = np.array([[ref({**{name: (v[s] if v.ndim == 1 else list(v[s])) for name, v in th.items()},
                                       "validities": list(val)}, np.stack([A[j], B[j]]), EMPTY_HISTORY)[1]
                                  for j in range(len(A))] for s in range(6)])
            for mode in ("columns", "one", "scalar"):
                worst = max(worst, float(np.abs(C.S.call(m, th, A, B, val, mode) - expected).max()))
            n += expected.size
        ok = worst < 1e-12 and m.mode == "columns" and same_code
        failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {m.name:18s} largest difference {worst:.1e} over {n} predictions; "
              f"takes all draws at once: {m.mode == 'columns'}; {plain}.yaml and {sampling}.yaml have the same predict code: {same_code}")
        print(f"      ranges in the repository file: {dict(ranges)} | PARAMS of the model file: {m.params}")
    sys.exit(1 if failed else 0)

"""Validate the archived V100 run against the measured cohort and published folds."""
from collections import Counter
from itertools import product
import json
import math
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

from common import RESULT, partitions, read
from graphs import pairs


def verify_predictions(run):
    meta = json.loads((run / "run.json").read_text())
    assert meta["device"] == "cuda" and meta["device_name"] == "Tesla V100-SXM3-32GB"
    assert meta["seeds"] == [11, 29, 47]
    rows = read(run / "predictions.csv")
    cases = pairs()
    assert len(cases) == 57 and len(rows) == 342
    for cut, seed in product(("random", "100"), meta["seeds"]):
        folds = {r["complex"]: int(r["fold_id"]) for r in partitions(cut) if r["complex"] in cases}
        ordered = sorted(set(folds.values()))
        observed = [r for r in rows if r["cut"] == cut and int(r["seed"]) == seed]
        assert Counter(r["id"] for r in observed) == Counter(cases.keys())
        for r in observed:
            test = folds[r["id"]]
            validation = ordered[(ordered.index(test) + 1) % len(ordered)]
            train = [cases[k][2] for k, fold in folds.items() if fold not in (test, validation)]
            assert int(r["fold"]) == test and int(r["val_fold"]) == validation
            assert int(r["n_train"]) == len(train)
            assert int(r["n_val"]) == sum(fold == validation for fold in folds.values())
            assert float(r["true"]) == cases[r["id"]][2]
            assert float(r["train_median"]) == median(train)
            assert math.isfinite(float(r["pred"])) and 1 <= int(r["epoch"]) <= meta["epochs"]


def verify_metrics(run):
    with TemporaryDirectory() as temp:
        work = Path(temp)
        for name in ("predictions.csv", "run.json"):
            shutil.copyfile(run / name, work / name)
        command = [sys.executable, str(Path(__file__).with_name("compare.py")), "--run", temp]
        subprocess.run(command, check=True)
        for name, count in (("metrics.csv", 10), ("fold_metrics.csv", 70)):
            saved, rebuilt = read(run / name), read(work / name)
            assert len(saved) == len(rebuilt) == count
            for original, computed in zip(saved, rebuilt):
                assert original.keys() == computed.keys()
                for key, value in original.items():
                    if key in {"r", "mae", "rmse", "sd_ratio"}:
                        a, b = float(value), float(computed[key])
                        assert math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-10) or (math.isnan(a) and math.isnan(b))
                    else:
                        assert value == computed[key]


if __name__ == "__main__":
    archived = RESULT / "v100"
    verify_predictions(archived)
    verify_metrics(archived)
    print("Verified 342 held-out predictions, 10 pooled rows and 70 fold-level rows.")

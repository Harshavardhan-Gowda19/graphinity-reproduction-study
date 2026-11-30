"""Data layout and descriptive statistics shared by the analyses."""
import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "data/release/data/ddg_experimental/Experimental_ddG_645"
PREDS = ROOT / "data/release/results/ddg_experimental/Experimental_ddG_645/model_predictions"
RESULT = ROOT / "results"
CUTS = ("random", "100", "90", "70")


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows):
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".tmp")
    with part.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    part.replace(path)


def partitions(cut, reverse=False, nonbind=False):
    setting = "Experimental_ddG_645_{}Reverse_Mutations_{}Non_Binders".format(
        "+" if reverse else "-", "+" if nonbind else "-")
    return read(EXP / "cdr_seqid_cutoffs" / setting / f"{setting}-cutoff_{cut}-10foldcv.csv")


def correlation(x, y):
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def stats(y, p):
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    if len(y) != len(p) or not np.all(np.isfinite(y) & np.isfinite(p)):
        raise ValueError("Missing or unpaired observation")
    sy, sp = np.std(y), np.std(p)
    return dict(n=len(y), r=correlation(y, p), mae=np.mean(np.abs(y - p)),
                rmse=np.sqrt(np.mean((y - p)**2)),
                sd_ratio=min(sy, sp) / max(sy, sp) if max(sy, sp) else float("nan"))

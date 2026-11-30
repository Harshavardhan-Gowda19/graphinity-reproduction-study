"""Recalculate published synthetic prediction summaries from publisher source-data ZIPs."""
import csv
import hashlib
import io
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from common import ROOT, RESULT, stats, write


def values(archive, name):
    with archive.open(name) as raw, io.TextIOWrapper(raw) as f:
        rows = csv.DictReader(f)
        return np.fromiter((float(row[k]) for row in rows for k in ("true_label", "pred_score")),
                           dtype=float).reshape(-1, 2)


def main():
    summaries = []
    for record in (ROOT / "data/source.sha256").read_text().splitlines():
        digest, rel = record.split()
        path = ROOT / rel
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Incorrect source archive: " + rel)
        with ZipFile(path) as source:
            folds = {}
            for member in sorted(source.namelist()):
                if not member.startswith("Figure") or not member.endswith(".csv"):
                    continue
                panel = member.split("/")[1].split("-")[0]
                if panel in ("Figure2a", "Figure2b", "Figure2d"):
                    continue  # experimental CSVs handled in audit.py; 2d reuses 2c.
                name = Path(member).stem.split("-")[-1]
                item = values(source, member)
                setting = Path(member).stem.split("-")[-2] if "fold" in name else name
                summaries.append(dict(panel=panel, setting=setting, fold=name if "fold" in name else "single",
                                      **stats(*item.T)))
                if "fold" in name:
                    folds.setdefault(setting, []).append(item)
            for setting, parts in folds.items():
                assert len(parts) == 10
                pooled = np.concatenate(parts)
                summaries.append(dict(panel="Figure2c" if "MOESM4" in rel else "Figure4a",
                                      setting=setting, fold="pooled", **stats(*pooled.T)))
                if "MOESM4" in rel:
                    # Store a 2-D histogram, retaining density across the full energy range.
                    counts, xe, ye = np.histogram2d(*pooled.T, bins=120)
                    np.savez_compressed(RESULT/"synthetic_density.npz", count=counts, x=xe, y=ye)
                    bins = np.linspace(-8, 5, 66)
                    hist = [np.histogram(col, bins=bins)[0] for col in pooled.T]
                    write(RESULT / "synthetic_histogram.csv", [dict(left=l,right=r,true_count=a,pred_count=b)
                          for l,r,a,b in zip(bins[:-1],bins[1:],*hist)])
    write(RESULT / "synthetic_metrics.csv", summaries)


if __name__ == "__main__":
    main()

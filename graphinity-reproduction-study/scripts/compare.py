"""Summarize pilot seeds and compare to predictions on the identical test measurements."""
import argparse
import json
from pathlib import Path
from common import PREDS, RESULT, read, stats, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=RESULT / "pilot")
    args = parser.parse_args()
    observations = read(args.run / "predictions.csv")
    meta = json.loads((args.run / "run.json").read_text())
    model_label = "Small EGNN" if meta["layers"]==2 and meta["width"]==32 else "Independent EGNN"
    results, by_fold = [], []
    for cut in ("random","100"):
        rows = [r for r in observations if r["cut"] == cut]
        seeds = sorted({int(r["seed"]) for r in rows})
        files = (PREDS / "no_rev_muts_no_non_binders").glob("*-" + ("random" if cut=="random" else "cutoff_100") + "-fold*.csv")
        reference = {(r["mut_pdb"][:-8], int(f.stem.rsplit("fold",1)[1]), round(float(r["true_label"]),4)):
                     float(r["pred_score"]) for f in files for r in read(f)}
        for model, col in [(model_label,"pred"),("Training median","train_median"),("Released Graphinity","reference")]:
            for seed in (seeds if col=="pred" else seeds[:1]):
                data = [r for r in rows if int(r["seed"])==seed]
                for r in data:
                    r["reference"] = reference[(r["id"],int(r["fold"]),round(float(r["true"]),4))]
                keys = dict(cut=cut, model=model, seed=seed if col=="pred" else "")
                for fold in sorted({r["fold"] for r in data}):
                    sr = [r for r in data if r["fold"]==fold]
                    by_fold.append(dict(**keys, fold=fold,**stats([r["true"] for r in sr],[r[col] for r in sr])))
                results.append(dict(**keys, **stats([r["true"] for r in data],[r[col] for r in data])))
    write(args.run / "metrics.csv", results)
    write(args.run / "fold_metrics.csv", by_fold)


if __name__ == "__main__":
    main()

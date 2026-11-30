"""Exploratory single-feature control on exactly the pilot's training and test rows."""
import numpy as np
from common import RESULT, read, stats, write
from graphs import pairs


def main():
    examples = pairs()
    # Cross-partner edges occur in both directions. Use counts of unordered pairs.
    loss = {k: (int(w[3].sum()) - int(m[3].sum())) / 2 for k, (w,m,_) in examples.items()}
    assignments = read(RESULT / "pilot/predictions.csv")
    summaries, detail = [], []
    for cut in ("random","100"):
        first = assignments[0]["seed"]
        rows = [r for r in assignments if r["seed"] == first and r["cut"] == cut]
        actual, predicted = [], []
        for fold in sorted(set(r["fold"] for r in rows)):
            test = [r for r in rows if r["fold"]==fold]
            val = test[0]["val_fold"]
            train = [r for r in rows if r["fold"] not in (fold,val)]
            features = np.array([[1,loss[r["id"]]] for r in train])
            coef = np.linalg.lstsq(features,[float(r["true"]) for r in train],rcond=None)[0]
            for r in test:
                y = float(r["true"])
                p = coef[0] + coef[1]*loss[r["id"]]
                detail.append(dict(cut=cut, fold=fold, id=r["id"], contact_loss=loss[r["id"]],
                                   intercept=coef[0], slope=coef[1], true=y, pred=p))
                actual.append(y)
                predicted.append(p)
        summaries.append(dict(cut=cut,**stats(actual,predicted)))
    write(RESULT / "contact_metrics.csv",summaries)
    write(RESULT / "contact_predictions.csv",detail)


if __name__ == "__main__":
    main()

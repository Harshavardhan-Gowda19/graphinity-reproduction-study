"""Match released test files to fold assignments and audit reciprocal examples."""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import numpy as np
from common import CUTS, EXP, PREDS, RESULT, partitions, read, stats, write


def key(code, label):
    return code.upper(), round(float(label), 4)


def inverse(k):
    code, label = k
    pdb, mut = code.rsplit("_", 1)
    return pdb + "_" + mut[-1] + mut[1:-1] + mut[0], -label


def main():
    summaries, folds, pair_counts, contrasts = [], [], [], []
    base = read(EXP / "Experimental_ddG_645.csv")
    for cut, rev, nb in product(CUTS, [False, True], [False, True]):
        d = partitions(cut, rev, nb)
        forward = Counter(key(r["complex"],r["labels"]) for r in base if nb or float(r["labels"]) != -8)
        assert not (set(forward) & {inverse(k) for k in forward})
        observed = Counter()
        inverse_folds = defaultdict(list)
        for r in d:
            k = key(r["complex"], r["labels"])
            if k in forward:
                observed[k, int(r["fold_id"])] += 1
            else:
                assert rev and inverse(k) in forward
                inverse_folds[inverse(k)].append(int(r["fold_id"]))
        assert Counter({k: sum(v for (item,_),v in observed.items() if item == k) for k in forward}) == forward
        setting = ("w" if rev else "no") + "_rev_muts_" + ("w" if nb else "no") + "_non_binders"
        split = "random" if cut == "random" else "cutoff_" + cut
        metadata = dict(cut=cut, reverse=int(rev), nonbind=int(nb))
        matched, all_y, all_p, rs = Counter(), [], [], []
        strata = defaultdict(list)
        for fold in range(10):
            f, = (PREDS / setting).glob(f"*-{split}-fold{fold}.csv")
            rows = read(f)
            y, p = [], []
            for r in rows:
                assert r["mut_pdb"].endswith("_fwd.pdb")
                k = key(r["mut_pdb"][:-8], r["true_label"])
                matched[k, fold] += 1
                y.append(float(r["true_label"]))
                p.append(float(r["pred_score"]))
                if rev:
                    reverse_fold, = inverse_folds[k]
                    strata[reverse_fold != fold].append((y[-1], p[-1]))
            metrics = stats(y, p)
            folds.append(dict(**metadata, fold=fold, **metrics))
            rs.append(metrics["r"])
            all_y.extend(y)
            all_p.extend(p)
        assert matched == observed
        if rev:
            assert sum(map(len,inverse_folds.values())) == sum(forward.values())
            for cross, values in strata.items():
                pair_counts.append(dict(**metadata, reverse_in_other_fold=int(cross), **stats(*zip(*values))))
        summary = dict(**metadata, **stats(all_y, all_p), mean_fold_r=np.mean(rs), sd_fold_r=np.std(rs,ddof=1))
        summaries.append(summary)
    for rev, nb in product([0,1], repeat=2):
        by_cut = {r["cut"]:r for r in summaries if r["reverse"]==rev and r["nonbind"]==nb}
        contrasts.append(dict(reverse=rev, nonbind=nb, **{
            m:(by_cut["random"][m]-by_cut["100"][m])/by_cut["random"][m] for m in ["r","mean_fold_r"]}))
    write(RESULT / "experimental_metrics.csv",summaries)
    write(RESULT / "experimental_folds.csv",folds)
    write(RESULT / "reciprocal_pairs.csv",pair_counts)
    write(RESULT / "relative_decline.csv",contrasts)


if __name__ == "__main__":
    main()

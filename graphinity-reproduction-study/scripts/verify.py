"""Check geometry, batching, fold separation, coverage and key reported scores."""
from itertools import product
import numpy as np
import torch
from common import RESULT, read
from graphs import pairs
from train import Siamese, collate


def main():
    torch.manual_seed(11)
    data = pairs()
    assert len(data)==57
    a, b, _ = next(iter(data.values()))
    model = Siamese().eval()
    def encode(graphs):
        return model.encode(collate(graphs, "cpu"),len(graphs))
    def rigid(g):
        types,x,edge,cross=g
        rotation=torch.tensor([[0.,1.,0.],[-1.,0.,0.],[0.,0.,1.]])
        return types, x@rotation + torch.tensor([4.,1.,-3.]),edge,cross
    with torch.no_grad():
        torch.testing.assert_close(encode([a,b]), encode([rigid(a),rigid(b)]),rtol=1e-4,atol=1e-4)
        torch.testing.assert_close(encode([a,b]), torch.cat([encode([a]),encode([b])]),rtol=1e-4,atol=1e-4)
    for wt,mut,_ in data.values():
        for t,x,e,c in (wt,mut):
            assert len(t)==len(x) and len(c)==e.shape[1] and torch.all(e[0]!=e[1])
            assert torch.all((x[e[0]]-x[e[1]]).norm(dim=1) < 4.00001)
    exp=read(RESULT/"experimental_metrics.csv")
    high=next(r for r in exp if r["cut"]=="random" and r["reverse"]==r["nonbind"]=="1")
    assert len(exp)==16 and abs(float(high["r"])-.8695756383)<1e-7
    syn=read(RESULT/"synthetic_metrics.csv")
    pooled,=[r for r in syn if r["panel"]=="Figure2c" and r["fold"]=="pooled"]
    assert int(pooled["n"])==942723 and abs(float(pooled["r"])-.8926867823)<1e-7
    pilot=read(RESULT/"pilot/predictions.csv")
    for cut,seed in product(("random","100"),("11","29","47")):
        rows=[r for r in pilot if r["cut"]==cut and r["seed"]==seed]
        assert len(rows)==57 and {r["id"] for r in rows}==set(data)
        assert all(r["val_fold"]!=r["fold"] for r in rows)
        if cut=="100":
            groups = {}
            for r in rows:
                groups.setdefault(r["id"].split("_")[0],set()).add(r["fold"])
            assert len(groups)==4 and all(len(g)==1 for g in groups.values())
    print("Verified 57 graph pairs, rigid-motion invariance, disjoint graph batching, "
          "experimental and synthetic reference metrics, and six complete pilot predictions per case.")


if __name__=="__main__":
    main()

"""Cross-validated Siamese EGNN on the fixed lysozyme benchmark."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import RESULT, correlation, partitions, write
from graphs import foldx_pairs, pairs


def collate(graphs, device):
    offset, edges = 0, []
    for nodes, _, idx, _ in graphs:
        edges.append(idx + offset)
        offset += len(nodes)
    types, xyz, _, cross = zip(*graphs)
    batch = torch.cat([torch.full_like(t, i) for i, t in enumerate(types)])
    return tuple(t.to(device) for t in (torch.cat(types), torch.cat(xyz), torch.cat(edges, 1),
                                         torch.cat(cross), batch))


class Convolution(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.message = nn.Sequential(nn.Linear(2*width+3, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU())
        self.shift = nn.Sequential(nn.Linear(width, 1, bias=False), nn.Tanh())
        self.update = nn.Sequential(nn.Linear(2*width, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, h, x, edge, cross):
        i, j = edge
        d = x[i] - x[j]
        msg = self.message(torch.cat([h[i], h[j], d.square().sum(-1, keepdim=True), cross], -1))
        agg = torch.zeros_like(h).index_add_(0, i, msg)
        displacement = torch.zeros_like(x).index_add_(0, i, d * self.shift(msg))
        degree = torch.bincount(i, minlength=len(h)).clamp_min(1).unsqueeze(1)
        return h + self.update(torch.cat([h, agg], -1)), x + displacement / degree


class Siamese(nn.Module):
    def __init__(self, width=32, layers=2, types=5):
        super().__init__()
        self.embed = nn.Embedding(types, width)
        self.layers = nn.ModuleList(Convolution(width) for _ in range(layers))
        self.head = nn.Linear(width, 1)

    def encode(self, data, count):
        types, x, edge, cross, batch = data
        h = self.embed(types)
        if self.training:
            keep = torch.rand(edge.shape[1], device=x.device) >= 0.2
            edge, cross = edge[:, keep], cross[keep]
        cross = F.one_hot(cross, num_classes=2).to(h)
        for layer in self.layers:
            h, x = layer(h, x, edge, cross)
        pooled = h.new_full((count, h.shape[1]), -torch.inf)
        return pooled.scatter_reduce(0, batch[:, None].expand_as(h), h, reduce="amax")

    def forward(self, batch):
        a, b, y = batch
        return self.head(self.encode(a, len(y)) - self.encode(b, len(y))).flatten()


def fit(examples, foldmap, cut, fold, seed, args):
    active = sorted(set(foldmap.values()))
    val = active[(active.index(fold) + 1) % len(active)]
    train = [k for k, f in foldmap.items() if f not in (val, fold)]
    valid = [k for k, f in foldmap.items() if f == val]
    test = [k for k, f in foldmap.items() if f == fold]
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = Siamese(args.width, args.layers, args.types).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-16)
    def batch(keys):
        a, b, y = zip(*(examples[k] for k in keys))
        return collate(a, args.device), collate(b, args.device), torch.tensor(y, device=args.device)
    valid_batch, test_batch = batch(valid), batch(test)
    best, state = -np.inf, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        rng.shuffle(train)
        for start in range(0, len(train), 32):
            data = batch(train[start:start+32])
            optimizer.zero_grad()
            F.mse_loss(model(data), data[-1]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            score = correlation(valid_batch[-1].tolist(), model(valid_batch).tolist())
        if np.isfinite(score) and score > best:
            best, chosen = score, epoch
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if state is None:
        raise ValueError("Validation Pearson undefined throughout training")
    model.load_state_dict(state)
    with torch.no_grad():
        pred = model(test_batch).tolist()
    median = float(np.median([examples[k][2] for k in train]))
    return [dict(cut=cut, fold=fold, val_fold=val, seed=seed, id=k, n_train=len(train),
                 n_val=len(valid), epoch=chosen, val_r=best, true=examples[k][2],
                 pred=v, train_median=median) for k, v in zip(test, pred)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda","cpu"], required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11,29,47])
    parser.add_argument("--foldx-graphs", type=Path, help="Cache from prepare_foldx.py")
    parser.add_argument("--out", type=Path, default=RESULT / "repeat")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment")
    if min(args.epochs, args.layers, args.width) < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use positive model dimensions and epochs, and distinct seeds")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    if args.foldx_graphs:
        examples, args.types = foldx_pairs(args.foldx_graphs)
    else:
        examples, args.types = pairs(), 5
    rows = []
    for cut in ("random", "100"):
        foldmap = {r["complex"]: int(r["fold_id"]) for r in partitions(cut) if r["complex"] in examples}
        assert set(foldmap) == set(examples)
        for seed in args.seeds:
            for fold in sorted(set(foldmap.values())):
                rows.extend(fit(examples, foldmap, cut, fold, seed, args))
            print(cut, seed, "complete", flush=True)
    write(args.out / "predictions.csv", rows)
    meta = dict(vars(args), out=str(args.out.name), torch=str(torch.__version__),
                cuda=torch.version.cuda, device_name=torch.cuda.get_device_name(0) if args.device=="cuda" else "CPU")
    (args.out / "run.json").write_text(json.dumps(meta, indent=2, default=str)+"\n")


if __name__ == "__main__":
    main()

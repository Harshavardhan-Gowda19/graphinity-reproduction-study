"""Paired local atomic graphs for the fixed published lysozyme alanine measurements."""
from functools import lru_cache
import numpy as np
import torch
from common import ROOT, partitions

COMPLEXES = {"1vfb", "1mlc", "1dqj", "3hfm"}
ELEMENTS = ("C", "N", "O", "S", "other")
THREE = dict(zip("CDEFGHIKLMNPQRSTVWY", "CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR".split()))


@lru_cache(None)
def atoms(pdb):
    return parse_atoms(ROOT / "data/lysozyme" / (pdb.upper() + ".pdb"))


def parse_atoms(path):
    rows = []
    for line in path.read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith("ATOM  ") and line[16] in " A":
            element = line[76:78].strip() or line[12:16].strip()[0]
            if element not in {"H", "D"}:
                rows.append((line[21], line[22:27].strip(), line[17:20], line[12:16].strip(),
                             element, tuple(float(line[i:i+8]) for i in (30, 38, 46))))
    return rows


def graph(rows, site, partners):
    chain, resid = site
    xyz = np.array([a[-1] for a in rows])
    chain_ids = np.array([a[0] for a in rows])
    target = np.array([a[:2] == site for a in rows])
    def near(points):
        return (((xyz[:, None] - points)**2).sum(-1) < 16).any(1)
    local = (chain_ids == chain) & near(xyz[target])
    keep = local | (np.isin(chain_ids, list(partners)) & near(xyz[local]))
    points = xyz[keep]
    d2 = ((points[:, None] - points[None])**2).sum(-1)
    i, j = np.where((d2 < 16) & ~np.eye(len(points), dtype=bool))
    elem = [a[4] for a, use in zip(rows, keep) if use]
    types = ([int(i) for i in elem] if isinstance(elem[0], (int, np.integer)) else
             [ELEMENTS.index(e) if e in ELEMENTS else 4 for e in elem])
    side = local[keep]
    cross = side[i] != side[j]
    return (torch.tensor(types), torch.tensor(points - points.mean(0), dtype=torch.float32),
            torch.tensor(np.stack([i, j])), torch.tensor(cross.astype('int64')))


@lru_cache(None)
def pairs():
    examples = {}
    for row in partitions("random"):
        code = row["complex"]
        mut = code.rsplit("_", 1)[1]
        if row["pdb"] not in COMPLEXES or mut[-1] != "A" or mut[0] == "G":
            continue
        site = (mut[1], mut[2:-1])
        rows = atoms(row["pdb"])
        residue = [a for a in rows if a[:2] == site]
        if {a[2] for a in residue} != {THREE[mut[0]]} or "CB" not in {a[3] for a in residue}:
            raise ValueError("WT residue mismatch at " + code)
        partner = row["ag_chain"] if site[0] in row["ab_chain"] else row["ab_chain"]
        mutant = [a for a in rows if a[:2] != site or a[3] in {"N","CA","C","O","OXT","CB"}]
        if code in examples:
            raise ValueError("Duplicate observation " + code)
        examples[code] = (graph(rows, site, partner), graph(mutant, site, partner), float(row["labels"]))
    return examples


def foldx_pairs(folder):
    import json
    info = json.loads((folder / "info.json").read_text())
    reference = pairs()
    if info["cohort"] != len(reference) or info["typer"] != "GninaIndexTyper":
        raise ValueError("Incompatible structure cache")
    data = {}
    for key, (_, _, label) in reference.items():
        with np.load(folder / (key+".npz"), allow_pickle=False) as f:
            graphs = [tuple(torch.tensor(f[p+str(i)].tolist(), dtype=torch.float32 if i==1 else torch.long)
                            .reshape(f[p+str(i)].shape) for i in range(4)) for p in ("w","m")]
        data[key] = (*graphs, label)
    return data, info["n_types"]

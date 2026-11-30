"""Prepare the fixed 57-case lysozyme cohort with licensed FoldX 5 and LibMolGrid.

This optional preparation runs on Linux in the chemistry environment. Training
reads the resulting NPZ files independently of FoldX, molgrid, and Open Babel.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from common import ROOT, partitions
from graphs import COMPLEXES, THREE, graph, parse_atoms


def typed_atoms(path, typer):
    from openbabel import pybel
    rows = parse_atoms(path)
    # Keep the same conformer and atom records in both readers. Map by coordinates
    # AND atom name/residue/chain to avoid relying on Open Babel atom order.
    lines = []
    for line in path.read_text().splitlines():
        if line.startswith("ENDMDL"):
            break
        if line.startswith("ATOM  ") and line[16] in " A":
            lines.append(line[:16] + " " + line[17:])
    mol = pybel.readstring("pdb", "\n".join(lines)+"\nEND\n")
    mol.addh()
    types = {}
    for atom in mol.atoms:
        if atom.atomicnum == 1:
            continue
        res = atom.OBAtom.GetResidue()
        key = (res.GetChain(), res.GetAtomID(atom.OBAtom).strip(), tuple(round(x,3) for x in atom.coords))
        idx, _ = typer.get_atom_type_index(atom.OBAtom)
        if idx < 0 or idx >= typer.num_types() or key in types:
            raise ValueError(f"Ambiguous LibMolGrid assignment in {path}: {key}")
        types[key] = idx
    return [(chain, pos, res, name, types[(chain,name,xyz)], xyz)
            for chain,pos,res,name,_,xyz in rows]


def main():
    import molgrid
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--foldx", required=True, type=Path)
    parser.add_argument("--rotabase", type=Path, help="Optional rotabase.txt supplied with FoldX")
    parser.add_argument("--out", type=Path, default=ROOT/"data/foldx_lysozyme")
    args = parser.parse_args()
    exe = args.foldx.resolve(strict=True)
    args.out.mkdir(parents=True, exist_ok=True)
    typer = molgrid.GninaIndexTyper()
    rows = [r for r in partitions("random") if r["pdb"] in COMPLEXES and
            r["complex"].endswith("A") and r["complex"].rsplit("_",1)[1][0] != "G"]
    for pdb in sorted(COMPLEXES):
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            if args.rotabase:
                shutil.copyfile(args.rotabase, work/"rotabase.txt")
            shutil.copyfile(ROOT/"data/lysozyme"/(pdb.upper()+".pdb"), work/"base.pdb")
            subprocess.run([str(exe),"--command=RepairPDB","--pdb=base.pdb"],cwd=work,check=True)
            repaired = work/"base_Repair.pdb"
            wt = typed_atoms(repaired, typer)
            group = [r for r in rows if r["pdb"]==pdb]
            muts = [r["complex"].rsplit("_",1)[1] for r in group]
            (work/"individual_list.txt").write_text("".join(m+";\n" for m in muts))
            subprocess.run([str(exe),"--command=BuildModel","--pdb="+repaired.name,
                            "--mutant-file=individual_list.txt","--numberOfRuns=1"],cwd=work,check=True)
            for i,(r,mut) in enumerate(zip(group,muts),1):
                mutant = typed_atoms(work/f"base_Repair_{i}.pdb", typer)
                site = mut[1],mut[2:-1]
                partner = r["ag_chain"] if site[0] in r["ab_chain"] else r["ab_chain"]
                arrays = {}
                for prefix, atoms, aa in [("w",wt,THREE[mut[0]]),("m",mutant,"ALA")]:
                    if {a[2] for a in atoms if a[:2]==site} != {aa}:
                        raise ValueError("FoldX residue or numbering mismatch: "+r["complex"])
                    for j,tensor in enumerate(graph(atoms,site,partner)):
                        arrays[prefix+str(j)] = np.asarray(tensor.tolist(),dtype=("float32" if j==1 else "int64")).reshape(tensor.shape)
                np.savez_compressed(args.out/(r["complex"]+".npz"),**arrays)
    meta = dict(cohort=len(rows), source="FoldX5 RepairPDB WT and BuildModel mutant",
                foldx_sha256=hashlib.sha256(exe.read_bytes()).hexdigest(),
                typer="GninaIndexTyper",type_names=list(typer.get_type_names()), n_types=typer.num_types())
    (args.out/"info.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    main()

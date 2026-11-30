"""Restore the three publisher ZIP files from the Europe PMC supplementary archive."""
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile
import hashlib
import shutil
import subprocess
from fetch_release import ROOT


def main():
    expected = [(ROOT / name, digest) for digest, name in
                (line.split() for line in (ROOT/"data/source.sha256").read_text().splitlines())]
    def valid(path, digest):
        return path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==digest
    missing = [(p,h) for p,h in expected if not valid(p,h)]
    if missing:
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"supplement.zip"
            subprocess.run(["curl","-fLsS","--retry","3",
                            "https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12374841/supplementaryFiles",
                            "-o",str(path)],check=True)
            with ZipFile(path) as z:
                for dest, digest in missing:
                    dest.parent.mkdir(exist_ok=True,parents=True)
                    part=dest.with_suffix(".part")
                    with z.open(dest.name) as raw, part.open("wb") as f:
                        shutil.copyfileobj(raw,f)
                    if not valid(part,digest):
                        raise ValueError("Source archive checksum mismatch: "+dest.name)
                    part.replace(dest)
    print("Verified three publisher source-data archives.")


if __name__=="__main__":
    main()

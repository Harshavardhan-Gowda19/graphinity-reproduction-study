"""Retrieve only the immutable tables listed in the data manifest."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / "data/release.json").read_text())


def git_hash(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def fetch(job):
    repo, commit, folder, path, digest = job
    dest = ROOT / "data" / folder / path
    if dest.exists() and git_hash(dest.read_bytes()) == digest:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = "https://raw.githubusercontent.com/{}/{}/{}".format(
        repo, commit, quote(path))
    data = subprocess.check_output(["curl", "-fsSL", "--retry", "3", url])
    if git_hash(data) != digest:
        raise ValueError("Unexpected content at " + path)
    dest.with_suffix(".part").write_bytes(data)
    dest.with_suffix(".part").replace(dest)


if __name__ == "__main__":
    structures = json.loads((ROOT / "data/lysozyme_sources.json").read_text())
    jobs = [(repo, manifest["commit"], folder, path, digest)
            for repo, folder, manifest in [("amhummer/Graphinity", "release", MANIFEST),
                                            ("sarahsirin/AB-Bind-Database", "lysozyme", structures)]
            for path, digest in manifest["files"].items()]
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(fetch, jobs))
    print(f"Verified {len(jobs)} release files.")

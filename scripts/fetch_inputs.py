"""Fetch optional numeric records into results/past without changing branches.

Run from a source archive, a shallow clone, or a full Git clone. Reuse verified
files and existing Git objects. A mismatching file is never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "paper/short/data/inputs.sha256"
URL = "https://github.com/Q-Yicheng/MoE-FirstChoice.git"
SNAPSHOTS = {
    "tinymoe": "2ded8492ead3a512fa9bb9b9ca699b31dc555388",
    "olmoe-00-21": "37a54d8447ffb3b316a5ff570ee4715172a50b27",
    "olmoe-22-43": "77d6844094c35bc8c759f7fa8f4dc09858090c2b",
}


def inventory():
    chunks = {k: {} for k in SNAPSHOTS}
    for line in MANIFEST.read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ")
        path = Path(name)
        if (path.parts[:2] != ("results", "past") or ".." in path.parts
                or path.suffix not in (".json", ".npz") or len(digest) != 64):
            raise ValueError(f"Invalid manifest entry {name}")
        family = path.parts[2]
        if family in {"anchor_quality", "price_evidence"}:
            chunk = "tinymoe"
        elif family in {"depth", "extra"}:
            book = int(path.parts[3 if family == "depth" else 4])
            chunk = "olmoe-00-21" if book < 22 else "olmoe-22-43"
        else:
            raise ValueError(f"Unexpected family {family}")
        chunks[chunk][name] = digest
    if [len(c) for c in chunks.values()] != [1324, 132, 132]:
        raise ValueError("Incomplete manifest")
    return chunks


def present(name, digest):
    path = ROOT / name
    if path.resolve() != path:
        raise ValueError(f"Refusing a symlink in {name}")
    if not path.exists():
        return False
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    if actual != digest:
        raise ValueError(f"Existing file differs from the paper. Preserved {name}")
    return True


def restore(repo, commit, missing):
    # Only write numeric files named in the main branch's trusted checksum list.
    # Read each member at most once and check its digest before creating a file.
    args = ["git", "archive", "--format=tar", commit, "--", "results/past"]
    with subprocess.Popen(args, cwd=repo, stdout=subprocess.PIPE) as process:
        with process.stdout as stream, tarfile.open(fileobj=stream, mode="r|") as archive:
            for item in archive:
                name = item.name
                if name not in missing:
                    continue
                if not item.isfile() or item.size > 16 * 1024 * 1024:
                    raise ValueError(f"Unexpected archive member {name}")
                data = archive.extractfile(item).read()
                if hashlib.sha256(data).hexdigest() != missing[name]:
                    raise ValueError(f"Checksum mismatch for {name}")
                dest = ROOT / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                # Linking an already verified temporary file is atomic and never
                # replaces an existing file, even if a second process is running.
                with tempfile.NamedTemporaryFile(dir=dest.parent) as temp:
                    temp.write(data)
                    temp.flush()
                    os.link(temp.name, dest)
                del missing[name]
        if process.wait():
            raise RuntimeError("Could not read the Git archive")
    if missing:
        raise ValueError(f"{len(missing)} requested files absent from archive")


def fetch(chunk, expected):
    missing = {p: h for p, h in expected.items() if not present(p, h)}
    if missing:
        commit = SNAPSHOTS[chunk]
        with tempfile.TemporaryDirectory(prefix="moe-records-") as tmp:
            repo = ROOT
            if not (ROOT / ".git").exists() or subprocess.run(
                    ["git", "cat-file", "-e", commit + "^{commit}"],
                    cwd=ROOT, stderr=subprocess.DEVNULL).returncode:
                print(f"Downloading data/{chunk} from GitHub ...", flush=True)
                repo = Path(tmp)
                subprocess.run(["git", "init", "--bare", "--quiet"], cwd=repo, check=True)
                subprocess.run(["git", "fetch", "--no-tags", "--depth=1", URL,
                                f"refs/heads/data/{chunk}"], cwd=repo, check=True)
                actual = subprocess.check_output(["git", "rev-parse", "FETCH_HEAD"],
                                                 cwd=repo, text=True).strip()
                if actual != commit:
                    raise ValueError(f"Expected {commit} but got {actual}")
            restore(repo, commit, missing)
    print(f"{chunk}: verified {len(expected):,} files", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny-only", action="store_true",
                        help="Fetch just TinyMoE for audit.py bounds (206 MB).")
    args = parser.parse_args()
    for key, records in inventory().items():
        if not args.tiny_only or key == "tinymoe":
            fetch(key, records)

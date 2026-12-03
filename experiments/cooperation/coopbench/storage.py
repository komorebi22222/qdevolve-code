import hashlib
import json
import os
from pathlib import Path

from coopbench import ROOT


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")


def source_hash():
    files = {}
    for folder in ("coopbench", "skydiscover", "references"):
        for p in sorted((ROOT / folder).rglob("*")):
            if p.suffix in {".py", ".yaml", ".txt"}:
                files[str(p.relative_to(ROOT))] = hashlib.sha256(p.read_bytes()).hexdigest()
    return digest(files)


def seal_checkpoint(path, fingerprint, iteration):
    path = Path(path)
    files = {str(p.relative_to(path)): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(path.rglob("*")) if p.is_file() and p.name != "coop_commit.json"}
    atomic(path / "coop_commit.json", dict(source_hash=fingerprint, iteration=iteration, files=files))


def valid_checkpoint(path, fingerprint):
    path = Path(path)
    try:
        state = json.loads((path / "coop_commit.json").read_text())
        return state["source_hash"] == fingerprint and all(
            (path / name).is_file() and hashlib.sha256((path / name).read_bytes()).hexdigest() == expected
            for name, expected in state["files"].items())
    except (OSError, ValueError, KeyError):
        return False

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from vmas_suite import ROOT


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def append(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, allow_nan=False) + "\n")


def records(path):
    path = Path(path)
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()] if path.exists() else []


def source_hash():
    files = {str(p.relative_to(ROOT)): file_hash(p)
             for name in ("vmas_suite", "skydiscover", "references",
                          "native_baselines/baselines", "native_baselines/locks", "native_baselines/vendor")
             for p in sorted((ROOT/name).rglob("*"))
             if p.is_file() and p.suffix in (".py", ".yaml", ".txt", ".json")}
    for name in ("run.py", "run.sh"):
        if (ROOT/name).is_file():
            files[name] = file_hash(ROOT/name)
    return digest(dict(files=files, runtime=runtime_versions()))


def runtime_versions():
    """Seal simulator/numerics versions as well as local experiment source."""
    return {name: importlib.metadata.version(name)
            for name in ("vmas", "torch", "numpy", "scipy", "cloudpickle")}


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state())


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])

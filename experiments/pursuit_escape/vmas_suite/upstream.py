"""Paired-role OpenEvolve/ShinkaEvolve adapter for the sole unified environment."""
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from vmas_suite import ROOT, VERSION
from vmas_suite.environment import task_config
from vmas_suite.policies import policy_spec
from vmas_suite.storage import atomic, file_hash, read, source_hash

METHODS = ("openevolve", "shinkaevolve")
ROLES = ("runner", "pursuer")
DEFAULT_EMBEDDING = os.environ.get("QDEVOLVE_EMBEDDING_MODEL", str(Path.home()/".cache/qdevolve/all-MiniLM-L6-v2"))


def subprocess_environment():
    native = ROOT / "native_baselines"
    paths = [native, ROOT, native / "vendor/openevolve", native / "vendor/ShinkaEvolve"]
    env = os.environ.copy()
    env.update(PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONDONTWRITEBYTECODE="1",
               PYTHONNOUSERSITE="1", PYTHONHASHSEED="0", CUDA_VISIBLE_DEVICES="",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", SDL_VIDEODRIVER="dummy")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    for key in ("SKYDISCOVER_ADVERSARY_PROGRAM", "SKYDISCOVER_ADVERSARY_CANONICAL_BLUE"):
        env.pop(key, None)
    return env


def run_pair(method, seed, output, source, smoke=False, mock=False, *, iterations=None,
             api_base=None, embedding_path=DEFAULT_EMBEDDING, finalists=5):
    """Train both roles, select on validation, export common-panel-compatible files.

    Each role runs the unchanged pinned search in an isolated subprocess. Existing
    native checkpoints resume; finished roles reuse sealed train/validation caches.
    There is no final test panel in this adapter.
    """
    if method not in METHODS or seed < 0 or (mock and not smoke):
        raise ValueError("Invalid native method/seed, or mock requested for a formal run")
    total = iterations if iterations is not None else (2 if smoke else 100)
    if total < 1 or finalists < 1:
        raise ValueError("Iterations and finalists must be positive")
    if source_hash() != source:
        raise RuntimeError("Unified source differs from the supplied fingerprint")
    output = Path(output).resolve()
    api_base = (api_base or os.environ.get("QDEVOLVE_API_BASE", "http://127.0.0.1:8001/v1")).rstrip("/")
    manifest = dict(version=VERSION, method=method, task=asdict(task_config("pursuit_escape")),
                    seed=seed, source_hash=source, smoke=bool(smoke), mock=bool(mock),
                    model="qwen3.6-27b", total=total, pilot=0, slots_per_role=total,
                    api_base=api_base, validation_finalists=finalists,
                    embedding_path=str(Path(embedding_path).resolve()),
                    upstream_lock_sha256=file_hash(ROOT / "native_baselines/locks/upstream.json"),
                    selection="native best training finalists, then fixed validation rules; no final test",
                    final_test_owner="vmas_suite.common_panel")
    old = read(output / "manifest.json")
    if old is not None and old != manifest:
        raise RuntimeError("Paired upstream manifest differs; use a new output directory")
    if old is None and output.exists() and any(output.iterdir()):
        raise RuntimeError("Cannot initialize a nonempty output directory")
    atomic(output / "manifest.json", manifest)
    for role in ROLES:
        if source_hash() != source:
            raise RuntimeError("Unified source changed between role runs")
        directory = output / role
        directory.mkdir(parents=True, exist_ok=True)
        job = dict(method=method, role=role, seed=seed, output=str(directory / "search"), source=source,
                   smoke=bool(smoke), mock=bool(mock), iterations=total, api_base=api_base,
                   embedding_path=str(Path(embedding_path).resolve()), finalists=finalists)
        command = [sys.executable, "-m", "baselines.cli", "--job", json.dumps(job)]
        atomic(directory / "invocation.json", dict(argv=command, cwd=str(ROOT)))
        with (directory / "upstream.log").open("a", buffering=1) as log:
            subprocess.run(command, cwd=ROOT, env=subprocess_environment(), stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        summary = read(directory / "search/summary.json")
        if (not summary or not summary.get("final_valid") or not summary.get("test_not_run") or
                (directory / "search/evaluations/test").exists()):
            raise RuntimeError("Native role did not finish validation-only selection")
        source_path = directory / "search/best_program.py"
        selected = directory / "selected_program.py"
        selected.write_bytes(source_path.read_bytes())
        spec = policy_spec(selected, role, algorithm=method, seed=seed,
                           native_selected_candidate=summary["selected_candidate"])
        validation = summary["validation_record"]
        if Path(validation["program"]).read_bytes() != selected.read_bytes():
            raise RuntimeError("Selected native policy differs from its validation record")
        atomic(directory / "selected.json", dict(policy=spec, metrics=summary["validation"],
               games=validation["raw"]["episodes"], source_hash=source,
               task=manifest["task"], selection=manifest["selection"],
               native_summary=str(directory / "search/summary.json")))
        atomic(directory / "complete.json", dict(iterations=total, selected_sha256=spec["sha256"],
                                                  source_hash=source, test_not_run=True))
    if source_hash() != source:
        raise RuntimeError("Unified source changed before paired completion")
    complete = dict(manifest=manifest, finished=time.time())
    atomic(output / "complete.json", complete)
    return complete

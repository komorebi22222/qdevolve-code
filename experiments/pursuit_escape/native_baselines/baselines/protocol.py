"""Bind pinned upstream engines to the single unified environment and its cache."""
from importlib.metadata import version
from pathlib import Path
import os
import sys

from baselines import ROOT, VERSION
from baselines.storage import atomic, atomic_text, digest, file_hash, now, read
from baselines.tasks import ALGORITHMS, definition, initial_path, marked_initial, runtime

DEPENDENCIES = ("openevolve", "shinka-evolve", "openai", "numpy", "torch", "vmas",
                "sentence-transformers", "transformers", "pydantic", "PyYAML")
SCOPE = {
    "openevolve": "native pinned OpenEvolve upstream with unified environment and transport adapters",
    "shinkaevolve": "native pinned ShinkaEvolve upstream; local embedding and one-model ablation",
}


def verify_vendor():
    lock = read(ROOT / "locks/upstream.json")
    for name, item in lock["vendors"].items():
        folder = ROOT / "vendor" / name
        actual = {str(p.relative_to(folder)): file_hash(p) for p in folder.rglob("*")
                  if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
        if actual != item["files"]:
            raise RuntimeError(f"Pinned upstream files differ: {name}")
    return {name: dict(commit=item["commit"], files_hash=digest(item["files"]))
            for name, item in lock["vendors"].items()}


def fingerprint():
    from vmas_suite import VERSION as domain_version
    from vmas_suite.storage import source_hash
    record = dict(version=VERSION, domain_version=domain_version, unified_source_hash=source_hash(),
                  vendor=verify_vendor(), python=sys.version,
                  packages={name: version(name) for name in DEPENDENCIES})
    return dict(record, fingerprint=digest(record))


def embedding_fingerprint(path):
    path = Path(path)
    names = ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json",
             "sentence_bert_config.json", "modules.json", "1_Pooling/config.json")
    missing = [name for name in names if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete local MiniLM model {path}: {missing}")
    return dict(model="sentence-transformers/all-MiniLM-L6-v2",
                revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
                files={name: file_hash(path / name) for name in names},
                pooling="normalized mean of all 254-token code chunks; CPU")


def prepare(output, algorithm, task, model="qwen", seed=42, iterations=None, *, smoke=False,
            api_base="http://127.0.0.1:8001/v1", model_name="qwen3.6-27b", max_tokens=16000,
            embedding_path=None, finalists=5, expected_source=None):
    embedding_path = embedding_path or os.environ.get("QDEVOLVE_EMBEDDING_MODEL", str(Path.home()/".cache/qdevolve/all-MiniLM-L6-v2"))
    if algorithm not in ALGORITHMS or model != "qwen":
        raise ValueError("This adapter supports native Open/Shinka with Qwen")
    if seed < 0 or (iterations is not None and iterations < 1) or finalists < 1:
        raise ValueError("Invalid seed, candidate budget, or finalist count")
    task = definition(task, smoke)
    total = iterations if iterations is not None else task["default_iterations"]
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing nonempty native run: {output}")
    source = fingerprint()
    if expected_source and source["unified_source_hash"] != expected_source:
        raise RuntimeError("Unified source differs from paired-run manifest")
    output.mkdir(parents=True, exist_ok=True)
    from baselines.evaluation import call_worker
    prompt = call_worker(task, "describe", work_dir=output)
    if "prompt" not in prompt:
        raise RuntimeError(f"Task description failed: {prompt}")
    manifest = dict(version=VERSION, created_at=now(), algorithm=algorithm, model=model, seed=seed,
                    task=task, iterations=total, source_fingerprint=source["fingerprint"],
                    source_hash=source["unified_source_hash"],
                    reproduction_scope=SCOPE[algorithm], evaluation_timeout=180 if smoke else 1200,
                    validation_finalists=finalists, final_test_enabled=False,
                    initial_sha256=file_hash(initial_path("adversarial")),
                    engine_python=sys.executable, domain_python=runtime("adversarial"),
                    embedding_path=str(Path(embedding_path).resolve()),
                    embedding_backend=embedding_fingerprint(embedding_path) if algorithm == "shinkaevolve" else None,
                    llm=dict(api_base=api_base.rstrip("/"), name=model_name, max_tokens=max_tokens,
                             temperature=.7, top_p=.95, timeout=1800, max_transport_attempts=2,
                             enable_thinking=True, reasoning_effort=None, seed=seed),
                    budget_definition="N evolutionary slots after initial evaluation; native repair/novelty/meta calls counted separately")
    atomic_text(output / "initial.py", marked_initial("adversarial"))
    atomic_text(output / "task_prompt.txt", prompt["prompt"])
    atomic(output / "provenance.json", source)
    atomic(output / "manifest.json", manifest)
    return output / "manifest.json"


def verify(manifest_path):
    path = Path(manifest_path)
    manifest = read(path)
    actual = fingerprint()
    if manifest["source_fingerprint"] != actual["fingerprint"]:
        raise RuntimeError("Unified environment, adapter, packages or upstream sources changed")
    if manifest["source_hash"] != actual["unified_source_hash"]:
        raise RuntimeError("Unified source identity differs")
    if manifest["task"] != definition(manifest["task"]["id"], manifest["task"]["smoke"]):
        raise RuntimeError("Task or panel changed")
    if (path.parent / "initial.py").read_text() != marked_initial("adversarial"):
        raise RuntimeError("Initial policy changed")
    if manifest.get("embedding_backend") and embedding_fingerprint(manifest["embedding_path"]) != manifest["embedding_backend"]:
        raise RuntimeError("Embedding model changed")
    if manifest.get("final_test_enabled") is not False or "test" in manifest["task"]["panels"]:
        raise RuntimeError("Native search must not open the final test panel")
    return manifest

"""Prepare result-free run configs; validate code identity before execution."""
import os
from pathlib import Path
import sys

from native_baselines import ROOT, VERSION
from native_baselines.dependencies import PINNED
from native_baselines.evaluation import call_worker
from native_baselines.storage import atomic, atomic_text, digest, file_hash, now, read
from native_baselines.tasks import ALGORITHMS, INITIAL, definition, marked_initial, runtime


def fingerprint():
    files = {}
    for relative in ("native_baselines", "suite", "controlled_coevo", "league",
                     "skydiscover", "benchmarks/multi_agent", "pyquaticus/pyquaticus"):
        folder = ROOT / relative
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix in {".py", ".yaml", ".yml", ".txt"}:
                if "__pycache__" not in path.parts:
                    files[str(path.relative_to(ROOT))] = file_hash(path)
    return dict(version=VERSION, files=files, upstream=PINNED,
                fingerprint=digest(dict(files=files, upstream=PINNED)))


def embedding_fingerprint(path):
    if not path:
        raise ValueError("Shinka requires --embedding-path or QDEVOLVE_EMBEDDING_PATH pointing to local MiniLM weights")
    folder = Path(path).expanduser().resolve()
    if not folder.is_dir():
        raise FileNotFoundError(f"Local MiniLM directory is missing: {folder}")
    config_files = ("config.json", "tokenizer_config.json", "modules.json")
    if any(not (folder / name).is_file() for name in config_files):
        raise ValueError("Embedding directory must contain an exported SentenceTransformer MiniLM model")
    weights = [folder / name for name in ("model.safetensors", "pytorch_model.bin") if (folder / name).is_file()]
    if not weights:
        raise FileNotFoundError("MiniLM model weights are missing; weights are intentionally not shipped in this project")
    files = [folder / name for name in config_files] + weights
    return dict(model="sentence-transformers/all-MiniLM-L6-v2",
                files={str(p.relative_to(folder)): file_hash(p) for p in files},
                pooling="normalized mean of all code chunks; CPU")


def prepare(output, algorithm, *, seed=42, iterations=100,
            api_base="http://127.0.0.1:8000/v1", model_name="qwen3.6-27b",
            max_tokens=16000, embedding_path=None, finalists=5,
            validation_seeds=(2000, 2001, 2002), domain_python=None,
            evaluation_timeout=1800):
    if algorithm not in ALGORITHMS:
        raise ValueError("Only native OpenEvolve and ShinkaEvolve are supported")
    if seed < 0 or min(iterations, max_tokens, finalists, evaluation_timeout) < 1:
        raise ValueError("Seed must be nonnegative and budgets must be positive")
    task = definition(validation_seeds)
    embedding_path = embedding_path or os.environ.get("QDEVOLVE_EMBEDDING_PATH")
    embedding = embedding_fingerprint(embedding_path) if algorithm == "shinkaevolve" else None
    domain_python = str(Path(domain_python or runtime()).expanduser().resolve())
    if not Path(domain_python).is_file():
        raise FileNotFoundError(f"MCTF Python interpreter not found: {domain_python}")
    output = Path(output).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Run directory is nonempty: {output}; use resume or a new output")
    output.mkdir(parents=True, exist_ok=True)
    os.environ["QDEVOLVE_MCTF_PYTHON"] = domain_python
    prompt_result = call_worker(task, "describe", timeout=evaluation_timeout, work_dir=output)
    if "prompt" not in prompt_result:
        raise RuntimeError(f"MCTF task prompt could not be loaded: {prompt_result}")
    source = fingerprint()
    manifest = dict(version=VERSION, created_at=now(), algorithm=algorithm, model="qwen",
                    seed=seed, task=task, iterations=iterations,
                    source_fingerprint=source["fingerprint"],
                    reproduction_scope="pinned upstream native search with shared MCTF evaluator and common Qwen transport",
                    evaluation_timeout=evaluation_timeout, validation_finalists=finalists,
                    initial_sha256=file_hash(INITIAL), engine_python=sys.executable,
                    domain_python=domain_python,
                    embedding_path=str(Path(embedding_path).expanduser().resolve()) if embedding else None,
                    embedding_backend=embedding,
                    llm=dict(api_base=api_base.rstrip("/"), name=model_name, max_tokens=max_tokens,
                             temperature=.7, top_p=.95, timeout=1800,
                             max_transport_attempts=2, enable_thinking=True,
                             reasoning_effort=None, seed=seed),
                    implementation_defaults=dict(training_scene_seed=42,
                        validation_scene_seeds=list(validation_seeds), validation_finalists=finalists,
                        validation_selection="capture_points_then_capture_margin_then_combined_score_then_hash"),
                    budget_definition="100 proposal slots after initial evaluation; permitted native repairs/novelty/meta calls remain separate",
                    final_test_opened=False)
    atomic_text(output / "initial.py", marked_initial())
    atomic_text(output / "task_prompt.txt", prompt_result["prompt"])
    atomic(output / "provenance.json", source)
    atomic(output / "manifest.json", manifest)
    return output / "manifest.json"


def verify(manifest_path):
    path = Path(manifest_path).resolve()
    manifest = read(path)
    if manifest["source_fingerprint"] != fingerprint()["fingerprint"]:
        raise RuntimeError("Code changed since preparation; start a new run rather than changing the frozen protocol")
    if (path.parent / "initial.py").read_text() != marked_initial():
        raise RuntimeError("Initial program differs from the shared MCTF initial policy")
    if manifest.get("embedding_backend") and embedding_fingerprint(manifest["embedding_path"]) != manifest["embedding_backend"]:
        raise RuntimeError("Embedding model changed since preparation")
    os.environ["QDEVOLVE_MCTF_PYTHON"] = manifest["domain_python"]
    return manifest

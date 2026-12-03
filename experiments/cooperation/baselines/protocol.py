"""Freeze the cooperative paper protocol before contacting a generator."""
import os
from pathlib import Path
import sys

from baselines import ROOT, VERSION
from baselines.evaluation import call_worker
from baselines.storage import atomic, atomic_text, digest, file_hash, now, read
from baselines.tasks import ALGORITHMS, definition, initial_path, marked_initial, runtime
from baselines.upstream import source_identity


def fingerprint():
    files = {}
    for name in ("baselines", "coopbench", "skydiscover", "references"):
        for path in sorted((ROOT / name).rglob("*")):
            if path.is_file() and not path.is_symlink() and path.suffix in {".py", ".yaml", ".yml", ".txt"}:
                files[str(path.relative_to(ROOT))] = file_hash(path)
    files["paper.py"] = file_hash(ROOT / "paper.py")
    return dict(version=VERSION, fingerprint=digest(files), files=files)


def embedding_fingerprint(path):
    path = Path(path)
    names = ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json",
             "sentence_bert_config.json", "modules.json", "1_Pooling/config.json")
    missing = [name for name in names if not (path / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete local MiniLM model; missing {missing}")
    return dict(model="sentence-transformers/all-MiniLM-L6-v2",
                files={name: file_hash(path / name) for name in names},
                pooling="normalized mean of all254-token code chunks; CPU")


def prepare(output, algorithm, task, model="qwen", seed=42, iterations=100, *, smoke=False,
            api_base="http://127.0.0.1:8001/v1", model_name=None, max_tokens=16000,
            embedding_path=None, finalists=5, mock=False):
    if algorithm not in ALGORITHMS or model != "qwen" or seed < 0 or iterations < 1:
        raise ValueError("Paper baselines require Qwen, a nonnegative seed and positive budget")
    if not smoke and (iterations != 100 or max_tokens != 16000 or finalists != 5):
        raise ValueError("Paper cooperative baselines use100 slots,16000 tokens and5 finalists")
    if mock and not smoke:
        raise ValueError("Mock generation is restricted to smoke checks")
    upstream = source_identity("shinka" if algorithm == "shinkaevolve" else "openevolve")
    task = definition(task, smoke)
    output = Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new output directory or --resume")
    output.mkdir(parents=True, exist_ok=True)
    source = fingerprint()
    prompt_result = call_worker(task, "describe", work_dir=output)
    if "prompt" not in prompt_result:
        raise RuntimeError(f"Task description failed: {prompt_result}")
    embedding_path = Path(embedding_path or os.environ.get("QDEVOLVE_EMBEDDING_MODEL", "models/all-MiniLM-L6-v2")).expanduser().resolve()
    manifest = dict(version=VERSION, created_at=now(), algorithm=algorithm, model=model, seed=seed,
                    task=task, iterations=iterations, source_fingerprint=source["fingerprint"], upstream=upstream,
                    reproduction_scope="pinned upstream search with the paper cooperative environment adapter",
                    evaluation_timeout=1200 if not smoke else 180, validation_finalists=finalists,
                    initial_sha256=file_hash(initial_path("coop")), engine_python=sys.executable,
                    domain_python=runtime("coop"), embedding_path=str(embedding_path),
                    embedding_backend=embedding_fingerprint(embedding_path) if algorithm == "shinkaevolve" and not mock else None,
                    llm=dict(api_base=api_base.rstrip("/"), name=model_name or "qwen3.6-27b",
                             max_tokens=max_tokens, temperature=.7, top_p=.95, timeout=1800,
                             max_transport_attempts=1, enable_thinking=True, reasoning_effort=None, seed=seed),
                    budget_definition="N outer slots after initial evaluation; native repairs/novelty/meta calls counted separately")
    atomic_text(output / "initial.py", marked_initial("coop"))
    atomic_text(output / "task_prompt.txt", prompt_result["prompt"])
    atomic(output / "provenance.json", source)
    atomic(output / "manifest.json", manifest)
    return output / "manifest.json"


def verify(manifest_path):
    manifest_path = Path(manifest_path)
    manifest = read(manifest_path)
    if manifest["source_fingerprint"] != fingerprint()["fingerprint"]:
        raise RuntimeError("Implementation changed after preparation")
    if manifest["task"] != definition(manifest["task"]["id"], manifest["task"]["smoke"]):
        raise RuntimeError("Frozen cooperative task changed")
    if (manifest_path.parent / "initial.py").read_text() != marked_initial("coop"):
        raise RuntimeError("Initial policy changed")
    if manifest["upstream"] != source_identity("shinka" if manifest["algorithm"] == "shinkaevolve" else "openevolve"):
        raise RuntimeError("Pinned upstream implementation changed")
    if manifest.get("embedding_backend") and embedding_fingerprint(manifest["embedding_path"]) != manifest["embedding_backend"]:
        raise RuntimeError("Embedding model changed")
    return manifest

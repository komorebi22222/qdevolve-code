#!/usr/bin/env python3
"""Verify source hashes and reject experiment artifacts in the delivery folder."""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_DIRS = {"outputs", "results", "logs", "checkpoints", "diagnostics", ".venv", ".envs",
                  "__pycache__", ".pytest_cache", ".ruff_cache", "node_modules", "build", "dist"}
SUFFIXES = {".py", ".sh", ".txt", ".md", ".toml", ".yaml", ".yml", ".html",
            ".j2", ".jinja2", ".spdx", ".license"}
STATIC_JSON = {
    "experiments/pursuit_escape/native_baselines/locks/upstream.json",
    "experiments/pursuit_escape/native_baselines/vendor/openevolve/openevolve/prompts/defaults/fragments.json",
    "experiments/pursuit_escape/native_baselines/vendor/ShinkaEvolve/shinka/tools/pricing/models_dev_overlay.json",
}
STATIC_CSV = {
    "experiments/pursuit_escape/native_baselines/vendor/ShinkaEvolve/shinka/embed/providers/pricing.csv",
    "experiments/pursuit_escape/native_baselines/vendor/ShinkaEvolve/shinka/llm/providers/pricing.csv",
}
NAMES = {"LICENSE", "AUTHORS", "NOTICE", "SKYDISCOVER_LICENSE", ".gitignore", ".env.example",
         "shinka_run", "shinka_launch", "shinka_visualize"}


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def files(root=ROOT, allow_generated=False):
    root = Path(root)
    paths = []
    for folder, dirs, names in os.walk(root, followlinks=False):
        for name in list(dirs):
            p = Path(folder) / name
            if p.is_symlink():
                raise ValueError(f"Directory symlink is not allowed: {p.relative_to(root)}")
            if name == ".git":
                dirs.remove(name)
            elif name in FORBIDDEN_DIRS or name.endswith(".egg-info"):
                if not allow_generated:
                    raise ValueError(f"Generated directory is not allowed in delivery: {p.relative_to(root)}")
                dirs.remove(name)
        dirs.sort()
        for name in sorted(names):
            path = Path(folder) / name
            rel = path.relative_to(root).as_posix()
            if rel == "MANIFEST.json":
                continue
            if path.is_symlink():
                raise ValueError(f"File symlink is not allowed: {rel}")
            suffix = path.suffix.lower()
            allowed = suffix in SUFFIXES or name in NAMES
            if suffix == ".json":
                allowed = rel in STATIC_JSON or rel.startswith("configs/") or rel.startswith("docs/") and rel.endswith("sources.json")
            if suffix == ".csv":
                allowed = rel in STATIC_CSV
            if not allowed:
                raise ValueError(f"Non-source or undeclared resource: {rel}")
            raw = path.read_text(encoding="utf-8")
            if re.search(r"/(?:home/[A-Za-z0-9_.-]+|data[0-9]+/[A-Za-z0-9_.-]+)/(?:Evolve|experiments|models|miniconda)", raw):
                raise ValueError(f"Personal machine path: {rel}")
            if re.search(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|\bsk-[A-Za-z0-9_-]{24,}", raw):
                raise ValueError(f"Potential embedded secret: {rel}")
            if suffix == ".py":
                tree = ast.parse(raw, filename=rel)
                for node in tree.body:
                    if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                        names_ = [n.id for n in node.targets if isinstance(n, ast.Name)]
                        if "_WEIGHTS_B85" in names_ and isinstance(node.value.value, str) and len(node.value.value) > 100:
                            raise ValueError(f"Embedded learned weights: {rel}")
            elif suffix == ".json":
                json.loads(raw)
            paths.append(path)
    return sorted(paths)


def inventory(root=ROOT, allow_generated=False):
    root = Path(root)
    return {p.relative_to(root).as_posix(): file_hash(p) for p in files(root, allow_generated)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write-manifest", action="store_true")
    p.add_argument("--allow-generated", action="store_true", help="Audit only source when repackaging a working copy")
    args = p.parse_args()
    current = inventory(allow_generated=args.allow_generated)
    path = ROOT / "MANIFEST.json"
    if args.write_manifest:
        data = dict(format_version=1, paper_sha256="5c2a28549c1a73fbb17a96608f88fa76b516be3293ed5dafdded015d676e8aba",
                    includes_experiment_results=False, includes_model_weights=False,
                    files=current, allowed_runtime_data=sorted(STATIC_JSON | STATIC_CSV))
        path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    elif json.loads(path.read_text())["files"] != current:
        raise SystemExit("Source hashes differ from MANIFEST.json; review changes before regenerating it")
    counts = Counter(Path(name).suffix or "[no extension]" for name in current)
    print(json.dumps(dict(verified=True, source_files=len(current), file_types=dict(sorted(counts.items())),
                          experiment_results=False, model_weights=False, external_symlinks=False), indent=2))


if __name__ == "__main__":
    main()

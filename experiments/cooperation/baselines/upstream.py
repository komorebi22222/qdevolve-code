"""Require the upstream revisions identified by Appendix B.1."""
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

PINS = {
    "openevolve": dict(distribution="openevolve", commit="411fb59c886c18704caaffb611e17cf9e7d824d2",
                       url="https://github.com/codelion/openevolve.git", env="QDEVOLVE_OPENEVOLVE_SOURCE"),
    "shinka": dict(distribution="shinka-evolve", commit="9912af12d423504b8d580f4179fd15f5f88b8c50",
                   url="https://github.com/SakanaAI/ShinkaEvolve.git", env="QDEVOLVE_SHINKA_SOURCE"),
}


def source_identity(package):
    pin = PINS[package]
    source = os.environ.get(pin["env"])
    if source:
        folder = Path(source).expanduser().resolve()
        head = subprocess.check_output(["git", "-C", str(folder), "rev-parse", "HEAD"], text=True).strip()
        if head != pin["commit"]:
            raise RuntimeError(f"{package} revision must be {pin['commit']}; found {head}")
        if subprocess.check_output(["git", "-c", "core.fileMode=false", "-C", str(folder), "diff", "--name-only", "HEAD"], text=True).strip():
            raise RuntimeError(f"{package} source contains tracked modifications")
        return dict(package=package, commit=head, location=str(folder), kind="git_checkout")
    try:
        dist = importlib.metadata.distribution(pin["distribution"])
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(f"Install {pin['distribution']} from {pin['url']}@{pin['commit']} first") from exc
    head = direct.get("vcs_info", {}).get("commit_id")
    if head != pin["commit"]:
        raise RuntimeError(f"{package} must be installed from the pinned Git revision {pin['commit']}; "
                           f"or set {pin['env']} to a clean checkout at that revision")
    return dict(package=package, commit=head, version=dist.version, kind="pinned_pip_install")


def require_engine(package):
    identity = source_identity(package)
    if identity["kind"] == "git_checkout":
        sys.path.insert(0, identity["location"])
    module = importlib.import_module(package)
    if identity["kind"] == "git_checkout" and not Path(module.__file__).resolve().is_relative_to(Path(identity["location"])):
        raise RuntimeError(f"A conflicting {package} module is already imported")
    return module

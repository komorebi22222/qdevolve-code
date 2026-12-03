"""Attest installed native search backends against the paper revisions."""
from importlib import metadata
import json
from pathlib import Path
import subprocess

PINNED = {
    "openevolve": dict(distribution="openevolve", module="openevolve",
                       repository="https://github.com/algorithmicsuperintelligence/openevolve",
                       commit="411fb59c886c18704caaffb611e17cf9e7d824d2"),
    "shinkaevolve": dict(distribution="shinka-evolve", module="shinka",
                         repository="https://github.com/SakanaAI/ShinkaEvolve",
                         commit="9912af12d423504b8d580f4179fd15f5f88b8c50"),
}


def installed_backend(algorithm, *, required=False):
    pin = PINNED[algorithm]
    record = dict(pin, installed=False, verified=False)
    try:
        dist = metadata.distribution(pin["distribution"])
    except metadata.PackageNotFoundError:
        if required:
            raise RuntimeError("Install native_baselines/requirements-native.txt before starting search") from None
        return record
    record.update(installed=True, version=dist.version)
    direct = json.loads(dist.read_text("direct_url.json") or "{}")
    commit = direct.get("vcs_info", {}).get("commit_id")
    # Existing editable developer installs may have no PEP610 vcs_info. A local
    # checkout can attest the same revision; release users install the VCS pins.
    if commit is None and direct.get("url", "").startswith("file://"):
        from urllib.parse import unquote, urlparse
        folder = Path(unquote(urlparse(direct["url"]).path))
        if (folder / ".git").exists():
            commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=folder, text=True).strip()
    record.update(detected_commit=commit, verified=commit == pin["commit"])
    if required and not record["verified"]:
        raise RuntimeError(f"Unverified {algorithm} revision {commit!r}; install the exact requirements-native.txt pin")
    return record

#!/usr/bin/env python3
"""Create a deterministic, relocatable source-only tar.gz outside this folder."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tarfile

sys.dont_write_bytecode = True
from verify_package import ROOT, inventory


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT.parent / "QDEvolvePaperCode.tar.gz")
    args = p.parse_args()
    output = args.output.expanduser().resolve()
    if output.is_relative_to(ROOT):
        raise SystemExit("Write archives outside the source folder")
    current = inventory(allow_generated=True)
    if json.loads((ROOT / "MANIFEST.json").read_text())["files"] != current:
        raise SystemExit("Manifest mismatch; verify the source before packaging")
    with output.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for name in sorted([*current, "MANIFEST.json"]):
                path = ROOT / name
                info = tar.gettarinfo(str(path), arcname=ROOT.name + "/" + name)
                info.uid = info.gid = info.mtime = 0
                info.uname = info.gname = ""
                info.mode = 0o755 if path.suffix == ".sh" else 0o644
                with path.open("rb") as f:
                    tar.addfile(info, f)
    sha = hashlib.sha256(output.read_bytes()).hexdigest()
    output.with_name(output.name + ".sha256").write_text(f"{sha}  {output.name}\n")
    print(f"{output}: {output.stat().st_size:,} bytes; SHA256 {sha}")


if __name__ == "__main__":
    main()

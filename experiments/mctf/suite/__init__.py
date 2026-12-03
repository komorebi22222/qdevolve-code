"""Isolated MCTF experiment suite. Import this before the vendored engines."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ["PYQUATICUS_REPO"] = str(ROOT / "pyquaticus")
sys.path.insert(0, str(ROOT / "pyquaticus"))


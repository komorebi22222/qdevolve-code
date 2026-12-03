"""Common task adapters; search implementations live in their upstream projects."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
UNIFIED_ROOT = ROOT.parent
VERSION = "unified-pursuit-native-adapters-v1"

# Use the byte-locked local upstream copies, including in spawned workers.
IMPORT_PATHS = [ROOT, UNIFIED_ROOT, ROOT / "vendor/openevolve", ROOT / "vendor/ShinkaEvolve"]
for path in reversed(IMPORT_PATHS):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

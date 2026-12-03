"""Shared MCTF domain, with disjoint training and validation scene panels."""
import os
from pathlib import Path
import sys

from native_baselines import ROOT

ALGORITHMS = ("openevolve", "shinkaevolve")
INITIAL = ROOT / "benchmarks/multi_agent/pyquaticus/ctf/initial_program_official_competition_easy.py"


def definition(validation_seeds=(2000, 2001, 2002)):
    seeds = [int(s) for s in validation_seeds]
    if len(seeds) != 3 or len(set(seeds)) != 3 or any(s < 0 or s == 42 for s in seeds):
        raise ValueError("Exactly three distinct nonnegative validation seeds, disjoint from training seed42, required")
    return dict(id="mctf", family="mctf", smoke=False,
                config=dict(max_time=600.0, train_roles=["blue"],
                            validation_roles=["blue", "red"],
                            train_starts=["fixed"], validation_starts=["randomized"]),
                panels=dict(train=[42], validation=seeds),
                training_games=4, validation_games=24,
                objective="original mean combined_score; upstream scalar fitness, not QD lexicographic ranking",
                paper_protocol="100proposals;4traininggames;24validationgames;finaltestinghandledbysuite.panel",
                implementation_defaults="scene seed values, fixed training starts, scalar fitness, finalist count and selection tie breakers")


def runtime(family="mctf"):
    if family != "mctf":
        raise ValueError("This adapter contains only the shared MCTF task")
    return os.environ.get("QDEVOLVE_MCTF_PYTHON", sys.executable)


def worker_env(family="mctf"):
    if family != "mctf":
        raise ValueError("Unsupported domain")
    env = os.environ.copy()
    # Use the same simulator and evaluator as the other methods. No snapshots,
    # site-specific Conda paths, or second PyQuaticus checkout are needed.
    env.update(PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / "pyquaticus")]),
               PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1",
               CUDA_VISIBLE_DEVICES="", SDL_VIDEODRIVER="dummy")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    env.pop("SKYDISCOVER_ADVERSARY_PROGRAM", None)
    return env


def marked_initial():
    source = INITIAL.read_text()
    if "# EVOLVE-BLOCK-START" not in source:
        source = "# EVOLVE-BLOCK-START\n" + source.rstrip() + "\n# EVOLVE-BLOCK-END\n"
    return source

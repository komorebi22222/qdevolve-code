"""Paper cooperative tasks; every method uses the same simulator and panels."""
import os
from pathlib import Path
import sys

from baselines import ROOT
from coopbench.spec import SPLITS, TASKS

ALGORITHMS = ("openevolve", "shinkaevolve")


def task_ids():
    return [f"coop/{task}" for task in TASKS]


def definition(task_id, smoke=False):
    if task_id not in task_ids():
        raise ValueError(f"Unknown cooperative task {task_id!r}")
    panels = {key: list(values[:1] if smoke else values) for key, values in SPLITS.items()}
    return dict(id=task_id, family="coop", smoke=bool(smoke), panels=panels,
                config=dict(task=task_id.split("/", 1)[1], horizon=20 if smoke else 300,
                            hold_steps=5 if smoke else 20), default_iterations=100,
                objective="success_count > worst_quality_bin > mean_quality_bin > safety_bin (integer packed)")


def runtime(family):
    if family != "coop":
        raise ValueError("Only the cooperative paper environment is supported")
    return os.environ.get("QDEVOLVE_COOP_PYTHON", sys.executable)


def worker_env(family):
    runtime(family)
    env = os.environ.copy()
    env.update(PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               CUDA_VISIBLE_DEVICES="", SDL_VIDEODRIVER="dummy", MPLBACKEND="Agg")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[name] = "1"
    env.pop("SKYDISCOVER_ADVERSARY_PROGRAM", None)
    return env


def initial_path(family):
    runtime(family)
    return ROOT / "coopbench/initial_program.py"


def marked_initial(family):
    source = initial_path(family).read_text()
    if "# EVOLVE-BLOCK-START" not in source:
        source = "# EVOLVE-BLOCK-START\n" + source.rstrip() + "\n# EVOLVE-BLOCK-END\n"
    return source

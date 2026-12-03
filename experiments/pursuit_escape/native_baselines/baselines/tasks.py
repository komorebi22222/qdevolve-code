"""One shared adversarial environment; there is deliberately no domain snapshot."""
from dataclasses import asdict, replace
import os
import sys

from baselines import IMPORT_PATHS, UNIFIED_ROOT

ALGORITHMS = ("openevolve", "shinkaevolve")


def source_path(family):
    if family != "adversarial":
        raise ValueError("Only the new unified pursuit/escape environment is supported")
    return UNIFIED_ROOT


def definition(task_id, smoke=False):
    from vmas_suite import VERSION
    from vmas_suite.environment import task_config
    parts = task_id.split("/")
    if len(parts) != 3 or parts[:2] != ["adversarial", "pursuit_escape"] or parts[2] not in {"runner", "pursuer"}:
        raise ValueError(f"Unknown unified role task: {task_id}")
    canonical = task_config("pursuit_escape")
    task = replace(canonical, horizon=min(canonical.horizon, 12)) if smoke else canonical
    from vmas_suite.protocol import validation_scenes
    panels = dict(train=[1000], validation=validation_scenes())
    if smoke:
        panels = {key: value[:1] for key, value in panels.items()}
    return dict(id=task_id, family="adversarial", version=VERSION,
                config=dict(task="pursuit_escape", role=parts[2], settings=asdict(task)),
                canonical_task=asdict(canonical), panels=panels, smoke=bool(smoke),
                objective="10000 * win_rate + 10 * worst_opponent_win_rate + mean_win_speed",
                default_iterations=100,
                final_test="disabled; use the frozen common_panel after all training")


def runtime(family):
    source_path(family)
    return sys.executable


def worker_env(family):
    source_path(family)
    env = os.environ.copy()
    env.update(PYTHONPATH=os.pathsep.join(map(str, IMPORT_PATHS)), PYTHONHASHSEED="0",
               PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", SDL_VIDEODRIVER="dummy",
               PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    for key in ("SKYDISCOVER_ADVERSARY_PROGRAM", "SKYDISCOVER_ADVERSARY_CANONICAL_BLUE"):
        env.pop(key, None)
    return env


def initial_path(family):
    return source_path(family) / "vmas_suite/initial_program.py"


def marked_initial(family):
    source = initial_path(family).read_text()
    if "# EVOLVE-BLOCK-START" not in source:
        source = "# EVOLVE-BLOCK-START\n" + source.rstrip() + "\n# EVOLVE-BLOCK-END\n"
    return source

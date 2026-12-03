#!/usr/bin/env python3
"""Run isolated paper experiment domains; dry-run never creates experiment data."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
DOMAINS = ("cooperation", "pursuit_escape", "mctf")
COOP_TASKS = ("aggregation", "flocking", "shaping", "encircling", "crossing",
              "coverage", "exploration", "pursuing", "bridging", "clustering")
METHODS = ("QDEvolve", "QDCoevolve", "AdaEvolve", "OpenEvolve", "ShinkaEvolve",
           "IPPO", "MAPPO", "VDN", "QMIX")
PURSUIT_METHODS = dict(QDCoevolve="coevolve", QDEvolve="coevolve_fixed", AdaEvolve="ada",
                       OpenEvolve="openevolve", ShinkaEvolve="shinkaevolve",
                       IPPO="ippo", MAPPO="mappo", VDN="vdn", QMIX="qmix")
PURSUIT_VARIANTS = dict(no_mpe="qd_success_only", no_pilot="qd_no_pilot",
                        no_history="qd_no_curriculum")


def execution_environment(domain):
    project = ROOT / "experiments" / domain
    environment = os.environ.copy()
    paths = [str(project)]
    if domain == "mctf":
        paths.append(str(project / "pyquaticus"))
        environment["PYQUATICUS_REPO"] = str(project / "pyquaticus")
    environment.update(PYTHONPATH=os.pathsep.join(paths), PYTHONDONTWRITEBYTECODE="1",
                       PYTHONNOUSERSITE="1", SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
                       MPLBACKEND="Agg")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[key] = "1"
    for key in ("SKYDISCOVER_ADVERSARY_PROGRAM", "SKYDISCOVER_ADVERSARY_CANONICAL_BLUE"):
        environment.pop(key, None)
    return project, environment


def interpreter(args):
    group = "mctf" if args.suite == "mctf" else "vmas"
    value = args.python or os.environ.get("QDEVOLVE_" + group.upper() + "_PYTHON")
    prefix = Path(os.environ.get("QDEVOLVE_ENV_ROOT",
                  str(Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache"))) / "qdevolve/envs")))
    return str(Path(value).expanduser().resolve() if value else prefix / group / "bin/python")


def command(args):
    project, environment = execution_environment(args.suite)
    python = interpreter(args)
    if args.command == "check":
        argv = [python, str(project / ("run.py" if args.suite == "pursuit_escape" else "paper.py")), "check"]
        if args.search:
            if args.suite == "pursuit_escape":
                raise ValueError("Use pursuit_escape/run.py test for its offline contract tests")
            argv.append("--search")
        return argv, project, environment
    method = args.method or ("QDEvolve" if args.suite == "cooperation" else "QDCoevolve")
    output = (args.output or ROOT / "outputs" / args.suite / (args.task or "default") /
              method / args.variant / f"seed{args.seed}").expanduser().resolve()
    if args.seed < 0:
        raise ValueError("Seed must be nonnegative")
    if args.team_steps is not None and args.team_steps < 1:
        raise ValueError("Team steps must be positive")
    common = ["--seed", str(args.seed), "--output", str(output), "--api-base", args.api_base]
    if args.suite == "pursuit_escape":
        if args.task not in (None, "pursuit_escape"):
            raise ValueError("Unified pursuit_escape is one game with two controlled roles")
        if args.variant != "full" and method != "QDCoevolve":
            raise ValueError("Pursuit component comparisons require QDCoevolve")
        if args.variant == "no_both":
            raise ValueError("The pursuit paper ablates ranking, Pilot and history separately")
        native = PURSUIT_METHODS[method] if args.variant == "full" else PURSUIT_VARIANTS[args.variant]
        argv = [python, str(project / "run.py"), "train", "--method", native] + common
        if args.team_steps is not None:
            argv += ["--marl-steps", str(args.team_steps)]
        argv += ["--device", args.device]
    else:
        if args.suite == "cooperation":
            if method not in ("QDEvolve", "AdaEvolve", "OpenEvolve", "ShinkaEvolve"):
                raise ValueError("The cooperative paper compares four program-evolution methods")
            if args.task not in COOP_TASKS:
                raise ValueError("Cooperation requires one of the ten --task names")
            if args.variant == "no_history":
                raise ValueError("Cooperation has no opponent curriculum")
        elif args.task not in (None, "ctf", "mctf"):
            raise ValueError("The MCTF domain contains the paper's3v3 task")
        if args.suite == "mctf" and args.variant == "no_both":
            raise ValueError("The MCTF paper ablates ranking, Pilot and history separately")
        argv = [python, str(project / "paper.py"), "run", "--method", method,
                "--variant", args.variant] + common
        if args.suite == "cooperation":
            argv += ["--task", args.task]
        else:
            argv += ["--device", args.device]
            if args.team_steps is not None:
                argv += ["--team-steps", str(args.team_steps)]
    if args.embedding_path:
        argv += ["--embedding-path", str(args.embedding_path.expanduser().resolve())]
    if args.resume:
        argv.append("--resume")
    if args.smoke:
        argv.append("--smoke")
        if args.suite != "mctf" and method not in {"IPPO", "MAPPO", "VDN", "QMIX"}:
            argv.append("--mock-llm")
    return argv, project, environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    for name in ("run", "check"):
        p = sub.add_parser(name)
        p.add_argument("--suite", "--environment", choices=DOMAINS, required=True)
        p.add_argument("--python", help="Compatible interpreter; overrides the setup.sh cache environment")
        p.add_argument("--dry-run", action="store_true")
        if name == "check":
            p.add_argument("--search", action="store_true", help="Include temporary offline mock searches")
        else:
            p.add_argument("--method", choices=METHODS)
            p.add_argument("--task")
            p.add_argument("--variant", choices=("full", "no_mpe", "no_pilot", "no_both", "no_history"), default="full")
            p.add_argument("--seed", type=int, default=42,
                           help="Implementation default; the paper does not specify random seed values")
            p.add_argument("--output", type=Path)
            p.add_argument("--api-base", default=os.environ.get("QDEVOLVE_API_BASE", "http://127.0.0.1:8001/v1"))
            p.add_argument("--embedding-path", type=Path)
            p.add_argument("--team-steps", type=int)
            p.add_argument("--device", default="cpu")
            p.add_argument("--resume", action="store_true")
            p.add_argument("--smoke", action="store_true", help="Offline diagnostic; never a paper experiment")
    args = parser.parse_args()
    if args.command == "list":
        print(json.dumps(dict(suites=DOMAINS, cooperative_tasks=COOP_TASKS,
                              generator="Qwen3.6-27B", proposal_slots=100, pilot=30, refine=70,
                              paper_sha256="5c2a28549c1a73fbb17a96608f88fa76b516be3293ed5dafdded015d676e8aba"), indent=2))
        return
    try:
        argv, project, environment = command(args)
    except (ValueError, KeyError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps(dict(cwd=str(project), argv=argv, shell=shlex.join(argv),
                              pythonpath=environment["PYTHONPATH"], creates_results=False), indent=2))
        return
    if not Path(argv[0]).is_file():
        parser.error(f"Interpreter not found: {argv[0]}. Run setup.sh or pass --python.")
    raise SystemExit(subprocess.call(argv, cwd=project, env=environment))


if __name__ == "__main__":
    main()

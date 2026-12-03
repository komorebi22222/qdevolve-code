#!/usr/bin/env python3
"""Single-environment training and MCTF-compatible held-out panels."""
import argparse
import asyncio
from dataclasses import asdict
import json
import os
from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parent
MAIN_METHODS = ("coevolve", "ada", "openevolve", "shinkaevolve", "ippo", "mappo", "vdn", "qmix")
ABLATIONS = ("qd_full", "qd_success_only", "qd_no_pilot", "qd_no_curriculum")
METHODS = MAIN_METHODS + ("coevolve_fixed",) + ABLATIONS


def train(args):
    from vmas_suite import TASK_NAME
    from vmas_suite.environment import task_config
    from vmas_suite.storage import source_hash
    task_config()
    output = args.output.resolve()
    if output.exists() and not args.resume:
        raise ValueError("Existing run requires --resume; use a new output for a new protocol")
    if args.resume and not (output/"manifest.json").is_file():
        raise ValueError("No run manifest to resume")
    os.environ["PURSUIT_API_BASE"] = args.api_base
    if args.validation_scenes:
        os.environ["QDEVOLVE_PURSUIT_VALIDATION_SEEDS"] = ",".join(map(str,args.validation_scenes))
    source = source_hash()
    if args.method in ("openevolve", "shinkaevolve"):
        from vmas_suite.upstream import run_pair
        run_pair(args.method, args.seed, output, source, smoke=args.smoke, mock=args.mock_llm,
                 api_base=args.api_base, embedding_path=args.embedding_path)
    elif args.method in ("coevolve", "coevolve_fixed", "ada") + ABLATIONS:
        if args.method in ABLATIONS:
            from vmas_suite.ablation_experiments import evolve_pair
        else:
            from vmas_suite.experiments import evolve_pair
        if args.mock_llm:
            if not args.smoke:
                raise ValueError("--mock-llm requires --smoke")
            from unittest.mock import patch
            from skydiscover.llm.base import LLMResponse
            ordinal = [0]
            async def mock(*a, **kw):
                ordinal[0] += 1
                code = (ROOT/"vmas_suite/initial_program.py").read_text()
                code = code.replace(".65*delta", f"{.5+.01*ordinal[0]}*delta")
                return LLMResponse(text="```python\n"+code+"\n```")
            with patch("skydiscover.llm.llm_pool.LLMPool.generate", mock):
                extra=dict(mock=True) if args.method in ABLATIONS else {}
                asyncio.run(evolve_pair(args.method, TASK_NAME, args.seed, output, source, True, **extra))
        else:
            asyncio.run(evolve_pair(args.method, TASK_NAME, args.seed, output, source, args.smoke))
    else:
        if args.mock_llm:
            raise ValueError("MARL does not call an LLM")
        from vmas_suite.marl import train_pair
        train_pair(args.method, TASK_NAME, args.seed, output, source,
                   steps=256 if args.smoke else args.marl_steps,
                   batch_size=args.batch_size, device=args.device, smoke=args.smoke)


def plan(args):
    from vmas_suite import VERSION
    from vmas_suite.environment import task_config
    from vmas_suite.storage import atomic, runtime_versions, source_hash
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Duplicate training seed")
    jobs, runs = [], []
    for seed in args.seeds:
        for method in MAIN_METHODS:
            output = (args.results_root/method/f"seed{seed}").resolve()
            argv = ["bash", str(ROOT/"run.sh"), "train", "--method", method,
                    "--seed", str(seed), "--output", str(output), "--api-base", args.api_base]
            jobs.append(dict(method=method, seed=seed, argv=argv, command=shlex.join(argv)))
            runs.append(dict(method=method, seed=seed, run=str(output)))
    runs_file = args.output.with_name(args.output.stem+"_runs.json")
    if args.output.exists() or runs_file.exists():
        raise ValueError("Plan already exists; choose a new filename")
    atomic(args.output, dict(version=VERSION, task=asdict(task_config()), source_hash=source_hash(),
                            runtime=runtime_versions(), jobs=jobs, launched=False))
    atomic(runs_file, dict(runs=runs))
    print(json.dumps(dict(jobs=len(jobs), plan=str(args.output), selected_runs=str(runs_file),
                          launched=False), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("train")
    t.add_argument("--method", choices=METHODS, required=True)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--output", type=Path, required=True)
    t.add_argument("--api-base", default="http://127.0.0.1:8001/v1")
    t.add_argument("--marl-steps", type=int, default=5_000_000)
    t.add_argument("--batch-size", type=int, default=32)
    t.add_argument("--embedding-path", default=os.environ.get("QDEVOLVE_EMBEDDING_MODEL", str(Path.home()/".cache/qdevolve/all-MiniLM-L6-v2")))
    t.add_argument("--validation-scenes", type=int, nargs="+", help="Override implementation-default validation scene IDs; four games per role per scene")
    t.add_argument("--device", default="cpu")
    t.add_argument("--resume", action="store_true")
    t.add_argument("--smoke", action="store_true")
    t.add_argument("--mock-llm", action="store_true")
    p = sub.add_parser("plan")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--results-root", type=Path, default=ROOT/"outputs/formal")
    p.add_argument("--api-base", default="http://127.0.0.1:8001/v1")
    p.add_argument("--output", type=Path, required=True)
    sub.add_parser("check")
    sub.add_parser("test")
    args = parser.parse_args()
    try:
        import torch
        torch.set_num_threads(1)
        if getattr(args, "seed", 0) < 0 or any(s < 0 for s in getattr(args, "seeds", [])):
            raise ValueError("Training seed must be nonnegative")
        if args.command == "train":
            if args.marl_steps < 1 or args.batch_size < 1:
                raise ValueError("Training steps and batch size must be positive")
            train(args)
        elif args.command == "plan":
            plan(args)
        elif args.command == "check":
            from vmas_suite import VERSION
            from vmas_suite.environment import task_config
            from vmas_suite.storage import runtime_versions, source_hash
            print(json.dumps(dict(version=VERSION, task=asdict(task_config()),
                                  runtime=runtime_versions(), source_hash=source_hash()), indent=2))
        else:
            import unittest
            suite = unittest.defaultTestLoader.discover(str(ROOT/"tests"))
            result = unittest.TextTestRunner(verbosity=2).run(suite)
            raise SystemExit(not result.wasSuccessful())
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

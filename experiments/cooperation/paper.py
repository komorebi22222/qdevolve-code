#!/usr/bin/env python3
"""Run the paper's ten cooperative tasks without importing other task engines."""
import argparse
import asyncio
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent
TASKS = ("aggregation", "flocking", "shaping", "encircling", "crossing",
         "coverage", "exploration", "pursuing", "bridging", "clustering")
METHODS = ("QDEvolve", "AdaEvolve", "OpenEvolve", "ShinkaEvolve")
VARIANTS = {"full": "qd_full", "no_mpe": "qd_success_only", "no_pilot": "qd_no_pilot",
            "no_both": "qd_success_only_no_pilot"}


def options(args):
    no_pilot = args.variant in {"no_pilot", "no_both"}
    if args.variant != "full" and args.method != "QDEvolve":
        raise ValueError("Component ablations apply to QDEvolve")
    if args.mock_llm and not args.smoke:
        raise ValueError("--mock-llm requires --smoke")
    total = args.iterations if args.iterations is not None else (4 if args.smoke else 100)
    pilot = args.pilot if args.pilot is not None else (0 if no_pilot else 3 if args.smoke else 30)
    if args.method != "QDEvolve":
        pilot = 0
    if not args.smoke and (total != 100 or (args.method == "QDEvolve" and pilot != (0 if no_pilot else 30))):
        raise ValueError("The paper uses100 slots:30 Pilot +70 Refine, or0 +100 without Pilot")
    if args.seed < 0 or total < 1:
        raise ValueError("Seed must be nonnegative and budget must be positive")
    if args.method == "QDEvolve" and ((no_pilot and pilot != 0) or (not no_pilot and not 2 <= pilot < total)):
        raise ValueError("Pilot must be0 when disabled; otherwise2 <= pilot < total")
    method = "adaptive_hqd" if args.method == "QDEvolve" else "ada"
    if args.method == "QDEvolve" and args.variant != "full":
        method = VARIANTS[args.variant]
    return SimpleNamespace(output=args.output.resolve(), task=args.task, method=method, model="qwen",
                           seed=args.seed, total=total, pilot=pilot, smoke=args.smoke, resume=args.resume,
                           optimized=args.method == "QDEvolve", ablation=args.variant != "full",
                           skip_test=False, api_base=args.api_base)


async def run_local(opt, mock=False):
    from coopbench.run import run
    if not mock:
        return await run(opt)
    from skydiscover.llm.base import LLMResponse
    source = (ROOT / "coopbench/initial_program.py").read_text()
    ordinal = [0]
    async def generate(*args, **kwargs):
        ordinal[0] += 1
        child = source.replace("actions = -1.5 * v", f"actions = -{.10 + .03 * ordinal[0]:.4f} * p - 1.5 * v")
        return LLMResponse(text="```python\n" + child + "\n```")
    with patch("skydiscover.llm.llm_pool.LLMPool.generate", side_effect=generate):
        await run(opt)


def check(search=False):
    import numpy as np
    import torch
    import skydiscover
    from skydiscover.config import Config
    from coopbench.environment import CoopEnv
    from coopbench.spec import Settings, SPLITS
    from coopbench.configuration import configuration
    from coopbench.optimization import configure
    from coopbench.ablation import configure as ablation_configure
    from coopbench.storage import source_hash
    torch.set_num_threads(1)
    if not Path(skydiscover.__file__).resolve().is_relative_to(ROOT):
        raise RuntimeError("A foreign engine was imported")
    assert [len(SPLITS[k]) for k in ("train", "validation", "test")] == [8, 32, 200]
    assert not any(set(SPLITS[a]) & set(SPLITS[b]) for a, b in
                   (("train", "validation"), ("train", "test"), ("validation", "test")))
    with tempfile.TemporaryDirectory(prefix="qdevolve-paper-coop-") as tmp:
        temporary = Path(tmp)
        for task in TASKS:
            env = CoopEnv(Settings(task), 9000)
            try:
                assert env.observation.shape == (10, 61)
                obs, _, _, _ = env.step(np.zeros((10, 2)))
                assert np.isfinite(obs).all()
            finally:
                env.close()
            raw = configure("adaptive_hqd", "qwen", 42, temporary, source_hash(), task=task, total=100, pilot=30)
            Config.from_dict(deepcopy(raw))
        Config.from_dict(configuration("ada", "qwen", 42, temporary, source_hash(), task="aggregation"))
        for variant, method in VARIANTS.items():
            raw = ablation_configure(method, "qwen", 42, temporary, source_hash(), task="aggregation",
                                     pilot=0 if variant in {"no_pilot", "no_both"} else 30)
            Config.from_dict(deepcopy(raw))
        if search:
            for variant in VARIANTS:
                args = SimpleNamespace(method="QDEvolve", variant=variant, task="aggregation", seed=42,
                                       iterations=4, pilot=None, smoke=True, resume=False, mock_llm=True,
                                       api_base="http://127.0.0.1:1/v1", output=temporary / variant)
                asyncio.run(run_local(options(args), mock=True))
            args.method, args.variant, args.output = "AdaEvolve", "full", temporary / "ada"
            asyncio.run(run_local(options(args), mock=True))
    print(json.dumps(dict(status="passed", offline=True, tasks=list(TASKS), agents=10,
                          observation=[10, 61], horizon=300, proposal_slots=100, pilot_slots=30,
                          panels={k: len(v) for k, v in SPLITS.items()}, mock_search_checked=search), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("check")
    p.add_argument("--search", action="store_true", help="Also run local mocked QD/Ada pipelines in temporary directories")
    p = sub.add_parser("run")
    p.add_argument("--method", choices=METHODS, default="QDEvolve")
    p.add_argument("--variant", choices=VARIANTS, default="full")
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--iterations", type=int)
    p.add_argument("--pilot", type=int)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--api-base", default="http://127.0.0.1:8001/v1")
    p.add_argument("--embedding-path", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--mock-llm", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.command == "check":
        return check(args.search)
    try:
        opt = options(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps(dict(method=args.method, variant=args.variant, task=args.task, seed=args.seed,
                              model="qwen3.6-27b", temperature=.7, top_p=.95, max_tokens=16000,
                              total=opt.total, pilot=opt.pilot, refine=opt.total-opt.pilot,
                              agents=10, observation=[10,61], horizon=300 if not args.smoke else 20,
                              training_scenes=8 if not args.smoke else 1,
                              validation_scenes=32 if not args.smoke else 1,
                              test_scenes=200 if not args.smoke else 1,
                              validation_finalists=5, output=str(opt.output), launched=False), indent=2))
        return
    if args.method in {"QDEvolve", "AdaEvolve"}:
        return asyncio.run(run_local(opt, args.mock_llm))
    from baselines.protocol import prepare
    from baselines.cli import execute
    algorithm = "openevolve" if args.method == "OpenEvolve" else "shinkaevolve"
    manifest = opt.output / "manifest.json" if args.resume else prepare(
        opt.output, algorithm, "coop/" + args.task, seed=args.seed, iterations=opt.total,
        smoke=args.smoke, api_base=args.api_base, embedding_path=args.embedding_path, mock=args.mock_llm)
    print(json.dumps(execute(manifest, resume=args.resume, mock=args.mock_llm), indent=2))


if __name__ == "__main__":
    main()

"""CPU-only diagnostic runs; optional offline native-search integration test."""
import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
import time
from unittest.mock import patch
import torch

from coopbench import ROOT, VERSION
from coopbench.evaluator import evaluate_source
from coopbench.spec import TASKS, Settings
from coopbench.storage import atomic, source_hash


def rollouts(args):
    torch.set_num_threads(1)
    report = dict(version=VERSION, source_hash=source_hash(), diagnostic_only=True, results=[])
    for task in TASKS:
        for policy_name in ("noop", "initial", "reference"):
            source = ("import numpy as np\ndef compute_velocities(observation, step_idx, config):\n    return np.zeros((10,2))\n"
                      if policy_name == "noop" else (ROOT / f"coopbench/{policy_name}_program.py").read_text())
            settings = Settings(task, horizon=args.steps, hold_steps=min(20, args.steps))
            result = evaluate_source(source, settings, args.seeds)
            report["results"].append(dict(task=task, policy=policy_name, settings=asdict(settings), **result))
            atomic(args.output / "rollouts.json", report)
            print(f"{task:12s} {policy_name:9s} success={result['metrics']['success_rate']:.2f} "
                  f"quality={result['metrics']['mean_quality']:.3f} sec={result['cost']['seconds']:.1f}", flush=True)
    return report


async def search(args):
    from skydiscover.llm.base import LLMResponse
    from coopbench.run import run
    from coopbench.configuration import METHODS
    source = (ROOT / "coopbench/initial_program.py").read_text()
    count = 0
    async def fake_generate(*positional, **kwargs):
        nonlocal count
        count += 1
        variant = source.replace("actions = -1.5 * v", f"actions = -{.15 + .13 * count:.4f} * p - 1.5 * v")
        return LLMResponse(text="```python\n" + variant + "\n```")
    for method in METHODS:
        options = SimpleNamespace(output=args.output / method, task="aggregation", method=method,
                                  model="qwen", seed=42, total=4, pilot=3, smoke=True, resume=False,
                                  api_base="http://127.0.0.1:1/v1")
        with patch("skydiscover.llm.llm_pool.LLMPool.generate", side_effect=fake_generate):
            await run(options)
    atomic(args.output / "offline_search.json", dict(offline=True, llm_calls=count, methods=list(METHODS)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[9000])
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/diagnostics")
    parser.add_argument("--search", action="store_true")
    args = parser.parse_args()
    if args.search:
        asyncio.run(search(args))
    else:
        rollouts(args)


if __name__ == "__main__":
    main()

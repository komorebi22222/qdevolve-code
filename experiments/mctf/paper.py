#!/usr/bin/env python3
"""Paper configuration entry point for MCTF; generated data go to --output."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
METHODS = ("QDCoevolve", "QDEvolve", "AdaEvolve", "OpenEvolve", "ShinkaEvolve",
           "IPPO", "MAPPO", "VDN", "QMIX")
VARIANTS = {"full": "coevolve", "no_mpe": "qd_success_only",
            "no_pilot": "qd_no_pilot", "no_history": "qd_no_curriculum"}


def commands(args):
    output = args.output.resolve()
    base = [sys.executable]
    if args.method in {"QDCoevolve", "QDEvolve", "AdaEvolve"}:
        if args.variant != "full" and args.method != "QDCoevolve":
            raise ValueError("MCTF component comparisons require QDCoevolve")
        method = VARIANTS[args.variant] if args.method == "QDCoevolve" else {
            "QDEvolve": "adaptive_hqd", "AdaEvolve": "ada"}[args.method]
        command = base + ["-m", "suite.run", "--algorithm", method, "--model", "qwen",
                          "--seed", str(args.seed), "--output-dir", str(output),
                          "--api-base", args.api_base]
        if args.resume:
            command.append("--resume")
        else:
            command += ["--iterations", "100", "--pilot", "30"]
        if args.smoke:
            command.append("--smoke")
        result = [command]
    elif args.method in {"OpenEvolve", "ShinkaEvolve"}:
        if args.variant != "full":
            raise ValueError("Component variants apply to QDCoevolve")
        if args.resume:
            command = base + ["-m", "native_baselines", "resume", str(output)]
        else:
            command = base + ["-m", "native_baselines", "run", "--algorithm", args.method.lower(),
                              "--seed", str(args.seed), "--output", str(output),
                              "--api-base", args.api_base, "--model-name", args.model_name]
            if args.embedding_path:
                command += ["--embedding-path", args.embedding_path]
        if args.smoke:
            raise ValueError("Use native_baselines offline checks; no synthetic upstream production run")
        return [command]
    else:
        if args.variant != "full" or args.resume or args.smoke:
            raise ValueError("MARL uses its native trainer for resume and smoke settings")
        config = ROOT / "benchmarks/multi_agent/pyquaticus/ctf/marl/config_improved.yaml"
        command = base + ["-m", "benchmarks.multi_agent.pyquaticus.ctf.marl.train",
                          "--algorithm", args.method.lower(), "--config", str(config),
                          "--seed", str(args.seed), "--output-dir", str(output),
                          "--total-env-steps", str(args.team_steps), "--device", args.device]
        result = [command]
    if not args.skip_selection:
        select = base + ["-m", "suite.panel", "select", "--run", str(output),
                         "--method", args.method, "--workers", str(args.workers)]
        if args.variant == "no_mpe":
            select.append("--success-only")
        if args.smoke:
            select.append("--smoke")
        result.append(select)
    return result


def check(search=False):
    import tempfile
    from controlled_coevo.protocol import INITIAL, officials
    from suite.configuration import configuration
    from suite.panel import game_config
    from benchmarks.multi_agent.pyquaticus.ctf import evaluator
    for method in ("coevolve", "ada", "qd_full", "qd_success_only", "qd_no_pilot", "qd_no_curriculum"):
        raw = configuration(method, "qwen", 42, Path(tempfile.gettempdir()) / "unused_qdevolve_check")
        assert raw["max_iterations"] == 100
        assert raw["num_eval_episodes"] == 1
        assert raw["llm"]["temperature"] == .7 and raw["llm"]["top_p"] == .95
        if method not in {"ada", "qd_no_pilot"}:
            assert raw["search"]["database"]["behavior_descriptor_pilot_size"] == 31
    cfg = game_config(smoke=True)
    actor = evaluator._PolicyAdapter(str(INITIAL), canonical_blue_frame=True)
    row = evaluator._simulate(blue_policy=actor, red_policy=None,
                              red_policy_spec=officials(cfg)[0], config=cfg, seed=1,
                              evaluated_role="blue")
    assert 0 < row["steps_run"] <= 20
    print("MCTF: paper configurations and headless initial-policy rollout passed")
    if search:
        with tempfile.TemporaryDirectory(prefix="qdevolve-mctf-search-") as temporary:
            command = [sys.executable, "-m", "suite.run", "--algorithm", "qd_full",
                       "--model", "qwen", "--seed", "42", "--output-dir", temporary + "/run", "--smoke"]
            subprocess.run(command, cwd=ROOT, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("check")
    c.add_argument("--search", action="store_true")
    c = sub.add_parser("run")
    c.add_argument("--method", choices=METHODS, required=True)
    c.add_argument("--variant", choices=VARIANTS, default="full")
    c.add_argument("--seed", type=int, default=42)
    c.add_argument("--output", type=Path, required=True)
    c.add_argument("--api-base", default=os.environ.get("QDEVOLVE_API_BASE", "http://127.0.0.1:8001/v1"))
    c.add_argument("--model-name", default=os.environ.get("QDEVOLVE_MODEL_NAME", "qwen3.6-27b"))
    c.add_argument("--embedding-path", default=os.environ.get("QDEVOLVE_EMBEDDING_PATH"))
    c.add_argument("--team-steps", type=int, default=200000,
                   help="MCTF implementation default; the paper does not specify this budget")
    c.add_argument("--device", default="cpu")
    c.add_argument("--workers", type=int, default=4)
    c.add_argument("--skip-selection", action="store_true")
    c.add_argument("--resume", action="store_true")
    c.add_argument("--smoke", action="store_true")
    c.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.command == "check":
        check(args.search)
        return
    if args.seed < 0 or args.team_steps < 1:
        p.error("Seed must be nonnegative and team steps positive")
    os.environ["QDEVOLVE_MODEL_NAME"] = args.model_name
    try:
        plan = commands(args)
    except ValueError as exc:
        p.error(str(exc))
    if args.dry_run:
        print(json.dumps(dict(cwd=str(ROOT), commands=plan, results_created=False), indent=2))
        return
    for command in plan:
        subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()

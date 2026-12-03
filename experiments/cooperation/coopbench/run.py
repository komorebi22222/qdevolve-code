"""Plan, run, resume, and evaluate a reproducible evolutionary experiment."""
import argparse
import asyncio
from copy import deepcopy
from dataclasses import asdict
from importlib.metadata import version
import json
from pathlib import Path
import random
import time
import numpy as np
import torch

from coopbench import ROOT, VERSION
from coopbench.configuration import DEFAULT_METHODS, DEFAULT_PILOT, DEFAULT_TOTAL, METHODS, configuration
from coopbench.evaluator import isolated_evaluate
from coopbench.spec import SPLITS, TASKS, Settings
from coopbench.storage import append, atomic, digest, seal_checkpoint, source_hash, valid_checkpoint


def selection_key(result):
    m = result["metrics"]
    return tuple(m[k] for k in ("success_count", "worst_quality_bin", "mean_quality_bin", "safety_bin"))


def seal_manifest(raw, args, source):
    return dict(version=VERSION, source_hash=source, method=args.method, model=args.model,
                seed=args.seed, config=raw, initial_hash=digest((ROOT / "coopbench/initial_program.py").read_text()),
                packages={p: version(p) for p in ("vmas", "torch", "numpy", "scipy", "openai", "PyYAML")},
                splits={k: list(v) for k, v in SPLITS.items()},
                total_proposal_slots=args.total, pilot_proposal_slots=raw["coopbench"]["pilot"],
                generation_attempts_per_slot=3, extra_costs="Ada paradigm calls; final common validation/test",
                evaluation_budget="same eight training scenes per valid proposal; no descriptor-only extra games",
                selector="best of five unique training finalists on validation; test winner once",
                smoke=args.smoke,
                development_validation_only=bool(getattr(args, "skip_test", False)))


async def run(args):
    from skydiscover.config import Config
    from skydiscover.runner import Runner
    from coopbench.controllers import register
    output = args.output.resolve()
    fingerprint = source_hash()
    configure = configuration
    if getattr(args, "optimized", False):
        from coopbench.optimization import configure
    if getattr(args, "ablation", False):
        from coopbench.ablation import configure
    raw = configure(args.method, args.model, args.seed, output, fingerprint, task=args.task,
                        total=args.total, pilot=args.pilot, smoke=args.smoke, api_base=args.api_base)
    manifest = seal_manifest(raw, args, fingerprint)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous != manifest:
            raise RuntimeError("Protocol/source differs from this run; choose a new output directory")
        if not args.resume:
            raise RuntimeError("Run already exists; use --resume or a new output directory")
    elif args.resume:
        raise RuntimeError("Cannot resume without an existing manifest")
    else:
        output.mkdir(parents=True, exist_ok=False)
        atomic(manifest_path, manifest)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    register()
    if getattr(args, "optimized", False):
        from coopbench.optimization import register as register_optimized
        register_optimized()
    if getattr(args, "ablation", False):
        from coopbench.ablation import register as register_ablation
        register_ablation()
    runner = Runner(str(ROOT / "coopbench/evaluator.py"), str(ROOT / "coopbench/initial_program.py"),
                    config=Config.from_dict(deepcopy(raw)), output_dir=str(output))
    checkpoint = None
    completed = 0
    if args.resume:
        candidates = sorted((p for p in (output / "checkpoints").glob("checkpoint_*")
                             if valid_checkpoint(p, fingerprint)), key=lambda p: int(p.name.split("_")[-1]))
        if not candidates and (output / "progress.jsonl").exists():
            raise RuntimeError("Progress exists but no valid checkpoint; inspect before resuming")
        if candidates:
            checkpoint = str(candidates[-1])
            completed = int(candidates[-1].name.split("_")[-1])
            rng = Path(checkpoint) / "coop_rng.pt"
            if rng.exists():
                state = torch.load(rng, weights_only=False)
                random.setstate(state["random"])
                np.random.set_state(state["numpy"])
                torch.set_rng_state(state["torch"])
    native_checkpoint = runner._save_checkpoint
    def save(iteration):
        native_checkpoint(iteration)
        path = output / "checkpoints" / f"checkpoint_{iteration}"
        torch.save(dict(random=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state()), path / "coop_rng.pt")
        seal_checkpoint(path, fingerprint, iteration)
    runner._save_checkpoint = save
    if completed >= args.total:
        runner._load_checkpoint(checkpoint)
    else:
        await runner.run(iterations=args.total - completed, checkpoint_path=checkpoint)
        status = json.loads((output / "status.json").read_text())
        if status["iteration"] != args.total:
            raise RuntimeError("Search stopped early; resume its latest checkpoint")
    if getattr(args, "optimized", False):
        programs = sorted(runner.database.programs.values(),
                          key=lambda p: (tuple(-v for v in runner.database._quality_key(p)[:-1]), digest(p.solution)))
    else:
        programs = sorted(runner.database.programs.values(), key=lambda p: (-p.metrics["combined_score"], digest(p.solution)))
    finalists, seen = [], set()
    for p in programs:
        signature = digest(p.solution)
        if signature not in seen:
            finalists.append(p)
            seen.add(signature)
        if len(finalists) == 5:
            break
    if not finalists:
        raise RuntimeError("No valid finalists")
    settings = Settings(**raw["coopbench"]["settings"])
    evaluated, invalid = [], []
    for p in finalists:
        signature = digest(p.solution)
        policy_path = output / "finalists" / (signature + ".py")
        policy_path.parent.mkdir(exist_ok=True)
        policy_path.write_text(p.solution)
        result_path = output / "validation" / (signature + ".json")
        result = evaluate_once(p.solution, settings, SPLITS["validation"][:1] if args.smoke else SPLITS["validation"], result_path,
                               allow_candidate_failure=getattr(args, "optimized", False))
        if result["metrics"].get("validity") != 1:
            invalid.append(dict(hash=signature, error=result["metrics"].get("error")))
        else:
            evaluated.append((p, result))
    atomic(output / "validation_status.json", dict(valid=len(evaluated), invalid=invalid, attempted=len(finalists)))
    if not evaluated:
        raise RuntimeError("Every training-selected finalist failed validation; no policy selected")
    validation_key = selection_key
    if getattr(args, "ablation", False):
        from coopbench.ablation import selection_key as ablation_selection_key
        validation_key = lambda result: ablation_selection_key(result, args.method)
    winner, validation = min(evaluated, key=lambda item: (tuple(-v for v in validation_key(item[1])), digest(item[0].solution)))
    selected = output / "selected_program.py"
    selected.write_text(winner.solution)
    if getattr(args, "skip_test", False):
        atomic(output / "development_result.json", dict(manifest_hash=digest(manifest),
               selected_hash=digest(winner.solution), selected_iteration=winner.iteration_found,
               validation=validation["metrics"], finalists=len(finalists), valid_finalists=len(evaluated),
               algorithm=args.method, task=args.task, model=args.model, seed=args.seed,
               smoke=args.smoke, completed=args.total,
               optimization=raw["coopbench"].get("optimization"), validation_invalid=invalid,
               test_not_run=True))
        print(json.dumps(dict(output=str(output), validation=validation["metrics"], test="NOT RUN"), indent=2))
        return
    test = evaluate_once(winner.solution, settings, SPLITS["test"][:1] if args.smoke else SPLITS["test"], output / "test.json",
                         allow_candidate_failure=getattr(args, "optimized", False))
    all_stats = runner.database.get_statistics()
    stats = {key: all_stats[key] for key in ("multiagent_qd", "hqd", "adaptive_hqd") if key in all_stats}
    stats["retained_programs"] = len(runner.database.programs)
    result_metadata = {}
    if getattr(args, "ablation", False):
        result_metadata = dict(variant=args.method, ablation=raw["coopbench"]["ablation"])
    atomic(output / "result.json", dict(manifest_hash=digest(manifest), selected_hash=digest(winner.solution),
           selected_iteration=winner.iteration_found, validation=validation["metrics"], test=test["metrics"],
           finalists=len(finalists), algorithm=args.method, task=args.task, model=args.model, seed=args.seed,
           smoke=args.smoke, completed=args.total, statistics=stats,
           optimization=raw["coopbench"].get("optimization"), validation_invalid=invalid,
           final_valid=test["metrics"].get("validity") == 1, **result_metadata))
    print(json.dumps(dict(output=str(output), test=test["metrics"]), indent=2))


def evaluate_once(source, settings, seeds, path, allow_candidate_failure=False):
    signature = digest(dict(source=source, settings=asdict(settings), seeds=list(seeds), engine=source_hash()))
    if path.exists():
        data = json.loads(path.read_text())
        if data["signature"] != signature:
            raise RuntimeError("Saved evaluation belongs to a different protocol or policy")
        return data["result"]
    started = time.monotonic()
    result = isolated_evaluate(source, settings, seeds, timeout=max(600, 30 * len(seeds)))
    if result["metrics"].get("error"):
        error = result["metrics"]["error"]
        # Candidate exceptions may disqualify a finalist; infrastructure failures stop.
        trace = result.get("failure", {}).get("traceback", "")
        candidate_error = '<candidate>' in trace or ("coopbench/policy.py" in trace and "ValueError:" in error)
        candidate_error |= "Policy must return finite actions" in error
        candidate_error &= error.startswith(("ValueError:", "IndexError:", "KeyError:", "TypeError:",
                                             "ZeroDivisionError:", "FloatingPointError:", "OverflowError:",
                                             "NameError:", "AttributeError:", "UnboundLocalError:"))
        if not allow_candidate_failure or not candidate_error:
            raise RuntimeError(error)
    atomic(path, dict(signature=signature, result=result))
    append(path.parent / "costs.jsonl", dict(path=str(path), wall_seconds=time.monotonic() - started,
           error=result["metrics"].get("error"), **result.get("cost", {})))
    return result


def plan(args):
    fingerprint = source_hash()
    jobs = []
    for task in TASKS:
        for model in args.models:
            for method in args.methods:
                for seed in args.seeds:
                    output = args.output.resolve() / model / task / method / f"seed{seed}"
                    raw = configuration(method, model, seed, output, fingerprint, task=task,
                                        total=args.total, pilot=args.pilot)
                    jobs.append(dict(task=task, model=model, method=method, seed=seed,
                                     total=args.total, pilot=raw["coopbench"]["pilot"],
                                     formal=args.total - raw["coopbench"]["pilot"],
                                     output=str(output), config=raw,
                                     argv=[str(ROOT / ".venv/bin/python"), "-m", "coopbench.run", "run",
                                           "--task", task, "--method", method, "--model", model,
                                           "--seed", str(seed), "--total", str(args.total),
                                           "--pilot", str(args.pilot), "--output", str(output)]))
    atomic(args.output / "plan.json", dict(version=VERSION, source_hash=fingerprint,
           methods=list(args.methods), total_proposal_slots=args.total,
           models=list(args.models), seeds=list(args.seeds), jobs=jobs))
    print(f"Wrote {len(jobs)} jobs to {args.output / 'plan.json'}; no jobs launched")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(DEFAULT_METHODS))
    p.add_argument("--models", nargs="+", choices=["oss", "qwen"], default=["qwen"])
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--total", type=int, default=DEFAULT_TOTAL)
    p.add_argument("--pilot", type=int, default=DEFAULT_PILOT)
    p.add_argument("--output", type=Path, default=ROOT / "outputs/plan_seed42")
    p = sub.add_parser("run")
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--model", choices=["oss", "qwen"], default="qwen")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--total", type=int, default=DEFAULT_TOTAL)
    p.add_argument("--pilot", type=int, default=DEFAULT_PILOT)
    p.add_argument("--api-base", default="http://127.0.0.1:8001/v1")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--optimized", action="store_true", help="Use the isolated cooperative QD optimization profile")
    p.add_argument("--skip-test", action="store_true", help="Development run: validate finalists but never evaluate test")
    p.add_argument("--smoke", action="store_true", help="Short physics episodes; still calls the real configured LLM")
    p = sub.add_parser("evaluate")
    p.add_argument("--task", choices=TASKS, required=True)
    p.add_argument("--program", type=Path, default=ROOT / "coopbench/initial_program.py")
    p.add_argument("--split", choices=SPLITS, default="test")
    p.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        plan(args)
    elif args.command == "evaluate":
        result = evaluate_once(args.program.read_text(), Settings(args.task), SPLITS[args.split], args.output)
        print(json.dumps(result["metrics"], indent=2))
    else:
        asyncio.run(run(args))


if __name__ == "__main__":
    main()

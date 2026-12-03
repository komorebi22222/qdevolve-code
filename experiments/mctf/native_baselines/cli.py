"""Run pinned native baselines; never open held-out test scenes here."""
import argparse
import json
import os
from pathlib import Path

from native_baselines import ROOT
from native_baselines.dependencies import installed_backend
from native_baselines.evaluation import evaluate, finalize
from native_baselines.protocol import prepare, verify
from native_baselines.storage import atomic, lock, now, read
from native_baselines.tasks import ALGORITHMS, definition


def execute(manifest_path, *, resume=False, skip_final=False):
    manifest_path = Path(manifest_path).resolve()
    output = manifest_path.parent
    with lock(output / "run.lock", blocking=False):
        manifest = verify(manifest_path)
        installed_backend(manifest["algorithm"], required=True)
        if (output / "status.json").exists() and not resume:
            raise ValueError("Run already started; use resume")
        # Both upstreams launch local workers. Give them this domain's adapter
        # package, not another experiment family's namespace.
        os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "pyquaticus")])
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[key] = "1"
        atomic(output / "status.json", dict(status="running", updated_at=now()))
        try:
            initial = evaluate(manifest_path, output / "initial.py")
            if initial["metrics"]["validity"] != 1:
                raise RuntimeError("Initial policy evaluation failed: " + initial["feedback"])
            if not (output / "search_complete.json").exists():
                from native_baselines.gateway import Gateway
                from native_baselines import engines
                with Gateway(manifest_path, embedding=manifest["algorithm"] == "shinkaevolve") as gateway:
                    progress = getattr(engines, manifest["algorithm"])(manifest_path, gateway, resume)
                atomic(output / "search_complete.json", dict(at=now(), **progress))
            result = read(output / "search_complete.json") if skip_final else finalize(manifest_path)
            atomic(output / "status.json", dict(status="evolution_complete" if skip_final else "validation_selected",
                   final_test_opened=False, updated_at=now()))
            return result
        except BaseException as exc:
            atomic(output / "status.json", dict(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                   error=f"{type(exc).__name__}: {exc}", final_test_opened=False, updated_at=now()))
            raise


def run_arguments(parser):
    parser.add_argument("--algorithm", choices=ALGORITHMS, required=True)
    parser.add_argument("--output", "--output-dir", dest="output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--api-base", default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"))
    parser.add_argument("--model-name", default=os.environ.get("QDEVOLVE_MODEL_NAME", "qwen3.6-27b"))
    parser.add_argument("--max-tokens", type=int, default=16000)
    parser.add_argument("--embedding-path", default=os.environ.get("QDEVOLVE_EMBEDDING_PATH"))
    parser.add_argument("--finalists", type=int, default=5)
    parser.add_argument("--validation-seeds", type=int, nargs=3, default=[2000, 2001, 2002])
    parser.add_argument("--domain-python", default=os.environ.get("QDEVOLVE_MCTF_PYTHON"))
    parser.add_argument("--evaluation-timeout", type=int, default=1800)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    config = commands.add_parser("config", help="Read-only configuration and dependency check; no simulation or LLM")
    config.add_argument("--algorithm", choices=ALGORITHMS)
    for name in ("prepare", "run"):
        sub = commands.add_parser(name)
        run_arguments(sub)
        if name == "run":
            sub.add_argument("--skip-final", action="store_true", help="Defer validation selection")
    for name in ("resume", "finalize"):
        sub = commands.add_parser(name)
        sub.add_argument("run_dir", type=Path)
        if name == "resume":
            sub.add_argument("--skip-final", action="store_true")
    ev = commands.add_parser("evaluate", help="Train or validation only; test is handled by suite.panel")
    ev.add_argument("run_dir", type=Path)
    ev.add_argument("--program", type=Path, required=True)
    ev.add_argument("--split", choices=["train", "validation"], default="train")
    args = parser.parse_args()
    if args.command == "config":
        methods = [args.algorithm] if args.algorithm else ALGORITHMS
        result = dict(task=definition(), proposal_slots=100,
                      generator=dict(model="Qwen3.6-27B", temperature=.7, top_p=.95,
                                     max_tokens=16000, enable_thinking=True),
                      upstream={m: installed_backend(m) for m in methods},
                      final_test_opened=False)
    elif args.command in {"prepare", "run"}:
        path = prepare(args.output, args.algorithm, seed=args.seed, iterations=args.iterations,
                       api_base=args.api_base, model_name=args.model_name, max_tokens=args.max_tokens,
                       embedding_path=args.embedding_path, finalists=args.finalists,
                       validation_seeds=args.validation_seeds, domain_python=args.domain_python,
                       evaluation_timeout=args.evaluation_timeout)
        result = {"manifest": str(path), "final_test_opened": False}
        if args.command == "run":
            result = execute(path, skip_final=args.skip_final)
    elif args.command == "resume":
        result = execute(args.run_dir / "manifest.json", resume=True, skip_final=args.skip_final)
    elif args.command == "finalize":
        path = args.run_dir / "manifest.json"
        verify(path)
        with lock(args.run_dir / "run.lock", blocking=False):
            result = finalize(path)
            # The deferred-selection route must publish the same completion
            # state as run/resume without --skip-final. The shared final panel
            # checks this state before accepting selected.json.
            atomic(args.run_dir / "status.json", dict(status="validation_selected",
                   final_test_opened=False, updated_at=now()))
    else:
        path = args.run_dir / "manifest.json"
        verify(path)
        result = evaluate(path, args.program, args.split)["metrics"]
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

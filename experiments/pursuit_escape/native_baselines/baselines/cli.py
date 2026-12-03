"""Execute one role with pinned native search; final testing is never opened."""
import argparse
import json
import os
from pathlib import Path

from baselines.evaluation import evaluate, finalize
from baselines.gateway import Gateway
from baselines.protocol import prepare, verify
from baselines.storage import atomic, lock, now, read
from baselines.tasks import worker_env


def execute(manifest_path, *, resume=False, mock=False):
    path = Path(manifest_path).resolve()
    output = path.parent
    with lock(output / "run.lock", blocking=False):
        manifest = verify(path)
        if mock and not manifest["task"]["smoke"]:
            raise ValueError("Mock LLM is only allowed in diagnostic smoke runs")
        identity = output / "execution_mode.json"
        if identity.exists() and read(identity)["mock"] != mock:
            raise ValueError("Cannot mix mock and real generations")
        if (output / "status.json").exists() and not resume:
            raise ValueError("Run already started; resume it explicitly")
        atomic(identity, {"mock": mock})
        os.environ.update(worker_env("adversarial"))
        atomic(output / "status.json", dict(status="running", updated_at=now()))
        try:
            initial = evaluate(path, output / "initial.py")
            if initial["metrics"]["validity"] != 1:
                raise RuntimeError("Initial policy failed: " + initial["feedback"])
            if not (output / "search_complete.json").exists():
                with Gateway(path, embedding=manifest["algorithm"] == "shinkaevolve", mock=mock) as gateway:
                    from baselines import engines
                    progress = getattr(engines, manifest["algorithm"])(path, gateway, resume)
                atomic(output / "search_complete.json", dict(at=now(), **progress))
            report = finalize(path)
            atomic(output / "status.json", dict(status="complete", updated_at=now()))
            return report
        except BaseException as exc:
            atomic(output / "status.json", dict(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                   error=f"{type(exc).__name__}: {exc}", updated_at=now()))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, help="JSON job produced by vmas_suite.upstream")
    args = parser.parse_args()
    job = json.loads(args.job)
    path = Path(job["output"]) / "manifest.json"
    resume = path.exists()
    if resume:
        existing = verify(path)
        checks = {"algorithm": job["method"], "seed": job["seed"], "iterations": job["iterations"],
                  "source_hash": job["source"], "validation_finalists": job["finalists"]}
        if any(existing[key] != expected for key, expected in checks.items()):
            raise RuntimeError("Native resume request differs from its manifest")
        if (existing["task"]["config"]["role"] != job["role"] or
                existing["task"]["smoke"] != job["smoke"] or
                existing["llm"]["api_base"] != job["api_base"].rstrip("/") or
                existing["embedding_path"] != str(Path(job["embedding_path"]).resolve())):
            raise RuntimeError("Role, execution mode, API or embedding path changed")
    else:
        prepare(job["output"], job["method"], f"adversarial/pursuit_escape/{job['role']}",
                seed=job["seed"], iterations=job["iterations"], smoke=job["smoke"],
                api_base=job["api_base"], embedding_path=job["embedding_path"],
                finalists=job["finalists"], expected_source=job["source"])
    print(json.dumps(execute(path, resume=resume, mock=job["mock"]), indent=2))


if __name__ == "__main__":
    main()

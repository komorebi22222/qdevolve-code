"""Run a prepared plan with an explicit worker limit and resumable status."""
import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from coopbench import ROOT
from coopbench.storage import atomic, source_hash


def launch(plan_path, workers, model=None):
    plan = json.loads(plan_path.read_text())
    if plan["source_hash"] != source_hash():
        raise RuntimeError("Plan source differs; regenerate the plan before launch")
    if workers < 1:
        raise ValueError("workers must be positive")
    if model is None and len({j["model"] for j in plan["jobs"]}) > 1:
        raise ValueError("Select --model to match the currently deployed model server")
    jobs = [dict(job, status="pending") for job in plan["jobs"] if model is None or job["model"] == model]
    active = []
    started = time.time()
    try:
        while any(job["status"] in {"pending", "running"} for job in jobs):
            for job in jobs:
                if len(active) >= workers:
                    break
                if job["status"] != "pending":
                    continue
                output = Path(job["output"])
                if (output / "result.json").exists():
                    manifest = json.loads((output / "manifest.json").read_text())
                    if manifest["source_hash"] != plan["source_hash"] or manifest["config"] != job["config"]:
                        raise ValueError(f"Completed output belongs to a different experiment: {output}")
                    job["status"] = "complete"
                    continue
                argv = list(job["argv"])
                if (output / "manifest.json").exists():
                    argv.append("--resume")
                logdir = plan_path.parent / "logs"
                logdir.mkdir(parents=True, exist_ok=True)
                log = (logdir / ("_".join(str(job[k]) for k in ("model", "task", "method", "seed")) + ".log")).open("a")
                process = subprocess.Popen(argv, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                job.update(status="running", pid=process.pid, started=time.time(), log=str(log.name))
                active.append((process, log, job))
                print(f"Started {job['task']}/{job['method']}/seed{job['seed']} pid={process.pid}", flush=True)
            for process, log, job in list(active):
                code = process.poll()
                if code is not None:
                    job.update(status="complete" if code == 0 else "failed", exit_code=code,
                               finished=time.time(), wall_seconds=time.time()-job["started"])
                    log.close()
                    active.remove((process, log, job))
                    print(f"{job['status']}: {job['task']}/{job['method']}/seed{job['seed']}", flush=True)
            counts = {state: sum(j["status"] == state for j in jobs)
                      for state in ("pending", "running", "complete", "failed")}
            atomic(plan_path.parent / f"batch_status_{model or 'all'}.json",
                   dict(time=time.time(), started=started, workers=workers, counts=counts, jobs=jobs))
            if active:
                time.sleep(2)
    finally:
        # Graceful native shutdown saves a checkpoint; preserve outputs for --resume.
        for process, log, job in active:
            os.killpg(process.pid, signal.SIGTERM)
        for process, log, job in active:
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            log.close()
    if any(job["status"] == "failed" for job in jobs):
        raise RuntimeError("Some jobs failed; inspect batch_status and per-run logs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--model", choices=["oss", "qwen"])
    args = parser.parse_args()
    launch(args.plan, args.workers, args.model)

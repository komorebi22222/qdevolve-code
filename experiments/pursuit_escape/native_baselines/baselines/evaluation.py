"""Shared evaluation, immutable candidates, and split-aware caching."""
import argparse
import contextlib
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import uuid

from baselines import ROOT
from baselines.storage import append, atomic, atomic_text, digest, file_hash, lock, now, read
from baselines.tasks import runtime, worker_env

INVALID_SCORE = -1e30


def call_worker(task, operation, *, program=None, split="train", timeout=1200, work_dir=None):
    with tempfile.TemporaryDirectory(prefix="worker-", dir=work_dir) as temporary:
        folder = Path(temporary)
        atomic(folder / "request.json", dict(task=task, operation=operation,
                                             program=str(program) if program else None, split=split))
        command = [runtime(task["family"]), "-m", "baselines.worker", "--request",
                   str(folder / "request.json"), "--output", str(folder / "result.json")]
        with (folder / "worker.log").open("w+") as log:
            process = subprocess.Popen(command, env=worker_env(task["family"]), cwd=ROOT,
                                       stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                process.wait(timeout=timeout)
            except BaseException:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise
            if process.returncode or not (folder / "result.json").exists():
                log.seek(0)
                raise RuntimeError(f"Task worker exited {process.returncode}: {log.read()[-6000:]}")
        return read(folder / "result.json")


def numeric_metrics(result):
    values = result.get("metrics", {})
    metrics = {k: float(v) for k, v in values.items()
               if isinstance(v, (int, float)) and math.isfinite(v)}
    valid = not result.get("error") and metrics.get("validity", 0) == 1
    valid = valid and "combined_score" in metrics
    if not valid:
        metrics.update(combined_score=INVALID_SCORE, validity=0)
    return metrics


def feedback(result, task):
    if result.get("error"):
        return ("Invalid candidate: " + result["error"] + "\n" + result.get("traceback", ""))[-6000:]
    import json
    metrics = numeric_metrics(result)
    # Seeds, initial-state hashes, simulator internals and trajectories stay on disk.
    fields = ("success", "raw_success", "mean_quality", "collision_rate", "terminal_event",
              "steps", "terminal_separation", "visible_contact_fraction", "hold_interruptions",
              "opponent_strategy_name", "candidate_role", "initial_positions", "combined_score",
              "competition_capture_margin", "competition_grab_margin", "blue_captures", "red_captures")
    scenes = [{k: row[k] for k in fields if k in row} for row in result.get("episodes", [])[:16]]
    return ("Measured training evidence. Do not infer unobserved causes.\nObjective: "
            + task["objective"] + "\nAggregate: " + json.dumps(metrics, sort_keys=True)
            + "\nScene outcomes (fixed order, IDs hidden): " + json.dumps(scenes))[:10000]


def evaluate(manifest_path, program_path, split="train"):
    manifest_path = Path(manifest_path).resolve()
    manifest = read(manifest_path)
    output = manifest_path.parent
    if split not in {"train", "validation"}:
        raise ValueError("Final tests are reserved for common_panel")
    from vmas_suite.storage import source_hash
    from baselines.tasks import definition
    if manifest["source_hash"] != source_hash():
        raise RuntimeError("Unified environment changed; evaluation/cache reuse refused")
    if manifest["task"] != definition(manifest["task"]["id"], manifest["task"]["smoke"]):
        raise RuntimeError("Unified task or split differs from the sealed native manifest")
    source = Path(program_path).read_text()
    sha = digest(source)
    policy = output / "candidates" / (sha + ".py")
    key = digest(dict(source=sha, task=manifest["task"], split=split, seed=manifest["seed"],
                      snapshot=manifest["source_fingerprint"], engine=manifest["source_hash"]))
    path = output / "evaluations" / split / (key + ".json")
    started = time.monotonic()
    with lock(output / "locks" / (key + ".lock")):
        if policy.exists() and policy.read_text() != source:
            raise RuntimeError("Immutable candidate changed")
        atomic_text(policy, source)
        cached = path.exists()
        if cached:
            record = read(path)
            if (record.get("cache_key") != key or record.get("source_hash") != manifest["source_hash"]
                    or record.get("candidate") != sha or record.get("split") != split):
                raise RuntimeError("Cached native evaluation identity differs")
        else:
            try:
                result = call_worker(manifest["task"], "evaluate", program=policy, split=split,
                                     timeout=manifest["evaluation_timeout"], work_dir=output)
            except Exception as exc:
                result = dict(error=f"{type(exc).__name__}: {exc}", metrics={})
            metrics = numeric_metrics(result)
            record = dict(candidate=sha, program=str(policy), split=split, metrics=metrics,
                          cache_key=key, source_hash=manifest["source_hash"],
                          feedback=feedback(result, manifest["task"]), raw=result,
                          elapsed_seconds=time.monotonic() - started, created_at=now(),
                          task=manifest["task"]["id"], smoke=manifest["task"]["smoke"])
            # Infrastructure interruptions are retriable; invalid policy results are cacheable.
            if not str(result.get("error", "")).startswith(("TimeoutExpired:", "RuntimeError: Task worker exited")):
                atomic(path, record)
            else:
                path = output / "evaluation_failures" / f"{key}_{uuid.uuid4().hex}.json"
                atomic(path, record)
    append(output / "evaluations.jsonl", dict(at=now(), candidate=sha, split=split, cached=cached,
           validity=record["metrics"]["validity"], score=record["metrics"]["combined_score"],
           seconds=time.monotonic() - started, result=str(path)))
    return record


def finalize(manifest_path):
    manifest_path = Path(manifest_path)
    output = manifest_path.parent
    manifest = read(manifest_path)
    rows = [read(p) for p in (output / "evaluations/train").glob("*.json")]
    valid = sorted((r for r in rows if r["metrics"]["validity"] == 1),
                   key=lambda r: (-r["metrics"]["combined_score"], r["candidate"]))
    if not valid:
        raise RuntimeError("No valid candidate; refusing to report an invalid best program")
    finalists = valid[:manifest["validation_finalists"]]
    validation = [evaluate(manifest_path, row["program"], "validation") for row in finalists]
    validation = [r for r in validation if r["metrics"]["validity"] == 1]
    if not validation:
        raise RuntimeError("All validation candidates failed; test was not opened")
    winner = sorted(validation, key=lambda r: (-r["metrics"]["combined_score"], r["candidate"]))[0]
    atomic_text(output / "best_program.py", Path(winner["program"]).read_text())
    report = dict(algorithm=manifest["algorithm"], model=manifest["model"], seed=manifest["seed"],
                  task=manifest["task"]["id"], smoke=manifest["task"]["smoke"],
                  reproduction_scope=manifest["reproduction_scope"],
                  iterations_requested=manifest["iterations"], unique_evaluated=len(rows),
                  unique_valid=len(valid), train_best=valid[0]["metrics"],
                  train_best_candidate=valid[0]["candidate"], selected_candidate=winner["candidate"],
                  validation=winner["metrics"], validation_record=winner,
                  test_not_run=True, test_owner="vmas_suite.common_panel",
                  final_valid=winner["metrics"]["validity"] == 1, finalized_at=now())
    if (output / "search_complete.json").exists():
        report["search_budget"] = read(output / "search_complete.json")
    atomic(output / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--program_path", required=True)
    parser.add_argument("--results_dir", required=True)
    args = parser.parse_args()
    record = evaluate(args.manifest, args.program_path)
    folder = Path(args.results_dir)
    atomic(folder / "metrics.json", dict(combined_score=record["metrics"]["combined_score"],
           public=record["metrics"], private={}, text_feedback=record["feedback"]))
    atomic(folder / "correct.json", dict(correct=record["metrics"]["validity"] == 1,
                                         error=record["raw"].get("error")))


if __name__ == "__main__":
    main()

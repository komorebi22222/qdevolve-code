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

from native_baselines import ROOT
from native_baselines.storage import append, atomic, atomic_text, digest, file_hash, lock, now, read
from native_baselines.tasks import runtime, worker_env

INVALID_SCORE = -1e30


def call_worker(task, operation, *, program=None, split="train", timeout=1200, work_dir=None):
    with tempfile.TemporaryDirectory(prefix="worker-", dir=work_dir) as temporary:
        folder = Path(temporary)
        atomic(folder / "request.json", dict(task=task, operation=operation,
                                             program=str(program) if program else None, split=split))
        command = [runtime(task["family"]), "-m", "native_baselines.worker", "--request",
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
        raise ValueError("Native adapters evaluate train/validation only; use suite.panel for final test")
    source = Path(program_path).read_text()
    sha = digest(source)
    policy = output / "candidates" / (sha + ".py")
    key = digest(dict(source=sha, task=manifest["task"], split=split,
                      snapshot=manifest["source_fingerprint"]))
    path = output / "evaluations" / split / (key + ".json")
    started = time.monotonic()
    with lock(output / "locks" / (key + ".lock")):
        if policy.exists() and policy.read_text() != source:
            raise RuntimeError("Immutable candidate changed")
        atomic_text(policy, source)
        cached = path.exists()
        if cached:
            record = read(path)
        else:
            try:
                result = call_worker(manifest["task"], "evaluate", program=policy, split=split,
                                     timeout=manifest["evaluation_timeout"], work_dir=output)
            except Exception as exc:
                result = dict(error=f"{type(exc).__name__}: {exc}", metrics={})
            metrics = numeric_metrics(result)
            record = dict(candidate=sha, program=str(policy), split=split, metrics=metrics,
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
    """Freeze the validation winner; final tests belong to suite.panel only."""
    manifest_path = Path(manifest_path).resolve()
    output = manifest_path.parent
    manifest = read(manifest_path)
    if not (output / "search_complete.json").is_file():
        raise RuntimeError("Complete the frozen search budget before validation selection")
    rows = [read(p) for p in (output / "evaluations/train").glob("*.json")]
    valid = sorted((r for r in rows if r["metrics"]["validity"] == 1),
                   key=lambda r: (-r["metrics"]["combined_score"], r["candidate"]))
    if not valid:
        raise RuntimeError("No valid training candidate")
    finalists = valid[:manifest["validation_finalists"]]
    validation = [evaluate(manifest_path, r["program"], "validation") for r in finalists]
    validation = [r for r in validation if r["metrics"]["validity"] == 1]
    if not validation:
        raise RuntimeError("No valid validation candidate; final testing remains closed")
    winner = max(validation, key=lambda r: (
        r["metrics"]["capture_score_rate"],
        r["metrics"]["competition_capture_margin"],
        r["metrics"]["combined_score"],
        # Stable hash breaks exact ties without consulting held-out scenes.
        r["candidate"]))
    program = output / "best_program.py"
    atomic_text(program, Path(winner["program"]).read_text())
    from native_baselines.storage import file_hash
    selected = dict(program=str(program), sha256=file_hash(program),
                    canonical_blue_frame=True,
                    method={"openevolve": "OpenEvolve", "shinkaevolve": "ShinkaEvolve"}[manifest["algorithm"]],
                    training_seed=manifest["seed"], validation_games=24,
                    selection_uses_test=False, selected_at=now(),
                    validation_candidate=winner["candidate"],
                    validation=winner["metrics"],
                    selection_rule="validation_capture_points_then_capture_margin_then_combined_score_then_hash",
                    selection_rule_source="implementation_default; paper specifies24validationgames only",
                    validation_finalists=len(finalists),
                    iterations=manifest["iterations"])
    atomic(output / "selected.json", selected)
    return selected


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

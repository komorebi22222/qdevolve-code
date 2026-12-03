"""Shared physical-game execution; no historical policies or cached games."""
from __future__ import annotations
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import fcntl
import math
import multiprocessing
import os
from pathlib import Path
import random
import signal
import time
import traceback
from suite.storage import atomic_json, append_json, digest, file_hash, read_json, records
CONFIG = None

def verify_policy(entry):
    if entry.get("baseline"):
        return
    if not isinstance(entry.get("canonical_blue_frame"), bool):
        raise ValueError("Every policy must declare its original action/frame adapter")
    if file_hash(entry["program"]) != entry["sha256"]:
        raise ValueError(f"Policy changed: {entry['name']}")


def task(phase, seed, blue, red, fixed=False):
    """Create an immutable physical-game specification."""
    item = dict(phase=phase, seed=seed, blue=deepcopy(blue), red=deepcopy(red), fixed=fixed)
    item["id"] = digest(item)
    return item


def official_tasks(entries, opponents, phase, seeds, fixed=False):
    return [task(phase, scene, *sides, fixed=fixed)
            for entry in entries for opponent in opponents for scene in seeds
            for sides in ((entry, opponent), (opponent, entry))]


def worker_initialize(config):
    global CONFIG
    CONFIG = deepcopy(config)
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["SDL_VIDEODRIVER"] = "dummy"


def worker_play(item):
    if CONFIG is None:
        raise RuntimeError("Match worker is not initialized")
    return play_task(item, CONFIG)


def play_task(item, config):
    """One full physical game; use processes, not threads (environment hooks)."""
    import numpy as np
    from benchmarks.multi_agent.pyquaticus.ctf import evaluator as domain
    from suite import ROOT
    if not Path(domain.__file__).resolve().is_relative_to(ROOT):
        raise ValueError("Evaluator was imported from a different project")

    def timeout(signum, frame):
        raise TimeoutError("Offline match exceeded 300 seconds")

    prior_handler = signal.signal(signal.SIGALRM, timeout)
    signal.alarm(300)
    start, cpu_start = time.monotonic(), time.process_time()
    original_build = domain._build_env
    try:
        cfg = deepcopy(config)
        cfg["default_init"] = item["fixed"]
        cfg["pyquaticus_config"]["default_init"] = item["fixed"]
        scene = item["seed"]
        random.seed(scene)
        np.random.seed(scene)
        adapters = []
        for side in (item["blue"], item["red"]):
            verify_policy(side)
            adapters.append(None if side.get("baseline") else domain._PolicyAdapter(
                side["program"], canonical_blue_frame=side["canonical_blue_frame"]))
        initial = {}

        def tracked_build(*args, **kwargs):
            env = original_build(*args, **kwargs)
            original_reset = env.reset

            def tracked_reset(*a, **kw):
                random.seed(scene)
                np.random.seed(scene)
                result = original_reset(*a, **kw)
                for key in ("agent_position", "agent_heading", "agent_speed", "agent_has_flag", "agent_is_tagged"):
                    initial[key] = np.asarray(env.state[key]).tolist()
                return result
            env.reset = tracked_reset
            return env

        domain._build_env = tracked_build
        result = domain._simulate(
            blue_policy=adapters[0], red_policy=adapters[1],
            blue_policy_spec=item["blue"] if adapters[0] is None else None,
            red_policy_spec=item["red"] if adapters[1] is None else None,
            config=cfg, seed=scene, evaluated_role="blue")
        for side in (item["blue"], item["red"]):
            verify_policy(side)
        return dict(id=item["id"], phase=item["phase"], seed=scene, fixed=item["fixed"],
                    blue=item["blue"]["name"], red=item["red"]["name"],
                    initial_state=initial, initial_state_hash=digest(initial), metrics=result,
                    elapsed_seconds=time.monotonic() - start, cpu_seconds=time.process_time() - cpu_start)
    finally:
        domain._build_env = original_build
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prior_handler)


def seal_record(item, row, fingerprint):
    row = deepcopy(row)
    row.update(task_hash=digest(item), fingerprint=fingerprint)
    row.pop("record_hash", None)
    row["record_hash"] = digest(row)
    return row


def audit_rows(rows, tasks, *, complete=True, fingerprint=None):
    """Fail closed on stale/foreign/duplicate/changed or incomplete cached games."""
    expected = {t["id"]: t for t in tasks}
    if len(expected) != len(tasks):
        raise ValueError("Duplicate fixture IDs")
    seen, states = set(), {}
    for row in rows:
        ident = row.get("id")
        if ident not in expected or ident in seen:
            raise ValueError("Foreign or duplicate cached match")
        seen.add(ident)
        item = expected[ident]
        if digest({k: v for k, v in item.items() if k != "id"}) != ident:
            raise ValueError("Fixture ID does not match its complete task object")
        if row.get("record_hash") != digest({k: v for k, v in row.items() if k != "record_hash"}):
            raise ValueError("Cached match contents changed")
        if row.get("task_hash") != digest(item) or (fingerprint is not None and row.get("fingerprint") != fingerprint):
            raise ValueError("Cached match has a different task/config/source fingerprint")
        wanted = dict(phase=item["phase"], seed=item["seed"], fixed=item["fixed"],
                      blue=item["blue"]["name"], red=item["red"]["name"])
        if any(row.get(key) != value for key, value in wanted.items()):
            raise ValueError("Cached match fixture metadata changed")
        initial = row.get("initial_state")
        required = {"agent_position", "agent_heading", "agent_speed", "agent_has_flag", "agent_is_tagged"}
        if not isinstance(initial, dict) or set(initial) != required or row.get("initial_state_hash") != digest(initial):
            raise ValueError("Missing or invalid initial state audit")
        key = (item["fixed"], item["seed"])
        if states.setdefault(key, row["initial_state_hash"]) != row["initial_state_hash"]:
            raise ValueError(f"Unpaired initial states for scene {key}")
        metrics = row["metrics"]
        for name in ("competition_capture_margin", "blue_captures", "red_captures", "combined_score", "steps_run"):
            if not isinstance(metrics.get(name), (int, float)) or not math.isfinite(metrics[name]):
                raise ValueError(f"Missing or nonfinite game metric: {name}")
        if metrics["competition_capture_margin"] != metrics["blue_captures"] - metrics["red_captures"]:
            raise ValueError("Capture-margin outcome is inconsistent with terminal captures")
        if metrics.get("evaluated_role") != "blue" or not 0 < metrics["steps_run"] <= 1500:
            raise ValueError("Wrong perspective or incomplete/overlong game")
        for name in ("elapsed_seconds", "cpu_seconds"):
            if not isinstance(row.get(name), (int, float)) or not math.isfinite(row[name]) or row[name] < 0:
                raise ValueError("Missing game cost accounting")
    if complete and seen != set(expected):
        raise ValueError(f"Incomplete panel: {len(seen)}/{len(expected)} games")
    return {str(seed): value for (fixed, seed), value in states.items() if not fixed}


def execute_tasks(tasks, config, output, workers=8, fingerprint=None):
    if not isinstance(workers, int) or isinstance(workers, bool) or not 1 <= workers <= 32:
        raise ValueError("Choose between 1 and 32 bounded CPU workers")
    if not isinstance(fingerprint, str) or not fingerprint:
        raise ValueError("An explicit frozen evaluation fingerprint is required")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("This evaluation is already running") from exc
        for item in tasks:
            verify_policy(item["blue"])
            verify_policy(item["red"])
        rows = records(output / "matches.jsonl")
        audit_rows(rows, tasks, complete=False, fingerprint=fingerprint)
        done = {r["id"] for r in rows}
        pending = [t for t in tasks if t["id"] not in done]
        failed = []
        started = time.monotonic()
        atomic_json(output / "status.json", dict(status="running", completed=len(rows), total=len(tasks), fingerprint=fingerprint))
        if pending:
            with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                     initializer=worker_initialize, initargs=(config,)) as pool:
                futures = {pool.submit(worker_play, item): item for item in pending}
                for future in as_completed(futures):
                    item = futures[future]
                    try:
                        row = seal_record(item, future.result(), fingerprint)
                        audit_rows(rows + [row], tasks, complete=False, fingerprint=fingerprint)
                        append_json(output / "matches.jsonl", row)
                        rows.append(row)
                    except Exception:
                        failure = dict(task=item, traceback=traceback.format_exc())
                        append_json(output / "errors.jsonl", failure)
                        failed.append(failure)
                    atomic_json(output / "status.json", dict(status="running", completed=len(rows), total=len(tasks),
                                errors=len(failed), fingerprint=fingerprint, invocation_seconds=time.monotonic() - started))
        for item in tasks:
            verify_policy(item["blue"])
            verify_policy(item["red"])
        if failed:
            atomic_json(output / "status.json", dict(status="failed", completed=len(rows), total=len(tasks), errors=len(failed), fingerprint=fingerprint))
            raise RuntimeError(f"{len(failed)} matches failed; verified successes are resumable")
        audit_rows(rows, tasks, fingerprint=fingerprint)
        atomic_json(output / "status.json", dict(status="completed", completed=len(rows), total=len(tasks), fingerprint=fingerprint))
        return rows


def views(rows, name):
    result = []
    for row in rows:
        if name not in (row["blue"], row["red"]):
            continue
        role = "blue" if row["blue"] == name else "red"
        sign = 1 if role == "blue" else -1
        metrics = row["metrics"]
        result.append(dict(margin=sign * metrics["competition_capture_margin"],
                           score=sign * metrics["combined_score"], role=role,
                           opponent=row["red"] if role == "blue" else row["blue"], seed=row["seed"],
                           phase=row["phase"], metrics=deepcopy(metrics)))
    return result


def stats(sample):
    if not sample:
        raise ValueError("Cannot report an empty sample")
    margins = [r["margin"] for r in sample]
    wins, draws, losses = sum(v > 0 for v in margins), sum(v == 0 for v in margins), sum(v < 0 for v in margins)
    blocks = defaultdict(list)
    for row in sample:
        blocks[(row["role"], row["opponent"])].append(row["margin"])
    return dict(games=len(sample), wins=wins, draws=draws, losses=losses,
                points=(wins + .5 * draws) / len(sample), win_rate=wins / len(sample),
                mean_margin=sum(margins) / len(sample),
                worst_role_opponent_margin=min(sum(v) / len(v) for v in blocks.values()),
                legacy_wins=sum(r["score"] > 0 for r in sample))



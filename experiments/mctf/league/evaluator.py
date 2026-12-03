"""Evaluator entrypoint with an immutable schedule and a hard process timeout."""

from __future__ import annotations

import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

from league.common import ROOT, atomic_json, digest, read_json, validate_schedule, verify_owned_policy


def evaluate(program_path, config=None):
    settings = (config or {})["league"]
    schedule = read_json(settings["schedule_path"])
    if digest(schedule) != settings["schedule_hash"]:
        raise ValueError("Frozen opponent schedule was changed")
    validate_schedule(schedule)
    if settings.get("run_id"):
        if schedule.get("run_id", settings["run_id"]) != settings["run_id"]:
            raise ValueError("Opponent schedule belongs to a different run")
        for opponent in schedule["opponents"]:
            verify_owned_policy(opponent, settings["run_id"], settings["policy_store"])
    start = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="mctf-league-") as temporary:
        request = Path(temporary) / "request.json"
        response = Path(temporary) / "response.json"
        atomic_json(request, {"program_path": str(Path(program_path).resolve()),
                              "schedule": schedule, "raw_games": settings.get("raw_games", False),
                              **{k: settings[k] for k in
                              ("environment", "cache_dir", "source_hash", "workers", "floor")}})
        process = subprocess.Popen([sys.executable, "-m", "league.matches", str(request), str(response)],
                                   cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, start_new_session=True)
        try:
            stdout, stderr = process.communicate(timeout=settings["timeout"])
        except BaseException:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.communicate()
            raise
        if process.returncode:
            raise RuntimeError(f"League match worker failed ({process.returncode}): {stderr[-6000:]}")
        result = read_json(response)
    result["metrics"].update(eval_time=time.monotonic() - start,
                              league_schedule_hash=settings["schedule_hash"])
    if settings.get("compact_feedback"):
        # Full per-game evidence stays in the immutable match cache. Avoid
        # dumping position arrays and policy filesystem paths into LLM prompts.
        result["artifacts"].pop("league_match_results", None)
        result["artifacts"].pop("league_schedule", None)
        profiles = result["metrics"]["opponent_profiles"]
        lines = ["Current frozen-stage results; flag win=1, draw=.5, loss=0."]
        for opponent in schedule["opponents"]:
            profile = profiles[opponent["id"]]
            lines.append(f"{opponent.get('bucket', 'probe')} / {opponent['name']}: "
                         f"weight={opponent['weight']:.3f}, points={profile['points']:.3f}, "
                         f"mean flag margin={profile['margin']:+.3f}")
        result["artifacts"]["feedback"] = "\n".join(lines)
    return result

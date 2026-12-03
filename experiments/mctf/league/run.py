"""Prepare, run or resume a stage-frozen AdaptiveHQD league."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
import urllib.request
import uuid

import yaml

from league.common import (INITIAL_PROGRAM, QUALITY, ROOT, RUN_KIND, SCHEMA_VERSION, SIDES,
                           atomic_json, digest, exclusive_run,
                           frozen_roster, history_candidates, official_opponents,
                           opponent_spec, read_json, require_self_play_manifest, snapshot,
                           source_fingerprint, verify_owned_policy)
from league.evaluator import evaluate
from league.matches import domain


PROMPT = """You are evolving a deterministic 3v3 Pyquaticus Capture-the-Flag team policy.
Keep class solution and compute_action(agent_id, full_obs_normalized, full_obs, global_state).
The adapter always presents canonical BLUE semantics (agent_0..agent_2); the same
code is tested as physical blue AND red via a 180-degree mirror adapter. Do not
detect physical colors or opponent filenames, read external files, or inspect the evaluator.
Keep observation helpers, EVOLVE-BLOCK markers and future-import placement intact.
Return valid AFP labels or integer discrete actions 0..16. Headings for actions
0..7 are [180,135,90,45,0,-45,-90,-135] at speed 1; 8..15 use speed .5; 16 is noop.
The 160x80m field, surveyor dynamics, 10m catch radius, 60s tag cooldown, and
600s horizon follow the original benchmark. Starts are randomized, paired by seed
and physical role. Recovering the enemy flag means returning across the center line.

LEAGUE OBJECTIVE:
Every candidate faces the SAME frozen opponent schedule throughout this stage.
The first stage uses only four official baselines. Later stages mix those baselines,
your most recently published champion, and your own earlier published policies.
There is no separate challenger or policy imported from another evolution run.
Scores from other stages are NOT comparable. Use per-opponent feedback to improve
weak matchups without forgetting previous skills. No opponent source code is exposed.
Within each niche use lexicographic quality: official_viable, league_points,
league_worst_margin, league_mean_margin, official_points, league_grab_margin,
league_dense_tiebreak. Points are capture win=1, draw=.5, loss=0, NOT dense-score wins.
Viability prevents excessive regression against official TRAINING probes;
it is not a guarantee of held-out performance.
Behavior descriptors are measured ONLY against the fixed official probes, independent
of learned-opponent changes. During pilot follow the requested structural style;
after selection target the supplied niche while improving league performance.
Return only the requested code edits. Do not write explanatory prose.
"""


def merge(base, overrides):
    result = deepcopy(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def build_config(seed, profile_path):
    profile = yaml.safe_load(profile_path.read_text())
    base = yaml.safe_load((ROOT / profile["base_config"]).read_text())
    config = merge(base, profile["overrides"])
    for pool in ("models", "evaluator_models", "guide_models"):
        for model in config["llm"].get(pool, []):
            model.setdefault("api_base", config["llm"]["api_base"])
            model.setdefault("api_key", config["llm"]["api_key"])
    config["search"]["database"]["random_seed"] = seed
    return config


def equal_schedule(opponents, seeds):
    unique = list({p["id"]: p for p in opponents}.values())
    return {"opponents": [{**opponent_spec(p), "weight": 1 / len(unique)} for p in unique],
            "seeds": list(seeds), "roles": ["blue", "red"]}


def validate_config(settings):
    if {"initial_main", "initial_challenger", "challenger_iterations"} & settings.keys():
        raise ValueError("Legacy two-learner settings are not supported")
    if (ROOT / settings["initial_program"]).resolve() != (ROOT / INITIAL_PROGRAM).resolve():
        raise ValueError("Self-play must start from the built-in initial program, not another run")
    positive = ("epochs", "pilot_size", "pilot_attempt_limit", "main_iterations",
                "history_slots", "history_candidates",
                "breeding_carry", "publish_count", "match_workers", "match_timeout",
                "max_consecutive_errors")
    for key in positive:
        if not isinstance(settings[key], int) or isinstance(settings[key], bool) or settings[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if settings["pilot_size"] < 3 or settings["pilot_attempt_limit"] < settings["pilot_size"]:
        raise ValueError("Pilot needs at least 3 valid candidates and enough attempts")
    if (not 0 < settings["official_weight"] < 1
            or not 0 < settings["recent_self_weight"] < 1 - settings["official_weight"]
            or not 0 <= settings["pfsp_uniform_mix"] <= 1):
        raise ValueError("Invalid league mixture")
    for key in ("official_points_tolerance", "official_margin_tolerance"):
        if settings[key] < 0:
            raise ValueError(f"{key} must be nonnegative")
    for key in ("train_seeds", "validation_seeds"):
        seeds = settings[key]
        if not seeds or len(seeds) != len(set(seeds)) or any(not isinstance(s, int) or s < 0 for s in seeds):
            raise ValueError(f"Invalid {key}")
    if set(settings["train_seeds"]) & set(settings["validation_seeds"]):
        raise ValueError("Training and monitoring seeds must be disjoint")


def prepare(config_path, output, smoke=False):
    settings = yaml.safe_load(config_path.read_text())
    if smoke:
        settings.update(epochs=2, pilot_size=3, pilot_attempt_limit=6, main_iterations=2,
                        history_slots=1, history_candidates=4,
                        breeding_carry=2, publish_count=2, train_seeds=[42001],
                        validation_seeds=[52001])
    validate_config(settings)
    base = build_config(settings["evolution_seed"], ROOT / settings["base_profile"])
    base["llm"] = merge(base["llm"], settings["llm_overrides"])
    environment = domain()._merge_config(domain().DEFAULT_CONFIG, base)
    # Keep only environment settings in the match cache key, never model secrets.
    environment = {k: environment[k] for k in domain().DEFAULT_CONFIG if k != "opponent_strategy_pool"}
    environment["pyquaticus_config"]["default_init"] = not settings["randomize_initial_positions"]
    if smoke:
        environment["pyquaticus_config"]["max_time"] = 30.0
        base["diff_based_generation"] = False
    sources = {"main": ROOT / settings["initial_program"]}
    for source in sources.values():
        if not source.is_file():
            raise FileNotFoundError(source)
    output.mkdir(parents=True, exist_ok=False)
    run_id = uuid.uuid4().hex
    initial = {side: snapshot(source, output / "policies", label=f"initial_{side}", run_id=run_id)
               for side, source in sources.items()}
    manifest = {"schema_version": SCHEMA_VERSION, "run_kind": RUN_KIND, "run_id": run_id,
                "created_at": datetime.now().astimezone().isoformat(),
                "source_project": str(ROOT), "config_path": str(config_path),
                "config_file_hash": digest(yaml.safe_load(config_path.read_text())),
                "source_hash": source_fingerprint(), "settings": settings,
                "base_config": base, "environment": environment, "initial": initial,
                "smoke": smoke, "status": "prepared",
                "budget": {"pilot_valid_total_including_initial": settings["pilot_size"],
                           "main_formal_attempts": settings["epochs"] * settings["main_iterations"],
                           "note": "Pilot failures, revalidation, PFSP profiling and monitoring are extra evaluation cost."}}
    atomic_json(output / "manifest.json", manifest)
    atomic_json(output / "state.json", {"run_id": run_id, "completed_epochs": 0, "current": initial,
                                         "carry": {s: [p] for s, p in initial.items()},
                                         "history": [], "geometry": None,
                                         "formal_counts": {s: 0 for s in SIDES}})
    return manifest


def evaluation_settings(manifest, output, schedule_path, floor=None):
    settings = manifest["settings"]
    return {"schedule_path": str(schedule_path.resolve()), "schedule_hash": digest(read_json(schedule_path)),
            "run_id": manifest["run_id"], "policy_store": str(output / "policies"),
            "environment": manifest["environment"], "cache_dir": str(output / "match_cache"),
            "source_hash": manifest["source_hash"], "workers": settings["match_workers"],
            "timeout": settings["match_timeout"],
            "floor": floor or {"points": 0, "margin": -1000000}}


def checked_json(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Immutable stage artifact changed: {path}")
    else:
        atomic_json(path, value)


def assess(manifest, output, program, schedule, path):
    verify_owned_policy(program, manifest["run_id"], output / "policies")
    for opponent in schedule["opponents"]:
        verify_owned_policy(opponent, manifest["run_id"], output / "policies")
    schedule_path = path.with_suffix(".schedule.json")
    checked_json(schedule_path, schedule)
    if path.exists():
        return read_json(path)
    result = evaluate(program["program_path"], {"league": evaluation_settings(manifest, output, schedule_path)})
    atomic_json(path, result)
    return result


def make_job(manifest, state, output, epoch, side, frozen, floor, geo):
    require_self_play_manifest(manifest)
    if side not in SIDES:
        raise ValueError("Only the single main learner is supported")
    settings = manifest["settings"]
    directory = output / "epochs" / f"epoch_{epoch:03d}" / side
    schedule_path = directory / "schedule.json"
    checked_json(schedule_path, frozen)
    config = deepcopy(manifest["base_config"])
    config.update(max_parallel_iterations=1, max_iterations=settings[f"{side}_iterations"],
                  checkpoint_interval=10)
    db = config["search"]["database"]
    db.update(random_seed=settings["evolution_seed"] + epoch * 100 + SIDES.index(side),
              quality_objectives=QUALITY, adaptive_descriptor_quality_metrics=["league_points", "league_mean_margin"],
              behavior_descriptor_pilot_size=settings["pilot_size"],
              adaptive_descriptor_pilot_max_size=settings["pilot_size"],
              behavior_descriptor_pilot_seed_program_paths=[], exclude_pilot_from_search_budget=True)
    config["prompt"]["system_message"] = PROMPT + f"\nYour learner identity in this stage is {side}.\n"
    config["evaluator"].update(max_retries=0, timeout=settings["match_timeout"] + 30)
    config["evaluator"]["runtime_config"] = {"league": evaluation_settings(manifest, output, schedule_path, floor)}
    config["evaluator"]["runtime_config"]["league"]["compact_feedback"] = True
    llm = config["llm"]
    llm["request_metrics"] = dict(llm.get("request_metrics") or {})
    llm["request_metrics"]["path"] = str(directory / "llm_requests.jsonl")
    for pool in ("models", "evaluator_models", "guide_models"):
        for model in llm.get(pool, []):
            # Explicit per-model values otherwise override top-level settings.
            for key in ("api_base", "api_key", "max_tokens", "timeout", "retries", "retry_delay",
                        "temperature", "top_p", "reasoning_effort", "extra_body", "request_metrics"):
                if key in llm:
                    model[key] = deepcopy(llm[key])
    job = {"schema_version": SCHEMA_VERSION, "run_kind": RUN_KIND, "run_id": manifest["run_id"],
           "epoch": epoch, "side": side, "output": str(directory), "config": config,
           "schedule_hash": digest(frozen), "warm_start": state["carry"][side],
           "geometry": geo, "formal_budget": settings[f"{side}_iterations"],
           "formal_offset": state["formal_counts"][side],
           "pilot_attempt_limit": settings["pilot_attempt_limit"],
           "max_consecutive_errors": settings["max_consecutive_errors"],
           "breeding_carry": settings["breeding_carry"], "publish_count": settings["publish_count"],
           "policy_store": str(output / "policies"), "smoke": manifest["smoke"],
           "proposal_bank": [p["program_path"] for p in manifest["initial"].values()]}
    checked_json(directory / "job.json", job)
    return directory / "job.json"


def monitor(manifest, output, current, directory):
    schedule = equal_schedule(official_opponents(), manifest["settings"]["validation_seeds"])
    result = {}
    for side in SIDES:
        evaluation = assess(manifest, output, current[side], schedule, directory / f"{side}.json")
        result[side] = {"policy": current[side]["id"], "metrics": evaluation["metrics"]}
    atomic_json(directory / "summary.json", result)
    return result


def write_report(manifest, state, output):
    lines = ["# MCTF Historical Self-Play", "", f"Completed epochs: {state['completed_epochs']}",
             f"Run ID: {manifest['run_id']}",
             f"Smoke test (synthetic proposals): {manifest['smoke']}", "",
             "Fixed monitoring starts are NOT used by PFSP, prompts or champion selection.",
             "League training scores from different epochs must not be compared directly.", "",
             "| Epoch | Learner | Official flag points | Official mean flag margin |",
             "|---|---|---|---|"]
    summaries = [(-1, output / "monitoring/initial/summary.json")]
    summaries.extend((i, output / f"monitoring/epoch_{i:03d}/summary.json")
                     for i in range(state["completed_epochs"]))
    for epoch, path in summaries:
        if path.exists():
            for side, record in read_json(path).items():
                m = record["metrics"]
                lines.append(f"| {epoch} | {side} | {m['official_points']:.3f} | {m['official_mean_margin']:+.3f} |")
    lines.extend(["", "- `epochs/epoch_NNN/SIDE/schedule.json`: immutable opponent weights and paired seeds.",
                  "- `epochs/epoch_NNN/SIDE/profile.json`: training-only matchup estimates for PFSP.",
                  "- `epochs/epoch_NNN/SIDE/complete.json`: geometry, refreshed archive, generation counters.",
                  "- `epochs/epoch_NNN/SIDE/llm_requests.jsonl`: real model token/latency/truncation logs.",
                  "- `best/main.py`: latest stage champion, not cross-stage maximum fitness.",
                  "- `policies/`: permanent content-addressed history; no old fitness is reused.",
                  "- `crossplay/`: optional historical cross-play matrix from `--crossplay`.", ""])
    (output / "REPORT.md").write_text("\n".join(lines))


def validate_state(manifest, state, output):
    require_self_play_manifest(manifest)
    run_id = manifest["run_id"]
    if state.get("run_id") != run_id:
        raise ValueError("State belongs to a different run")
    count = state["completed_epochs"]
    if not isinstance(count, int) or not 0 <= count <= manifest["settings"]["epochs"]:
        raise ValueError("Invalid completed epoch count")
    history, formal_count = {}, 0
    current = manifest["initial"]
    carry = {"main": [current["main"]]}
    geo = None
    for epoch in range(count):
        directory = output / "epochs" / f"epoch_{epoch:03d}" / "main"
        job = read_json(directory / "job.json")
        complete = read_json(directory / "complete.json")
        if (job.get("run_id") != run_id or complete.get("run_id") != run_id
                or complete["job_hash"] != digest(job)):
            raise ValueError("Historical publication has a different run/job identity")
        for policy in complete["published"]:
            history.setdefault(policy["id"], policy)
        current, carry = {"main": complete["best"]}, {"main": complete["carry"]}
        formal_count += complete["progress"]["formal_attempts"]
        if geo is None:
            geo = complete["geometry"]
        elif any(complete["geometry"][key] != geo[key] for key in ("names", "edges", "measurement")):
            raise ValueError("A later stage changed the frozen pilot geometry")
    if (state["history"] != list(history.values()) or state["current"] != current
            or state["carry"] != carry or state["geometry"] != geo
            or state["formal_counts"] != {"main": formal_count}):
        raise ValueError("State does not match this run's committed stage publications")
    for policy in [*manifest["initial"].values(), *history.values(), *current.values(), *carry["main"]]:
        verify_owned_policy(policy, run_id, output / "policies")


def run_league(manifest, output):
    settings = manifest["settings"]
    state = read_json(output / "state.json")
    validate_state(manifest, state, output)
    if manifest["source_hash"] != source_fingerprint():
        raise ValueError("Source changed after preparation; create a new experiment directory")
    if not manifest["smoke"] and state["completed_epochs"] < settings["epochs"]:
        llm = manifest["base_config"]["llm"]
        endpoint = llm["api_base"].rstrip("/") + "/models"
        request = urllib.request.Request(endpoint, headers={"Authorization": f"Bearer {llm.get('api_key', '')}"})
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                available = {item["id"] for item in json.load(response)["data"]}
            required = {model["name"] for model in llm["models"]}
            if not required <= available:
                raise RuntimeError(f"Required models {required}; served models {available}")
        except Exception as exc:
            raise RuntimeError(f"Model preflight failed at {endpoint}; no server is started automatically") from exc
    monitor(manifest, output, manifest["initial"], output / "monitoring/initial")
    for epoch in range(state["completed_epochs"], settings["epochs"]):
        print(f"Epoch {epoch + 1}/{settings['epochs']}: freeze and profile opponents", flush=True)
        rosters, floors = {}, {}
        # Only policies committed before this epoch can become opponents.
        for side in SIDES:
            focus = state["current"][side] if state["history"] else None
            recent_id = focus["id"] if focus else None
            seed = settings["evolution_seed"] + epoch * 100 + SIDES.index(side)
            pool = history_candidates(state["history"], recent_id, settings["history_candidates"], random.Random(seed))
            roster_history = ([focus] if focus else []) + pool
            profile_schedule = equal_schedule(official_opponents() + roster_history, settings["train_seeds"])
            path = output / "epochs" / f"epoch_{epoch:03d}" / side / "profile.json"
            profile = assess(manifest, output, state["current"][side], profile_schedule, path)["metrics"]
            rates = {p["id"]: profile["opponent_profiles"][p["id"]]["points"] for p in pool}
            roster = frozen_roster(roster_history, rates, recent_id=recent_id, seed=seed,
                                   slots=settings["history_slots"], official_weight=settings["official_weight"],
                                   recent_weight=settings["recent_self_weight"],
                                   uniform_mix=settings["pfsp_uniform_mix"])
            roster.update(seeds=settings["train_seeds"], roles=["blue", "red"], epoch=epoch,
                          learner=side, run_id=manifest["run_id"])
            rosters[side] = roster
            checked_json(path.with_name("schedule.json"), roster)
            floors[side] = {"points": max(0, profile["official_points"] - settings["official_points_tolerance"]),
                            "margin": profile["official_mean_margin"] - settings["official_margin_tolerance"]}
        completed = {}
        geo = state["geometry"]
        for side in SIDES:
            job_path = make_job(manifest, state, output, epoch, side, rosters[side], floors[side], geo)
            if not job_path.with_name("complete.json").exists():
                print(f"  {side}: {settings[f'{side}_iterations']} formal attempts; log {job_path.parent / 'worker.log'}", flush=True)
                with job_path.with_name("worker.log").open("a") as log:
                    subprocess.run([sys.executable, "-m", "league.worker", str(job_path)], cwd=ROOT,
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
            completed[side] = read_json(job_path.with_name("complete.json"))
            if (completed[side]["job_hash"] != digest(read_json(job_path))
                    or completed[side].get("run_id") != manifest["run_id"]):
                raise ValueError("Worker completion has a different job identity")
            if geo is None:
                geo = completed[side]["geometry"]
        current = {s: completed[s]["best"] for s in SIDES}
        monitor(manifest, output, current, output / f"monitoring/epoch_{epoch:03d}")
        updated = deepcopy(state)
        updated.update(current=current, geometry=geo, completed_epochs=epoch + 1,
                       carry={s: completed[s]["carry"] for s in SIDES})
        for side in SIDES:
            updated["formal_counts"][side] += completed[side]["progress"]["formal_attempts"]
            for policy in completed[side]["published"]:
                if policy["id"] not in {p["id"] for p in updated["history"]}:
                    updated["history"].append(policy)
        atomic_json(output / "state.json", updated)
        state = updated
        (output / "best").mkdir(exist_ok=True)
        for side in SIDES:
            (output / "best" / f"{side}.py").write_bytes(Path(current[side]["program_path"]).read_bytes())
        atomic_json(output / "best/info.json", current)
        write_report(manifest, state, output)
        print(f"Epoch {epoch + 1} committed; historical policies={len(state['history'])}", flush=True)
    manifest["status"] = "completed"
    atomic_json(output / "manifest.json", manifest)
    write_report(manifest, state, output)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "league/config.yaml")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Real short matches, synthetic proposals, no LLM requests")
    parser.add_argument("--tmux", action="store_true")
    parser.add_argument("--crossplay", action="store_true", help="Evaluate completed historical champions; no model needed")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.crossplay:
        from league.crossplay import run_crossplay
        with exclusive_run(output / ".lock"):
            run_crossplay(output)
        return
    if args.resume:
        manifest = read_json(output / "manifest.json")
        require_self_play_manifest(manifest)
        if manifest["config_file_hash"] != digest(yaml.safe_load(args.config.read_text())):
            raise ValueError("Config changed; resume requires the original config")
    else:
        manifest = prepare(args.config.resolve(), output, smoke=args.smoke)
    print(f"Experiment: {output}\nBudget: {manifest['budget']}", flush=True)
    if args.prepare_only:
        return
    if args.tmux:
        session = f"mctf_coevo_{datetime.now():%Y%m%d_%H%M%S}"
        command = ["bash", str(ROOT / "league/run.sh"), "--config", str(args.config.resolve()),
                   "--output", str(output), "--resume"]
        subprocess.run(["tmux", "new-session", "-d", "-s", session, "-c", str(ROOT), shlex.join(command)], check=True)
        atomic_json(output / "tmux.json", {"session": session, "command": command})
        print(f"tmux attach -t {session}")
        return
    with exclusive_run(output / ".lock"):
        run_league(manifest, output)


if __name__ == "__main__":
    main()

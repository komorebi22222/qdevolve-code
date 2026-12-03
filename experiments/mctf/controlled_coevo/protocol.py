"""Frozen reference settings and within-run opponent schedules."""
from __future__ import annotations

from copy import deepcopy
import hashlib
from pathlib import Path
import random

import yaml

from league.common import atomic_json, digest, pfsp_weights, read_json, source_fingerprint

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = Path(__file__).resolve().parent
INITIAL = (
    ROOT / "benchmarks/multi_agent/pyquaticus/ctf/initial_program_official_competition_easy.py"
)
INITIAL_HASH = "b1a5f5ec9a07d086a71e71369780ce9b5a3dfaae47c3746008b73119336c9b75"
KIND = "adaptive_hqd_opponent_only_v1"
STAGE_LENGTH = 30


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint():
    return digest(
        {
            "engine": source_fingerprint(),
            "controlled": {
                str(p.relative_to(ROOT)): file_hash(p)
                for p in sorted(PACKAGE.iterdir())
                if p.suffix in {".py", ".yaml"}
            },
            "initial": file_hash(INITIAL),
        }
    )


def reference(model):
    if model not in {"oss", "qwen"}:
        raise ValueError("Model must be oss or qwen")
    return yaml.safe_load((PACKAGE / f"reference_{model}.yaml").read_text())


def configuration(model, seed, output, *, smoke=False):
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("Evolution seed must be a nonnegative integer")
    config = deepcopy(reference(model))
    config["search"]["database"]["random_seed"] = seed
    # Config resolves bare model names before inheriting a top-level endpoint.
    for pool in ("models", "evaluator_models", "guide_models"):
        for model_config in config["llm"].get(pool, []):
            model_config.setdefault("api_base", config["llm"]["api_base"])
            model_config.setdefault("api_key", config["llm"]["api_key"])
    if config["llm"].get("request_metrics") is not None:
        config["llm"]["request_metrics"]["path"] = str(Path(output) / "llm_requests.jsonl")
    if smoke:
        config["max_iterations"] = 4
        config["checkpoint_interval"] = 1
        config["checkpoint_pilot_every_candidate"] = True
        config["diff_based_generation"] = False
        config["pyquaticus_config"]["max_time"] = 4.0
        db = config["search"]["database"]
        db["behavior_descriptor_pilot_size"] = 3
        db["adaptive_descriptor_pilot_max_size"] = 3
    return config


def officials(config):
    entries = deepcopy(config["opponent_strategy_pool"]["strategies"])
    if len(entries) != 4 or any(not e.get("baseline") or "action_space" not in e for e in entries):
        raise ValueError("Exactly four native-mode official baselines required")
    return entries


def frozen_official_schedule(config, run_id):
    return {"run_id": run_id, "stage": 0, "opponents": officials(config)}


def publish(program, output, run_id, stage):
    code = program.solution.encode("utf-8")
    sha = hashlib.sha256(code).hexdigest()
    path = Path(output) / "policies" / f"{sha}.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != code:
            raise ValueError("Published policy mutated")
    else:
        path.write_bytes(code)
    return {
        "name": f"history_{sha[:12]}",
        "sha256": sha,
        "program_path": str(path.resolve()),
        "origin_run_id": run_id,
        "published_stage": stage,
        "canonical_blue_frame": True,
    }


def verify_schedule(schedule, config, output, run_id):
    if schedule.get("run_id") != run_id:
        raise ValueError("Schedule belongs to a different run")
    entries = schedule["opponents"]
    if len(entries) != 4 or len({e["name"] for e in entries}) != 4:
        raise ValueError("A candidate must play four distinct scheduled opponents")
    builtins = {e["name"]: e for e in officials(config)}
    for opponent in entries:
        if opponent.get("baseline"):
            if opponent != builtins.get(opponent["name"]):
                raise ValueError("Official opponent differs from the reference")
        else:
            expected = (Path(output) / "policies" / f"{opponent['sha256']}.py").resolve()
            if (
                opponent.get("origin_run_id") != run_id
                or Path(opponent["program_path"]).resolve() != expected
            ):
                raise ValueError("Only this run's own published policies are allowed")
            if (
                not opponent.get("canonical_blue_frame")
                or file_hash(expected) != opponent["sha256"]
            ):
                raise ValueError("History policy mutated or lacks red-side adaptation")


def next_schedule(config, output, run_id, stage, seed, history, champion, rates):
    if stage < 1:
        raise ValueError("Self-play stages start after the pilot")
    if config.get("mctf_ablation", {}).get("no_curriculum"):
        schedule = {"run_id": run_id, "stage": stage, "opponents": officials(config)}
        verify_schedule(schedule, config, output, run_id)
        return schedule
    own = {p["sha256"]: deepcopy(p) for p in history}
    if champion not in own:
        raise ValueError("Champion is not in published history")
    recent = own.pop(champion)
    candidates = sorted(own.values(), key=lambda p: p["sha256"])
    selected = [recent]
    if candidates:
        weights = pfsp_weights([rates.get(p["sha256"], 0.5) for p in candidates], uniform_mix=0.15)
        rng = random.Random(seed + stage * 10007)
        selected.append(rng.choices(candidates, weights=weights, k=1)[0])
    official = officials(config)
    offset = ((stage - 1) * 2) % 4
    official = official[offset:] + official[:offset]
    schedule = {
        "run_id": run_id,
        "stage": stage,
        "opponents": official[: 4 - len(selected)] + selected,
    }
    verify_schedule(schedule, config, output, run_id)
    return schedule


def prompt_for_schedule(original, schedule, ablation=None):
    if not schedule["stage"]:
        return original
    begin = (
        original.index("    - Every candidate")
        if "    - Every candidate" in original
        else original.index("- Every candidate")
    )
    end = original.index("- Keep the policy usable", begin)
    indentation = original[original.rfind("\n", 0, end) + 1 : end]
    names = ", ".join(e["name"] for e in schedule["opponents"])
    replacement = (
        "- Every candidate plays exactly four games at environment seed 42, against\n"
        "  the same frozen roster of official and own-history opponents in this stage.\n"
        f"- Current opponent roster: {names}.\n"
        "- Historical opponents are only from this run and use a blue-to-red mirror adapter.\n"
        "- Rank by wins across these four opponents, then worst-opponent capture margin,\n"
        "  mean capture margin, mean grab margin and the existing dense tie-break.\n" + indentation
    )
    if ablation:
        names = ", ".join(e["name"] for e in schedule["opponents"])
        replacement = (
            "- Every candidate plays exactly four games at environment seed 42, against\n"
            "  the same frozen roster in this global course stage.\n"
            f"- Current opponent roster: {names}.\n"
        )
        if ablation.get("no_curriculum"):
            replacement += "- The four official opponents remain fixed; archive scores are refreshed at shared boundaries.\n"
        else:
            replacement += "- Historical opponents are only from this run and use a blue-to-red mirror adapter.\n"
        if ablation.get("success_only"):
            from suite.ablation import SUCCESS_INSTRUCTION
            replacement += "- " + SUCCESS_INSTRUCTION + "\n"
        else:
            replacement += ("- Rank by wins, then worst-opponent capture margin, mean capture margin,\n"
                            "  mean grab margin and the existing dense tie-break.\n")
        replacement += indentation
    message = original[:begin] + replacement + original[end:]
    message = message.replace("official\n  opponent wins", "scheduled\n  opponent wins")
    message = message.replace("public opponent set", "scheduled opponent set")
    return message


def save_schedule(output, schedule):
    path = Path(output) / "schedules" / f"stage_{schedule['stage']:03d}.json"
    if path.exists() and read_json(path) != schedule:
        raise ValueError("Frozen schedule changed; resume its matching checkpoint")
    atomic_json(path, schedule)
    return path


def profile_path(output, code_hash, schedule):
    key = digest({"code": code_hash, "schedule": digest(schedule)})
    return Path(output) / "matchup_profiles" / f"{key}.json"

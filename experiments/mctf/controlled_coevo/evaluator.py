"""Original MCTF scoring and four-game evaluation with a frozen rival roster."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import time

from benchmarks.multi_agent.pyquaticus.ctf import evaluator as domain
from controlled_coevo.protocol import (
    atomic_json,
    digest,
    file_hash,
    profile_path,
    read_json,
    verify_schedule,
)
from controlled_coevo.refresh_failures import FAILURE_ARTIFACT, policy_failure


def aggregate(rows):
    result = domain._aggregate_results(rows)
    # The legacy key name says 'official', but learned opponents must count too.
    # The win predicate and lexicographic ordering are otherwise unchanged.
    if any(not row.get("opponent_baseline") for row in rows):
        all_opponents = [{k: v for k, v in row.items() if k != "opponent_baseline"} for row in rows]
        result["metrics"].update(domain._robust_quality_metrics(all_opponents))
    return result


def evaluate(program_path, config=None):
    settings = (config or {})["controlled_coevo"]
    manifest = read_json(settings["manifest_path"])
    schedule = read_json(settings["schedule_path"])
    if digest(schedule) != settings["schedule_hash"]:
        raise ValueError("Frozen opponent schedule changed")
    output = Path(settings["manifest_path"]).resolve().parent
    reference = manifest["config"]
    verify_schedule(schedule, reference, output, manifest["run_id"])
    active = domain._merge_config(domain.DEFAULT_CONFIG, reference)
    if active["evaluated_role"] != "blue" or active["num_eval_episodes"] != 1:
        raise ValueError("Controlled protocol requires one blue-side episode per opponent")
    active["opponent_strategy_pool"]["strategies"] = deepcopy(schedule["opponents"])
    pool = domain._get_opponent_strategy_pool(active)
    seed = int(active["seed"])
    batch = domain._sample_strategy_pool_schedule(pool, [seed])[0]
    specs = {p["name"]: p for p in schedule["opponents"]}
    rows = []
    attempted = 0
    started = time.monotonic()
    error = None
    failure = None
    current_opponent = None
    opponent_path = None
    try:
        candidate = domain._PolicyAdapter(str(Path(program_path).resolve()))
        for index, item in enumerate(batch):
            spec = specs[item["name"]]
            current_opponent = item["name"]
            opponent_path = spec.get("program_path")
            opponent = (
                None
                if spec.get("baseline")
                else domain._PolicyAdapter(spec["program_path"], canonical_blue_frame=True)
            )
            attempted += 1
            row = domain._simulate(
                blue_policy=candidate,
                red_policy=opponent,
                red_policy_spec=item if spec.get("baseline") else None,
                config=active,
                seed=seed,
                evaluated_role="blue",
            )
            rows.append(domain._attach_opponent_metadata(row, item, role="red", index=index))
        if len(rows) != 4:
            raise ValueError("Incomplete four-game candidate evaluation")
        result = aggregate(rows)
        result["metrics"].update(
            eval_time=time.monotonic() - started,
            evaluated_role="blue",
            opponent_program_path=str(Path(domain._baseline_program_path()).resolve()),
            opponent_strategy_pool_enabled=True,
            opponent_strategy_pool_sample_size=4,
            env_family=domain.ENV_FAMILY,
            team_size=domain._team_size(active),
        )
        # PFSP bookkeeping stays out of LLM feedback to preserve the baseline's
        # feedback schema; only the actual opponent names and outcomes differ.
        atomic_json(
            profile_path(output, file_hash(program_path), schedule),
            [
                {
                    "name": row["opponent_strategy_name"],
                    "sha256": specs[row["opponent_strategy_name"]].get("sha256"),
                    "points": 1.0
                    if row["competition_capture_margin"] > 0
                    else 0.0
                    if row["competition_capture_margin"] < 0
                    else 0.5,
                    "margin": row["competition_capture_margin"],
                }
                for row in rows
            ],
        )
        return result
    except Exception as exc:
        error = repr(exc)
        # Match the original evaluator's failure contract and retry behavior.
        failure = policy_failure(exc, program_path, opponent_path, current_opponent, seed)
        return {"combined_score": 0.0, "error": str(exc), "env_family": domain.ENV_FAMILY,
                "artifacts": {FAILURE_ARTIFACT: failure}}
    finally:
        record = {
            "purpose": settings.get("purpose", "candidate"),
            "stage": schedule["stage"],
            "schedule_hash": digest(schedule),
            "candidate_sha256": file_hash(program_path),
            "games_completed": len(rows),
            "games_requested": 4,
            "games_attempted": attempted,
            "error": error,
            "policy_failure": failure,
            "seconds": time.monotonic() - started,
        }
        with (output / "evaluation_costs.jsonl").open("a") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")

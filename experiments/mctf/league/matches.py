"""Real Pyquaticus games with content-addressed, role-aware caching."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import multiprocessing
from pathlib import Path
import random
import sys

import numpy as np

from league.common import ROOT, atomic_json, digest, points, read_json, verify_policy


def domain():
    from benchmarks.multi_agent.pyquaticus.ctf import evaluator
    return evaluator


def play(task):
    focal, opponent = task["focal"], task["opponent"]
    verify_policy(focal)
    verify_policy(opponent)
    key = digest({"focal": focal["sha256"],
                  "opponent": opponent.get("sha256") or {k: opponent.get(k) for k in
                              ("id", "baseline", "mode", "action_space", "role_pattern")},
                  "role": task["role"], "seed": task["seed"],
                  "environment": task["environment"], "source_hash": task["source_hash"],
                  "adapter": "canonical_blue_both_v1"})
    cache = Path(task["cache_dir"]) / f"{key}.json"
    if cache.exists():
        stored = read_json(cache)
        if stored["key"] != key:
            raise ValueError("Corrupt match cache")
        return {**stored["result"], "opponent_id": opponent["id"],
                "opponent_strategy_name": opponent["name"], "cache_hit": True}
    ev = domain()
    random.seed(task["seed"])
    np.random.seed(task["seed"])
    candidate = ev._PolicyAdapter(focal["program_path"], canonical_blue_frame=True)
    other = None if opponent.get("baseline") else ev._PolicyAdapter(
        opponent["program_path"], canonical_blue_frame=True)
    role = task["role"]
    initial = {}
    build_env = ev._build_env
    def tracked_env(*args, **kwargs):
        env = build_env(*args, **kwargs)
        reset = env.reset
        def tracked_reset(*reset_args, **reset_kwargs):
            # Pyquaticus also samples from legacy global numpy RNG, not just
            # Gymnasium's seeded generator. Reset before any initial sampling.
            random.seed(task["seed"])
            np.random.seed(task["seed"])
            observation = reset(*reset_args, **reset_kwargs)
            for name in ("agent_position", "agent_heading", "agent_speed", "agent_has_flag", "agent_is_tagged"):
                if name in env.state:
                    initial[name] = np.asarray(env.state[name]).tolist()
            return observation
        env.reset = tracked_reset
        return env
    ev._build_env = tracked_env
    try:
        result = ev._simulate(
            blue_policy=candidate if role == "blue" else other,
            red_policy=other if role == "blue" else candidate,
            blue_policy_spec=opponent if role == "red" and opponent.get("baseline") else None,
            red_policy_spec=opponent if role == "blue" and opponent.get("baseline") else None,
            config=task["environment"], seed=task["seed"], evaluated_role=role,
        )
    finally:
        ev._build_env = build_env
    for key_name in ("combined_score", "competition_capture_margin", "competition_grab_margin", "competition_dense_tiebreak"):
        if not np.isfinite(result[key_name]):
            raise ValueError(f"Nonfinite match result: {key_name}")
    result.update(opponent_id=opponent["id"], opponent_strategy_name=opponent["name"],
                  focal_sha256=focal["sha256"], role=role,
                  flag_points=points(result["competition_capture_margin"]),
                  initial_state=initial, initial_state_hash=digest(initial))
    if opponent.get("baseline"):
        result["opponent_baseline"] = opponent["baseline"]
    atomic_json(cache, {"key": key, "result": result})
    return {**result, "cache_hit": False}


def evaluate_games(program_path, schedule, environment, cache_dir, source_hash, workers=4):
    code = Path(program_path).read_bytes()
    sha = hashlib.sha256(code).hexdigest()
    focal = {"program_path": str(Path(program_path).resolve()), "sha256": sha, "name": sha[:10]}
    tasks = [dict(focal=focal, opponent=opponent, role=role, seed=seed,
                  environment=environment, cache_dir=str(cache_dir), source_hash=source_hash)
             for opponent in schedule["opponents"] for seed in schedule["seeds"] for role in schedule["roles"]]
    if workers == 1:
        return [play(task) for task in tasks]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return list(pool.map(play, tasks))


def aggregate(rows, schedule, *, floor=None):
    from skydiscover.evaluation.multiagent_qd import build_multiagent_qd_result
    official = [r for r in rows if r.get("opponent_baseline")]
    if not official:
        raise ValueError("A league evaluation requires fixed official descriptor probes")
    expected = len(schedule["seeds"]) * len(schedule["roles"])
    profiles = {}
    for opponent in schedule["opponents"]:
        own = [r for r in rows if r["opponent_id"] == opponent["id"]]
        if len(own) != expected:
            raise ValueError("Incomplete schedule; a failed game is not a loss or zero score")
        profiles[opponent["id"]] = {
            "points": float(np.mean([r["flag_points"] for r in own])),
            "margin": float(np.mean([r["competition_capture_margin"] for r in own])),
            "grab_margin": float(np.mean([r["competition_grab_margin"] for r in own])),
            "dense_tiebreak": float(np.mean([r["competition_dense_tiebreak"] for r in own])),
            "weight": opponent["weight"], "games": len(own),
        }
    def weighted(key):
        return sum(p["weight"] * p[key] for p in profiles.values())
    official_points = float(np.mean([r["flag_points"] for r in official]))
    official_margin = float(np.mean([r["competition_capture_margin"] for r in official]))
    floor = floor or {"points": 0, "margin": -float("inf")}
    metrics = {
        "official_viable": float(official_points + 1e-12 >= floor["points"] and official_margin + 1e-12 >= floor["margin"]),
        "league_points": weighted("points"),
        "league_worst_margin": min(p["margin"] for p in profiles.values()),
        "league_mean_margin": weighted("margin"),
        "league_grab_margin": weighted("grab_margin"),
        "league_dense_tiebreak": weighted("dense_tiebreak"),
        "official_points": official_points, "official_mean_margin": official_margin,
        "official_opponent_wins": float(sum(r["competition_capture_margin"] > 0 for r in official)),
        "competition_capture_margin": weighted("margin"),
        "competition_grab_margin": weighted("grab_margin"),
        "competition_dense_tiebreak": weighted("dense_tiebreak"),
        "combined_score": weighted("margin") * 1e6 + weighted("grab_margin") * 1e3 + weighted("dense_tiebreak"),
        "league_games": len(rows), "official_games": len(official),
        "cache_hits": sum(r["cache_hit"] for r in rows),
        "opponent_profiles": profiles,
    }
    # Descriptor means and noise estimates always use the same official probes.
    result = build_multiagent_qd_result(metrics, official, descriptor_space="mctf_adaptive_hqd_v1")
    result["artifacts"].update(league_schedule=schedule, league_match_results=rows,
                               descriptor_protocol="fixed_official_only")
    return result


def execute(request):
    rows = evaluate_games(request["program_path"], request["schedule"], request["environment"],
                          request["cache_dir"], request["source_hash"], request.get("workers", 4))
    if request.get("raw_games"):
        return {"metrics": {"games": len(rows)}, "games": rows}
    return aggregate(rows, request["schedule"], floor=request.get("floor"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("response", type=Path)
    args = parser.parse_args()
    atomic_json(args.response, execute(read_json(args.request)))


if __name__ == "__main__":
    main()

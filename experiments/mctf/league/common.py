"""Immutable policies, experiment identities and deterministic match schedules."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

ROOT = Path(__file__).resolve().parents[1]
SIDES = ("main",)
SCHEMA_VERSION = 2
RUN_KIND = "historical_self_play"
INITIAL_PROGRAM = "benchmarks/multi_agent/pyquaticus/ctf/initial_program.py"
QUALITY = ["official_viable", "league_points", "league_worst_margin",
           "league_mean_margin", "official_points", "league_grab_margin",
           "league_dense_tiebreak"]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def snapshot(path, store, *, label, epoch=-1, run_id=None):
    code = Path(path).read_bytes()
    sha = hashlib.sha256(code).hexdigest()
    store = Path(store)
    store.mkdir(parents=True, exist_ok=True)
    target = store / f"{sha}.py"
    if target.exists():
        if target.read_bytes() != code:
            raise ValueError(f"Snapshot hash collision: {target}")
    else:
        target.write_bytes(code)
    return {"id": sha, "sha256": sha, "program_path": str(target.resolve()),
            "name": f"{label}_{sha[:10]}", "label": label, "epoch": epoch,
            "canonical_blue_frame": True, "origin_run_id": run_id}


def verify_policy(policy):
    if policy.get("baseline"):
        return
    actual = hashlib.sha256(Path(policy["program_path"]).read_bytes()).hexdigest()
    if actual != policy["sha256"]:
        raise ValueError(f"Policy changed: {policy['name']}")


def opponent_spec(policy):
    fields = ("id", "name", "sha256", "program_path", "canonical_blue_frame",
              "label", "epoch", "baseline", "mode", "action_space", "role_pattern", "origin_run_id")
    return {key: policy[key] for key in fields if key in policy}


def verify_owned_policy(policy, run_id, store):
    if policy.get("baseline"):
        expected = next((p for p in official_opponents() if p["id"] == policy["id"]), None)
        if expected is None or any(policy.get(k) != expected.get(k) for k in
                                   ("baseline", "mode", "action_space", "role_pattern")):
            raise ValueError("Only the four built-in official opponents are allowed")
        return
    if policy.get("origin_run_id") != run_id:
        raise ValueError("Historical policy belongs to a different run")
    expected = Path(store).resolve() / f"{policy['sha256']}.py"
    if Path(policy["program_path"]).resolve() != expected:
        raise ValueError("Historical policy must be a snapshot inside this run's policy store")
    verify_policy(policy)


def require_self_play_manifest(manifest):
    if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("run_kind") != RUN_KIND:
        raise ValueError("Legacy two-learner outputs are read-only; prepare a new historical-self-play run")
    if not manifest.get("run_id") or set(manifest.get("initial", {})) != set(SIDES):
        raise ValueError("Invalid single-learner run identity")


def source_fingerprint():
    # Includes vendored domain logic; cached games must never survive code changes.
    paths = []
    for directory in ("league", "skydiscover", "benchmarks/multi_agent", "pyquaticus/pyquaticus"):
        paths.extend((ROOT / directory).rglob("*.py"))
    return digest({str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(paths)})


def official_opponents():
    return [
        {"id": "official_noop", "name": "official_noop", "baseline": "noop"},
        {"id": "official_easy", "name": "official_easy", "baseline": "mixed", "mode": "competition_easy"},
        {"id": "official_medium", "name": "official_medium", "baseline": "mixed", "mode": "competition_medium"},
        {"id": "official_hard", "name": "official_hard", "baseline": "heuristic", "mode": "hard"},
    ]


def points(margin):
    return 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5


def pfsp_weights(rates, *, power=2.0, uniform_mix=0.15):
    """Prioritize difficult opponents without eliminating easy historical ones."""
    if not rates:
        return []
    if power <= 0 or not 0 <= uniform_mix <= 1:
        raise ValueError("Invalid PFSP parameters")
    if any(not math.isfinite(r) or not 0 <= r <= 1 for r in rates):
        raise ValueError("PFSP rates must be finite in [0, 1]")
    values = [(1 - rate) ** power for rate in rates]
    total = sum(values)
    probabilities = [v / total for v in values] if total else [1 / len(rates)] * len(rates)
    return [(1 - uniform_mix) * p + uniform_mix / len(rates) for p in probabilities]


def history_candidates(history, focus_id, limit, rng):
    unique = {p["id"]: p for p in history if p["id"] != focus_id}
    pool = list(unique.values())
    if len(pool) <= limit:
        return pool
    recent = pool[-max(1, limit // 2):]
    older = pool[:-len(recent)]
    return rng.sample(older, limit - len(recent)) + recent


def frozen_roster(history, rates, *, recent_id, seed, slots=3,
                  official_weight=0.50, recent_weight=0.25, uniform_mix=0.15):
    if slots < 1 or not 0 < official_weight < 1 or not 0 < recent_weight < 1 - official_weight:
        raise ValueError("Invalid roster settings")
    rng = random.Random(seed)
    unique = {p["id"]: p for p in history}
    focus = unique.get(recent_id)
    if unique and focus is None:
        raise ValueError("The recent champion must be in this run's published history")
    pool = [p for p in unique.values() if p["id"] != recent_id]
    remaining_weights = pfsp_weights([rates[p["id"]] for p in pool], uniform_mix=uniform_mix)
    selected = []
    sampling = dict(zip((p["id"] for p in pool), remaining_weights))
    while pool and len(selected) < slots:
        index = rng.choices(range(len(pool)), weights=remaining_weights, k=1)[0]
        selected.append(pool.pop(index))
        remaining_weights.pop(index)
    focus_weight = recent_weight
    history_weight = 1 - official_weight - focus_weight
    if not selected:
        focus_weight += history_weight
    if focus is None:
        official_weight = 1.0
    entries = [{**p, "weight": official_weight / 4, "bucket": "official"}
               for p in official_opponents()]
    if focus is not None:
        entries.append({**opponent_spec(focus), "weight": focus_weight, "bucket": "recent_self"})
    entries.extend({**opponent_spec(p), "weight": history_weight / len(selected), "bucket": "history"}
                   for p in selected)
    return {"opponents": entries, "selection_seed": seed,
            "pfsp_sampling_probabilities": sampling,
            "pfsp_point_rates": rates, "sampling": "weighted_without_replacement",
            "history_source": "current_run_only", "bootstrap_official_only": focus is None}


def validate_schedule(schedule):
    entries = schedule["opponents"]
    if not entries or len({p["id"] for p in entries}) != len(entries):
        raise ValueError("Empty or duplicate opponent schedule")
    weights = [p["weight"] for p in entries]
    if any(not math.isfinite(w) or w <= 0 for w in weights) or not math.isclose(sum(weights), 1):
        raise ValueError("Opponent weights must be positive and sum to one")
    if set(schedule["roles"]) != {"blue", "red"} or len(schedule["roles"]) != 2:
        raise ValueError("Both physical roles must appear exactly once")
    seeds = schedule["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Match seeds must be nonempty and unique")
    for policy in entries:
        verify_policy(policy)


@contextlib.contextmanager
def exclusive_run(path):
    import fcntl
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("This output directory already has a running writer") from exc
        yield

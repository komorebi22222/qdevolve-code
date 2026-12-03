# EVOLVE-BLOCK-START
"""MCTF/Pyquaticus-compatible baseline policy.

This file intentionally follows the official Pyquaticus competition strategy
shape: instantiate ``solution`` and call ``compute_action`` once per controlled
agent.  The evaluator can evolve this file directly, and the resulting
``best_program.py`` can be used as a ``solution.py``-style submission policy.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

NOOP_ACTION = 16
DISCRETE_HEADINGS = (180.0, 135.0, 90.0, 45.0, 0.0, -45.0, -90.0, -135.0)
VALID_PROFILES = {"aggressive", "balanced", "defensive"}
EPS = 1e-9


def _agent_sort_key(agent_id: str) -> tuple[int, str]:
    digits = "".join(ch for ch in str(agent_id) if ch.isdigit())
    return (int(digits) if digits else 10_000, str(agent_id))


def _angle180(deg: float) -> float:
    while deg > 180.0:
        deg -= 360.0
    while deg < -180.0:
        deg += 360.0
    return float(deg)


def _global_rect_to_abs_bearing(vec: np.ndarray) -> float:
    return _angle180(90.0 - math.degrees(math.atan2(float(vec[1]), float(vec[0]))))


def _nearest_discrete_action(rel_bearing: float, *, speed: float = 1.0) -> int:
    speed_offset = 0 if float(speed) >= 0.75 else 8
    idx = min(
        range(len(DISCRETE_HEADINGS)),
        key=lambda i: abs(_angle180(float(rel_bearing) - DISCRETE_HEADINGS[i])),
    )
    return int(speed_offset + idx)


def _action_towards(
    pos: np.ndarray,
    heading: float,
    target: np.ndarray,
    *,
    speed: float = 1.0,
) -> int:
    vec = np.asarray(target, dtype=np.float64) - np.asarray(pos, dtype=np.float64)
    if not np.all(np.isfinite(vec)) or np.linalg.norm(vec) < 0.25:
        return NOOP_ACTION
    abs_bearing = _global_rect_to_abs_bearing(vec)
    rel_bearing = _angle180(abs_bearing - float(heading))
    return _nearest_discrete_action(rel_bearing, speed=speed)


def _team_info(agent_id: str, global_state: dict[str, Any]) -> tuple[str, str, list[str], int]:
    agent_ids = sorted(
        {
            str(key[0])
            for key in global_state
            if isinstance(key, tuple) and len(key) == 2 and key[1] == "pos"
        },
        key=_agent_sort_key,
    )
    if not agent_ids:
        numeric = _agent_sort_key(agent_id)[0]
        team_size = 3 if numeric >= 3 else max(1, numeric + 1)
        team = "blue" if numeric < team_size else "red"
        return team, ("red" if team == "blue" else "blue"), [agent_id], 0

    half = max(1, len(agent_ids) // 2)
    idx = agent_ids.index(agent_id) if agent_id in agent_ids else 0
    team = "blue" if idx < half else "red"
    team_ids = agent_ids[:half] if team == "blue" else agent_ids[half:]
    role_idx = team_ids.index(agent_id) if agent_id in team_ids else 0
    return team, ("red" if team == "blue" else "blue"), team_ids, role_idx


def _field_point(global_state: dict[str, Any], name: str, fallback: tuple[float, float]) -> np.ndarray:
    value = global_state.get(name, fallback)
    return np.asarray(value, dtype=np.float64)


def _agent_value(
    global_state: dict[str, Any],
    agent_id: str,
    field: str,
    default: Any,
) -> Any:
    return global_state.get((agent_id, field), default)


def _opponent_ids(global_state: dict[str, Any], own_ids: list[str]) -> list[str]:
    all_ids = sorted(
        {
            str(key[0])
            for key in global_state
            if isinstance(key, tuple) and len(key) == 2 and key[1] == "pos"
        },
        key=_agent_sort_key,
    )
    own = set(own_ids)
    return [agent_id for agent_id in all_ids if agent_id not in own]


def _nearest_agent(
    global_state: dict[str, Any],
    pos: np.ndarray,
    candidates: list[str],
    *,
    require_untagged: bool = False,
) -> tuple[str | None, np.ndarray | None, float]:
    best_id = None
    best_pos = None
    best_dist = float("inf")
    for other_id in candidates:
        if require_untagged and bool(_agent_value(global_state, other_id, "is_tagged", False)):
            continue
        other_pos = np.asarray(_agent_value(global_state, other_id, "pos", pos), dtype=np.float64)
        dist = float(np.linalg.norm(other_pos - pos))
        if dist < best_dist:
            best_id = other_id
            best_pos = other_pos
            best_dist = dist
    return best_id, best_pos, best_dist


def _role_for(profile: str, role_idx: int, team_size: int) -> str:
    if team_size <= 1:
        return "attacker"
    plans = {
        "aggressive": ("attacker", "attacker", "defender"),
        "balanced": ("attacker", "support", "defender"),
        "defensive": ("attacker", "defender", "defender"),
    }
    plan = plans.get(profile, plans["balanced"])
    return plan[min(role_idx, len(plan) - 1)]


def _guard_point(
    own_flag: np.ndarray,
    opp_flag: np.ndarray,
    role_idx: int,
    profile: str,
) -> np.ndarray:
    direction = opp_flag - own_flag
    norm = float(np.linalg.norm(direction))
    if norm < EPS:
        direction = np.array([1.0, 0.0], dtype=np.float64)
        norm = 1.0
    unit = direction / norm
    side = np.array([-unit[1], unit[0]], dtype=np.float64)
    depth = {"aggressive": 0.42, "balanced": 0.30, "defensive": 0.18}.get(profile, 0.30)
    lateral = (role_idx - 1) * 7.0
    return own_flag + depth * direction + lateral * side


class solution:
    """Competition-shaped Pyquaticus policy used as the evolution seed."""

    def __init__(self, strategy_profile: str = "balanced"):
        profile = str(strategy_profile).strip().lower()
        self.strategy_profile = profile if profile in VALID_PROFILES else "balanced"

    def compute_action(
        self,
        agent_id: str,
        full_obs_normalized: dict,
        full_obs: dict,
        global_state: dict,
    ):
        if not isinstance(global_state, dict):
            return NOOP_ACTION

        team, opponent, team_ids, role_idx = _team_info(agent_id, global_state)
        opponent_ids = _opponent_ids(global_state, team_ids)
        role = _role_for(self.strategy_profile, role_idx, len(team_ids))

        pos = np.asarray(_agent_value(global_state, agent_id, "pos", (0.0, 0.0)), dtype=np.float64)
        heading = float(_agent_value(global_state, agent_id, "heading", 0.0))
        own_flag = _field_point(global_state, f"{team}_flag_pos", (0.0, 0.0))
        enemy_flag = _field_point(global_state, f"{opponent}_flag_pos", (0.0, 0.0))
        own_home = _field_point(global_state, f"{team}_flag_home", tuple(own_flag))

        if bool(_agent_value(global_state, agent_id, "is_tagged", False)):
            return _action_towards(pos, heading, own_home, speed=1.0)

        if bool(_agent_value(global_state, agent_id, "has_flag", False)):
            return _action_towards(pos, heading, own_home, speed=1.0)

        enemy_carriers = [
            opp_id
            for opp_id in opponent_ids
            if bool(_agent_value(global_state, opp_id, "has_flag", False))
        ]
        if enemy_carriers:
            _, carrier_pos, _ = _nearest_agent(global_state, pos, enemy_carriers)
            if carrier_pos is not None:
                return _action_towards(pos, heading, carrier_pos, speed=1.0)

        teammate_carriers = [
            mate_id
            for mate_id in team_ids
            if mate_id != agent_id and bool(_agent_value(global_state, mate_id, "has_flag", False))
        ]
        if teammate_carriers and role != "defender":
            _, carrier_pos, _ = _nearest_agent(global_state, pos, teammate_carriers)
            if carrier_pos is not None:
                escort = 0.65 * carrier_pos + 0.35 * own_home
                return _action_towards(pos, heading, escort, speed=1.0)

        if role == "defender":
            _, intruder_pos, intruder_dist = _nearest_agent(
                global_state,
                own_flag,
                opponent_ids,
                require_untagged=True,
            )
            alert_radius = {"aggressive": 22.0, "balanced": 32.0, "defensive": 46.0}.get(
                self.strategy_profile,
                32.0,
            )
            if intruder_pos is not None and intruder_dist < alert_radius:
                return _action_towards(pos, heading, intruder_pos, speed=1.0)
            return _action_towards(
                pos,
                heading,
                _guard_point(own_flag, enemy_flag, role_idx, self.strategy_profile),
                speed=0.5,
            )

        if role == "support":
            _, nearest_opp_pos, nearest_opp_dist = _nearest_agent(
                global_state,
                own_flag,
                opponent_ids,
                require_untagged=True,
            )
            if nearest_opp_pos is not None and nearest_opp_dist < 28.0:
                return _action_towards(pos, heading, nearest_opp_pos, speed=1.0)
            staging = 0.55 * enemy_flag + 0.45 * own_flag
            return _action_towards(pos, heading, staging, speed=1.0)

        return _action_towards(pos, heading, enemy_flag, speed=1.0)


# EVOLVE-BLOCK-END

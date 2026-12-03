# EVOLVE-BLOCK-START
"""Deterministic QD pilot calibration policy.

Style: posture=midfield, anchor rotation=rotating, variant=2.
The policy is intentionally simple: it turns two interpretable behavior knobs
into movement, while descriptors are still measured from full game trajectories.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

NOOP_ACTION = 16
DISCRETE_HEADINGS = (180.0, 135.0, 90.0, 45.0, 0.0, -45.0, -90.0, -135.0)
POSTURE_DEPTH = 0.440000
ROLE_GAP = 0.250000
LATERAL_SPACING = 11.000000
ROTATION_MODE = "rotating"
ROTATION_PERIOD = 170


def _sort_key(agent_id: str) -> tuple[int, str]:
    digits = "".join(char for char in str(agent_id) if char.isdigit())
    return (int(digits) if digits else 10_000, str(agent_id))


def _angle180(value: float) -> float:
    return float((value + 180.0) % 360.0 - 180.0)


def _action_towards(position: np.ndarray, heading: float, target: np.ndarray) -> int:
    delta = np.asarray(target, dtype=np.float64) - np.asarray(position, dtype=np.float64)
    distance = float(np.linalg.norm(delta))
    if not np.all(np.isfinite(delta)) or distance < 0.8:
        return NOOP_ACTION
    absolute_bearing = _angle180(
        90.0 - math.degrees(math.atan2(float(delta[1]), float(delta[0])))
    )
    relative_bearing = _angle180(absolute_bearing - float(heading))
    index = min(
        range(len(DISCRETE_HEADINGS)),
        key=lambda idx: abs(_angle180(relative_bearing - DISCRETE_HEADINGS[idx])),
    )
    speed_offset = 8 if distance < 7.0 else 0
    return int(speed_offset + index)


def _agent_value(state: dict[str, Any], agent_id: str, field: str, default: Any) -> Any:
    return state.get((agent_id, field), default)


def _team_context(agent_id: str, state: dict[str, Any]) -> tuple[str, str, list[str], int]:
    ids = sorted(
        {
            str(key[0])
            for key in state
            if isinstance(key, tuple) and len(key) == 2 and key[1] == "pos"
        },
        key=_sort_key,
    )
    half = max(1, len(ids) // 2)
    index = ids.index(agent_id) if agent_id in ids else 0
    team = "blue" if index < half else "red"
    team_ids = ids[:half] if team == "blue" else ids[half:]
    role_index = team_ids.index(agent_id) if agent_id in team_ids else 0
    opponent = "red" if team == "blue" else "blue"
    return team, opponent, team_ids, role_index


class solution:
    def __init__(self):
        self._calls = 0

    def reset(self) -> None:
        self._calls = 0

    def _anchor_index(self, team_size: int) -> int:
        completed_steps = self._calls // max(1, team_size)
        phase = completed_steps // max(1, ROTATION_PERIOD)
        if ROTATION_MODE == "fixed":
            return 0
        if ROTATION_MODE == "partial":
            return int(phase % min(2, team_size))
        return int(phase % team_size)

    def compute_action(
        self,
        agent_id: str,
        full_obs_normalized: dict,
        full_obs: dict,
        global_state: dict,
    ) -> int:
        if not isinstance(global_state, dict):
            return NOOP_ACTION

        team, opponent, team_ids, role_index = _team_context(agent_id, global_state)
        anchor_index = self._anchor_index(len(team_ids))
        self._calls += 1

        position = np.asarray(
            _agent_value(global_state, agent_id, "pos", (0.0, 0.0)),
            dtype=np.float64,
        )
        heading = float(_agent_value(global_state, agent_id, "heading", 0.0))
        own_home = np.asarray(
            global_state.get(f"{team}_flag_home", (0.0, 0.0)),
            dtype=np.float64,
        )
        enemy_home = np.asarray(
            global_state.get(f"{opponent}_flag_home", (0.0, 0.0)),
            dtype=np.float64,
        )

        if bool(_agent_value(global_state, agent_id, "is_tagged", False)):
            return _action_towards(position, heading, own_home)
        if bool(_agent_value(global_state, agent_id, "has_flag", False)):
            return _action_towards(position, heading, own_home)

        attack_axis = enemy_home - own_home
        axis_norm = max(float(np.linalg.norm(attack_axis)), 1.0e-9)
        attack_unit = attack_axis / axis_norm
        lateral_unit = np.array([-attack_unit[1], attack_unit[0]], dtype=np.float64)

        if role_index == anchor_index:
            depth = POSTURE_DEPTH - (2.0 / 3.0) * ROLE_GAP
        else:
            depth = POSTURE_DEPTH + (1.0 / 3.0) * ROLE_GAP
        depth = float(np.clip(depth, 0.05, 0.82))
        lateral = (role_index - 0.5 * (len(team_ids) - 1)) * LATERAL_SPACING
        target = own_home + depth * attack_axis + lateral * lateral_unit
        return _action_towards(position, heading, target)


# EVOLVE-BLOCK-END

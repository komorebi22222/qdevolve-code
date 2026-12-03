# EVOLVE-BLOCK-START
"""Official PyQuaticus competition_easy seed policy for the fixed 3v3 CTF task.

The public baseline is environment-bound: it receives a PyQuaticusEnv object
when it is constructed.  SkyDiscover policies instead receive global state at
each control step, so this source reproduces the public mixed-role
competition_easy controller in the benchmark's fixed 160m x 80m arena.

For a three-agent team, the role pattern is attacker, defender, attacker.
Actions are Aquaticus Field Point (AFP) labels, exactly like the public
competition_easy controller.
"""

from __future__ import annotations

import math
from typing import Any


NOOP_ACTION = 16
DEFAULT_ROLE_PATTERN = ("attacker", "defender", "attacker")
FIELD_WIDTH = 160.0
FIELD_HEIGHT = 80.0
FIELD_POINTS = {
    "SC": (0.50, 0.25),
    "CFX": (0.875, 0.50),
    "PC": (0.50, 0.75),
    "CF": (0.125, 0.50),
    "PM": (0.375, 0.75),
    "SM": (0.375, 0.25),
}


def _agent_sort_key(agent_id: str) -> tuple[int, str]:
    digits = "".join(ch for ch in str(agent_id) if ch.isdigit())
    return (int(digits) if digits else 10_000, str(agent_id))


def _agent_ids(global_state: dict[str, Any]) -> list[str]:
    return sorted(
        {
            str(key[0])
            for key in global_state
            if isinstance(key, tuple) and len(key) == 2 and key[1] == "pos"
        },
        key=_agent_sort_key,
    )


def _team_context(agent_id: str, global_state: dict[str, Any]) -> tuple[int, bool]:
    """Return the within-team index and whether this agent is on red."""
    agent_ids = _agent_ids(global_state)
    if agent_ids:
        team_size = max(1, len(agent_ids) // 2)
        index = agent_ids.index(agent_id) if agent_id in agent_ids else 0
        return index % team_size, index >= team_size

    numeric = _agent_sort_key(agent_id)[0]
    return numeric % 3, numeric >= 3


def _xy(value: Any) -> tuple[float, float]:
    try:
        return float(value[0]), float(value[1])
    except (IndexError, KeyError, TypeError, ValueError):
        return (0.0, 0.0)


def _distance(left: tuple[float, float], right: tuple[float, float]) -> float:
    return math.hypot(left[0] - right[0], left[1] - right[1])


def _physical_label(goal: str, is_red: bool) -> str:
    """Mirror a logical AFP label exactly as PyQuaticus does for red."""
    label = str(goal)
    if not is_red:
        return label
    if "P" in label:
        label = "S" + label[1:]
    elif "S" in label:
        label = "P" + label[1:]
    if "X" not in label and label not in {"SC", "CC", "PC"}:
        label += "X"
    elif label not in {"SC", "CC", "PC"}:
        label = label[:-1]
    return label


def _goal_position(goal: str, is_red: bool) -> tuple[float, float]:
    label = _physical_label(goal, is_red)
    x_fraction, y_fraction = FIELD_POINTS.get(label, FIELD_POINTS["SC"])
    return (x_fraction * FIELD_WIDTH, y_fraction * FIELD_HEIGHT)


class solution:
    """Mixed attacker/defender public competition_easy seed."""

    action_space = "afp"
    supports_afp_actions = True

    def __init__(self) -> None:
        self._goals: dict[str, str] = {}

    def reset(self) -> None:
        """The evaluator calls this once at the beginning of every rollout."""
        self._goals.clear()

    def _attacker_action(
        self,
        agent_id: str,
        position: tuple[float, float],
        is_red: bool,
        is_tagged: bool,
    ) -> str:
        goal = self._goals.get(agent_id, "SC")
        target = _goal_position(goal, is_red)

        # This ordering follows BaseAttacker(mode="competition_easy").
        if is_tagged:
            goal = "SC"
        if _distance(position, target) <= 2.5:
            if goal == "SC":
                goal = "CFX"
            elif goal == "CFX":
                goal = "PC"
            elif goal == "PC":
                goal = "CF"
            elif goal == "CF":
                goal = "SC"
        if goal == "CF" and _distance(position, target) <= 6.0:
            goal = "SC"

        self._goals[agent_id] = goal
        return goal

    def _defender_action(
        self,
        agent_id: str,
        position: tuple[float, float],
        is_red: bool,
        is_tagged: bool,
    ) -> str:
        goal = self._goals.get(agent_id, "PM")
        target = _goal_position(goal, is_red)

        # This ordering follows BaseDefender(mode="competition_easy").
        if is_tagged:
            goal = "SC"
        if _distance(position, target) <= 2.5:
            goal = "PM" if goal == "SM" else "SM"

        self._goals[agent_id] = goal
        return goal

    def compute_action(
        self,
        agent_id: str,
        full_obs_normalized: dict,
        full_obs: dict,
        global_state: dict,
        config: dict | None = None,
    ) -> str:
        del full_obs_normalized, full_obs, config
        team_index, is_red = _team_context(agent_id, global_state)
        role = DEFAULT_ROLE_PATTERN[team_index % len(DEFAULT_ROLE_PATTERN)]
        position = _xy(global_state.get((agent_id, "pos"), (0.0, 0.0)))
        is_tagged = bool(global_state.get((agent_id, "is_tagged"), False))

        if role == "defender":
            return self._defender_action(agent_id, position, is_red, is_tagged)
        return self._attacker_action(agent_id, position, is_red, is_tagged)


# EVOLVE-BLOCK-END

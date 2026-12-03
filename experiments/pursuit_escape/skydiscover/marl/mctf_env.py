"""A cooperative-team training wrapper around the project's MCTF evaluator."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from benchmarks.multi_agent.pyquaticus.ctf import evaluator as ctf_evaluator


OFFICIAL_OPPONENTS: tuple[dict[str, Any], ...] = (
    {"name": "official_noop", "baseline": "noop", "action_space": "discrete"},
    {
        "name": "official_competition_easy",
        "baseline": "mixed",
        "mode": "competition_easy",
        "action_space": "afp",
    },
    {
        "name": "official_competition_medium",
        "baseline": "mixed",
        "mode": "competition_medium",
        "action_space": "continuous",
    },
    {
        "name": "official_heuristic_hard",
        "baseline": "heuristic",
        "mode": "hard",
        "action_space": "continuous",
    },
)


@dataclass(frozen=True)
class RewardWeights:
    """Weights for a bounded team reward aligned with the evaluator ordering."""

    capture: float = 10.0
    opponent_capture: float = 10.0
    grab: float = 1.0
    opponent_grab: float = 1.0
    tag: float = 0.10
    opponent_tag: float = 0.10
    collision: float = 0.05
    oob: float = 0.20
    potential: float = 0.05
    step: float = 0.0


@dataclass
class TeamTransition:
    observations: np.ndarray
    state: np.ndarray
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any] = field(default_factory=dict)


class MCTFTeamEnv:
    """Expose one trainable team while an official policy controls the other team."""

    def __init__(
        self,
        *,
        config: dict[str, Any] | None = None,
        opponents: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
        action_space: str = "discrete",
        controlled_role: str = "alternate",
        seed: int = 42,
        reward_weights: RewardWeights | None = None,
    ) -> None:
        self.config = ctf_evaluator._merge_config(ctf_evaluator.DEFAULT_CONFIG, config or {})
        self.team_size = int(self.config.get("team_size", 3))
        if self.team_size < 1 or self.team_size > 3:
            raise ValueError("MCTF training supports team_size in [1, 3]")

        self.action_space_name = str(action_space).strip().lower()
        if self.action_space_name not in {"discrete", "afp"}:
            raise ValueError("action_space must be 'discrete' or 'afp'")
        self.config["action_space"] = self.action_space_name

        self.controlled_role_mode = str(controlled_role).strip().lower()
        if self.controlled_role_mode not in {"blue", "red", "alternate", "random"}:
            raise ValueError("controlled_role must be blue, red, alternate, or random")
        self.opponents = tuple(copy.deepcopy(opponents or OFFICIAL_OPPONENTS))
        if not self.opponents:
            raise ValueError("At least one opponent specification is required")

        self.base_seed = int(seed)
        self.rng = random.Random(self.base_seed)
        self.reward_weights = reward_weights or RewardWeights()
        self.episode_index = 0
        self.total_steps = 0

        self.env: Any | None = None
        self.official_policy: Any | None = None
        self.Team: Any | None = None
        self.controlled_role = "blue"
        self.controlled_ids: list[str] = []
        self.opponent_ids: list[str] = []
        self.controlled_indices = np.empty(0, dtype=np.int64)
        self.opponent_indices = np.empty(0, dtype=np.int64)
        self.current_obs: dict[str, np.ndarray] = {}
        self.current_info: dict[str, dict[str, Any]] = {}
        self.current_opponent: dict[str, Any] = {}
        self.afp_labels: tuple[str, ...] = ()
        self.observation_dim = 0
        self.actor_input_dim = 0
        self.state_dim = 0
        self.action_dim = 0
        self._previous_oob = np.empty(0, dtype=bool)
        self._previous_potential = 0.0
        self._episode_steps = 0

    @property
    def max_episode_steps(self) -> int:
        return ctf_evaluator._max_rollout_steps(self.config)

    def _next_role(self) -> str:
        if self.controlled_role_mode in {"blue", "red"}:
            return self.controlled_role_mode
        if self.controlled_role_mode == "random":
            return self.rng.choice(("blue", "red"))
        return "blue" if self.episode_index % 2 == 0 else "red"

    def _close_live_env(self) -> None:
        if self.env is not None and hasattr(self.env, "close"):
            self.env.close()
        self.env = None
        self.official_policy = None

    def reset(self, seed: int | None = None) -> TeamTransition:
        """Start a game with a sampled official opponent and controlled side."""
        self._close_live_env()
        episode_seed = self.base_seed + self.episode_index if seed is None else int(seed)
        self.controlled_role = self._next_role()
        self.current_opponent = copy.deepcopy(self.rng.choice(self.opponents))

        blue_spec = self.current_opponent if self.controlled_role == "red" else None
        red_spec = self.current_opponent if self.controlled_role == "blue" else None
        self.env = ctf_evaluator._build_env(
            self.config,
            seed=episode_seed,
            blue_policy_spec=blue_spec,
            red_policy_spec=red_spec,
        )
        _PyQuaticusEnv, self.Team = ctf_evaluator._import_pyquaticus()
        self.official_policy = ctf_evaluator._build_official_baseline(
            self.current_opponent, self.env
        )

        self.current_obs, self.current_info = self.env.reset(seed=episode_seed)
        reset_fn = getattr(self.official_policy, "reset", None)
        if callable(reset_fn):
            reset_fn()

        blue_ids, red_ids = ctf_evaluator._team_agent_ids(self.env, self.Team)
        blue_indices, red_indices = ctf_evaluator._team_agent_indices(self.env, self.Team)
        if self.controlled_role == "blue":
            self.controlled_ids, self.opponent_ids = blue_ids, red_ids
            self.controlled_indices = np.asarray(blue_indices, dtype=np.int64)
            self.opponent_indices = np.asarray(red_indices, dtype=np.int64)
        else:
            self.controlled_ids, self.opponent_ids = red_ids, blue_ids
            self.controlled_indices = np.asarray(red_indices, dtype=np.int64)
            self.opponent_indices = np.asarray(blue_indices, dtype=np.int64)

        if self.action_space_name == "afp":
            for agent_id in self.controlled_ids:
                self.env.act_space_checked[agent_id] = True
                self.env.act_space_match[agent_id] = False

        self.afp_labels = tuple(str(label) for label in self.env.aquaticus_field_points)
        self.action_dim = 17 if self.action_space_name == "discrete" else len(self.afp_labels)
        first_obs = np.asarray(self.current_obs[self.controlled_ids[0]], dtype=np.float32).reshape(-1)
        self.observation_dim = int(first_obs.size)
        self.actor_input_dim = self.observation_dim + self.team_size
        initial_state = self._central_state()
        self.state_dim = int(initial_state.size)
        self._previous_oob = np.asarray(self.env.state["agent_oob"], dtype=bool).copy()
        self._previous_potential = self._team_potential(self.env.state)
        self._episode_steps = 0

        self.episode_index += 1
        return TeamTransition(
            observations=self._team_observations(),
            state=initial_state,
            reward=0.0,
            terminated=False,
            truncated=False,
            info={
                "episode_seed": episode_seed,
                "controlled_role": self.controlled_role,
                "opponent": self.current_opponent.get("name", "unknown"),
            },
        )

    def _team_observations(self) -> np.ndarray:
        observations = []
        for slot, agent_id in enumerate(self.controlled_ids):
            local = np.asarray(self.current_obs[agent_id], dtype=np.float32).reshape(-1)
            slot_encoding = np.zeros(self.team_size, dtype=np.float32)
            slot_encoding[slot] = 1.0
            observations.append(np.concatenate((local, slot_encoding), dtype=np.float32))
        return np.stack(observations, axis=0)

    def _central_state(self) -> np.ndarray:
        normalized = np.asarray(self.env.get_state(), dtype=np.float32).reshape(-1)
        role_indicator = np.asarray(
            [1.0 if self.controlled_role == "blue" else -1.0], dtype=np.float32
        )
        return np.concatenate((normalized, role_indicator), dtype=np.float32)

    def _raw_controlled_actions(self, actions: np.ndarray) -> dict[str, Any]:
        actions = np.asarray(actions, dtype=np.int64).reshape(-1)
        if actions.shape != (self.team_size,):
            raise ValueError(
                f"Expected {self.team_size} controlled actions, got shape {actions.shape}"
            )
        if np.any(actions < 0) or np.any(actions >= self.action_dim):
            raise ValueError(f"Actions must be in [0, {self.action_dim - 1}]")
        if self.action_space_name == "afp":
            return {
                agent_id: self.afp_labels[int(action)]
                for agent_id, action in zip(self.controlled_ids, actions)
            }
        return {
            agent_id: int(action)
            for agent_id, action in zip(self.controlled_ids, actions)
        }

    def _official_actions(self) -> dict[str, Any]:
        return ctf_evaluator._compute_team_actions(
            self.official_policy,
            self.opponent_ids,
            self.current_obs,
            self.current_info,
            self.env,
            self.config,
        )

    def _team_potential(self, state: dict[str, Any]) -> float:
        """Potential for flag progress; its discounted difference shapes sparse events."""
        own_team = 0 if self.controlled_role == "blue" else 1
        opponent_team = 1 - own_team
        own_flag_home = np.asarray(state["flag_home"][own_team], dtype=np.float64)
        opponent_flag = np.asarray(state["flag_position"][opponent_team], dtype=np.float64)
        positions = np.asarray(state["agent_position"], dtype=np.float64)
        has_flag = np.asarray(state["agent_has_flag"], dtype=bool)
        field_diagonal = max(1.0, float(np.linalg.norm(np.asarray(self.env.env_size))))

        values: list[float] = []
        for index in self.controlled_indices:
            target = own_flag_home if has_flag[index] else opponent_flag
            values.append(-float(np.linalg.norm(positions[index] - target)) / field_diagonal)

        opponent_carriers = [
            int(index) for index in self.opponent_indices if bool(has_flag[index])
        ]
        if opponent_carriers:
            carrier_position = positions[opponent_carriers[0]]
            defender_distance = min(
                float(np.linalg.norm(positions[index] - carrier_position))
                for index in self.controlled_indices
            )
            values.append(-defender_distance / field_diagonal)
        return float(np.mean(values)) if values else 0.0

    def _team_reward(self) -> tuple[float, dict[str, float]]:
        state = self.env.state
        previous = self.env.prev_state
        own_team = 0 if self.controlled_role == "blue" else 1
        opponent_team = 1 - own_team
        weights = self.reward_weights

        own_capture = float(state["captures"][own_team] - previous["captures"][own_team])
        opp_capture = float(
            state["captures"][opponent_team] - previous["captures"][opponent_team]
        )
        own_grab = float(state["grabs"][own_team] - previous["grabs"][own_team])
        opp_grab = float(state["grabs"][opponent_team] - previous["grabs"][opponent_team])
        own_tag = float(state["tags"][own_team] - previous["tags"][own_team])
        opp_tag = float(state["tags"][opponent_team] - previous["tags"][opponent_team])

        collision_delta = np.asarray(state["agent_collisions"], dtype=np.float64) - np.asarray(
            previous["agent_collisions"], dtype=np.float64
        )
        own_collisions = float(np.sum(collision_delta[self.controlled_indices]))
        current_oob = np.asarray(state["agent_oob"], dtype=bool)
        entered_oob = np.logical_and(current_oob, np.logical_not(self._previous_oob))
        own_oob = float(np.sum(entered_oob[self.controlled_indices]))
        self._previous_oob = current_oob.copy()

        potential = self._team_potential(state)
        potential_delta = potential - self._previous_potential
        self._previous_potential = potential

        components = {
            "capture": own_capture,
            "opponent_capture": opp_capture,
            "grab": own_grab,
            "opponent_grab": opp_grab,
            "tag": own_tag,
            "opponent_tag": opp_tag,
            "collision": own_collisions,
            "oob": own_oob,
            "potential_delta": potential_delta,
        }
        reward = (
            weights.capture * own_capture
            - weights.opponent_capture * opp_capture
            + weights.grab * own_grab
            - weights.opponent_grab * opp_grab
            + weights.tag * own_tag
            - weights.opponent_tag * opp_tag
            - weights.collision * own_collisions
            - weights.oob * own_oob
            + weights.potential * potential_delta
            + weights.step
        )
        return float(reward), components

    def step(self, actions: np.ndarray) -> TeamTransition:
        if self.env is None:
            raise RuntimeError("Call reset() before step()")
        action_dict = self._raw_controlled_actions(actions)
        action_dict.update(self._official_actions())
        obs, _unused_rewards, terminated, truncated, info = self.env.step(action_dict)
        self.current_obs = obs
        self.current_info = info
        self.total_steps += 1
        self._episode_steps += 1

        is_terminated = bool(terminated.get("__all__", False))
        is_truncated = bool(truncated.get("__all__", False)) or (
            self._episode_steps >= self.max_episode_steps
        )
        reward, components = self._team_reward()
        return TeamTransition(
            observations=self._team_observations(),
            state=self._central_state(),
            reward=reward,
            terminated=is_terminated,
            truncated=is_truncated,
            info={
                "controlled_role": self.controlled_role,
                "opponent": self.current_opponent.get("name", "unknown"),
                "reward_components": components,
                "captures": np.asarray(self.env.state["captures"], dtype=int).tolist(),
                "grabs": np.asarray(self.env.state["grabs"], dtype=int).tolist(),
            },
        )

    def close(self) -> None:
        self._close_live_env()

    def __enter__(self) -> "MCTFTeamEnv":
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

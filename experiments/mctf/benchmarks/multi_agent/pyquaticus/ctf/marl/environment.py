"""Training environment that reuses the QD/AdaEvolve PyQuaticus protocol."""

from __future__ import annotations

import importlib.util
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import yaml


HERE = Path(__file__).resolve().parent
CTF_DIR = HERE.parent
REPO_ROOT = HERE.parents[4]


@dataclass(frozen=True)
class RewardConfig:
    capture: float = 10.0
    grab: float = 1.0
    tag: float = 0.1
    collision: float = 0.05
    out_of_bounds: float = 0.1
    potential: float = 0.2
    tactical_potential: float = 0.0
    potential_gamma: float = 0.99
    clip: float = 20.0

    @classmethod
    def from_mapping(cls, values: dict[str, Any] | None) -> "RewardConfig":
        values = dict(values or {})
        known = {field_name for field_name in cls.__dataclass_fields__}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"Unknown reward configuration keys: {unknown}")
        return cls(**{key: float(value) for key, value in values.items()})


def load_evaluator(path: str | Path | None = None) -> ModuleType:
    evaluator_path = Path(path or (CTF_DIR / "evaluator.py")).resolve()
    if not evaluator_path.is_file():
        raise FileNotFoundError(f"MCTF evaluator not found: {evaluator_path}")
    for import_path in (REPO_ROOT, evaluator_path.parent):
        if str(import_path) not in sys.path:
            sys.path.insert(0, str(import_path))
    module_name = f"mctf_marl_evaluator_{abs(hash(str(evaluator_path)))}"
    spec = importlib.util.spec_from_file_location(module_name, evaluator_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load evaluator module from {evaluator_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_benchmark_config(path: str | Path, evaluator: ModuleType) -> dict[str, Any]:
    config_path = Path(path).resolve()
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a YAML mapping in {config_path}")
    config = evaluator._merge_config(evaluator.DEFAULT_CONFIG, payload)
    config["render_mode"] = None
    config["action_space"] = "discrete"
    return config


def _agent_sort_key(agent_id: str) -> tuple[int, str]:
    digits = "".join(char for char in str(agent_id) if char.isdigit())
    return (int(digits) if digits else 10_000, str(agent_id))


class MCTFTrainingEnv:
    """One trainable team versus an official/configured opponent pool.

    The wrapper deliberately constructs environments through the existing CTF
    evaluator. This keeps geometry, observations, action dispatch, and opponent
    implementations identical to the QD/AdaEvolve experiments.
    """

    def __init__(
        self,
        *,
        benchmark_config: str | Path,
        train_role: str = "blue",
        action_mode: str = "discrete",
        seed: int = 42,
        max_episode_steps: int | None = None,
        action_repeat: int = 1,
        afp_action_labels: list[str] | tuple[str, ...] | None = None,
        opponent_curriculum: dict[str, Any] | None = None,
        reward_config: dict[str, Any] | RewardConfig | None = None,
        evaluator_path: str | Path | None = None,
    ) -> None:
        self.evaluator = load_evaluator(evaluator_path)
        self.config_path = Path(benchmark_config).resolve()
        self.config = load_benchmark_config(self.config_path, self.evaluator)
        self.train_role = str(train_role).strip().lower()
        if self.train_role not in {"blue", "red"}:
            raise ValueError("train_role must be 'blue' or 'red'")
        self.action_mode = str(action_mode).strip().lower()
        if self.action_mode not in {"discrete", "afp"}:
            raise ValueError("action_mode must be 'discrete' or 'afp'")
        self.config["action_space"] = self.action_mode
        self.config["evaluated_role"] = self.train_role
        self.base_seed = int(seed)
        self.rng = random.Random(self.base_seed)
        self.max_episode_steps = (
            None if max_episode_steps is None else max(1, int(max_episode_steps))
        )
        self.action_repeat = max(1, int(action_repeat))
        self._configured_afp_action_labels = (
            None
            if afp_action_labels is None
            else [str(label).strip() for label in afp_action_labels]
        )
        if self._configured_afp_action_labels is not None:
            if self.action_mode != "afp":
                raise ValueError("afp_action_labels can only be used with action_mode='afp'")
            if not self._configured_afp_action_labels:
                raise ValueError("afp_action_labels must not be empty")
            if len(set(self._configured_afp_action_labels)) != len(
                self._configured_afp_action_labels
            ):
                raise ValueError("afp_action_labels must not contain duplicates")
        self.opponent_curriculum = dict(opponent_curriculum or {})
        self.training_progress = 0.0
        self.current_curriculum_stage = -1
        self.reward_config = (
            reward_config
            if isinstance(reward_config, RewardConfig)
            else RewardConfig.from_mapping(reward_config)
        )
        self.env: Any | None = None
        self.opponent_policy: Any | None = None
        self.own_ids: list[str] = []
        self.opponent_ids: list[str] = []
        self.all_ids: list[str] = []
        self.obs: dict[str, Any] = {}
        self.info: dict[str, Any] = {}
        self.episode_steps = 0
        self.episode_decisions = 0
        self.episode_index = 0
        self.current_seed = self.base_seed
        self.current_opponent: dict[str, Any] = {}
        self._pool_entries = self._load_opponent_entries()
        self._previous_snapshot: dict[str, Any] | None = None
        self._episode_reward_components: dict[str, float] = {}

    def _load_opponent_entries(self) -> list[dict[str, Any]]:
        pool = self.evaluator._get_opponent_strategy_pool(self.config)
        entries = list((pool or {}).get("entries") or [])
        if not entries:
            entries = [
                {
                    "name": "official_noop",
                    "baseline": "noop",
                    "mode": "competition_easy",
                    "action_space": "discrete",
                    "program_path": str(CTF_DIR / "initial_program.py"),
                    "config_overrides": {},
                }
            ]
        return [dict(entry) for entry in entries]

    @property
    def n_agents(self) -> int:
        return len(self.own_ids)

    @property
    def obs_dim(self) -> int:
        if not self.own_ids:
            raise RuntimeError("Call reset() before reading obs_dim")
        return int(np.asarray(self.obs[self.own_ids[0]]).size)

    @property
    def state_dim(self) -> int:
        if self.env is None:
            raise RuntimeError("Call reset() before reading state_dim")
        return int(self._central_state().size)

    @property
    def n_actions(self) -> int:
        if self.env is None or not self.own_ids:
            raise RuntimeError("Call reset() before reading n_actions")
        if self.action_mode == "afp" and self._configured_afp_action_labels is not None:
            return len(self._configured_afp_action_labels)
        action_space = self.env.action_spaces[self.own_ids[0]]
        if not hasattr(action_space, "n"):
            raise TypeError(f"MARL value baselines require a discrete action space, got {action_space}")
        return int(action_space.n)

    @property
    def action_labels(self) -> list[str] | None:
        if self.action_mode != "afp":
            return None
        if self.env is None:
            raise RuntimeError("Call reset() before reading action_labels")
        available = [str(label) for label in self.env.aquaticus_field_points]
        if self._configured_afp_action_labels is None:
            return available
        unknown = sorted(set(self._configured_afp_action_labels) - set(available))
        if unknown:
            raise ValueError(f"Unknown AFP action labels: {unknown}")
        return list(self._configured_afp_action_labels)

    def set_training_progress(self, progress: float) -> None:
        self.training_progress = float(np.clip(progress, 0.0, 1.0))

    def _curriculum_stage(self) -> tuple[int, dict[str, Any] | None]:
        if not bool(self.opponent_curriculum.get("enabled", False)):
            return -1, None
        stages = list(self.opponent_curriculum.get("stages") or [])
        if not stages:
            raise ValueError("Enabled opponent_curriculum requires at least one stage")
        for index, raw_stage in enumerate(stages):
            stage = dict(raw_stage or {})
            if self.training_progress <= float(stage.get("until_fraction", 1.0)):
                return index, stage
        return len(stages) - 1, dict(stages[-1] or {})

    def _choose_opponent(self, opponent_index: int | None) -> dict[str, Any]:
        if opponent_index is None:
            stage_index, stage = self._curriculum_stage()
            self.current_curriculum_stage = stage_index
            if stage is None:
                return dict(self.rng.choice(self._pool_entries))
            configured_weights = dict(stage.get("weights") or {})
            known_names = {
                str(entry.get("name", "opponent")) for entry in self._pool_entries
            }
            unknown = sorted(set(configured_weights) - known_names)
            if unknown:
                raise ValueError(f"Unknown curriculum opponents: {unknown}")
            weights = [
                max(0.0, float(configured_weights.get(entry.get("name"), 0.0)))
                for entry in self._pool_entries
            ]
            if not any(weight > 0.0 for weight in weights):
                raise ValueError(f"Curriculum stage {stage_index} has no positive weights")
            return dict(self.rng.choices(self._pool_entries, weights=weights, k=1)[0])
        self.current_curriculum_stage = -1
        if opponent_index < 0 or opponent_index >= len(self._pool_entries):
            raise IndexError(
                f"opponent_index must be in [0, {len(self._pool_entries) - 1}], "
                f"got {opponent_index}"
            )
        return dict(self._pool_entries[opponent_index])

    def reset(
        self,
        *,
        seed: int | None = None,
        opponent_index: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        self.close()
        self.current_seed = int(
            self.base_seed + self.episode_index if seed is None else seed
        )
        self.current_opponent = self._choose_opponent(opponent_index)
        blue_spec = self.current_opponent if self.train_role == "red" else None
        red_spec = self.current_opponent if self.train_role == "blue" else None
        self.env = self.evaluator._build_env(
            self.config,
            self.current_seed,
            blue_policy_spec=blue_spec,
            red_policy_spec=red_spec,
        )
        _PyQuaticusEnv, Team = self.evaluator._import_pyquaticus()
        blue_ids, red_ids = self.evaluator._team_agent_ids(self.env, Team)
        self.own_ids = blue_ids if self.train_role == "blue" else red_ids
        self.opponent_ids = red_ids if self.train_role == "blue" else blue_ids
        self.all_ids = sorted([*blue_ids, *red_ids], key=_agent_sort_key)

        if self.current_opponent.get("baseline"):
            self.opponent_policy = self.evaluator._build_official_baseline(
                self.current_opponent, self.env
            )
        else:
            self.opponent_policy = self.evaluator._PolicyAdapter(
                str(self.current_opponent["program_path"]),
                config_overrides=dict(self.current_opponent.get("config_overrides") or {}),
            )
        reset_fn = getattr(self.opponent_policy, "reset", None)
        if callable(reset_fn):
            reset_fn()

        self.obs, self.info = self.env.reset(seed=self.current_seed)
        self.episode_steps = 0
        self.episode_decisions = 0
        self.episode_index += 1
        self._previous_snapshot = self._snapshot()
        self._episode_reward_components = {}
        if self.action_mode == "afp":
            self.action_labels
        return self._own_observations(), self._central_state(), self._episode_info()

    def _own_observations(self) -> np.ndarray:
        return np.stack(
            [np.asarray(self.obs[agent_id], dtype=np.float32).reshape(-1) for agent_id in self.own_ids]
        )

    def _central_state(self) -> np.ndarray:
        if self.env is None:
            raise RuntimeError("Environment is not active")
        global_state = self.env.state_to_global_state(True)
        if not isinstance(global_state, dict):
            return np.asarray(global_state, dtype=np.float32).reshape(-1)
        return np.concatenate(
            [
                np.asarray(value, dtype=np.float32).reshape(-1)
                for value in global_state.values()
            ]
        ).astype(np.float32, copy=False)

    def _snapshot(self) -> dict[str, Any]:
        if self.env is None:
            raise RuntimeError("Environment is not active")
        _PyQuaticusEnv, Team = self.evaluator._import_pyquaticus()
        own_team = Team.BLUE_TEAM if self.train_role == "blue" else Team.RED_TEAM
        opponent_team = Team.RED_TEAM if self.train_role == "blue" else Team.BLUE_TEAM
        own_index = int(own_team)
        opponent_index = int(opponent_team)
        own_agent_indices = np.asarray(self.env.agent_inds_of_team[own_team], dtype=int)
        opponent_agent_indices = np.asarray(
            self.env.agent_inds_of_team[opponent_team], dtype=int
        )
        state = self.env.state
        return {
            "own_captures": float(state["captures"][own_index]),
            "opponent_captures": float(state["captures"][opponent_index]),
            "own_grabs": float(state["grabs"][own_index]),
            "opponent_grabs": float(state["grabs"][opponent_index]),
            "own_tags": float(state["tags"][own_index]),
            "opponent_tags": float(state["tags"][opponent_index]),
            "own_collisions": float(np.sum(state["agent_collisions"][own_agent_indices])),
            "opponent_collisions": float(
                np.sum(state["agent_collisions"][opponent_agent_indices])
            ),
            "own_oob": np.asarray(state["agent_oob"][own_agent_indices], dtype=bool).copy(),
            "opponent_oob": np.asarray(
                state["agent_oob"][opponent_agent_indices], dtype=bool
            ).copy(),
            "potential": self._team_potential(),
            "tactical_potential": self._tactical_potential(),
        }

    def _team_potential(self) -> float:
        if self.env is None:
            return 0.0
        global_state = self.env.state_to_global_state(False)
        own_name = self.train_role
        opponent_name = "red" if own_name == "blue" else "blue"
        own_home = np.asarray(global_state[f"{own_name}_flag_home"], dtype=np.float64)
        opponent_flag = np.asarray(
            global_state[f"{opponent_name}_flag_pos"], dtype=np.float64
        )
        diagonal = max(1.0, float(np.linalg.norm(np.asarray(self.env.env_size))))
        distances = []
        for agent_id in self.own_ids:
            position = np.asarray(global_state[(agent_id, "pos")], dtype=np.float64)
            target = own_home if bool(global_state[(agent_id, "has_flag")]) else opponent_flag
            distances.append(float(np.linalg.norm(position - target)) / diagonal)
        return -float(np.mean(distances)) if distances else 0.0

    def _tactical_potential(self) -> float:
        """Reward one attacker and one defender making useful progress."""

        if self.env is None:
            return 0.0
        global_state = self.env.state_to_global_state(False)
        own_name = self.train_role
        opponent_name = "red" if own_name == "blue" else "blue"
        own_home = np.asarray(global_state[f"{own_name}_flag_home"], dtype=np.float64)
        opponent_flag = np.asarray(
            global_state[f"{opponent_name}_flag_pos"], dtype=np.float64
        )
        own_positions = [
            np.asarray(global_state[(agent_id, "pos")], dtype=np.float64)
            for agent_id in self.own_ids
        ]
        opponent_positions = [
            np.asarray(global_state[(agent_id, "pos")], dtype=np.float64)
            for agent_id in self.opponent_ids
        ]
        diagonal = max(1.0, float(np.linalg.norm(np.asarray(self.env.env_size))))

        own_carriers = [
            position
            for agent_id, position in zip(self.own_ids, own_positions)
            if bool(global_state[(agent_id, "has_flag")])
        ]
        if own_carriers:
            offense_distance = min(np.linalg.norm(position - own_home) for position in own_carriers)
        else:
            offense_distance = min(
                np.linalg.norm(position - opponent_flag) for position in own_positions
            )

        opponent_carriers = [
            position
            for agent_id, position in zip(self.opponent_ids, opponent_positions)
            if bool(global_state[(agent_id, "has_flag")])
        ]
        defense_targets = opponent_carriers or [own_home]
        defense_distance = min(
            np.linalg.norm(position - target)
            for position in own_positions
            for target in defense_targets
        )
        offense = -float(offense_distance) / diagonal
        defense = -float(defense_distance) / diagonal
        return 0.7 * offense + 0.3 * defense

    def _shaped_reward(self, current: dict[str, Any]) -> tuple[float, dict[str, float]]:
        previous = self._previous_snapshot
        if previous is None:
            return 0.0, {}
        cfg = self.reward_config
        components: dict[str, float] = {}
        for event, weight in (
            ("captures", cfg.capture),
            ("grabs", cfg.grab),
            ("tags", cfg.tag),
        ):
            own_delta = current[f"own_{event}"] - previous[f"own_{event}"]
            opponent_delta = current[f"opponent_{event}"] - previous[f"opponent_{event}"]
            components[event] = weight * (own_delta - opponent_delta)
        own_collision_delta = current["own_collisions"] - previous["own_collisions"]
        opponent_collision_delta = (
            current["opponent_collisions"] - previous["opponent_collisions"]
        )
        components["collisions"] = cfg.collision * (
            opponent_collision_delta - own_collision_delta
        )
        own_oob = np.logical_and(current["own_oob"], np.logical_not(previous["own_oob"]))
        opponent_oob = np.logical_and(
            current["opponent_oob"], np.logical_not(previous["opponent_oob"])
        )
        components["out_of_bounds"] = cfg.out_of_bounds * (
            float(np.sum(opponent_oob)) - float(np.sum(own_oob))
        )
        components["potential"] = cfg.potential * (
            cfg.potential_gamma * float(current["potential"])
            - float(previous["potential"])
        )
        components["tactical_potential"] = cfg.tactical_potential * (
            cfg.potential_gamma * float(current["tactical_potential"])
            - float(previous["tactical_potential"])
        )
        reward = float(sum(components.values()))
        if cfg.clip > 0.0:
            clipped = float(np.clip(reward, -cfg.clip, cfg.clip))
            components["clip_adjustment"] = clipped - reward
            reward = clipped
        return reward, components

    def step(
        self, actions: np.ndarray | list[int]
    ) -> tuple[np.ndarray, np.ndarray, float, bool, dict[str, Any]]:
        if self.env is None or self.opponent_policy is None:
            raise RuntimeError("Call reset() before step()")
        actions_array = np.asarray(actions, dtype=np.int64).reshape(-1)
        if actions_array.size != len(self.own_ids):
            raise ValueError(
                f"Expected {len(self.own_ids)} team actions, got {actions_array.size}"
            )
        if np.any(actions_array < 0) or np.any(actions_array >= self.n_actions):
            raise ValueError(f"Actions must be in [0, {self.n_actions - 1}]")

        if self.action_mode == "afp":
            labels = self.action_labels
            assert labels is not None
            action_dict = {
                agent_id: labels[int(actions_array[index])]
                for index, agent_id in enumerate(self.own_ids)
            }
            for agent_id in self.own_ids:
                self.env.act_space_checked[agent_id] = True
                self.env.act_space_match[agent_id] = False
        else:
            action_dict = {
                agent_id: int(actions_array[index])
                for index, agent_id in enumerate(self.own_ids)
            }
        terminated: Any = False
        truncated: Any = False
        transition_steps = 0
        done = False
        for _ in range(self.action_repeat):
            joint_actions = dict(action_dict)
            joint_actions.update(
                self.evaluator._compute_team_actions(
                    self.opponent_policy,
                    self.opponent_ids,
                    self.obs,
                    self.info,
                    self.env,
                    self.config,
                )
            )
            self.obs, _raw_rewards, terminated, truncated, self.info = self.env.step(
                joint_actions
            )
            self.episode_steps += 1
            transition_steps += 1
            done = bool(self.evaluator._done(terminated, truncated))
            if self.max_episode_steps is not None and self.episode_steps >= self.max_episode_steps:
                done = True
            if done:
                break
        self.episode_decisions += 1
        current = self._snapshot()
        reward, reward_components = self._shaped_reward(current)
        self._previous_snapshot = current
        for name, value in reward_components.items():
            self._episode_reward_components[name] = (
                self._episode_reward_components.get(name, 0.0) + float(value)
            )
        info = self._episode_info()
        info["transition_steps"] = int(transition_steps)
        info["terminated_by_environment"] = bool(
            self.evaluator._done(terminated, truncated)
        )
        info["time_limit_reached"] = bool(
            self.max_episode_steps is not None
            and self.episode_steps >= self.max_episode_steps
            and not info["terminated_by_environment"]
        )
        return self._own_observations(), self._central_state(), reward, done, info

    def _episode_info(self) -> dict[str, Any]:
        snapshot = self._previous_snapshot or {}
        return {
            "seed": int(self.current_seed),
            "opponent": str(self.current_opponent.get("name", "opponent")),
            "role": self.train_role,
            "action_mode": self.action_mode,
            "episode_steps": int(self.episode_steps),
            "episode_decisions": int(self.episode_decisions),
            "action_repeat": int(self.action_repeat),
            "curriculum_stage": int(self.current_curriculum_stage),
            "capture_margin": float(
                snapshot.get("own_captures", 0.0)
                - snapshot.get("opponent_captures", 0.0)
            ),
            "grab_margin": float(
                snapshot.get("own_grabs", 0.0) - snapshot.get("opponent_grabs", 0.0)
            ),
            "collision_margin": float(
                snapshot.get("opponent_collisions", 0.0)
                - snapshot.get("own_collisions", 0.0)
            ),
            **{
                f"reward_{name}": float(value)
                for name, value in sorted(self._episode_reward_components.items())
            },
        }

    def close(self) -> None:
        if self.env is not None and hasattr(self.env, "close"):
            self.env.close()
        self.env = None
        self.opponent_policy = None

    def __enter__(self) -> "MCTFTrainingEnv":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

"""Evaluator for Pyquaticus/MCTF capture-the-flag benchmarks.

This benchmark keeps SkyDiscover's evolution loop unchanged while replacing the
old VMAS CTF task layer with the Pyquaticus environment and a competition-shaped
policy interface:

    class solution:
        def compute_action(agent_id, full_obs_normalized, full_obs, global_state): ...
"""

from __future__ import annotations

import inspect
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from skydiscover.evaluation.adversarial_utils import (
    has_external_program_override,
    load_module_from_path,
    resolve_program_path,
)
from skydiscover.evaluation.multiagent_qd import (
    build_multiagent_qd_result,
    clip01,
    compute_pairwise_distance_stats,
)

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from scoring import compute_competition_score_components


ENV_FAMILY = "pyquaticus"
DESCRIPTOR_SPACE = "mctf_pyquaticus_v2"
NOOP_ACTION = 16


PYQUATICUS_COMPETITION_CONFIG = {
    "gps_env": False,
    "env_bounds": [160.0, 80.0],
    "env_bounds_unit": "m",
    "blue_flag_home": "auto",
    "red_flag_home": "auto",
    "flag_homes_unit": "m",
    "scrimmage_coords": "auto",
    "scrimmage_coords_unit": "m",
    "topo_contour_eps": 0.001,
    "agent_radius": 2.0,
    "flag_radius": 2.0,
    "flag_keepout": 3.0,
    "catch_radius": 10.0,
    "slip_radius": 10.0,
    "n_circle_segments": 8,
    "obstacles": None,
    "oob_speed_frac": 0.5,
    "dynamics": "surveyor",
    "tau": 0.1,
    "sim_speedup_factor": 4,
    "default_init": True,
    "on_sides_init": True,
    "max_score": 20,
    "max_time": 600.0,
    "tagging_cooldown": 60.0,
    "tag_on_collision": False,
    "tag_on_oob": True,
    "normalize_obs": True,
    "short_obs_hist_length": 1,
    "short_obs_hist_interval": 1,
    "long_obs_hist_length": 1,
    "long_obs_hist_interval": 4,
    "lidar_obs": False,
    "lidar_range": 200.0,
    "num_lidar_rays": 50,
    "normalize_state": False,
    "short_state_hist_length": 1,
    "short_state_hist_interval": 1,
    "long_state_hist_length": 1,
    "long_state_hist_interval": 4,
    "render_fps": 30,
    "screen_frac": 0.90,
    "arena_buffer_frac": 0.05,
    "render_agent_ids": True,
    "render_field_points": False,
    "render_traj_mode": None,
    "render_traj_freq": 1,
    "render_traj_cutoff": None,
    "render_lidar_mode": None,
    "render_saving": False,
    "render_transparency_alpha": 128,
    "suppress_numpy_warnings": True,
}


DEFAULT_CONFIG = {
    "team_size": 3,
    "num_agents": 3,
    "n_opponents": 3,
    "num_eval_episodes": 3,
    "seed": 42,
    "action_space": "discrete",
    "render_mode": None,
    "max_rollout_steps": None,
    "pass_unnormalized_global_state": True,
    "pyquaticus_config": dict(PYQUATICUS_COMPETITION_CONFIG),
    "evaluated_role": "blue",
    "opponent_strategy_pool": {
        "enabled": True,
        "strategy_key": "strategy_profile",
        "sample_size": 1,
        "sample_all": False,
        "sample_with_replacement": False,
        "use_for_default_baseline": True,
        "use_for_baseline_override": True,
        "seed_offset": 0,
        "strategies": [
            {"name": "official_noop", "baseline": "noop"},
            {
                "name": "official_competition_easy",
                "baseline": "mixed",
                "mode": "competition_easy",
            },
            {
                "name": "official_competition_medium",
                "baseline": "mixed",
                "mode": "competition_medium",
            },
            {
                "name": "official_heuristic_hard",
                "baseline": "heuristic",
                "mode": "hard",
            },
        ],
    },
}

CONFIG = dict(DEFAULT_CONFIG)


def make_variant_config(team_size: int) -> dict:
    if team_size < 1 or team_size > 3:
        raise ValueError(f"team_size must be in [1, 3], got {team_size}")
    config = _merge_config(DEFAULT_CONFIG, {})
    config["team_size"] = int(team_size)
    config["num_agents"] = int(team_size)
    config["n_opponents"] = int(team_size)
    return config


def _merge_config(base: dict, override: dict | None) -> dict:
    merged = dict(base)
    merged["pyquaticus_config"] = dict(base.get("pyquaticus_config") or {})
    merged["opponent_strategy_pool"] = dict(base.get("opponent_strategy_pool") or {})
    if not override:
        return merged
    for key, value in override.items():
        if key == "pyquaticus_config" and isinstance(value, dict):
            nested = dict(merged.get("pyquaticus_config") or {})
            nested.update(value)
            merged[key] = nested
        elif key == "opponent_strategy_pool" and isinstance(value, dict):
            nested = dict(merged.get("opponent_strategy_pool") or {})
            nested.update(value)
            merged[key] = nested
        else:
            merged[key] = value
    return merged


def _ensure_pyquaticus_import_path() -> None:
    candidates = []
    env_path = os.environ.get("PYQUATICUS_REPO")
    if env_path:
        candidates.append(Path(env_path))
    candidates.append(HERE.parents[4] / "pyquaticus")
    candidates.append(HERE.parents[3] / "pyquaticus")
    for candidate in candidates:
        package_dir = candidate / "pyquaticus"
        if package_dir.is_dir() and str(candidate) not in sys.path:
            sys.path.insert(0, str(candidate))


def _import_pyquaticus():
    _ensure_pyquaticus_import_path()
    from pyquaticus.envs.pyquaticus import PyQuaticusEnv, Team

    return PyQuaticusEnv, Team


def _runtime_pyquaticus_config(config: dict) -> dict:
    py_config = dict(PYQUATICUS_COMPETITION_CONFIG)
    py_config.update(dict(config.get("pyquaticus_config") or {}))
    for key in PYQUATICUS_COMPETITION_CONFIG:
        if key in config:
            py_config[key] = config[key]
    return py_config


def _team_size(config: dict) -> int:
    return int(config.get("team_size", config.get("num_agents", 3)))


def _max_rollout_steps(config: dict) -> int:
    explicit = config.get("max_rollout_steps")
    if explicit is not None:
        return max(1, int(explicit))
    py_config = _runtime_pyquaticus_config(config)
    dt = float(py_config.get("tau", 0.1))
    speedup = float(py_config.get("sim_speedup_factor", 1))
    max_time = float(py_config.get("max_time", 600.0))
    return max(1, int(np.ceil(max_time / max(dt * speedup, 1.0e-9))) + 5)


def _build_env(
    config: dict,
    seed: int | None = None,
    render_mode: str | None = None,
    blue_policy_spec: dict | None = None,
    red_policy_spec: dict | None = None,
):
    PyQuaticusEnv, _Team = _import_pyquaticus()
    py_config = _runtime_pyquaticus_config(config)
    if render_mode is not None:
        py_config["render_saving"] = True
    action_space = config.get("action_space", "discrete")
    if blue_policy_spec and blue_policy_spec.get("baseline"):
        action_space = _with_official_team_action_space(
            config,
            action_space,
            team_name="blue",
            baseline_action_space=str(blue_policy_spec.get("action_space", "discrete")),
        )
    if red_policy_spec and red_policy_spec.get("baseline"):
        action_space = _with_official_team_action_space(
            config,
            action_space,
            team_name="red",
            baseline_action_space=str(red_policy_spec.get("action_space", "discrete")),
        )
    env = PyQuaticusEnv(
        team_size=_team_size(config),
        config_dict=py_config,
        render_mode=render_mode if render_mode is not None else config.get("render_mode"),
        reward_config={},
        action_space=action_space,
    )
    for team_name, policy_spec in (
        ("blue", blue_policy_spec),
        ("red", red_policy_spec),
    ):
        if not policy_spec or not policy_spec.get("baseline"):
            continue
        start = 0 if team_name == "blue" else _team_size(config)
        for idx in range(start, start + _team_size(config)):
            agent_id = f"agent_{idx}"
            if agent_id in env.act_space_checked:
                # Official baselines intentionally mix discrete, continuous,
                # and Aquaticus Field Point actions.  Let PyQuaticus dispatch
                # the raw action instead of emitting its one-time autodetect
                # warning for each baseline agent.
                env.act_space_checked[agent_id] = True
                env.act_space_match[agent_id] = False
    return env


def _with_official_team_action_space(
    config: dict,
    current_action_space: Any,
    *,
    team_name: str,
    baseline_action_space: str,
) -> dict:
    """Override only the official-baseline team's action-space type."""
    team_size = _team_size(config)
    if isinstance(current_action_space, dict):
        action_spaces = {
            str(agent_id): str(space)
            for agent_id, space in current_action_space.items()
        }
    else:
        default_space = str(current_action_space)
        action_spaces = {
            f"agent_{idx}": default_space
            for idx in range(2 * team_size)
        }
    start = 0 if team_name == "blue" else team_size
    for idx in range(start, start + team_size):
        action_spaces[f"agent_{idx}"] = baseline_action_space.strip().lower()
    return action_spaces


def _baseline_program_path() -> str:
    return str(HERE / "initial_program.py")


def _resolve_evaluated_role(config: dict | None) -> str:
    return str(
        os.environ.get("SKYDISCOVER_ADVERSARY_ROLE") or (config or {}).get("evaluated_role", "blue")
    ).strip().lower()


def _build_official_baseline(
    opponent_spec: dict,
    env: Any,
) -> Any:
    from official_baselines import OfficialBaselineTeam

    return OfficialBaselineTeam(
        env,
        baseline=str(opponent_spec["baseline"]),
        mode=str(opponent_spec.get("mode", "competition_easy")),
        action_space=str(opponent_spec.get("action_space", "discrete")),
        role_pattern=opponent_spec.get("role_pattern"),
    )


class _PolicyAdapter:
    def __init__(
        self,
        program_path: str,
        config_overrides: dict | None = None,
        *,
        canonical_blue_frame: bool = False,
    ):
        self.program_path = os.path.abspath(program_path)
        self.config_overrides = dict(config_overrides or {})
        self.canonical_blue_frame = bool(canonical_blue_frame)
        self.module = load_module_from_path(self.program_path, "pyquaticus_ctf_policy")
        self.policy = self._build_policy()
        # Policies may intentionally return public Aquaticus Field Point labels
        # (for example, the official competition_easy seed).  Mirror these
        # optional capabilities from the submitted policy onto the adapter.
        self.action_space = getattr(self.policy, "action_space", None)
        self.supports_afp_actions = bool(
            getattr(self.policy, "supports_afp_actions", False)
        )

    def _build_policy(self):
        if hasattr(self.module, "solution"):
            cls = getattr(self.module, "solution")
            if self.config_overrides:
                try:
                    return cls(**self.config_overrides)
                except TypeError:
                    policy = cls()
                    for key, value in self.config_overrides.items():
                        try:
                            setattr(policy, key, value)
                        except Exception:
                            pass
                    return policy
            return cls()
        if hasattr(self.module, "compute_action"):
            return self.module
        raise AttributeError(
            "Policy file must define class solution with compute_action(...) "
            "or a module-level compute_action(...)."
        )

    def compute_action(
        self,
        agent_id: str,
        full_obs_normalized: dict,
        full_obs: dict,
        global_state: dict,
        config: dict,
    ) -> Any:
        fn = getattr(self.policy, "compute_action")
        signature = inspect.signature(fn)
        params = list(signature.parameters.values())
        accepts_varargs = any(param.kind == inspect.Parameter.VAR_POSITIONAL for param in params)
        if accepts_varargs or len(params) >= 5:
            return fn(agent_id, full_obs_normalized, full_obs, global_state, config)
        return fn(agent_id, full_obs_normalized, full_obs, global_state)

    def reset(self) -> None:
        """Reset optional per-episode policy state before a fresh rollout."""
        reset_fn = getattr(self.policy, "reset", None)
        if callable(reset_fn):
            reset_fn()


def _action_space_name(config: dict) -> str:
    action_space = config.get("action_space", "discrete")
    if isinstance(action_space, str):
        return action_space
    return "discrete"


def _sanitize_discrete_action(value: Any) -> int:
    if value is None:
        return NOOP_ACTION
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return NOOP_ACTION
        value = value.reshape(-1)[0]
    elif isinstance(value, (list, tuple)):
        if not value:
            return NOOP_ACTION
        value = value[0]
    try:
        action = int(round(float(value)))
    except (TypeError, ValueError, OverflowError):
        return NOOP_ACTION
    if action < 0:
        return NOOP_ACTION
    return int(np.clip(action, 0, NOOP_ACTION))


def _sanitize_action(value: Any, config: dict) -> Any:
    if _action_space_name(config) == "continuous":
        action = np.asarray(value, dtype=np.float32).reshape(-1)
        if action.shape[0] != 2 or not np.all(np.isfinite(action)):
            return np.array([0.0, 0.0], dtype=np.float32)
        return action
    return _sanitize_discrete_action(value)


def _full_obs_from_info(obs: dict, info: dict) -> dict:
    full_obs = {}
    for agent_id, value in obs.items():
        agent_info = info.get(agent_id, {}) if isinstance(info, dict) else {}
        full_obs[agent_id] = agent_info.get("unnorm_obs", value)
    return full_obs


def _global_state_for_policy(env: Any, info: dict, config: dict) -> Any:
    if bool(config.get("pass_unnormalized_global_state", True)) and hasattr(
        env,
        "state_to_global_state",
    ):
        return env.state_to_global_state(False)
    if isinstance(info, dict) and info:
        first_info = next(iter(info.values()))
        if isinstance(first_info, dict) and "global_state" in first_info:
            return first_info["global_state"]
    return {}


def _mirror_point_to_blue(value: Any, env_size: Any) -> np.ndarray:
    point = np.asarray(value, dtype=np.float64).reshape(-1)
    bounds = np.asarray(env_size, dtype=np.float64).reshape(-1)
    if point.size != 2 or bounds.size != 2:
        raise ValueError("Canonical CTF mirroring requires two-dimensional positions")
    return bounds - point


def _mirror_heading_to_blue(value: Any) -> float:
    heading = (float(value) + 180.0) % 360.0
    return float(heading - 360.0 if heading > 180.0 else heading)


def _canonical_agent_id_map(
    blue_ids: list[str],
    red_ids: list[str],
) -> dict[str, str]:
    if len(blue_ids) != len(red_ids):
        raise ValueError(
            "Canonical CTF mirroring requires equal blue and red team sizes"
        )
    return {
        **dict(zip(red_ids, blue_ids)),
        **dict(zip(blue_ids, red_ids)),
    }


def _remap_agent_observations(
    observations: dict,
    agent_id_map: dict[str, str],
) -> dict:
    # PyQuaticus local observations are already expressed in each agent's
    # team-relative frame, so only their owning agent IDs need to be remapped.
    return {
        agent_id_map.get(str(agent_id), agent_id): value
        for agent_id, value in observations.items()
    }


def _canonicalize_global_state_dict(
    global_state: dict,
    *,
    blue_ids: list[str],
    red_ids: list[str],
    env_size: Any,
) -> dict:
    agent_id_map = _canonical_agent_id_map(blue_ids, red_ids)
    canonical: dict[Any, Any] = {}

    # Rebuild agent entries in canonical blue-then-red order. This preserves
    # the ordering expected by policies that flatten or iterate global state.
    for canonical_id in [*blue_ids, *red_ids]:
        physical_id = agent_id_map[canonical_id]
        for key, value in global_state.items():
            if not (
                isinstance(key, tuple)
                and len(key) == 2
                and str(key[0]) == physical_id
            ):
                continue
            field = key[1]
            if field == "pos":
                value = _mirror_point_to_blue(value, env_size)
            elif field == "heading":
                value = _mirror_heading_to_blue(value)
            canonical[(canonical_id, field)] = value

    point_fields = {
        "blue_flag_home": "red_flag_home",
        "red_flag_home": "blue_flag_home",
        "blue_flag_pos": "red_flag_pos",
        "red_flag_pos": "blue_flag_pos",
    }
    team_fields = {
        "blue_flag_pickup": "red_flag_pickup",
        "red_flag_pickup": "blue_flag_pickup",
        "blue_team_score": "red_team_score",
        "red_team_score": "blue_team_score",
    }
    special_fields = set(point_fields) | set(team_fields)

    for target, source in point_fields.items():
        if source in global_state:
            canonical[target] = _mirror_point_to_blue(global_state[source], env_size)
    for target, source in team_fields.items():
        if source in global_state:
            canonical[target] = global_state[source]

    # Preserve any future non-agent state that has no team-specific semantics.
    for key, value in global_state.items():
        if isinstance(key, tuple) and len(key) == 2:
            continue
        if key not in special_fields:
            canonical[key] = value
    return canonical


def _canonicalize_global_state_to_blue(
    global_state: Any,
    *,
    env: Any,
    blue_ids: list[str],
    red_ids: list[str],
) -> Any:
    if isinstance(global_state, dict):
        return _canonicalize_global_state_dict(
            global_state,
            blue_ids=blue_ids,
            red_ids=red_ids,
            env_size=env.env_size,
        )

    normalizer = getattr(env, "global_state_normalizer", None)
    if normalizer is None:
        raise TypeError(
            "Cannot mirror a normalized global state without its normalizer"
        )
    values = np.asarray(global_state)
    rows = values.reshape((-1, values.shape[-1])) if values.ndim > 1 else values[None, :]
    mirrored_rows = []
    for row in rows:
        unnormalized = normalizer.unnormalized(row)
        canonical = _canonicalize_global_state_dict(
            unnormalized,
            blue_ids=blue_ids,
            red_ids=red_ids,
            env_size=env.env_size,
        )
        mirrored_rows.append(normalizer.normalized(canonical))
    mirrored = np.stack(mirrored_rows)
    return mirrored.reshape(values.shape)


def _compute_team_actions(
    policy: _PolicyAdapter,
    agent_ids: list[str],
    obs: dict,
    info: dict,
    env: Any,
    config: dict,
) -> dict[str, Any]:
    full_obs = _full_obs_from_info(obs, info)
    global_state = _global_state_for_policy(env, info, config)
    policy_obs = obs
    policy_full_obs = full_obs
    policy_global_state = global_state
    policy_config = config
    policy_agent_ids = {agent_id: agent_id for agent_id in agent_ids}

    if bool(getattr(policy, "canonical_blue_frame", False)):
        _PyQuaticusEnv, Team = _import_pyquaticus()
        blue_ids, red_ids = _team_agent_ids(env, Team)
        red_id_set = set(red_ids)
        if agent_ids and all(agent_id in red_id_set for agent_id in agent_ids):
            agent_id_map = _canonical_agent_id_map(blue_ids, red_ids)
            policy_agent_ids = {
                agent_id: agent_id_map[agent_id] for agent_id in agent_ids
            }
            policy_obs = _remap_agent_observations(obs, agent_id_map)
            policy_full_obs = _remap_agent_observations(full_obs, agent_id_map)
            policy_global_state = _canonicalize_global_state_to_blue(
                global_state,
                env=env,
                blue_ids=blue_ids,
                red_ids=red_ids,
            )
            policy_config = dict(config)
            policy_config["evaluated_role"] = "blue"

    actions = {}
    for agent_id in agent_ids:
        raw_action = policy.compute_action(
            policy_agent_ids[agent_id],
            policy_obs,
            policy_full_obs,
            policy_global_state,
            policy_config,
        )
        action_config = policy_config
        policy_action_space = getattr(policy, "action_space", None)
        if policy_action_space:
            action_config = dict(policy_config)
            action_config["action_space"] = policy_action_space
        if getattr(policy, "supports_afp_actions", False) and isinstance(raw_action, str):
            # Public PyQuaticus competition_easy baselines return Aquaticus
            # Field Point labels (for example "SC" or "CFX").  PyQuaticus
            # accepts these labels directly even when learned policies use
            # the discrete action interface.
            actions[agent_id] = raw_action
        else:
            actions[agent_id] = _sanitize_action(raw_action, action_config)
    return actions


def _team_agent_ids(env: Any, Team: Any) -> tuple[list[str], list[str]]:
    blue_ids = [str(agent_id) for agent_id in env.agent_ids_of_team[Team.BLUE_TEAM]]
    red_ids = [str(agent_id) for agent_id in env.agent_ids_of_team[Team.RED_TEAM]]
    return blue_ids, red_ids


def _team_agent_indices(env: Any, Team: Any) -> tuple[list[int], list[int]]:
    blue_inds = [int(idx) for idx in env.agent_inds_of_team[Team.BLUE_TEAM]]
    red_inds = [int(idx) for idx in env.agent_inds_of_team[Team.RED_TEAM]]
    return blue_inds, red_inds


def _done(terminated: dict, truncated: dict) -> bool:
    return bool(
        (isinstance(terminated, dict) and terminated.get("__all__"))
        or (isinstance(truncated, dict) and truncated.get("__all__"))
    )


def _build_team_tracker() -> dict[str, Any]:
    return {
        "offense_closeness": [],
        "enemy_half_presence": [],
        "return_pressure": [],
        "not_tagged": [],
        "not_oob": [],
        "mean_pairwise_distance": [],
        "min_pairwise_distance": [],
        "coordinated_attack_rate": [],
        "defensive_anchor_rate": [],
        "territorial_split_rate": [],
        "two_agent_attack_depth": [],
        "defensive_anchor_depth": [],
        "team_forward_depth": [],
        "longitudinal_role_separation": [],
        "anchor_identity_counts": {},
        "agent_progress_sum": {},
        "agent_progress_count": {},
    }


def _field_diag(env: Any) -> float:
    size = np.asarray(getattr(env, "env_size", np.array([160.0, 80.0])), dtype=np.float64)
    return max(1.0, float(np.linalg.norm(size)))


def _update_team_tracker(env: Any, Team: Any, tracker: dict, team_name: str) -> None:
    global_state = env.state_to_global_state(False)
    blue_ids, red_ids = _team_agent_ids(env, Team)
    team_ids = blue_ids if team_name == "blue" else red_ids
    opponent = "red" if team_name == "blue" else "blue"
    diag = _field_diag(env)

    positions = np.asarray(
        [global_state[(agent_id, "pos")] for agent_id in team_ids],
        dtype=np.float64,
    )
    if len(team_ids) > 1:
        mean_pairwise, min_pairwise = compute_pairwise_distance_stats(positions)
    else:
        mean_pairwise, min_pairwise = 0.0, 0.0

    enemy_flag = np.asarray(global_state[f"{opponent}_flag_pos"], dtype=np.float64)
    enemy_home = np.asarray(global_state[f"{opponent}_flag_home"], dtype=np.float64)
    own_home = np.asarray(global_state[f"{team_name}_flag_home"], dtype=np.float64)
    dists_to_flag = np.linalg.norm(positions - enemy_flag, axis=1)
    flag_closeness = 1.0 - float(np.mean(np.clip(dists_to_flag / diag, 0.0, 1.0)))
    own_side = np.asarray(
        [bool(global_state[(agent_id, "on_side")]) for agent_id in team_ids],
        dtype=bool,
    )
    enemy_half_presence = float(np.mean(np.logical_not(own_side)))
    has_flag = np.asarray(
        [bool(global_state[(agent_id, "has_flag")]) for agent_id in team_ids],
        dtype=bool,
    )
    if np.any(has_flag):
        carrier_pos = positions[has_flag]
        return_dists = np.linalg.norm(carrier_pos - own_home, axis=1)
        return_pressure = 1.0 - float(np.mean(np.clip(return_dists / diag, 0.0, 1.0)))
    else:
        return_pressure = 0.0

    tagged = np.asarray(
        [bool(global_state[(agent_id, "is_tagged")]) for agent_id in team_ids],
        dtype=bool,
    )
    oob = np.asarray(
        [bool(global_state[(agent_id, "oob")]) for agent_id in team_ids],
        dtype=bool,
    )

    # Project positions onto the own-flag-to-enemy-flag axis. Unlike raw
    # half-field occupancy, this preserves how deeply each role advances.
    attack_axis = enemy_home - own_home
    axis_norm_sq = max(float(np.dot(attack_axis, attack_axis)), 1.0e-9)
    progress = np.clip(((positions - own_home) @ attack_axis) / axis_norm_sq, 0.0, 1.0)
    active = np.logical_not(np.logical_or(tagged, oob))
    active_progress = progress[active]

    if active_progress.size:
        enemy_count = int(np.sum(active_progress >= 0.5))
        own_count = int(np.sum(active_progress < 0.5))
        coordinated_attack = float(enemy_count >= 2)
        defensive_anchor = float(np.any(active_progress <= (1.0 / 3.0)))
        territorial_split = float(enemy_count > 0 and own_count > 0)
        sorted_progress = np.sort(active_progress)
        two_agent_depth = float(sorted_progress[-2]) if active_progress.size >= 2 else 0.0
        anchor_depth = float(1.0 - sorted_progress[0])
        team_forward_depth = float(np.mean(active_progress))
        role_separation = (
            float(sorted_progress[-1] - sorted_progress[0])
            if active_progress.size >= 2
            else 0.0
        )
        active_indices = np.flatnonzero(active)
        anchor_agent_id = team_ids[int(active_indices[int(np.argmin(active_progress))])]
        anchor_counts = tracker["anchor_identity_counts"]
        anchor_counts[anchor_agent_id] = int(anchor_counts.get(anchor_agent_id, 0)) + 1
    else:
        coordinated_attack = 0.0
        defensive_anchor = 0.0
        territorial_split = 0.0
        two_agent_depth = 0.0
        anchor_depth = 0.0
        team_forward_depth = 0.0
        role_separation = 0.0

    progress_sums = tracker["agent_progress_sum"]
    progress_counts = tracker["agent_progress_count"]
    for index, agent_id in enumerate(team_ids):
        progress_sums.setdefault(agent_id, 0.0)
        progress_counts.setdefault(agent_id, 0)
        if active[index]:
            progress_sums[agent_id] += float(progress[index])
            progress_counts[agent_id] += 1

    tracker["offense_closeness"].append(clip01(flag_closeness))
    tracker["enemy_half_presence"].append(clip01(enemy_half_presence))
    tracker["return_pressure"].append(clip01(return_pressure))
    tracker["not_tagged"].append(float(np.mean(np.logical_not(tagged))))
    tracker["not_oob"].append(float(np.mean(np.logical_not(oob))))
    tracker["mean_pairwise_distance"].append(float(mean_pairwise))
    tracker["min_pairwise_distance"].append(float(min_pairwise))
    tracker["coordinated_attack_rate"].append(coordinated_attack)
    tracker["defensive_anchor_rate"].append(defensive_anchor)
    tracker["territorial_split_rate"].append(territorial_split)
    tracker["two_agent_attack_depth"].append(clip01(two_agent_depth))
    tracker["defensive_anchor_depth"].append(clip01(anchor_depth))
    tracker["team_forward_depth"].append(clip01(team_forward_depth))
    tracker["longitudinal_role_separation"].append(clip01(role_separation))


def _finalize_team_tracker(tracker: dict, collision_events: float, steps_run: int, n_agents: int) -> dict:
    def mean(key: str) -> float:
        values = tracker.get(key, [])
        return float(np.mean(values)) if values else 0.0

    collision_rate = float(collision_events) / max(1.0, float(steps_run) * float(max(1, n_agents)))
    offense_pressure = clip01(
        0.45 * mean("offense_closeness")
        + 0.35 * mean("enemy_half_presence")
        + 0.20 * mean("return_pressure")
    )
    risk_control = clip01(
        0.45 * mean("not_tagged")
        + 0.35 * mean("not_oob")
        + 0.20 * (1.0 - min(1.0, 6.0 * collision_rate))
    )
    progress_sums = tracker.get("agent_progress_sum", {})
    progress_counts = tracker.get("agent_progress_count", {})
    agent_progress = [
        float(progress_sums.get(agent_id, 0.0))
        / max(1, int(progress_counts.get(agent_id, 0)))
        for agent_id in sorted(progress_sums)
    ]
    role_std = float(np.std(agent_progress)) if len(agent_progress) > 1 else 0.0
    max_role_std = (
        float(np.sqrt(len(agent_progress) - 1) / len(agent_progress))
        if len(agent_progress) > 1
        else 1.0
    )
    anchor_counts = tracker.get("anchor_identity_counts", {})
    anchor_total = float(sum(int(count) for count in anchor_counts.values()))
    anchor_entropy = 0.0
    if anchor_total > 0.0 and n_agents > 1:
        probabilities = [float(count) / anchor_total for count in anchor_counts.values()]
        anchor_entropy = -sum(
            probability * float(np.log(probability))
            for probability in probabilities
            if probability > 0.0
        ) / float(np.log(n_agents))
    return {
        "offense_pressure": offense_pressure,
        "return_pressure": clip01(mean("return_pressure")),
        "enemy_half_presence": clip01(mean("enemy_half_presence")),
        "risk_control": risk_control,
        "mean_pairwise_distance": mean("mean_pairwise_distance"),
        "min_pairwise_distance": mean("min_pairwise_distance"),
        "collision_rate": float(collision_rate),
        "coordinated_attack_rate": clip01(mean("coordinated_attack_rate")),
        "defensive_anchor_rate": clip01(mean("defensive_anchor_rate")),
        "territorial_split_rate": clip01(mean("territorial_split_rate")),
        "two_agent_attack_depth": clip01(mean("two_agent_attack_depth")),
        "defensive_anchor_depth": clip01(mean("defensive_anchor_depth")),
        "role_specialization": clip01(role_std / max(max_role_std, 1.0e-9)),
        "team_forward_depth": clip01(mean("team_forward_depth")),
        "longitudinal_role_separation": clip01(
            mean("longitudinal_role_separation")
        ),
        "anchor_role_rotation": clip01(anchor_entropy),
    }


def _team_event_metrics(env: Any, Team: Any, auto_tags: dict[str, int]) -> dict[str, float]:
    blue_inds, red_inds = _team_agent_indices(env, Team)
    state = env.state
    blue_idx = int(Team.BLUE_TEAM)
    red_idx = int(Team.RED_TEAM)
    return {
        "blue_captures": float(state["captures"][blue_idx]),
        "red_captures": float(state["captures"][red_idx]),
        "blue_grabs": float(state["grabs"][blue_idx]),
        "red_grabs": float(state["grabs"][red_idx]),
        "blue_tags": float(state["tags"][blue_idx]),
        "red_tags": float(state["tags"][red_idx]),
        "blue_collisions": float(np.sum(state["agent_collisions"][blue_inds])),
        "red_collisions": float(np.sum(state["agent_collisions"][red_inds])),
        "blue_auto_tags": float(auto_tags.get("blue", 0)),
        "red_auto_tags": float(auto_tags.get("red", 0)),
    }


def _match_control(
    *,
    metrics: dict[str, float],
    team_name: str,
    team_summary: dict[str, float],
    opponent_summary: dict[str, float],
    config: dict,
) -> float:
    py_config = _runtime_pyquaticus_config(config)
    max_score = max(1.0, float(py_config.get("max_score", 20)))
    if team_name == "blue":
        capture_margin = metrics["blue_captures"] - metrics["red_captures"]
        grab_margin = metrics["blue_grabs"] - metrics["red_grabs"]
        tag_margin = metrics["blue_tags"] - metrics["red_tags"]
    else:
        capture_margin = metrics["red_captures"] - metrics["blue_captures"]
        grab_margin = metrics["red_grabs"] - metrics["blue_grabs"]
        tag_margin = metrics["red_tags"] - metrics["blue_tags"]
    team_size = max(1.0, float(_team_size(config)))
    return clip01(
        0.50
        + 0.30 * np.clip(capture_margin / max_score, -1.0, 1.0)
        + 0.12 * np.clip(grab_margin / max(team_size, 1.0), -1.0, 1.0)
        + 0.06 * np.clip(tag_margin / max(4.0 * team_size, 1.0), -1.0, 1.0)
        + 0.07 * (team_summary["offense_pressure"] - opponent_summary["offense_pressure"])
        + 0.05 * (team_summary["risk_control"] - opponent_summary["risk_control"])
    )


def _build_behavior_outputs(
    *,
    metrics: dict[str, float],
    team_name: str,
    team_summary: dict[str, float],
    opponent_summary: dict[str, float],
    config: dict,
) -> tuple[dict[str, float], dict[str, float]]:
    world_scale = _field_scale_from_config(config)
    descriptor = {
        "attack_commitment": clip01(team_summary["enemy_half_presence"]),
        "formation_spread": clip01(
            team_summary["mean_pairwise_distance"] / max(world_scale, 1e-9)
        ),
        "coordinated_attack_rate": clip01(team_summary.get("coordinated_attack_rate", 0.0)),
        "defensive_anchor_rate": clip01(team_summary.get("defensive_anchor_rate", 0.0)),
        "territorial_split_rate": clip01(team_summary.get("territorial_split_rate", 0.0)),
        "two_agent_attack_depth": clip01(team_summary.get("two_agent_attack_depth", 0.0)),
        "defensive_anchor_depth": clip01(team_summary.get("defensive_anchor_depth", 0.0)),
        "role_specialization": clip01(team_summary.get("role_specialization", 0.0)),
        "team_forward_depth": clip01(team_summary.get("team_forward_depth", 0.0)),
        "longitudinal_role_separation": clip01(
            team_summary.get("longitudinal_role_separation", 0.0)
        ),
        "anchor_role_rotation": clip01(team_summary.get("anchor_role_rotation", 0.0)),
        # Retained as diagnostics and for compatibility with older experiment configs.
        "offense_pressure": clip01(team_summary["offense_pressure"]),
        "match_control": _match_control(
            metrics=metrics,
            team_name=team_name,
            team_summary=team_summary,
            opponent_summary=opponent_summary,
            config=config,
        ),
        "risk_control": clip01(team_summary["risk_control"]),
    }
    summary = dict(team_summary)
    summary["mean_pairwise_distance"] = float(team_summary["mean_pairwise_distance"])
    summary["min_pairwise_distance"] = float(team_summary["min_pairwise_distance"])
    summary["world_scale"] = world_scale
    summary["safe_distance"] = 2.0 * float(_runtime_pyquaticus_config(config).get("agent_radius", 2.0))
    return descriptor, summary


def _field_scale_from_config(config: dict) -> float:
    env_bounds = _runtime_pyquaticus_config(config).get("env_bounds", [160.0, 80.0])
    if isinstance(env_bounds, (list, tuple)) and len(env_bounds) == 2:
        return float(np.linalg.norm(np.asarray(env_bounds, dtype=np.float64)))
    if isinstance(env_bounds, (list, tuple)) and len(env_bounds) == 4:
        arr = np.asarray(env_bounds, dtype=np.float64)
        return float(np.linalg.norm(arr[2:4] - arr[0:2]))
    return 178.885


def _simulate(
    *,
    blue_policy: Any | None,
    red_policy: Any | None,
    blue_policy_spec: dict | None = None,
    red_policy_spec: dict | None = None,
    config: dict,
    seed: int,
    evaluated_role: str,
) -> dict:
    env = _build_env(
        config,
        seed,
        blue_policy_spec=blue_policy_spec,
        red_policy_spec=red_policy_spec,
    )
    _PyQuaticusEnv, Team = _import_pyquaticus()
    try:
        if blue_policy_spec and blue_policy_spec.get("baseline"):
            blue_policy = _build_official_baseline(blue_policy_spec, env)
        if red_policy_spec and red_policy_spec.get("baseline"):
            red_policy = _build_official_baseline(red_policy_spec, env)
        if blue_policy is None or red_policy is None:
            raise RuntimeError("Both team policies must be initialized before simulation")

        # A submitted policy may intentionally mix supported raw action forms
        # (AFP labels and discrete actions).  Skip PyQuaticus' one-time
        # auto-detection warning and let it dispatch by the raw action type.
        for policy, team in ((blue_policy, Team.BLUE_TEAM), (red_policy, Team.RED_TEAM)):
            if not bool(getattr(policy, "supports_afp_actions", False)):
                continue
            for agent_id in env.agent_ids_of_team[team]:
                agent_key = str(agent_id)
                if agent_key in env.act_space_checked:
                    env.act_space_checked[agent_key] = True
                    env.act_space_match[agent_key] = False

        obs, info = env.reset(seed=seed)
        for policy in (blue_policy, red_policy):
            reset_fn = getattr(policy, "reset", None)
            if callable(reset_fn):
                reset_fn()
        blue_ids, red_ids = _team_agent_ids(env, Team)
        blue_inds, red_inds = _team_agent_indices(env, Team)
        max_steps = _max_rollout_steps(config)
        steps_run = 0
        prev_oob = np.asarray(env.state["agent_oob"], dtype=bool)
        auto_tags = {"blue": 0, "red": 0}
        blue_tracker = _build_team_tracker()
        red_tracker = _build_team_tracker()

        for step in range(max_steps):
            steps_run = step + 1
            _update_team_tracker(env, Team, blue_tracker, "blue")
            _update_team_tracker(env, Team, red_tracker, "red")
            actions = {}
            actions.update(_compute_team_actions(blue_policy, blue_ids, obs, info, env, config))
            actions.update(_compute_team_actions(red_policy, red_ids, obs, info, env, config))
            obs, _rewards, terminated, truncated, info = env.step(actions)

            current_oob = np.asarray(env.state["agent_oob"], dtype=bool)
            entered_oob = np.logical_and(current_oob, np.logical_not(prev_oob))
            auto_tags["blue"] += int(np.sum(entered_oob[blue_inds]))
            auto_tags["red"] += int(np.sum(entered_oob[red_inds]))
            prev_oob = current_oob
            if _done(terminated, truncated):
                break

        metrics = _team_event_metrics(env, Team, auto_tags)
        blue_summary = _finalize_team_tracker(
            blue_tracker,
            collision_events=metrics["blue_collisions"] + metrics["blue_auto_tags"],
            steps_run=steps_run,
            n_agents=len(blue_ids),
        )
        red_summary = _finalize_team_tracker(
            red_tracker,
            collision_events=metrics["red_collisions"] + metrics["red_auto_tags"],
            steps_run=steps_run,
            n_agents=len(red_ids),
        )
        score_components = compute_competition_score_components(
            **metrics,
            blue_offense_pressure=blue_summary["offense_pressure"],
            red_offense_pressure=red_summary["offense_pressure"],
            blue_return_pressure=blue_summary["return_pressure"],
            red_return_pressure=red_summary["return_pressure"],
            blue_risk_control=blue_summary["risk_control"],
            red_risk_control=red_summary["risk_control"],
        )
        combined_score = float(score_components["combined_score"])
        behavior_team = "blue"
        behavior_descriptor, behavior_summary = _build_behavior_outputs(
            metrics=metrics,
            team_name="blue",
            team_summary=blue_summary,
            opponent_summary=red_summary,
            config=config,
        )
        if evaluated_role == "red":
            combined_score = -combined_score
            score_components = {
                key: (
                    -value
                    if key == "combined_score" or key.startswith("competition_")
                    else value
                )
                for key, value in score_components.items()
            }
            behavior_team = "red"
            behavior_descriptor, behavior_summary = _build_behavior_outputs(
                metrics=metrics,
                team_name="red",
                team_summary=red_summary,
                opponent_summary=blue_summary,
                config=config,
            )
        return {
            "combined_score": combined_score,
            **score_components,
            "win": bool(combined_score > 0.0),
            "steps_run": int(steps_run),
            "seed": int(seed),
            "evaluated_role": str(evaluated_role),
            "behavior_team": behavior_team,
            "behavior_descriptor": behavior_descriptor,
            "behavior_summary": behavior_summary,
            **metrics,
        }
    finally:
        if hasattr(env, "close"):
            env.close()


def _default_opponent_spec(program_path: str) -> dict:
    return {
        "name": Path(program_path).stem,
        "program_path": os.path.abspath(program_path),
        "config_overrides": {},
    }


def _get_opponent_strategy_pool(config: dict | None) -> dict | None:
    pool_config = dict((config or {}).get("opponent_strategy_pool") or {})
    if not bool(pool_config.get("enabled", False)):
        return None
    strategy_key = str(pool_config.get("strategy_key", "strategy_profile"))
    baseline_program = _baseline_program_path()
    raw_strategies = pool_config.get("strategies") or [
        {"name": "official_noop", "baseline": "noop"},
        {
            "name": "official_competition_easy",
            "baseline": "mixed",
            "mode": "competition_easy",
        },
        {
            "name": "official_competition_medium",
            "baseline": "mixed",
            "mode": "competition_medium",
        },
        {
            "name": "official_heuristic_hard",
            "baseline": "heuristic",
            "mode": "hard",
        },
    ]
    entries = []
    for idx, entry in enumerate(raw_strategies):
        if not isinstance(entry, dict):
            entry = {"name": str(entry), "profile": str(entry)}
        name = str(
            entry.get("name")
            or entry.get("profile")
            or entry.get("baseline")
            or f"strategy_{idx}"
        )
        overrides = dict(entry.get("config_overrides") or {})
        official_baseline = entry.get("baseline")
        result = {
            "name": name,
            "program_path": os.path.abspath(
                str(entry.get("program_path") or baseline_program)
            ),
            "config_overrides": overrides,
        }
        if official_baseline:
            result["baseline"] = str(official_baseline).strip().lower()
            result["mode"] = str(entry.get("mode", "competition_easy")).strip().lower()
            result["action_space"] = str(
                entry.get("action_space", "discrete")
            ).strip().lower()
            if entry.get("role_pattern") is not None:
                result["role_pattern"] = list(entry["role_pattern"])
        else:
            profile = str(entry.get("profile") or name).strip().lower()
            overrides[strategy_key] = profile
        entries.append(result)
    if not entries:
        return None
    return {
        "entries": entries,
        "sample_size": max(1, int(pool_config.get("sample_size", 1))),
        "sample_all": bool(pool_config.get("sample_all", False)),
        "sample_with_replacement": bool(pool_config.get("sample_with_replacement", False)),
        "use_for_default_baseline": bool(pool_config.get("use_for_default_baseline", True)),
        "use_for_baseline_override": bool(pool_config.get("use_for_baseline_override", True)),
        "seed_offset": int(pool_config.get("seed_offset", 0)),
    }


def _sample_strategy_pool_entries(pool: dict, seed: int, salt: int = 0) -> list[dict]:
    return _sample_strategy_pool_schedule(pool, [seed], salt=salt)[0]


def _sample_strategy_pool_schedule(
    pool: dict,
    seeds: list[int],
    salt: int = 0,
) -> list[list[dict]]:
    """Build one reproducible opponent batch per episode."""
    entries = list(pool.get("entries") or [])
    if not entries:
        return [[] for _ in seeds]
    if bool(pool.get("sample_all", False)):
        return [list(entries) for _ in seeds]

    sample_size = min(len(entries), max(1, int(pool.get("sample_size", 1))))
    base_seed = int(seeds[0]) if seeds else 0
    rng = random.Random(base_seed + int(pool.get("seed_offset", 0)) + 7919 * int(salt))
    if bool(pool.get("sample_with_replacement", False)):
        return [
            [rng.choice(entries) for _ in range(sample_size)]
            for _ in seeds
        ]

    # Consume a shuffled pool across episodes. With three episodes, three
    # entries, and sample_size=1, every style appears exactly once in a random
    # but reproducible order instead of reseeding into the same duplicate draw.
    remaining: list[dict] = []
    schedule: list[list[dict]] = []
    for _seed in seeds:
        selected: list[dict] = []
        while len(selected) < sample_size:
            if not remaining:
                remaining = [entry for entry in entries if entry not in selected]
                rng.shuffle(remaining)
            take = min(sample_size - len(selected), len(remaining))
            selected.extend(remaining[:take])
            del remaining[:take]
        schedule.append(selected)
    return schedule


def _attach_opponent_metadata(result: dict, opponent_spec: dict, role: str, index: int) -> dict:
    enriched = dict(result)
    enriched["opponent_strategy_name"] = str(opponent_spec.get("name", "opponent"))
    enriched["opponent_strategy_role"] = role
    enriched["opponent_strategy_program_path"] = os.path.abspath(
        str(opponent_spec.get("program_path", ""))
    )
    enriched["opponent_sample_index"] = int(index)
    overrides = dict(opponent_spec.get("config_overrides") or {})
    if overrides:
        enriched["opponent_strategy_overrides"] = overrides
    if opponent_spec.get("baseline"):
        enriched["opponent_baseline"] = str(opponent_spec["baseline"])
        enriched["opponent_baseline_mode"] = str(
            opponent_spec.get("mode", "competition_easy")
        )
    return enriched


def _robust_quality_metrics(results: list[dict]) -> dict[str, float]:
    """Build opponent-aware metrics used for lexicographic QD elite ranking."""
    official_results = [result for result in results if result.get("opponent_baseline")]
    if not official_results:
        official_results = [
            result for result in results if result.get("opponent_strategy_name")
        ]
    if not official_results:
        official_results = list(results)

    wins = float(sum(1 for result in official_results if bool(result.get("win"))))
    capture_margins_by_opponent: dict[str, list[float]] = {}
    for index, result in enumerate(official_results):
        raw_margin = result.get("competition_capture_margin")
        if not isinstance(raw_margin, (int, float)):
            continue
        opponent_name = str(
            result.get("opponent_strategy_name")
            or result.get("opponent_baseline")
            or f"opponent_{index}"
        )
        capture_margins_by_opponent.setdefault(opponent_name, []).append(float(raw_margin))

    opponent_capture_margins = [
        float(np.mean(margins))
        for margins in capture_margins_by_opponent.values()
        if margins
    ]
    return {
        "official_opponent_wins": wins,
        "official_opponent_win_rate": wins / max(1, len(official_results)),
        "official_opponent_games": float(len(official_results)),
        "official_opponent_count": float(len(capture_margins_by_opponent)),
        "worst_opponent_capture_margin": (
            float(min(opponent_capture_margins))
            if opponent_capture_margins
            else 0.0
        ),
    }


def _aggregate_results(results: list[dict]) -> dict:
    if not results:
        raise ValueError("No evaluation results to aggregate")
    metric_names = (
        "combined_score",
        "competition_official_score",
        "competition_dense_tiebreak",
        "competition_capture_margin",
        "competition_grab_margin",
        "competition_collision_margin",
        "competition_tag_margin",
        "competition_auto_tag_margin",
        "competition_offense_margin",
        "competition_return_margin",
        "competition_risk_margin",
        "blue_captures",
        "red_captures",
        "blue_grabs",
        "red_grabs",
        "blue_tags",
        "red_tags",
        "blue_collisions",
        "red_collisions",
        "blue_auto_tags",
        "red_auto_tags",
        "steps_run",
    )
    metrics = {}
    for name in metric_names:
        values = [float(result[name]) for result in results if isinstance(result.get(name), (int, float))]
        if values:
            if name == "combined_score" or name.startswith("competition_"):
                out_name = name
            elif name == "steps_run":
                out_name = "avg_steps_run"
            else:
                out_name = f"avg_{name}"
            metrics[out_name] = float(np.mean(values))
            if name == "combined_score":
                metrics["combined_score_std"] = float(np.std(values))
            elif name.startswith("competition_"):
                metrics[f"{name}_std"] = float(np.std(values))
            else:
                metrics[f"{out_name}_std"] = float(np.std(values))
    metrics["win_rate"] = float(np.mean([1.0 if result.get("win") else 0.0 for result in results]))
    metrics.update(_robust_quality_metrics(results))
    metrics["episode_scores"] = [float(result["combined_score"]) for result in results]
    metrics["episode_seeds"] = [int(result["seed"]) for result in results]
    opponent_names = [str(result["opponent_strategy_name"]) for result in results if result.get("opponent_strategy_name")]
    if opponent_names:
        counts: dict[str, int] = {}
        for name in opponent_names:
            counts[name] = counts.get(name, 0) + 1
        metrics["opponent_strategy_counts"] = counts
        metrics["opponent_strategy_names"] = sorted(counts)
    return build_multiagent_qd_result(metrics, results, descriptor_space=DESCRIPTOR_SPACE)


def evaluate(program_path: str, config: dict | None = None):
    try:
        active_config = _merge_config(DEFAULT_CONFIG, config)
        evaluated_role = _resolve_evaluated_role(active_config)
        if evaluated_role not in {"blue", "red"}:
            raise ValueError(f"evaluated_role must be 'blue' or 'red', got {evaluated_role!r}")

        num_eval_episodes = int(active_config.get("num_eval_episodes", 1))
        if num_eval_episodes <= 0:
            raise ValueError("num_eval_episodes must be >= 1")
        base_seed = int(active_config.get("seed", 42))
        seeds = [base_seed + idx for idx in range(num_eval_episodes)]

        abs_program_path = os.path.abspath(program_path)
        opponent_path = resolve_program_path(
            config=active_config,
            config_key="opponent_program_path",
            env_var="SKYDISCOVER_ADVERSARY_PROGRAM",
            default_path=_baseline_program_path(),
        )
        explicit_opponent = has_external_program_override(
            config=active_config,
            config_key="opponent_program_path",
            env_var="SKYDISCOVER_ADVERSARY_PROGRAM",
        )
        pool = _get_opponent_strategy_pool(active_config)
        baseline_path = os.path.abspath(_baseline_program_path())
        opponent_is_baseline = os.path.normcase(os.path.abspath(opponent_path)) == os.path.normcase(
            baseline_path
        )
        use_pool = bool(pool) and (
            (not explicit_opponent and bool(pool.get("use_for_default_baseline", True)))
            or (
                explicit_opponent
                and opponent_is_baseline
                and bool(pool.get("use_for_baseline_override", True))
            )
        )
        evaluated_policy = _PolicyAdapter(abs_program_path)
        fixed_policy = None if use_pool else _PolicyAdapter(opponent_path)
        opponent_schedule = (
            _sample_strategy_pool_schedule(pool, seeds)
            if use_pool and pool
            else [[_default_opponent_spec(opponent_path)] for _ in seeds]
        )

        episode_results: list[dict] = []
        start_time = time.time()
        for episode_idx, seed in enumerate(seeds):
            opponent_specs = opponent_schedule[episode_idx]
            for opponent_idx, opponent_spec in enumerate(opponent_specs):
                opponent_policy = None
                if use_pool and not opponent_spec.get("baseline"):
                    opponent_policy = _PolicyAdapter(
                        str(opponent_spec["program_path"]),
                        config_overrides=dict(opponent_spec.get("config_overrides") or {}),
                    )
                elif not use_pool:
                    opponent_policy = fixed_policy
                if opponent_policy is None and not opponent_spec.get("baseline"):
                    raise RuntimeError("Opponent policy was not initialized")
                if evaluated_role == "blue":
                    result = _simulate(
                        blue_policy=evaluated_policy,
                        red_policy=opponent_policy,
                        red_policy_spec=opponent_spec if use_pool else None,
                        config=active_config,
                        seed=seed,
                        evaluated_role=evaluated_role,
                    )
                    opponent_role = "red"
                else:
                    result = _simulate(
                        blue_policy=opponent_policy,
                        red_policy=evaluated_policy,
                        blue_policy_spec=opponent_spec if use_pool else None,
                        config=active_config,
                        seed=seed,
                        evaluated_role=evaluated_role,
                    )
                    opponent_role = "blue"
                result = _attach_opponent_metadata(
                    result,
                    opponent_spec,
                    role=opponent_role,
                    index=opponent_idx,
                )
                episode_results.append(result)

        result = _aggregate_results(episode_results)
        result.setdefault("metrics", {})
        result["metrics"]["eval_time"] = float(time.time() - start_time)
        result["metrics"]["evaluated_role"] = evaluated_role
        result["metrics"]["opponent_program_path"] = os.path.abspath(opponent_path)
        result["metrics"]["opponent_strategy_pool_enabled"] = bool(use_pool)
        if use_pool and pool:
            result["metrics"]["opponent_strategy_pool_sample_size"] = int(
                len(opponent_schedule[0])
            )
        result["metrics"]["env_family"] = ENV_FAMILY
        result["metrics"]["team_size"] = _team_size(active_config)
        return result
    except Exception as exc:
        return {"combined_score": 0.0, "error": str(exc), "env_family": ENV_FAMILY}

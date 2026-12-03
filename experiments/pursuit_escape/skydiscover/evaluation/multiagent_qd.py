"""Shared helpers for multi-agent quality-diversity evaluation outputs."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

EPS = 1e-9
DEFAULT_DESCRIPTOR_SPACE = "coordination_v1"
DEFAULT_DESCRIPTOR_NAMES = ("task_progress", "team_dispersion", "safety_margin")


def clip01(value: float) -> float:
    """Clamp a numeric value into [0, 1]."""
    return float(np.clip(float(value), 0.0, 1.0))


def compute_pairwise_distance_stats(positions: np.ndarray) -> Tuple[float, float]:
    """Return mean and minimum pairwise distances for agent positions."""
    positions = np.asarray(positions, dtype=np.float64)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("positions must have shape (num_agents, 2)")

    n_agents = positions.shape[0]
    if n_agents <= 1:
        return 0.0, 0.0

    diffs = positions[:, None, :] - positions[None, :, :]
    dists = np.linalg.norm(diffs, axis=2)
    upper = dists[np.triu_indices(n_agents, k=1)]
    if upper.size == 0:
        return 0.0, 0.0
    return float(np.mean(upper)), float(np.min(upper))


def estimate_world_scale(config: Dict[str, Any]) -> float:
    """Estimate the largest meaningful team spread for a coordination task."""
    if "x_dim" in config and "y_dim" in config:
        return max(1.0, 2.0 * math.hypot(float(config["x_dim"]), float(config["y_dim"])))
    if "world_size" in config:
        return max(1.0, 2.0 * math.sqrt(2.0) * float(config["world_size"]))
    if "target_ring_radius" in config:
        return max(1.0, 4.0 * float(config["target_ring_radius"]))
    if "desired_radius" in config:
        return max(1.0, 4.0 * float(config["desired_radius"]))
    return 5.0


def estimate_safe_distance(config: Dict[str, Any]) -> float:
    """Infer a nominal minimum safe pairwise distance for the task."""
    if "collision_distance" in config:
        return max(EPS, float(config["collision_distance"]))
    if "min_dist_between_entities" in config:
        return max(EPS, float(config["min_dist_between_entities"]))

    radius = float(config.get("agent_radius", config.get("robot_radius", 0.05)))
    return max(EPS, 2.0 * radius)


def summarize_coordination_episode(
    *,
    config: Dict[str, Any],
    progress_score: float,
    mean_pairwise_history: Sequence[float],
    min_pairwise_history: Sequence[float],
    collision_events: float = 0.0,
    steps_run: int = 1,
    n_agents: int = 1,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Build a normalized behavior descriptor from rollout statistics."""
    mean_pairwise = (
        float(np.mean(mean_pairwise_history)) if len(mean_pairwise_history) > 0 else 0.0
    )
    min_pairwise = (
        float(np.min(min_pairwise_history)) if len(min_pairwise_history) > 0 else 0.0
    )

    world_scale = estimate_world_scale(config)
    safe_distance = estimate_safe_distance(config)
    collision_rate = float(collision_events) / max(
        1.0, float(steps_run) * float(max(1, n_agents))
    )

    team_dispersion = clip01(mean_pairwise / max(world_scale, EPS))
    safe_distance_component = clip01(min_pairwise / max(safe_distance, EPS))
    collision_component = 1.0 - min(1.0, 4.0 * collision_rate)
    safety_margin = clip01(0.65 * safe_distance_component + 0.35 * collision_component)

    descriptor = {
        "task_progress": clip01(progress_score),
        "team_dispersion": team_dispersion,
        "safety_margin": safety_margin,
    }
    summary = {
        "mean_pairwise_distance": float(mean_pairwise),
        "min_pairwise_distance": float(min_pairwise),
        "world_scale": float(world_scale),
        "safe_distance": float(safe_distance),
        "collision_rate": float(collision_rate),
    }
    return descriptor, summary


def _ordered_descriptor_names(
    episode_descriptors: Sequence[Dict[str, float]],
) -> List[str]:
    seen = set()
    names: List[str] = []

    for name in DEFAULT_DESCRIPTOR_NAMES:
        if any(name in descriptor for descriptor in episode_descriptors):
            names.append(name)
            seen.add(name)

    for descriptor in episode_descriptors:
        for name in descriptor:
            if name not in seen:
                names.append(name)
                seen.add(name)

    return names


def _extract_episode_descriptor(result: Dict[str, Any]) -> Dict[str, float]:
    raw = result.get("behavior_descriptor")
    if isinstance(raw, dict):
        if isinstance(raw.get("values"), dict):
            raw = raw["values"]
        return {
            str(name): clip01(value)
            for name, value in raw.items()
            if isinstance(value, (int, float))
        }

    descriptor = {}
    for name in DEFAULT_DESCRIPTOR_NAMES:
        value = result.get(name)
        if isinstance(value, (int, float)):
            descriptor[name] = clip01(value)
    return descriptor


def build_multiagent_qd_result(
    metrics: Dict[str, Any],
    episode_results: Sequence[Dict[str, Any]],
    *,
    descriptor_space: str = DEFAULT_DESCRIPTOR_SPACE,
) -> Dict[str, Any]:
    """Wrap evaluator output with structured behavior descriptors."""
    merged_metrics = dict(metrics)

    episode_descriptors = [
        descriptor
        for descriptor in (_extract_episode_descriptor(result) for result in episode_results)
        if descriptor
    ]
    if not episode_descriptors:
        return {"metrics": merged_metrics, "artifacts": {}}

    descriptor_names = _ordered_descriptor_names(episode_descriptors)
    aggregate_descriptor: Dict[str, float] = {}
    descriptor_stds: Dict[str, float] = {}

    for name in descriptor_names:
        values = [descriptor[name] for descriptor in episode_descriptors if name in descriptor]
        if not values:
            continue
        aggregate_descriptor[name] = float(np.mean(values))
        descriptor_stds[name] = float(np.std(values))
        merged_metrics[name] = aggregate_descriptor[name]
        merged_metrics[f"{name}_std"] = descriptor_stds[name]

    summary_keys = (
        "mean_pairwise_distance",
        "min_pairwise_distance",
        "collision_rate",
        "world_scale",
        "safe_distance",
        "coordinated_attack_rate",
        "defensive_anchor_rate",
        "territorial_split_rate",
        "two_agent_attack_depth",
        "defensive_anchor_depth",
        "role_specialization",
        "team_forward_depth",
        "longitudinal_role_separation",
        "anchor_role_rotation",
    )
    aggregate_summary: Dict[str, float] = {}
    for key in summary_keys:
        values = [
            float(summary[key])
            for summary in (result.get("behavior_summary") for result in episode_results)
            if isinstance(summary, dict) and isinstance(summary.get(key), (int, float))
        ]
        if values:
            aggregate_summary[key] = float(np.mean(values))

    return {
        "metrics": merged_metrics,
        "artifacts": {
            "behavior_descriptor_space": descriptor_space,
            "behavior_descriptor": {
                "space": descriptor_space,
                "values": aggregate_descriptor,
            },
            "behavior_descriptor_std": descriptor_stds,
            "episode_behavior_descriptors": episode_descriptors,
            "behavior_summary": aggregate_summary,
        },
    }

"""Train IPPO, MAPPO, VDN, or QMIX on the project PyQuaticus benchmark."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from .environment import MCTFTrainingEnv
from .export import export_solution
from .ppo import PPOBaseline, PPOConfig, generalized_advantage_estimate
from .value_decomposition import (
    ReplayBuffer,
    ValueDecompositionBaseline,
    ValueDecompositionConfig,
)


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[4]
DEFAULT_CONFIG = HERE / "config.yaml"
ALGORITHMS = ("ippo", "mappo", "vdn", "qmix")
CHECKPOINT_SCHEMA_VERSION = 1


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return payload


def _resolve_relative(value: str | Path, base: Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def _device(value: str) -> torch.device:
    requested = str(value).strip().lower()
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return device


def _json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, torch.device):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


class JsonlLogger:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, **values: Any) -> None:
        row = {
            "time": time.time(),
            "event": event,
            **{key: _json_safe(value) for key, value in values.items()},
        }
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")


class TorchTeamPolicy:
    """Expose a live training model through the competition policy protocol."""

    supports_afp_actions = False
    action_space = "discrete"

    def __init__(
        self,
        model: PPOBaseline | ValueDecompositionBaseline,
        *,
        action_mode: str,
        action_labels: list[str] | None,
        action_repeat: int = 1,
    ) -> None:
        self.model = model
        self.action_mode = str(action_mode)
        self.action_space = self.action_mode
        self.supports_afp_actions = self.action_mode == "afp"
        self.action_labels = list(action_labels or [])
        self.action_repeat = max(1, int(action_repeat))
        self._cached_actions: dict[str, int | str] = {}
        self._remaining_repeats: dict[str, int] = {}

    @staticmethod
    def _numeric_id(agent_id: str) -> int:
        digits = "".join(character for character in str(agent_id) if character.isdigit())
        return int(digits) if digits else 0

    def reset(self) -> None:
        self._cached_actions.clear()
        self._remaining_repeats.clear()

    def compute_action(
        self,
        agent_id: str,
        full_obs_normalized: dict[str, Any],
        full_obs: dict[str, Any],
        global_state: dict[str, Any],
        config: dict[str, Any] | None = None,
    ) -> int | str:
        del full_obs, global_state, config
        remaining = self._remaining_repeats.get(agent_id, 0)
        if remaining > 0:
            self._remaining_repeats[agent_id] = remaining - 1
            return self._cached_actions[agent_id]
        numeric = self._numeric_id(agent_id)
        team_start = 0 if numeric < self.model.n_agents else self.model.n_agents
        team_ids = [f"agent_{team_start + index}" for index in range(self.model.n_agents)]
        observations = np.stack(
            [
                np.asarray(full_obs_normalized[team_id], dtype=np.float32).reshape(-1)
                for team_id in team_ids
            ]
        )
        if isinstance(self.model, PPOBaseline):
            actions, _log_probabilities, _values = self.model.act(
                observations,
                np.zeros(self.model.state_dim, dtype=np.float32),
                deterministic=True,
            )
        else:
            actions = self.model.act(observations, epsilon=0.0)
        slot = numeric % self.model.n_agents
        action = int(actions[slot])
        if self.action_mode == "afp":
            result: int | str = str(self.action_labels[action])
        else:
            result = action
        self._cached_actions[agent_id] = result
        self._remaining_repeats[agent_id] = self.action_repeat - 1
        return result


def _mean(values: list[float]) -> float:
    return float(np.mean(values)) if values else 0.0


def evaluate_model(
    *,
    model: PPOBaseline | ValueDecompositionBaseline,
    training_env: MCTFTrainingEnv,
    seed_start: int,
    num_seeds: int,
    max_episode_steps: int | None,
) -> dict[str, Any]:
    evaluator = training_env.evaluator
    runtime_config = evaluator._merge_config(evaluator.DEFAULT_CONFIG, training_env.config)
    runtime_config["opponent_strategy_pool"] = {"enabled": False}
    runtime_config["evaluated_role"] = training_env.train_role
    if max_episode_steps is not None:
        runtime_config["max_rollout_steps"] = max(1, int(max_episode_steps))
    policy = TorchTeamPolicy(
        model,
        action_mode=training_env.action_mode,
        action_labels=training_env.action_labels,
        action_repeat=training_env.action_repeat,
    )
    was_training = model.training
    model.eval()
    results: list[dict[str, Any]] = []
    try:
        for seed_offset in range(max(1, int(num_seeds))):
            seed = int(seed_start) + seed_offset
            for opponent in training_env._pool_entries:
                if training_env.train_role == "blue":
                    result = evaluator._simulate(
                        blue_policy=policy,
                        red_policy=None,
                        red_policy_spec=dict(opponent),
                        config=runtime_config,
                        seed=seed,
                        evaluated_role="blue",
                    )
                else:
                    result = evaluator._simulate(
                        blue_policy=None,
                        red_policy=policy,
                        blue_policy_spec=dict(opponent),
                        config=runtime_config,
                        seed=seed,
                        evaluated_role="red",
                    )
                results.append(
                    {
                        "seed": seed,
                        "opponent": str(opponent.get("name", "opponent")),
                        **result,
                    }
                )
    finally:
        model.train(was_training)

    metric_names = (
        "combined_score",
        "competition_official_score",
        "competition_capture_margin",
        "competition_grab_margin",
        "competition_collision_margin",
        "competition_dense_tiebreak",
    )
    metrics: dict[str, Any] = {
        "games": len(results),
        "win_rate": _mean([1.0 if result.get("win") else 0.0 for result in results]),
        "matches": results,
    }
    for name in metric_names:
        values = [float(result.get(name, 0.0)) for result in results]
        metrics[f"mean_{name}"] = _mean(values)
        metrics[f"std_{name}"] = float(np.std(values)) if values else 0.0
    return metrics


def _atomic_torch_save(payload: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)


def _checkpoint_payload(
    *,
    model: PPOBaseline | ValueDecompositionBaseline,
    environment_steps: int,
    episodes: int,
    best_evaluation_score: float,
    resolved_config: dict[str, Any],
    numpy_rng: np.random.Generator,
) -> dict[str, Any]:
    return {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "environment_steps": int(environment_steps),
        "episodes": int(episodes),
        "best_evaluation_score": float(best_evaluation_score),
        "baseline": model.checkpoint_state(),
        "resolved_config": _json_safe(resolved_config),
        "python_random_state": random.getstate(),
        "numpy_rng_state": numpy_rng.bit_generator.state,
        "torch_rng_state": torch.get_rng_state(),
    }


def save_checkpoint(
    *,
    output_dir: Path,
    model: PPOBaseline | ValueDecompositionBaseline,
    environment_steps: int,
    episodes: int,
    best_evaluation_score: float,
    resolved_config: dict[str, Any],
    numpy_rng: np.random.Generator,
    named: bool = True,
) -> Path:
    payload = _checkpoint_payload(
        model=model,
        environment_steps=environment_steps,
        episodes=episodes,
        best_evaluation_score=best_evaluation_score,
        resolved_config=resolved_config,
        numpy_rng=numpy_rng,
    )
    latest = output_dir / "checkpoints" / "latest.pt"
    _atomic_torch_save(payload, latest)
    if named:
        checkpoint = output_dir / "checkpoints" / f"step_{environment_steps:09d}.pt"
        if checkpoint != latest:
            shutil.copy2(latest, checkpoint)
        return checkpoint
    return latest


def export_best_policy(
    *,
    output_dir: Path,
    model: PPOBaseline | ValueDecompositionBaseline,
    training_env: MCTFTrainingEnv,
    environment_steps: int,
    seed: int,
    benchmark_hash: str,
) -> Path:
    return export_solution(
        output_dir / "best" / "best_program.py",
        models=model.export_models,
        algorithm=model.algorithm,
        obs_dim=model.obs_dim,
        n_actions=model.n_actions,
        n_agents=model.n_agents,
        role_conditioned=model.role_conditioned_export,
        action_mode=training_env.action_mode,
        action_labels=training_env.action_labels,
        metadata={
            "environment_steps": int(environment_steps),
            "training_seed": int(seed),
            "train_role": training_env.train_role,
            "action_repeat": int(training_env.action_repeat),
            "benchmark_config_sha256": benchmark_hash,
            "protocol": "project_pyquaticus_evaluator_v1",
        },
    )


def _make_model(
    *,
    algorithm: str,
    environment: MCTFTrainingEnv,
    config: dict[str, Any],
    device: torch.device,
) -> PPOBaseline | ValueDecompositionBaseline:
    if algorithm in {"ippo", "mappo"}:
        ppo_values = dict(config["ppo"])
        ppo_values.pop("rollout_steps", None)
        ppo_values["hidden_sizes"] = tuple(int(value) for value in ppo_values["hidden_sizes"])
        return PPOBaseline(
            algorithm=algorithm,
            obs_dim=environment.obs_dim,
            state_dim=environment.state_dim,
            n_agents=environment.n_agents,
            n_actions=environment.n_actions,
            config=PPOConfig(**ppo_values),
            device=device,
        )
    value_config = dict(config["value_decomposition"])
    value_config["hidden_sizes"] = tuple(
        int(value) for value in value_config["hidden_sizes"]
    )
    return ValueDecompositionBaseline(
        algorithm=algorithm,
        obs_dim=environment.obs_dim,
        state_dim=environment.state_dim,
        n_agents=environment.n_agents,
        n_actions=environment.n_actions,
        config=ValueDecompositionConfig(**value_config),
        device=device,
    )


def _collect_expert_demonstrations(
    *,
    environment: MCTFTrainingEnv,
    imitation_config: dict[str, Any],
    decision_steps: int | None = None,
    learner_model: PPOBaseline | ValueDecompositionBaseline | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    if environment.action_mode != "afp":
        raise ValueError("The configured official expert requires action_mode='afp'")
    decision_steps = max(
        1,
        int(
            imitation_config.get("decision_steps", 1_000)
            if decision_steps is None
            else decision_steps
        ),
    )
    opponent_indices = [
        int(value) for value in imitation_config.get("opponent_indices", [0, 1])
    ]
    if not opponent_indices:
        raise ValueError("imitation.opponent_indices must not be empty")
    if any(index < 0 or index >= len(environment._pool_entries) for index in opponent_indices):
        raise ValueError("imitation.opponent_indices contains an out-of-range index")
    expert_spec = {
        "baseline": "mixed",
        "mode": "competition_easy",
        "action_space": "afp",
        **dict(imitation_config.get("expert") or {}),
    }
    action_labels = environment.action_labels
    assert action_labels is not None
    action_lookup = {label: index for index, label in enumerate(action_labels)}
    observation_rows: list[np.ndarray] = []
    action_rows: list[np.ndarray] = []
    completed_episodes = 0

    while len(observation_rows) < decision_steps:
        opponent_index = opponent_indices[completed_episodes % len(opponent_indices)]
        observations, state, _info = environment.reset(opponent_index=opponent_index)
        assert environment.env is not None
        expert_policy = environment.evaluator._build_official_baseline(
            expert_spec, environment.env
        )
        reset_fn = getattr(expert_policy, "reset", None)
        if callable(reset_fn):
            reset_fn()
        done = False
        while not done and len(observation_rows) < decision_steps:
            raw_actions = environment.evaluator._compute_team_actions(
                expert_policy,
                environment.own_ids,
                environment.obs,
                environment.info,
                environment.env,
                environment.config,
            )
            try:
                actions = np.asarray(
                    [action_lookup[str(raw_actions[agent_id])] for agent_id in environment.own_ids],
                    dtype=np.int64,
                )
            except KeyError as exc:
                raise ValueError(
                    f"Expert action {exc.args[0]!r} is absent from afp_action_labels"
                ) from exc
            observation_rows.append(observations.copy())
            action_rows.append(actions.copy())
            executed_actions = actions
            if isinstance(learner_model, PPOBaseline):
                executed_actions, _log_probabilities, _values = learner_model.act(
                    observations, state, deterministic=True
                )
            elif isinstance(learner_model, ValueDecompositionBaseline):
                executed_actions = learner_model.act(observations, state, epsilon=0.0)
            observations, state, _reward, done, _step_info = environment.step(
                executed_actions
            )
        if done:
            completed_episodes += 1

    return (
        np.asarray(observation_rows, dtype=np.float32),
        np.asarray(action_rows, dtype=np.int64),
        completed_episodes,
    )


def _initialize_from_expert(
    *,
    model: PPOBaseline | ValueDecompositionBaseline,
    environment: MCTFTrainingEnv,
    imitation_config: dict[str, Any],
    logger: JsonlLogger,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    total_steps = max(1, int(imitation_config.get("decision_steps", 1_000)))
    dagger_rounds = max(0, int(imitation_config.get("dagger_rounds", 0)))
    segments = dagger_rounds + 1
    base_segment_steps, remainder = divmod(total_steps, segments)
    epoch_segments = [
        max(1, int(imitation_config.get("epochs", 10)) // segments)
        for _ in range(segments)
    ]
    all_observations: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    demonstration_episodes = 0
    metrics: dict[str, float] = {}
    for round_index in range(segments):
        round_steps = base_segment_steps + (1 if round_index < remainder else 0)
        observations, actions, round_episodes = _collect_expert_demonstrations(
            environment=environment,
            imitation_config=imitation_config,
            decision_steps=round_steps,
            learner_model=model if round_index > 0 else None,
        )
        all_observations.append(observations)
        all_actions.append(actions)
        demonstration_episodes += round_episodes
        combined_observations = np.concatenate(all_observations, axis=0)
        combined_actions = np.concatenate(all_actions, axis=0)
        metrics = model.behavior_clone(
            combined_observations,
            combined_actions,
            epochs=epoch_segments[round_index],
            batch_size=max(1, int(imitation_config.get("batch_size", 512))),
            learning_rate=float(imitation_config.get("learning_rate", 1.0e-3)),
        )
        logger.write(
            "imitation_round",
            round=round_index,
            learner_rollout=round_index > 0,
            new_decision_steps=round_steps,
            cumulative_decision_steps=int(combined_observations.shape[0]),
            **metrics,
        )
    logger.write(
        "imitation",
        decision_steps=total_steps,
        dagger_rounds=dagger_rounds,
        demonstration_episodes=demonstration_episodes,
        **metrics,
    )
    print(
        f"imitation steps={total_steps} dagger_rounds={dagger_rounds} "
        f"episodes={demonstration_episodes} "
        f"loss={metrics['loss']:.5f} accuracy={metrics['accuracy']:.3f}",
        flush=True,
    )

    environment.episode_index = 0
    environment.rng.seed(environment.base_seed)
    environment.set_training_progress(0.0)
    return environment.reset()


def _maybe_restore(
    *,
    resume_path: Path | None,
    model: PPOBaseline | ValueDecompositionBaseline,
    numpy_rng: np.random.Generator,
) -> tuple[int, int, float]:
    if resume_path is None:
        return 0, 0, -math.inf
    payload = torch.load(resume_path, map_location=model.device, weights_only=False)
    if int(payload.get("schema_version", -1)) != CHECKPOINT_SCHEMA_VERSION:
        raise ValueError(f"Unsupported checkpoint schema in {resume_path}")
    model.load_checkpoint_state(payload["baseline"], load_optimizer=True)
    if payload.get("python_random_state") is not None:
        random.setstate(payload["python_random_state"])
    if payload.get("numpy_rng_state") is not None:
        numpy_rng.bit_generator.state = payload["numpy_rng_state"]
    if payload.get("torch_rng_state") is not None:
        torch.set_rng_state(payload["torch_rng_state"])
    return (
        int(payload.get("environment_steps", 0)),
        int(payload.get("episodes", 0)),
        float(payload.get("best_evaluation_score", -math.inf)),
    )


def _run_evaluation_and_maybe_export(
    *,
    model: PPOBaseline | ValueDecompositionBaseline,
    environment: MCTFTrainingEnv,
    output_dir: Path,
    logger: JsonlLogger,
    environment_steps: int,
    episodes: int,
    best_evaluation_score: float,
    resolved_config: dict[str, Any],
    numpy_rng: np.random.Generator,
    benchmark_hash: str,
) -> float:
    evaluation_config = resolved_config["evaluation"]
    eval_max_steps = evaluation_config.get("max_episode_steps")
    if eval_max_steps is None:
        eval_max_steps = resolved_config.get("max_episode_steps")
    metrics = evaluate_model(
        model=model,
        training_env=environment,
        seed_start=int(evaluation_config["seed_start"]),
        num_seeds=int(evaluation_config["num_seeds"]),
        max_episode_steps=eval_max_steps,
    )
    score = float(metrics["mean_combined_score"])
    logger.write("evaluation", environment_steps=environment_steps, **metrics)
    print(
        f"eval step={environment_steps} games={metrics['games']} "
        f"win_rate={metrics['win_rate']:.3f} "
        f"capture_margin={metrics['mean_competition_capture_margin']:.3f} "
        f"combined={score:.6f}",
        flush=True,
    )
    if score > best_evaluation_score:
        best_evaluation_score = score
        export_best_policy(
            output_dir=output_dir,
            model=model,
            training_env=environment,
            environment_steps=environment_steps,
            seed=int(resolved_config["seed"]),
            benchmark_hash=benchmark_hash,
        )
        best_checkpoint = save_checkpoint(
            output_dir=output_dir,
            model=model,
            environment_steps=environment_steps,
            episodes=episodes,
            best_evaluation_score=best_evaluation_score,
            resolved_config=resolved_config,
            numpy_rng=numpy_rng,
            named=False,
        )
        best_dir = output_dir / "best"
        best_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_checkpoint, best_dir / "trainer.pt")
        (best_dir / "evaluation.json").write_text(
            json.dumps(_json_safe(metrics), indent=2, sort_keys=True, ensure_ascii=True),
            encoding="utf-8",
        )
        logger.write(
            "new_best", environment_steps=environment_steps, evaluation_score=score
        )
    return best_evaluation_score


def train_ppo(
    *,
    model: PPOBaseline,
    environment: MCTFTrainingEnv,
    observations: np.ndarray,
    state: np.ndarray,
    environment_steps: int,
    episodes: int,
    best_evaluation_score: float,
    resolved_config: dict[str, Any],
    output_dir: Path,
    logger: JsonlLogger,
    numpy_rng: np.random.Generator,
    benchmark_hash: str,
) -> tuple[int, int, float]:
    total_steps = int(resolved_config["total_env_steps"])
    rollout_steps = max(1, int(resolved_config["ppo"]["rollout_steps"]))
    checkpoint_interval = max(1, int(resolved_config["checkpoint_interval"]))
    evaluation_interval = max(1, int(resolved_config["evaluation"]["interval"]))
    next_checkpoint = ((environment_steps // checkpoint_interval) + 1) * checkpoint_interval
    next_evaluation = ((environment_steps // evaluation_interval) + 1) * evaluation_interval
    episode_return = 0.0

    while environment_steps < total_steps:
        progress = float(environment_steps) / max(1, total_steps)
        model.set_training_progress(progress)
        environment.set_training_progress(progress)
        rollout: dict[str, list[Any]] = {
            key: []
            for key in (
                "observations",
                "states",
                "actions",
                "log_probabilities",
                "values",
                "next_values",
                "rewards",
                "dones",
                "terminals",
            )
        }
        collect_steps = min(rollout_steps, total_steps - environment_steps)
        for _ in range(collect_steps):
            actions, log_probabilities, values = model.act(observations, state)
            next_observations, next_state, reward, done, info = environment.step(actions)
            terminal = bool(done and info.get("terminated_by_environment", False))
            next_values = (
                np.zeros(model.n_agents, dtype=np.float32)
                if terminal
                else model.values(next_observations, next_state)
            )
            rollout["observations"].append(observations.copy())
            rollout["states"].append(state.copy())
            rollout["actions"].append(actions.copy())
            rollout["log_probabilities"].append(log_probabilities.copy())
            rollout["values"].append(values.copy())
            rollout["next_values"].append(next_values.copy())
            rollout["rewards"].append(np.full(model.n_agents, reward, dtype=np.float32))
            rollout["dones"].append(done)
            rollout["terminals"].append(terminal)
            environment_steps += 1
            episode_return += reward
            if done:
                episodes += 1
                logger.write(
                    "episode",
                    environment_steps=environment_steps,
                    episode=episodes,
                    shaped_return=episode_return,
                    **info,
                )
                environment.set_training_progress(
                    float(environment_steps) / max(1, total_steps)
                )
                observations, state, _reset_info = environment.reset()
                episode_return = 0.0
            else:
                observations, state = next_observations, next_state

        rollout_arrays = {
            key: np.asarray(values) for key, values in rollout.items()
        }
        advantages, returns = generalized_advantage_estimate(
            rollout_arrays["rewards"],
            rollout_arrays["values"],
            rollout_arrays["next_values"],
            rollout_arrays["dones"],
            gamma=model.config.gamma,
            gae_lambda=model.config.gae_lambda,
            terminals=rollout_arrays["terminals"],
        )
        rollout_arrays["advantages"] = advantages
        rollout_arrays["returns"] = returns
        update_metrics = model.update(rollout_arrays)
        logger.write("update", environment_steps=environment_steps, **update_metrics)
        print(
            f"train algorithm={model.algorithm} step={environment_steps}/{total_steps} "
            f"loss={update_metrics['loss']:.5f} episodes={episodes}",
            flush=True,
        )

        if environment_steps >= next_checkpoint:
            checkpoint = save_checkpoint(
                output_dir=output_dir,
                model=model,
                environment_steps=environment_steps,
                episodes=episodes,
                best_evaluation_score=best_evaluation_score,
                resolved_config=resolved_config,
                numpy_rng=numpy_rng,
            )
            logger.write("checkpoint", environment_steps=environment_steps, path=checkpoint)
            next_checkpoint = (
                (environment_steps // checkpoint_interval) + 1
            ) * checkpoint_interval
        if (
            bool(resolved_config["evaluation"]["enabled"])
            and environment_steps >= next_evaluation
        ):
            best_evaluation_score = _run_evaluation_and_maybe_export(
                model=model,
                environment=environment,
                output_dir=output_dir,
                logger=logger,
                environment_steps=environment_steps,
                episodes=episodes,
                best_evaluation_score=best_evaluation_score,
                resolved_config=resolved_config,
                numpy_rng=numpy_rng,
                benchmark_hash=benchmark_hash,
            )
            next_evaluation = (
                (environment_steps // evaluation_interval) + 1
            ) * evaluation_interval
    return environment_steps, episodes, best_evaluation_score


def train_value_decomposition(
    *,
    model: ValueDecompositionBaseline,
    environment: MCTFTrainingEnv,
    observations: np.ndarray,
    state: np.ndarray,
    environment_steps: int,
    episodes: int,
    best_evaluation_score: float,
    resolved_config: dict[str, Any],
    output_dir: Path,
    logger: JsonlLogger,
    numpy_rng: np.random.Generator,
    benchmark_hash: str,
) -> tuple[int, int, float]:
    total_steps = int(resolved_config["total_env_steps"])
    checkpoint_interval = max(1, int(resolved_config["checkpoint_interval"]))
    evaluation_interval = max(1, int(resolved_config["evaluation"]["interval"]))
    log_interval = max(1, int(resolved_config["log_interval"]))
    next_checkpoint = ((environment_steps // checkpoint_interval) + 1) * checkpoint_interval
    next_evaluation = ((environment_steps // evaluation_interval) + 1) * evaluation_interval
    next_log = ((environment_steps // log_interval) + 1) * log_interval
    buffer = ReplayBuffer(
        capacity=model.config.replay_size,
        n_agents=model.n_agents,
        obs_dim=model.obs_dim,
        state_dim=model.state_dim,
        seed=int(resolved_config["seed"]) + 17,
    )
    episode_return = 0.0
    recent_updates: list[dict[str, float]] = []
    if environment_steps > 0:
        logger.write(
            "resume_replay_reset",
            environment_steps=environment_steps,
            message="Replay data is intentionally not stored in checkpoints.",
        )

    while environment_steps < total_steps:
        progress = float(environment_steps) / max(1, total_steps)
        model.set_training_progress(progress)
        environment.set_training_progress(progress)
        epsilon = model.epsilon(environment_steps)
        actions = model.act(observations, state, epsilon=epsilon, rng=numpy_rng)
        next_observations, next_state, reward, done, info = environment.step(actions)
        terminal = bool(done and info.get("terminated_by_environment", False))
        buffer.add(
            observations=observations,
            state=state,
            actions=actions,
            reward=reward,
            next_observations=next_observations,
            next_state=next_state,
            done=terminal,
        )
        environment_steps += 1
        episode_return += reward

        if (
            environment_steps >= model.config.learning_starts
            and environment_steps % max(1, model.config.train_frequency) == 0
            and len(buffer) >= model.config.batch_size
        ):
            for _ in range(max(1, model.config.updates_per_step)):
                recent_updates.append(model.update(buffer.sample(model.config.batch_size)))

        if done:
            episodes += 1
            logger.write(
                "episode",
                environment_steps=environment_steps,
                episode=episodes,
                shaped_return=episode_return,
                epsilon=epsilon,
                **info,
            )
            environment.set_training_progress(
                float(environment_steps) / max(1, total_steps)
            )
            observations, state, _reset_info = environment.reset()
            episode_return = 0.0
        else:
            observations, state = next_observations, next_state

        if environment_steps >= next_log:
            metrics = {
                key: _mean([update[key] for update in recent_updates])
                for key in recent_updates[0]
            } if recent_updates else {"loss": float("nan")}
            logger.write(
                "update",
                environment_steps=environment_steps,
                replay_size=len(buffer),
                epsilon=epsilon,
                **metrics,
            )
            print(
                f"train algorithm={model.algorithm} step={environment_steps}/{total_steps} "
                f"loss={metrics['loss']:.5f} epsilon={epsilon:.3f} episodes={episodes}",
                flush=True,
            )
            recent_updates.clear()
            next_log = ((environment_steps // log_interval) + 1) * log_interval

        if environment_steps >= next_checkpoint:
            checkpoint = save_checkpoint(
                output_dir=output_dir,
                model=model,
                environment_steps=environment_steps,
                episodes=episodes,
                best_evaluation_score=best_evaluation_score,
                resolved_config=resolved_config,
                numpy_rng=numpy_rng,
            )
            logger.write("checkpoint", environment_steps=environment_steps, path=checkpoint)
            next_checkpoint = (
                (environment_steps // checkpoint_interval) + 1
            ) * checkpoint_interval
        if (
            bool(resolved_config["evaluation"]["enabled"])
            and environment_steps >= next_evaluation
        ):
            best_evaluation_score = _run_evaluation_and_maybe_export(
                model=model,
                environment=environment,
                output_dir=output_dir,
                logger=logger,
                environment_steps=environment_steps,
                episodes=episodes,
                best_evaluation_score=best_evaluation_score,
                resolved_config=resolved_config,
                numpy_rng=numpy_rng,
                benchmark_hash=benchmark_hash,
            )
            next_evaluation = (
                (environment_steps // evaluation_interval) + 1
            ) * evaluation_interval
    return environment_steps, episodes, best_evaluation_score


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--algorithm", choices=ALGORITHMS, default=None)
    parser.add_argument("--benchmark-config", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--total-env-steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--train-role", choices=("blue", "red"), default=None)
    parser.add_argument("--action-mode", choices=("discrete", "afp"), default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--torch-threads", type=int, default=None)
    parser.add_argument("--max-episode-steps", type=int, default=None)
    parser.add_argument("--action-repeat", type=int, default=None)
    parser.add_argument("--checkpoint-interval", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--rollout-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-starts", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--entropy-coefficient", type=float, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--eval-seeds", type=int, default=None)
    parser.add_argument("--eval-seed-start", type=int, default=None)
    parser.add_argument("--no-eval", action="store_true")
    parser.add_argument("--no-imitation", action="store_true")
    parser.add_argument("--resume", default=None, help="Trainer checkpoint to resume.")
    parser.add_argument(
        "--allow-existing-output",
        action="store_true",
        help="Append to a non-empty output directory without deleting existing artifacts.",
    )
    return parser.parse_args(argv)


def resolve_config(args: argparse.Namespace) -> tuple[dict[str, Any], Path]:
    config_path = Path(args.config).expanduser().resolve()
    config = _load_yaml(config_path)
    scalar_overrides = {
        "algorithm": args.algorithm,
        "output_dir": args.output_dir,
        "total_env_steps": args.total_env_steps,
        "seed": args.seed,
        "train_role": args.train_role,
        "action_mode": args.action_mode,
        "device": args.device,
        "torch_threads": args.torch_threads,
        "max_episode_steps": args.max_episode_steps,
        "checkpoint_interval": args.checkpoint_interval,
        "log_interval": args.log_interval,
    }
    for key, value in scalar_overrides.items():
        if value is not None:
            config[key] = value
    if args.benchmark_config is not None:
        config["benchmark_config"] = args.benchmark_config
    if args.rollout_steps is not None:
        config["ppo"]["rollout_steps"] = args.rollout_steps
    if args.action_repeat is not None:
        config.setdefault("environment", {})["action_repeat"] = args.action_repeat
    if args.batch_size is not None:
        config["value_decomposition"]["batch_size"] = args.batch_size
        config["ppo"]["minibatch_size"] = args.batch_size
    if args.learning_starts is not None:
        config["value_decomposition"]["learning_starts"] = args.learning_starts
    if args.learning_rate is not None:
        config["ppo"]["learning_rate"] = args.learning_rate
        config["value_decomposition"]["learning_rate"] = args.learning_rate
    if args.entropy_coefficient is not None:
        config["ppo"]["entropy_coefficient"] = args.entropy_coefficient
    if args.eval_interval is not None:
        config["evaluation"]["interval"] = args.eval_interval
    if args.eval_seeds is not None:
        config["evaluation"]["num_seeds"] = args.eval_seeds
    if args.eval_seed_start is not None:
        config["evaluation"]["seed_start"] = args.eval_seed_start
    if args.no_eval:
        config["evaluation"]["enabled"] = False
    if args.no_imitation:
        config.setdefault("imitation", {})["enabled"] = False

    config["algorithm"] = str(config["algorithm"]).strip().lower()
    if config["algorithm"] not in ALGORITHMS:
        raise ValueError(f"algorithm must be one of {ALGORITHMS}")
    if int(config["total_env_steps"]) < 1:
        raise ValueError("total_env_steps must be >= 1")
    config["benchmark_config"] = str(
        _resolve_relative(config["benchmark_config"], config_path.parent)
    )
    if config.get("output_dir"):
        output_dir = _resolve_relative(config["output_dir"], Path.cwd())
    else:
        output_dir = (
            REPO_ROOT
            / "outputs"
            / "mctf"
            / "marl"
            / f"{config['algorithm']}_{config['action_mode']}_seed{int(config['seed'])}"
        ).resolve()
    config["output_dir"] = str(output_dir)
    return config, config_path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config, config_path = resolve_config(args)
    output_dir = Path(config["output_dir"]).resolve()
    resume_path = Path(args.resume).expanduser().resolve() if args.resume else None
    if resume_path is not None and not resume_path.is_file():
        raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.allow_existing_output and resume_path is None:
            raise FileExistsError(
                f"Output directory is not empty: {output_dir}. Choose another path or pass "
                "--allow-existing-output intentionally."
            )
    output_dir.mkdir(parents=True, exist_ok=True)

    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    numpy_rng = np.random.default_rng(seed)
    threads = max(1, int(config.get("torch_threads", 1)))
    torch.set_num_threads(threads)
    device = _device(str(config["device"]))
    benchmark_path = Path(config["benchmark_config"])
    benchmark_hash = hashlib.sha256(benchmark_path.read_bytes()).hexdigest()
    logger = JsonlLogger(output_dir / "training.jsonl")
    (output_dir / "resolved_config.yaml").write_text(
        yaml.safe_dump(_json_safe(config), sort_keys=False), encoding="utf-8"
    )

    environment_config = dict(config.get("environment") or {})
    environment = MCTFTrainingEnv(
        benchmark_config=benchmark_path,
        train_role=str(config["train_role"]),
        action_mode=str(config["action_mode"]),
        seed=seed,
        max_episode_steps=config.get("max_episode_steps"),
        action_repeat=int(environment_config.get("action_repeat", 1)),
        afp_action_labels=environment_config.get("afp_action_labels"),
        opponent_curriculum=environment_config.get("opponent_curriculum"),
        reward_config=config.get("reward"),
    )
    try:
        observations, state, reset_info = environment.reset()
        model = _make_model(
            algorithm=str(config["algorithm"]),
            environment=environment,
            config=config,
            device=device,
        )
        environment_steps, episodes, best_evaluation_score = _maybe_restore(
            resume_path=resume_path,
            model=model,
            numpy_rng=numpy_rng,
        )
        if resume_path is not None:
            environment.episode_index = episodes
            environment.set_training_progress(
                float(environment_steps) / max(1, int(config["total_env_steps"]))
            )
            observations, state, reset_info = environment.reset()

        manifest = {
            "algorithm": model.algorithm,
            "action_mode": environment.action_mode,
            "obs_dim": model.obs_dim,
            "central_state_dim": model.state_dim,
            "n_agents": model.n_agents,
            "n_actions": model.n_actions,
            "action_repeat": environment.action_repeat,
            "afp_action_labels": environment.action_labels,
            "seed": seed,
            "train_role": environment.train_role,
            "device": str(device),
            "benchmark_config": str(benchmark_path),
            "benchmark_config_sha256": benchmark_hash,
            "protocol": "project_pyquaticus_evaluator_v1",
            "mctf26_exact": False,
            "config_file": str(config_path),
        }
        (output_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=True),
            encoding="utf-8",
        )
        logger.write(
            "start",
            environment_steps=environment_steps,
            episodes=episodes,
            manifest=manifest,
            reset_info=reset_info,
            resume=resume_path,
        )
        print(
            f"start algorithm={model.algorithm} action_mode={environment.action_mode} "
            f"obs={model.obs_dim} state={model.state_dim} actions={model.n_actions} "
            f"device={device} output={output_dir}",
            flush=True,
        )

        imitation_config = dict(config.get("imitation") or {})
        if (
            resume_path is None
            and environment_steps == 0
            and bool(imitation_config.get("enabled", False))
        ):
            observations, state, reset_info = _initialize_from_expert(
                model=model,
                environment=environment,
                imitation_config=imitation_config,
                logger=logger,
            )
            if (
                bool(imitation_config.get("evaluate_after", True))
                and bool(config["evaluation"]["enabled"])
            ):
                best_evaluation_score = _run_evaluation_and_maybe_export(
                    model=model,
                    environment=environment,
                    output_dir=output_dir,
                    logger=logger,
                    environment_steps=environment_steps,
                    episodes=episodes,
                    best_evaluation_score=best_evaluation_score,
                    resolved_config=config,
                    numpy_rng=numpy_rng,
                    benchmark_hash=benchmark_hash,
                )

        if isinstance(model, PPOBaseline):
            environment_steps, episodes, best_evaluation_score = train_ppo(
                model=model,
                environment=environment,
                observations=observations,
                state=state,
                environment_steps=environment_steps,
                episodes=episodes,
                best_evaluation_score=best_evaluation_score,
                resolved_config=config,
                output_dir=output_dir,
                logger=logger,
                numpy_rng=numpy_rng,
                benchmark_hash=benchmark_hash,
            )
        else:
            environment_steps, episodes, best_evaluation_score = train_value_decomposition(
                model=model,
                environment=environment,
                observations=observations,
                state=state,
                environment_steps=environment_steps,
                episodes=episodes,
                best_evaluation_score=best_evaluation_score,
                resolved_config=config,
                output_dir=output_dir,
                logger=logger,
                numpy_rng=numpy_rng,
                benchmark_hash=benchmark_hash,
            )

        final_checkpoint = save_checkpoint(
            output_dir=output_dir,
            model=model,
            environment_steps=environment_steps,
            episodes=episodes,
            best_evaluation_score=best_evaluation_score,
            resolved_config=config,
            numpy_rng=numpy_rng,
        )
        best_program = output_dir / "best" / "best_program.py"
        if not best_program.is_file():
            export_best_policy(
                output_dir=output_dir,
                model=model,
                training_env=environment,
                environment_steps=environment_steps,
                seed=seed,
                benchmark_hash=benchmark_hash,
            )
            best_dir = output_dir / "best"
            best_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(final_checkpoint, best_dir / "trainer.pt")
        logger.write(
            "complete",
            environment_steps=environment_steps,
            episodes=episodes,
            best_evaluation_score=best_evaluation_score,
            final_checkpoint=final_checkpoint,
            best_program=best_program,
        )
        print(f"complete checkpoint={final_checkpoint}", flush=True)
        print(f"policy={best_program}", flush=True)
        return 0
    finally:
        environment.close()


if __name__ == "__main__":
    raise SystemExit(main())

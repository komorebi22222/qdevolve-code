"""Command-line training orchestration for the four MCTF MARL baselines."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from .algorithms import (
    PPOHyperparameters,
    PPORollout,
    PPOTrainer,
    ValueDecompositionHyperparameters,
    ValueDecompositionTrainer,
)
from .checkpoint import load_training_checkpoint, save_policy_bundle
from .mctf_env import MCTFTeamEnv, OFFICIAL_OPPONENTS, RewardWeights, TeamTransition
from .policy import evaluate_actor_against_official_pool


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = (
    REPO_ROOT
    / "benchmarks"
    / "multi_agent"
    / "pyquaticus"
    / "ctf"
    / "config_marl_baselines.yaml"
)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _default_configuration() -> dict[str, Any]:
    return {
        "experiment": {
            "total_steps": 1_000_000,
            "rollout_steps": 4_096,
            "checkpoint_interval": 100_000,
            "eval_interval": 100_000,
            "eval_seeds": [10_042],
            "evaluate_at_end": True,
            "progress_interval": 10_000,
        },
        "environment": {
            "team_size": 3,
            "action_space": "afp",
            "controlled_role": "alternate",
            "max_rollout_steps": None,
            "pyquaticus_config": {},
            "opponents": [dict(specification) for specification in OFFICIAL_OPPONENTS],
        },
        "reward": asdict(RewardWeights()),
        "ppo": asdict(PPOHyperparameters()),
        "value_decomposition": asdict(ValueDecompositionHyperparameters()),
    }


def load_configuration(path: str | Path | None) -> dict[str, Any]:
    configuration = _default_configuration()
    if path is None:
        return configuration
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"MARL configuration not found: {config_path}")
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        raise TypeError(f"Top-level MARL configuration must be a mapping: {config_path}")
    return _deep_merge(configuration, loaded)


def _dataclass_from_mapping(cls: type[Any], mapping: dict[str, Any]) -> Any:
    allowed = {item.name for item in fields(cls)}
    unknown = set(mapping) - allowed
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} settings: {sorted(unknown)}")
    values = dict(mapping)
    if "hidden_sizes" in values:
        values["hidden_sizes"] = tuple(int(size) for size in values["hidden_sizes"])
    return cls(**values)


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TrainingRun:
    """Own the live environment, trainer, logging, evaluation, and artifacts."""

    def __init__(
        self,
        *,
        algorithm: str,
        configuration: dict[str, Any],
        output_dir: Path,
        seed: int,
        device: str,
        resume: str | Path | None,
        disable_evaluation: bool,
    ) -> None:
        self.algorithm = str(algorithm).strip().lower()
        if self.algorithm not in {"ippo", "mappo", "vdn", "qmix"}:
            raise ValueError(f"Unsupported algorithm {algorithm!r}")
        self.configuration = configuration
        self.output_dir = output_dir.expanduser().resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.seed = int(seed)
        self.device_name = str(device)
        self.disable_evaluation = bool(disable_evaluation)
        _seed_everything(self.seed)

        experiment = dict(configuration["experiment"])
        self.total_steps = int(experiment["total_steps"])
        self.rollout_steps = int(experiment["rollout_steps"])
        self.checkpoint_interval = int(experiment["checkpoint_interval"])
        self.eval_interval = 0 if disable_evaluation else int(experiment["eval_interval"])
        self.eval_seeds = [int(value) for value in experiment["eval_seeds"]]
        self.evaluate_at_end = bool(experiment["evaluate_at_end"]) and not disable_evaluation
        self.progress_interval = int(experiment["progress_interval"])
        if self.total_steps < 1 or self.rollout_steps < 1:
            raise ValueError("total_steps and rollout_steps must be positive")

        environment_settings = dict(configuration["environment"])
        self.action_space = str(environment_settings.pop("action_space")).strip().lower()
        controlled_role = str(environment_settings.pop("controlled_role"))
        opponents = tuple(environment_settings.pop("opponents"))
        self.training_opponents = tuple(dict(item) for item in opponents)
        self.reward_weights = _dataclass_from_mapping(RewardWeights, configuration["reward"])
        self.env = MCTFTeamEnv(
            config=environment_settings,
            opponents=self.training_opponents,
            action_space=self.action_space,
            controlled_role=controlled_role,
            seed=self.seed,
            reward_weights=self.reward_weights,
        )
        self.current = self.env.reset(seed=self.seed)

        if self.algorithm in {"ippo", "mappo"}:
            hyperparameters = _dataclass_from_mapping(
                PPOHyperparameters, configuration["ppo"]
            )
            self.trainer: PPOTrainer | ValueDecompositionTrainer = PPOTrainer(
                algorithm=self.algorithm,
                n_agents=self.env.team_size,
                observation_dim=self.env.actor_input_dim,
                state_dim=self.env.state_dim,
                action_dim=self.env.action_dim,
                hyperparameters=hyperparameters,
                device=self.device_name,
            )
        else:
            hyperparameters = _dataclass_from_mapping(
                ValueDecompositionHyperparameters,
                configuration["value_decomposition"],
            )
            self.trainer = ValueDecompositionTrainer(
                algorithm=self.algorithm,
                n_agents=self.env.team_size,
                observation_dim=self.env.actor_input_dim,
                state_dim=self.env.state_dim,
                action_dim=self.env.action_dim,
                hyperparameters=hyperparameters,
                device=self.device_name,
                seed=self.seed,
            )

        self.global_step = 0
        self.episode_count = 0
        self.episode_return = 0.0
        self.episode_length = 0
        self.best_eval_score = float("-inf")
        self.last_eval_step = -1
        if resume is not None:
            self._resume(resume)

        self.next_checkpoint = self._next_boundary(
            self.global_step, self.checkpoint_interval
        )
        self.next_evaluation = self._next_boundary(self.global_step, self.eval_interval)
        self.next_progress = self._next_boundary(self.global_step, self.progress_interval)
        self.metrics_path = self.output_dir / "metrics.jsonl"

    @staticmethod
    def _next_boundary(current: int, interval: int) -> int | None:
        if interval <= 0:
            return None
        return (current // interval + 1) * interval

    def _resume(self, resume: str | Path) -> None:
        payload = load_training_checkpoint(resume)
        trainer_state = payload["trainer"]
        self.trainer.load_training_state(trainer_state)
        session = dict(payload.get("session") or {})
        self.global_step = int(session.get("global_step", 0))
        self.episode_count = int(session.get("episode_count", 0))
        self.best_eval_score = float(session.get("best_eval_score", float("-inf")))
        self.last_eval_step = int(session.get("last_eval_step", -1))

        self.env.episode_index = self.episode_count
        self.current = self.env.reset(seed=self.seed + self.episode_count)

    def _session_state(self) -> dict[str, Any]:
        return {
            "global_step": self.global_step,
            "episode_count": self.episode_count,
            "best_eval_score": self.best_eval_score,
            "last_eval_step": self.last_eval_step,
            "seed": self.seed,
        }

    def _manifest(self, evaluation: dict[str, Any] | None = None) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "device": str(self.trainer.device),
            "configuration": _json_ready(self.configuration),
            "reward_weights": asdict(self.reward_weights),
            "training_opponents": _json_ready(self.training_opponents),
            "evaluation": _json_ready(evaluation) if evaluation is not None else None,
            "notes": {
                "actor_input": "normalized local observation plus agent-slot one-hot",
                "central_state": "normalized PyQuaticus state plus controlled-role indicator",
                "deployment": "actor only; critic and mixer are training-only",
            },
        }

    def _save_bundle(
        self,
        relative_path: str | Path,
        evaluation: dict[str, Any] | None = None,
    ) -> Path:
        return save_policy_bundle(
            self.output_dir / relative_path,
            self.trainer,
            team_size=self.env.team_size,
            action_space=self.action_space,
            afp_labels=self.env.afp_labels,
            manifest=self._manifest(evaluation),
            session_state=self._session_state(),
        )

    def _record(self, event: str, **values: Any) -> None:
        payload = {
            "time": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "algorithm": self.algorithm,
            "global_step": self.global_step,
            "episode": self.episode_count,
            **values,
        }
        with self.metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(_json_ready(payload), ensure_ascii=True, sort_keys=True) + "\n")

    def _finish_episode(self, transition: TeamTransition) -> None:
        self.episode_count += 1
        self._record(
            "episode",
            episode_return=self.episode_return,
            episode_length=self.episode_length,
            controlled_role=transition.info.get("controlled_role"),
            opponent=transition.info.get("opponent"),
            captures=transition.info.get("captures"),
            grabs=transition.info.get("grabs"),
        )
        self.episode_return = 0.0
        self.episode_length = 0

    def _evaluate(self) -> dict[str, Any]:
        result = evaluate_actor_against_official_pool(
            self.trainer.actor,
            config=self.env.config,
            team_size=self.env.team_size,
            action_space=self.action_space,
            afp_labels=self.env.afp_labels,
            seeds=self.eval_seeds,
            device=self.trainer.device,
        )
        self.last_eval_step = self.global_step
        self._record(
            "evaluation",
            mean_combined_score=result["mean_combined_score"],
            std_combined_score=result["std_combined_score"],
            win_rate=result["win_rate"],
            num_matches=result["num_matches"],
        )
        if float(result["mean_combined_score"]) > self.best_eval_score:
            self.best_eval_score = float(result["mean_combined_score"])
            self._save_bundle("best", result)
        return result

    def _run_schedules(self) -> None:
        if self.next_checkpoint is not None and self.global_step >= self.next_checkpoint:
            self._save_bundle(Path("checkpoints") / f"step_{self.global_step:09d}")
            while self.next_checkpoint is not None and self.next_checkpoint <= self.global_step:
                self.next_checkpoint += self.checkpoint_interval

        if self.next_evaluation is not None and self.global_step >= self.next_evaluation:
            result = self._evaluate()
            print(
                json.dumps(
                    {
                        "algorithm": self.algorithm,
                        "step": self.global_step,
                        "eval_score": result["mean_combined_score"],
                        "win_rate": result["win_rate"],
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            while self.next_evaluation is not None and self.next_evaluation <= self.global_step:
                self.next_evaluation += self.eval_interval

        if self.next_progress is not None and self.global_step >= self.next_progress:
            progress = {
                "algorithm": self.algorithm,
                "step": self.global_step,
                "total_steps": self.total_steps,
                "episodes": self.episode_count,
            }
            if isinstance(self.trainer, ValueDecompositionTrainer):
                progress["epsilon"] = self.trainer.epsilon()
                progress["replay_size"] = len(self.trainer.replay)
            print(json.dumps(progress, sort_keys=True), flush=True)
            while self.next_progress is not None and self.next_progress <= self.global_step:
                self.next_progress += self.progress_interval

    def _advance_episode(self, next_transition: TeamTransition) -> None:
        self.episode_return += float(next_transition.reward)
        self.episode_length += 1
        done = next_transition.terminated or next_transition.truncated
        if done:
            self._finish_episode(next_transition)
            self.current = self.env.reset()
        else:
            self.current = next_transition

    def _train_ppo(self) -> None:
        assert isinstance(self.trainer, PPOTrainer)
        while self.global_step < self.total_steps:
            rollout = PPORollout(self.env.team_size)
            target_length = min(self.rollout_steps, self.total_steps - self.global_step)
            for _ in range(target_length):
                current = self.current
                actions, log_probs, values = self.trainer.act(
                    current.observations, current.state
                )
                next_transition = self.env.step(actions)
                done = next_transition.terminated or next_transition.truncated
                next_values = (
                    np.zeros(self.env.team_size, dtype=np.float32)
                    if done
                    else self.trainer.values(
                        next_transition.observations, next_transition.state
                    )
                )
                rollout.add(
                    observations=current.observations,
                    state=current.state,
                    actions=actions,
                    log_probs=log_probs,
                    reward=next_transition.reward,
                    done=done,
                    values=values,
                    next_values=next_values,
                )
                self.global_step += 1
                self._advance_episode(next_transition)

            update_metrics = self.trainer.update(rollout)
            self._record("update", **update_metrics)
            self._run_schedules()

    def _train_value_decomposition(self) -> None:
        assert isinstance(self.trainer, ValueDecompositionTrainer)
        recent_metrics: dict[str, float] | None = None
        while self.global_step < self.total_steps:
            current = self.current
            actions = self.trainer.act(current.observations)
            next_transition = self.env.step(actions)
            done = next_transition.terminated or next_transition.truncated
            self.trainer.observe(
                observations=current.observations,
                state=current.state,
                actions=actions,
                reward=next_transition.reward,
                next_observations=next_transition.observations,
                next_state=next_transition.state,
                done=done,
            )
            if self.trainer.ready_to_update():
                recent_metrics = self.trainer.update()
            self.global_step += 1
            self._advance_episode(next_transition)
            self._run_schedules()

            if recent_metrics is not None and self.global_step % max(
                1, self.progress_interval
            ) == 0:
                self._record("update", **recent_metrics)
                recent_metrics = None

    def run(self) -> Path:
        self._record(
            "start",
            total_steps=self.total_steps,
            observation_dim=self.env.observation_dim,
            actor_input_dim=self.env.actor_input_dim,
            state_dim=self.env.state_dim,
            action_dim=self.env.action_dim,
            action_space=self.action_space,
            device=str(self.trainer.device),
        )
        try:
            if isinstance(self.trainer, PPOTrainer):
                self._train_ppo()
            else:
                self._train_value_decomposition()

            final_evaluation: dict[str, Any] | None = None
            if self.evaluate_at_end and self.last_eval_step != self.global_step:
                final_evaluation = self._evaluate()
            final_path = self._save_bundle("final", final_evaluation)
            if self.best_eval_score == float("-inf"):
                self._save_bundle("best", final_evaluation)
            self._record("complete", final_policy=str(final_path / "solution.py"))
            return final_path
        finally:
            self.env.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train IPPO, MAPPO, VDN, or QMIX on the project's MCTF task"
    )
    parser.add_argument("--algorithm", required=True, choices=("ippo", "mappo", "vdn", "qmix"))
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--output", help="Run directory; defaults to outputs/mctf/marl/<algorithm>")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a torch device")
    parser.add_argument("--resume", help="Directory containing trainer.pt, or trainer.pt itself")
    parser.add_argument("--total-steps", type=int)
    parser.add_argument("--rollout-steps", type=int)
    parser.add_argument("--checkpoint-interval", type=int)
    parser.add_argument("--eval-interval", type=int)
    parser.add_argument("--eval-seeds", help="Comma-separated integer seeds")
    parser.add_argument("--action-space", choices=("discrete", "afp"))
    parser.add_argument(
        "--controlled-role", choices=("blue", "red", "alternate", "random")
    )
    parser.add_argument("--no-eval", action="store_true", help="Disable evaluator matches")
    parser.add_argument(
        "--probe-only",
        action="store_true",
        help="Build one environment, print derived dimensions, then exit",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Use a tiny episode and training budget to validate the full pipeline",
    )
    return parser


def _apply_cli_overrides(configuration: dict[str, Any], args: argparse.Namespace) -> None:
    experiment = configuration["experiment"]
    environment = configuration["environment"]
    for argument, key in (
        (args.total_steps, "total_steps"),
        (args.rollout_steps, "rollout_steps"),
        (args.checkpoint_interval, "checkpoint_interval"),
        (args.eval_interval, "eval_interval"),
    ):
        if argument is not None:
            experiment[key] = int(argument)
    if args.eval_seeds:
        experiment["eval_seeds"] = [
            int(value.strip()) for value in args.eval_seeds.split(",") if value.strip()
        ]
    if args.action_space:
        environment["action_space"] = args.action_space
    if args.controlled_role:
        environment["controlled_role"] = args.controlled_role

    if args.smoke_test:
        experiment.update(
            {
                "total_steps": 32,
                "rollout_steps": 16,
                "checkpoint_interval": 0,
                "eval_interval": 0,
                "evaluate_at_end": False,
                "progress_interval": 16,
            }
        )
        environment["max_rollout_steps"] = 8
        environment.setdefault("pyquaticus_config", {})["max_time"] = 3.2
        value_config = configuration["value_decomposition"]
        value_config.update(
            {
                "batch_size": 8,
                "replay_capacity": 128,
                "learning_starts": 8,
                "train_frequency": 1,
                "target_update_interval": 4,
                "epsilon_decay_steps": 16,
            }
        )
        ppo_config = configuration["ppo"]
        ppo_config.update({"update_epochs": 1, "minibatch_size": 16})


def _experimental_main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configuration = load_configuration(args.config)
    _apply_cli_overrides(configuration, args)
    output = (
        Path(args.output)
        if args.output
        else REPO_ROOT / "outputs" / "mctf" / "marl" / args.algorithm
    )
    run = TrainingRun(
        algorithm=args.algorithm,
        configuration=configuration,
        output_dir=output,
        seed=args.seed,
        device=args.device,
        resume=args.resume,
        disable_evaluation=args.no_eval or args.smoke_test,
    )
    if args.probe_only:
        print(
            json.dumps(
                {
                    "team_size": run.env.team_size,
                    "observation_dim": run.env.observation_dim,
                    "actor_input_dim": run.env.actor_input_dim,
                    "state_dim": run.env.state_dim,
                    "action_dim": run.env.action_dim,
                    "action_space": run.action_space,
                    "max_episode_steps": run.env.max_episode_steps,
                },
                indent=2,
                sort_keys=True,
            )
        )
        run.env.close()
        return 0
    final_path = run.run()
    print(f"Final deployable policy: {final_path / 'solution.py'}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Run the canonical, benchmark-aligned MARL trainer.

    The first MARL prototype remains above for import compatibility while the
    public CLI delegates to the implementation that is tested against the
    existing QD/Ada evaluator and exports a standalone NumPy policy.
    """
    from benchmarks.multi_agent.pyquaticus.ctf.marl.train import main as benchmark_main

    return benchmark_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())

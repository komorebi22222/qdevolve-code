"""Tune MCTF MARL hyperparameters with Optuna and live evaluation pruning."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any

import yaml


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[4]
DEFAULT_CONFIG = HERE / "config_improved.yaml"
ALGORITHMS = ("ippo", "mappo", "vdn", "qmix")


def _load_yaml(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return payload


def _sample_config(
    base: dict[str, Any], trial: Any, args: argparse.Namespace, trial_dir: Path
) -> dict[str, Any]:
    config = copy.deepcopy(base)
    config["algorithm"] = args.algorithm
    config["seed"] = int(args.seed)
    config["device"] = args.device
    config["output_dir"] = str(trial_dir / "run")
    config["total_env_steps"] = int(args.trial_steps)
    config["checkpoint_interval"] = int(args.trial_steps)
    evaluation = config.setdefault("evaluation", {})
    evaluation["enabled"] = True
    evaluation["interval"] = max(1_000, int(args.trial_steps) // args.evaluations)
    evaluation["num_seeds"] = int(args.eval_seeds)

    environment = config.setdefault("environment", {})
    environment["action_repeat"] = trial.suggest_categorical(
        "action_repeat", [10, 25, 50]
    )
    reward = config.setdefault("reward", {})
    reward["tactical_potential"] = trial.suggest_float(
        "tactical_potential", 0.5, 4.0, log=True
    )

    imitation = config.setdefault("imitation", {})
    if bool(imitation.get("enabled", False)):
        imitation["decision_steps"] = min(
            int(imitation.get("decision_steps", 1_000)), int(args.imitation_steps)
        )

    hidden_size = trial.suggest_categorical("hidden_size", [128, 256])
    gamma = trial.suggest_categorical("gamma", [0.99, 0.995, 0.997])
    if args.algorithm in {"ippo", "mappo"}:
        ppo = config["ppo"]
        learning_rate = trial.suggest_float("learning_rate", 3.0e-5, 8.0e-4, log=True)
        entropy = trial.suggest_float("entropy_coefficient", 1.0e-4, 1.0e-2, log=True)
        ppo.update(
            {
                "hidden_sizes": [hidden_size, hidden_size],
                "learning_rate": learning_rate,
                "learning_rate_end": learning_rate
                * trial.suggest_float("learning_rate_end_ratio", 0.05, 0.3),
                "gamma": gamma,
                "gae_lambda": trial.suggest_float("gae_lambda", 0.90, 0.98),
                "clip_ratio": trial.suggest_float("clip_ratio", 0.1, 0.3),
                "entropy_coefficient": entropy,
                "entropy_coefficient_end": entropy
                * trial.suggest_float("entropy_end_ratio", 0.05, 0.3),
                "update_epochs": trial.suggest_categorical("update_epochs", [3, 5, 8]),
                "minibatch_size": trial.suggest_categorical(
                    "minibatch_size", [256, 512]
                ),
                "rollout_steps": trial.suggest_categorical(
                    "rollout_steps", [512, 1024, 2048]
                ),
                "target_kl": trial.suggest_categorical(
                    "target_kl", [0.01, 0.02, 0.03]
                ),
            }
        )
    else:
        value = config["value_decomposition"]
        learning_rate = trial.suggest_float("learning_rate", 3.0e-5, 8.0e-4, log=True)
        epsilon_start = trial.suggest_float("epsilon_start", 0.1, 0.6)
        value.update(
            {
                "hidden_sizes": [hidden_size, hidden_size],
                "learning_rate": learning_rate,
                "learning_rate_end": learning_rate
                * trial.suggest_float("learning_rate_end_ratio", 0.05, 0.3),
                "gamma": gamma,
                "batch_size": trial.suggest_categorical("batch_size", [256, 512]),
                "learning_starts": trial.suggest_categorical(
                    "learning_starts", [1_000, 2_000, 5_000]
                ),
                "target_update_interval": trial.suggest_categorical(
                    "target_update_interval", [500, 1_000, 2_000, 5_000]
                ),
                "epsilon_start": epsilon_start,
                "epsilon_end": trial.suggest_float("epsilon_end", 0.01, 0.08),
                "epsilon_decay_steps": int(
                    int(args.trial_steps)
                    * trial.suggest_float("epsilon_decay_fraction", 0.4, 0.9)
                ),
            }
        )
        if args.algorithm == "qmix":
            value["mixer_embed_dim"] = trial.suggest_categorical(
                "mixer_embed_dim", [32, 64, 128]
            )
    return config


def _new_evaluations(path: Path, consumed: int) -> tuple[list[dict[str, Any]], int]:
    if not path.is_file():
        return [], consumed
    lines = path.read_text(encoding="utf-8").splitlines()
    rows: list[dict[str, Any]] = []
    for line in lines[consumed:]:
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("event") == "evaluation":
            rows.append(row)
    return rows, len(lines)


def _terminate(process: subprocess.Popen[Any]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=10)


def _run_trial(
    *,
    trial: Any,
    config: dict[str, Any],
    config_path: Path,
    trial_dir: Path,
    poll_seconds: float,
    min_evaluations: int,
) -> float:
    import optuna

    trial_dir.mkdir(parents=True, exist_ok=False)
    config_path.write_text(
        yaml.safe_dump(config, sort_keys=False), encoding="utf-8"
    )
    log_path = trial_dir / "console.log"
    command = [
        sys.executable,
        "-m",
        "skydiscover.marl.train",
        "--config",
        str(config_path),
    ]
    consumed = 0
    evaluations: list[dict[str, Any]] = []
    run_dir = Path(config["output_dir"])
    with log_path.open("w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            command,
            cwd=REPO_ROOT,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            while process.poll() is None:
                time.sleep(max(0.2, float(poll_seconds)))
                rows, consumed = _new_evaluations(
                    run_dir / "training.jsonl", consumed
                )
                for row in rows:
                    evaluations.append(row)
                    score = float(row["mean_combined_score"])
                    step = int(row["environment_steps"])
                    trial.report(score, step)
                    if len(evaluations) >= min_evaluations and trial.should_prune():
                        _terminate(process)
                        raise optuna.TrialPruned(
                            f"Pruned at step {step} with score {score:.6f}"
                        )
            rows, consumed = _new_evaluations(run_dir / "training.jsonl", consumed)
            evaluations.extend(rows)
        finally:
            _terminate(process)

    if process.returncode != 0:
        tail = deque(log_path.read_text(encoding="utf-8").splitlines(), maxlen=40)
        raise RuntimeError(
            f"Training subprocess failed with exit code {process.returncode}:\n"
            + "\n".join(tail)
        )
    if not evaluations:
        raise RuntimeError("Trial completed without an evaluation event")
    best = max(evaluations, key=lambda row: float(row["mean_combined_score"]))
    trial.set_user_attr("output_dir", str(run_dir))
    trial.set_user_attr("best_environment_steps", int(best["environment_steps"]))
    trial.set_user_attr(
        "best_capture_margin", float(best["mean_competition_capture_margin"])
    )
    trial.set_user_attr("best_win_rate", float(best["win_rate"]))
    return float(best["mean_combined_score"])


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--algorithm", choices=ALGORITHMS, default="mappo")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--study-name", default=None)
    parser.add_argument("--storage", default=None)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--trial-steps", type=int, default=50_000)
    parser.add_argument("--evaluations", type=int, default=5)
    parser.add_argument("--eval-seeds", type=int, default=1)
    parser.add_argument("--imitation-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--poll-seconds", type=float, default=2.0)
    parser.add_argument("--startup-trials", type=int, default=5)
    parser.add_argument("--min-evaluations", type=int, default=2)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    try:
        import optuna
    except ImportError as exc:
        raise RuntimeError(
            "Optuna is required for tuning; install the marl extra or `pip install optuna`."
        ) from exc

    args = parse_args(argv)
    config_path = Path(args.config).expanduser().resolve()
    base_config = _load_yaml(config_path)
    benchmark_config = Path(str(base_config["benchmark_config"])).expanduser()
    if not benchmark_config.is_absolute():
        benchmark_config = (config_path.parent / benchmark_config).resolve()
    base_config["benchmark_config"] = str(benchmark_config)
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else (REPO_ROOT / "outputs" / "mctf" / "marl_tuning" / args.algorithm).resolve()
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    study_name = args.study_name or f"mctf-{args.algorithm}"
    storage = args.storage
    if storage is None:
        storage = f"sqlite:///{(output_dir / 'study.db').as_posix()}"

    sampler = optuna.samplers.TPESampler(seed=int(args.seed))
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=max(0, int(args.startup_trials)),
        n_warmup_steps=0,
        interval_steps=1,
    )
    study = optuna.create_study(
        study_name=study_name,
        storage=storage,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    def objective(trial: Any) -> float:
        trial_dir = output_dir / f"trial_{trial.number:04d}"
        trial_config_path = trial_dir / "trial_config.yaml"
        config = _sample_config(base_config, trial, args, trial_dir)
        return _run_trial(
            trial=trial,
            config=config,
            config_path=trial_config_path,
            trial_dir=trial_dir,
            poll_seconds=args.poll_seconds,
            min_evaluations=max(1, int(args.min_evaluations)),
        )

    study.optimize(objective, n_trials=max(1, int(args.trials)), gc_after_trial=True)
    best = study.best_trial
    summary = {
        "study_name": study.study_name,
        "storage": storage,
        "algorithm": args.algorithm,
        "best_trial": best.number,
        "best_value": best.value,
        "best_params": best.params,
        "best_user_attrs": best.user_attrs,
        "completed_trials": len(study.trials),
    }
    (output_dir / "best_trial.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    best_output = Path(str(best.user_attrs["output_dir"]))
    best_config = _load_yaml(best_output.parent / "trial_config.yaml")
    best_config["output_dir"] = None
    for key in ("total_env_steps", "checkpoint_interval"):
        best_config[key] = base_config[key]
    for key in ("interval", "num_seeds", "seed_start", "max_episode_steps"):
        best_config["evaluation"][key] = base_config["evaluation"].get(key)
    if bool(best_config.get("imitation", {}).get("enabled", False)):
        best_config["imitation"]["decision_steps"] = base_config["imitation"][
            "decision_steps"
        ]
    (output_dir / "best_config.yaml").write_text(
        yaml.safe_dump(best_config, sort_keys=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

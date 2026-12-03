"""Checkpoint and deployable policy-bundle helpers for MCTF MARL."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from .algorithms import PPOTrainer, ValueDecompositionTrainer


Trainer = PPOTrainer | ValueDecompositionTrainer


def _cpu_state_dict(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {name: tensor.detach().cpu() for name, tensor in module.state_dict().items()}


def actor_payload(
    trainer: Trainer,
    *,
    team_size: int,
    action_space: str,
    afp_labels: tuple[str, ...],
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "algorithm": trainer.algorithm,
        "team_size": int(team_size),
        "action_space": str(action_space),
        "afp_labels": list(afp_labels),
        "input_dim": int(trainer.observation_dim),
        "action_dim": int(trainer.action_dim),
        "hidden_sizes": list(trainer.hp.hidden_sizes),
        "activation": str(trainer.hp.activation),
        "model_state_dict": _cpu_state_dict(trainer.actor),
    }


def save_policy_bundle(
    output_dir: str | Path,
    trainer: Trainer,
    *,
    team_size: int,
    action_space: str,
    afp_labels: tuple[str, ...],
    manifest: dict[str, Any],
    session_state: dict[str, Any],
    save_training_state: bool = True,
) -> Path:
    """Write an actor, manifest, solution adapter, and optional resume checkpoint."""
    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    torch.save(
        actor_payload(
            trainer,
            team_size=team_size,
            action_space=action_space,
            afp_labels=afp_labels,
        ),
        destination / "actor.pt",
    )
    if save_training_state:
        torch.save(
            {
                "format_version": 1,
                "trainer": trainer.training_state(),
                "session": dict(session_state),
            },
            destination / "trainer.pt",
        )

    payload = dict(manifest)
    payload.update(
        {
            "format_version": 1,
            "algorithm": trainer.algorithm,
            "team_size": int(team_size),
            "action_space": str(action_space),
            "observation_dim": int(trainer.observation_dim),
            "state_dim": int(trainer.state_dim),
            "action_dim": int(trainer.action_dim),
            "global_step": int(session_state.get("global_step", 0)),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "files": {
                "actor": "actor.pt",
                "solution": "solution.py",
                "trainer": "trainer.pt" if save_training_state else None,
            },
        }
    )
    (destination / "manifest.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    template = Path(__file__).resolve().with_name("solution_template.py")
    shutil.copyfile(template, destination / "solution.py")
    return destination


def load_training_checkpoint(path: str | Path) -> dict[str, Any]:
    candidate = Path(path).expanduser().resolve()
    checkpoint = candidate / "trainer.pt" if candidate.is_dir() else candidate
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Training checkpoint not found: {checkpoint}")
    try:
        return torch.load(checkpoint, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(checkpoint, map_location="cpu")


"""Inference adapters and exact evaluator-based validation for MARL actors."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from benchmarks.multi_agent.pyquaticus.ctf import evaluator as ctf_evaluator

from .mctf_env import OFFICIAL_OPPONENTS
from .models import MLPPolicy


def agent_slot(agent_id: str, team_size: int) -> int:
    digits = "".join(character for character in str(agent_id) if character.isdigit())
    numeric_id = int(digits) if digits else 0
    return numeric_id % int(team_size)


class TorchTeamPolicy:
    """Adapt a trained shared actor to the evaluator's team-policy protocol."""

    def __init__(
        self,
        actor: MLPPolicy,
        *,
        team_size: int,
        action_space: str,
        afp_labels: tuple[str, ...] = (),
        device: torch.device | str = "cpu",
    ) -> None:
        self.actor = actor
        self.team_size = int(team_size)
        self.action_space = str(action_space)
        self.afp_labels = tuple(afp_labels)
        self.supports_afp_actions = self.action_space == "afp"
        self.device = torch.device(device)
        self.actor.eval()

    def reset(self) -> None:
        return None

    @torch.no_grad()
    def compute_action(
        self,
        agent_id: str,
        full_obs_normalized: dict[str, Any],
        full_obs: dict[str, Any],
        global_state: Any,
        config: dict[str, Any] | None = None,
    ) -> int | str:
        del full_obs, global_state, config
        local = np.asarray(full_obs_normalized[agent_id], dtype=np.float32).reshape(-1)
        slot = agent_slot(agent_id, self.team_size)
        slot_encoding = np.zeros(self.team_size, dtype=np.float32)
        slot_encoding[slot] = 1.0
        actor_input = np.concatenate((local, slot_encoding), dtype=np.float32)
        tensor = torch.as_tensor(actor_input, dtype=torch.float32, device=self.device)
        action_index = int(torch.argmax(self.actor(tensor), dim=-1).item())
        if self.action_space == "afp":
            return self.afp_labels[action_index]
        return action_index


def evaluate_actor_against_official_pool(
    actor: MLPPolicy,
    *,
    config: dict[str, Any],
    team_size: int,
    action_space: str,
    afp_labels: tuple[str, ...],
    seeds: list[int] | tuple[int, ...],
    opponents: tuple[dict[str, Any], ...] = OFFICIAL_OPPONENTS,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Run deterministic matches in both colors and return focal-policy scores."""
    if not seeds:
        raise ValueError("At least one evaluation seed is required")
    eval_config = ctf_evaluator._merge_config(ctf_evaluator.DEFAULT_CONFIG, config)
    eval_config["team_size"] = int(team_size)
    eval_config["num_agents"] = int(team_size)
    eval_config["n_opponents"] = int(team_size)
    eval_config["action_space"] = str(action_space)
    policy = TorchTeamPolicy(
        actor,
        team_size=team_size,
        action_space=action_space,
        afp_labels=afp_labels,
        device=device,
    )

    matches: list[dict[str, Any]] = []
    for opponent in opponents:
        for seed in seeds:
            blue_result = ctf_evaluator._simulate(
                blue_policy=policy,
                red_policy=None,
                red_policy_spec=dict(opponent),
                config=eval_config,
                seed=int(seed),
                evaluated_role="blue",
            )
            matches.append(
                {
                    "opponent": str(opponent["name"]),
                    "role": "blue",
                    "seed": int(seed),
                    "combined_score": float(blue_result["combined_score"]),
                    "win": bool(blue_result["win"]),
                }
            )
            red_result = ctf_evaluator._simulate(
                blue_policy=None,
                red_policy=policy,
                blue_policy_spec=dict(opponent),
                config=eval_config,
                seed=int(seed),
                evaluated_role="red",
            )
            matches.append(
                {
                    "opponent": str(opponent["name"]),
                    "role": "red",
                    "seed": int(seed),
                    "combined_score": float(red_result["combined_score"]),
                    "win": bool(red_result["win"]),
                }
            )
    scores = np.asarray([match["combined_score"] for match in matches], dtype=np.float64)
    wins = np.asarray([match["win"] for match in matches], dtype=np.float64)
    return {
        "mean_combined_score": float(np.mean(scores)),
        "std_combined_score": float(np.std(scores)),
        "win_rate": float(np.mean(wins)),
        "num_matches": len(matches),
        "matches": matches,
    }


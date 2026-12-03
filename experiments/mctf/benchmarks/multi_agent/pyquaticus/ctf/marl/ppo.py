"""Reference IPPO and MAPPO implementations for discrete PyQuaticus teams."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from .networks import MLP


@dataclass(frozen=True)
class PPOConfig:
    hidden_sizes: tuple[int, ...] = (128, 128)
    learning_rate: float = 3.0e-4
    learning_rate_end: float | None = None
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.2
    value_coefficient: float = 0.5
    entropy_coefficient: float = 0.01
    entropy_coefficient_end: float | None = None
    max_grad_norm: float = 0.5
    update_epochs: int = 10
    minibatch_size: int = 256
    target_kl: float | None = None


def generalized_advantage_estimate(
    rewards: np.ndarray,
    values: np.ndarray,
    next_values: np.ndarray,
    dones: np.ndarray,
    *,
    gamma: float,
    gae_lambda: float,
    terminals: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute GAE with separate episode-boundary and bootstrap masks."""

    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    next_values = np.asarray(next_values, dtype=np.float32)
    dones = np.asarray(dones, dtype=np.float32)
    terminals = np.asarray(dones if terminals is None else terminals, dtype=np.float32)
    if rewards.shape != values.shape or rewards.shape != next_values.shape:
        raise ValueError("rewards, values, and next_values must have the same shape")
    if dones.ndim == 1:
        dones = np.repeat(dones[:, None], rewards.shape[1], axis=1)
    if dones.shape != rewards.shape:
        raise ValueError(f"dones shape {dones.shape} does not match rewards {rewards.shape}")
    if terminals.ndim == 1:
        terminals = np.repeat(terminals[:, None], rewards.shape[1], axis=1)
    if terminals.shape != rewards.shape:
        raise ValueError(
            f"terminals shape {terminals.shape} does not match rewards {rewards.shape}"
        )

    advantages = np.zeros_like(rewards, dtype=np.float32)
    accumulator = np.zeros(rewards.shape[1], dtype=np.float32)
    for step in range(rewards.shape[0] - 1, -1, -1):
        bootstrap_mask = 1.0 - terminals[step]
        continuation_mask = 1.0 - dones[step]
        delta = rewards[step] + gamma * next_values[step] * bootstrap_mask - values[step]
        accumulator = delta + gamma * gae_lambda * continuation_mask * accumulator
        advantages[step] = accumulator
    return advantages, advantages + values


class PPOBaseline(nn.Module):
    """IPPO (independent actor/critic) or MAPPO (shared actor, central critic)."""

    SUPPORTED = {"ippo", "mappo"}

    def __init__(
        self,
        *,
        algorithm: str,
        obs_dim: int,
        state_dim: int,
        n_agents: int,
        n_actions: int,
        config: PPOConfig,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.algorithm = str(algorithm).strip().lower()
        if self.algorithm not in self.SUPPORTED:
            raise ValueError(f"Expected one of {sorted(self.SUPPORTED)}, got {algorithm!r}")
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.config = config
        self.device = device

        if self.algorithm == "ippo":
            self.actors = nn.ModuleList(
                MLP(self.obs_dim, self.n_actions, config.hidden_sizes)
                for _ in range(self.n_agents)
            )
            self.critics = nn.ModuleList(
                MLP(self.obs_dim, 1, config.hidden_sizes) for _ in range(self.n_agents)
            )
            self.actor = None
            self.critic = None
        else:
            self.actor = MLP(
                self.obs_dim + self.n_agents,
                self.n_actions,
                config.hidden_sizes,
            )
            self.critic = MLP(
                self.state_dim + self.n_agents,
                1,
                config.hidden_sizes,
            )
            self.actors = nn.ModuleList()
            self.critics = nn.ModuleList()

        self.to(self.device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=config.learning_rate)
        self.current_entropy_coefficient = float(config.entropy_coefficient)

    @staticmethod
    def _annealed(start: float, end: float | None, progress: float) -> float:
        destination = start if end is None else float(end)
        fraction = min(1.0, max(0.0, float(progress)))
        return float(start + fraction * (destination - start))

    def set_training_progress(self, progress: float) -> None:
        learning_rate = self._annealed(
            self.config.learning_rate, self.config.learning_rate_end, progress
        )
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate
        self.current_entropy_coefficient = self._annealed(
            self.config.entropy_coefficient,
            self.config.entropy_coefficient_end,
            progress,
        )

    @property
    def export_models(self) -> list[MLP]:
        if self.algorithm == "mappo":
            assert self.actor is not None
            return [self.actor]
        return list(self.actors)

    @property
    def role_conditioned_export(self) -> bool:
        return self.algorithm == "mappo"

    def _roles(self, count: int | None = None) -> torch.Tensor:
        if count is None:
            return torch.arange(self.n_agents, device=self.device, dtype=torch.long)
        return torch.arange(count, device=self.device, dtype=torch.long) % self.n_agents

    def _one_hot(self, roles: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.one_hot(roles, num_classes=self.n_agents).to(torch.float32)

    def _policy_logits(self, observations: torch.Tensor, roles: torch.Tensor) -> torch.Tensor:
        if self.algorithm == "mappo":
            assert self.actor is not None
            return self.actor(torch.cat((observations, self._one_hot(roles)), dim=-1))
        all_logits = torch.stack([actor(observations) for actor in self.actors], dim=1)
        indices = torch.arange(observations.shape[0], device=self.device)
        return all_logits[indices, roles]

    def _values(
        self,
        observations: torch.Tensor,
        states: torch.Tensor,
        roles: torch.Tensor,
    ) -> torch.Tensor:
        if self.algorithm == "mappo":
            assert self.critic is not None
            critic_input = torch.cat((states, self._one_hot(roles)), dim=-1)
            return self.critic(critic_input).squeeze(-1)
        all_values = torch.stack(
            [critic(observations).squeeze(-1) for critic in self.critics], dim=1
        )
        indices = torch.arange(observations.shape[0], device=self.device)
        return all_values[indices, roles]

    @torch.no_grad()
    def act(
        self,
        observations: np.ndarray,
        state: np.ndarray,
        *,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        observations_tensor = torch.as_tensor(
            observations, dtype=torch.float32, device=self.device
        ).reshape(self.n_agents, self.obs_dim)
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        states_tensor = state_tensor.reshape(1, self.state_dim).repeat(self.n_agents, 1)
        roles = self._roles(self.n_agents)
        logits = self._policy_logits(observations_tensor, roles)
        distribution = Categorical(logits=logits)
        actions = torch.argmax(logits, dim=-1) if deterministic else distribution.sample()
        log_probabilities = distribution.log_prob(actions)
        values = self._values(observations_tensor, states_tensor, roles)
        return (
            actions.cpu().numpy().astype(np.int64),
            log_probabilities.cpu().numpy().astype(np.float32),
            values.cpu().numpy().astype(np.float32),
        )

    @torch.no_grad()
    def values(self, observations: np.ndarray, state: np.ndarray) -> np.ndarray:
        observations_tensor = torch.as_tensor(
            observations, dtype=torch.float32, device=self.device
        ).reshape(self.n_agents, self.obs_dim)
        states_tensor = torch.as_tensor(
            state, dtype=torch.float32, device=self.device
        ).reshape(1, self.state_dim).repeat(self.n_agents, 1)
        roles = self._roles(self.n_agents)
        return (
            self._values(observations_tensor, states_tensor, roles)
            .cpu()
            .numpy()
            .astype(np.float32)
        )

    def behavior_clone(
        self,
        observations: np.ndarray,
        actions: np.ndarray,
        *,
        epochs: int,
        batch_size: int,
        learning_rate: float,
    ) -> dict[str, float]:
        observations_array = np.asarray(observations, dtype=np.float32)
        actions_array = np.asarray(actions, dtype=np.int64)
        if observations_array.ndim != 3 or observations_array.shape[1:] != (
            self.n_agents,
            self.obs_dim,
        ):
            raise ValueError("Imitation observations must have shape [steps, agents, obs]")
        if actions_array.shape != observations_array.shape[:2]:
            raise ValueError("Imitation actions must have shape [steps, agents]")
        count = observations_array.shape[0] * self.n_agents
        flat_observations = torch.as_tensor(
            observations_array.reshape(count, self.obs_dim),
            dtype=torch.float32,
            device=self.device,
        )
        flat_actions = torch.as_tensor(
            actions_array.reshape(count), dtype=torch.long, device=self.device
        )
        roles = torch.arange(self.n_agents, device=self.device).repeat(
            observations_array.shape[0]
        )
        actor_parameters = (
            list(self.actor.parameters())
            if self.actor is not None
            else list(self.actors.parameters())
        )
        optimizer = torch.optim.Adam(actor_parameters, lr=float(learning_rate))
        minibatch_size = min(max(1, int(batch_size)), count)
        losses: list[float] = []
        for _ in range(max(1, int(epochs))):
            permutation = torch.randperm(count, device=self.device)
            for start in range(0, count, minibatch_size):
                batch = permutation[start : start + minibatch_size]
                logits = self._policy_logits(flat_observations[batch], roles[batch])
                loss = F.cross_entropy(logits, flat_actions[batch])
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(actor_parameters, self.config.max_grad_norm)
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
        with torch.no_grad():
            logits = self._policy_logits(flat_observations, roles)
            accuracy = (torch.argmax(logits, dim=-1) == flat_actions).float().mean()
        return {
            "loss": float(np.mean(losses)),
            "accuracy": float(accuracy.cpu()),
            "samples": float(count),
        }

    def update(self, rollout: dict[str, np.ndarray]) -> dict[str, float]:
        observations_array = np.asarray(rollout["observations"], dtype=np.float32)
        states_array = np.asarray(rollout["states"], dtype=np.float32)
        actions_array = np.asarray(rollout["actions"], dtype=np.int64)
        old_log_probabilities_array = np.asarray(
            rollout["log_probabilities"], dtype=np.float32
        )
        old_values_array = np.asarray(rollout["values"], dtype=np.float32)
        advantages_array = np.asarray(rollout["advantages"], dtype=np.float32)
        returns_array = np.asarray(rollout["returns"], dtype=np.float32)

        time_steps = observations_array.shape[0]
        expected_obs_shape = (time_steps, self.n_agents, self.obs_dim)
        if observations_array.shape != expected_obs_shape:
            raise ValueError(
                f"observations must have shape {expected_obs_shape}, got {observations_array.shape}"
            )
        flat_count = time_steps * self.n_agents
        observations = torch.as_tensor(
            observations_array.reshape(flat_count, self.obs_dim),
            dtype=torch.float32,
            device=self.device,
        )
        states = torch.as_tensor(
            np.repeat(states_array[:, None, :], self.n_agents, axis=1).reshape(
                flat_count, self.state_dim
            ),
            dtype=torch.float32,
            device=self.device,
        )
        roles = torch.arange(self.n_agents, device=self.device).repeat(time_steps)
        actions = torch.as_tensor(
            actions_array.reshape(flat_count), dtype=torch.long, device=self.device
        )
        old_log_probabilities = torch.as_tensor(
            old_log_probabilities_array.reshape(flat_count),
            dtype=torch.float32,
            device=self.device,
        )
        old_values = torch.as_tensor(
            old_values_array.reshape(flat_count), dtype=torch.float32, device=self.device
        )
        advantages = torch.as_tensor(
            advantages_array.reshape(flat_count), dtype=torch.float32, device=self.device
        )
        returns = torch.as_tensor(
            returns_array.reshape(flat_count), dtype=torch.float32, device=self.device
        )
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1.0e-8)

        stats: dict[str, list[float]] = {
            "loss": [],
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "approx_kl": [],
            "clip_fraction": [],
        }
        minibatch_size = min(max(1, self.config.minibatch_size), flat_count)
        epochs_completed = 0
        for _epoch in range(max(1, self.config.update_epochs)):
            epoch_kls: list[float] = []
            permutation = torch.randperm(flat_count, device=self.device)
            for start in range(0, flat_count, minibatch_size):
                batch = permutation[start : start + minibatch_size]
                logits = self._policy_logits(observations[batch], roles[batch])
                distribution = Categorical(logits=logits)
                new_log_probabilities = distribution.log_prob(actions[batch])
                entropy = distribution.entropy().mean()
                new_values = self._values(
                    observations[batch], states[batch], roles[batch]
                )

                log_ratio = new_log_probabilities - old_log_probabilities[batch]
                ratio = torch.exp(log_ratio)
                unclipped = ratio * advantages[batch]
                clipped = torch.clamp(
                    ratio,
                    1.0 - self.config.clip_ratio,
                    1.0 + self.config.clip_ratio,
                ) * advantages[batch]
                policy_loss = -torch.minimum(unclipped, clipped).mean()

                value_delta = new_values - old_values[batch]
                clipped_values = old_values[batch] + torch.clamp(
                    value_delta, -self.config.clip_ratio, self.config.clip_ratio
                )
                value_loss_unclipped = (new_values - returns[batch]).square()
                value_loss_clipped = (clipped_values - returns[batch]).square()
                value_loss = 0.5 * torch.maximum(
                    value_loss_unclipped, value_loss_clipped
                ).mean()
                loss = (
                    policy_loss
                    + self.config.value_coefficient * value_loss
                    - self.current_entropy_coefficient * entropy
                )

                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), self.config.max_grad_norm)
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_fraction = (
                        (torch.abs(ratio - 1.0) > self.config.clip_ratio)
                        .to(torch.float32)
                        .mean()
                    )
                epoch_kls.append(float(approx_kl.detach().cpu()))
                for name, value in (
                    ("loss", loss),
                    ("policy_loss", policy_loss),
                    ("value_loss", value_loss),
                    ("entropy", entropy),
                    ("approx_kl", approx_kl),
                    ("clip_fraction", clip_fraction),
                ):
                    stats[name].append(float(value.detach().cpu()))
            epochs_completed += 1
            if (
                self.config.target_kl is not None
                and epoch_kls
                and float(np.mean(epoch_kls)) > float(self.config.target_kl)
            ):
                break
        metrics = {name: float(np.mean(values)) for name, values in stats.items()}
        metrics.update(
            {
                "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
                "entropy_coefficient": float(self.current_entropy_coefficient),
                "epochs_completed": float(epochs_completed),
            }
        )
        return metrics

    def checkpoint_state(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "obs_dim": self.obs_dim,
            "state_dim": self.state_dim,
            "n_agents": self.n_agents,
            "n_actions": self.n_actions,
            "config": asdict(self.config),
            "model_state": self.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
        }

    def load_checkpoint_state(self, payload: dict[str, Any], *, load_optimizer: bool = True) -> None:
        for key, expected in (
            ("algorithm", self.algorithm),
            ("obs_dim", self.obs_dim),
            ("state_dim", self.state_dim),
            ("n_agents", self.n_agents),
            ("n_actions", self.n_actions),
        ):
            if payload.get(key) != expected:
                raise ValueError(
                    f"Checkpoint {key}={payload.get(key)!r} does not match runtime {expected!r}"
                )
        checkpoint_config = dict(payload.get("config") or {})
        checkpoint_config.setdefault("learning_rate_end", None)
        checkpoint_config.setdefault("entropy_coefficient_end", None)
        checkpoint_config.setdefault("target_kl", None)
        expected_config = asdict(self.config)
        if checkpoint_config != expected_config:
            raise ValueError(
                f"Checkpoint config {checkpoint_config!r} does not match runtime "
                f"{expected_config!r}"
            )
        self.load_state_dict(payload["model_state"])
        if load_optimizer and payload.get("optimizer_state"):
            self.optimizer.load_state_dict(payload["optimizer_state"])

"""VDN and QMIX baselines with shared decentralized agent Q-networks."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .networks import MLP, QMixer


@dataclass(frozen=True)
class ValueDecompositionConfig:
    hidden_sizes: tuple[int, ...] = (128, 128)
    learning_rate: float = 5.0e-4
    learning_rate_end: float | None = None
    gamma: float = 0.99
    batch_size: int = 256
    replay_size: int = 100_000
    learning_starts: int = 5_000
    train_frequency: int = 1
    updates_per_step: int = 1
    target_update_interval: int = 200
    max_grad_norm: float = 10.0
    mixer_embed_dim: int = 32
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 200_000


class ReplayBuffer:
    """Fixed-size replay buffer for feed-forward team transitions."""

    def __init__(
        self,
        *,
        capacity: int,
        n_agents: int,
        obs_dim: int,
        state_dim: int,
        seed: int,
    ) -> None:
        self.capacity = max(1, int(capacity))
        self.n_agents = int(n_agents)
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.observations = np.empty(
            (self.capacity, self.n_agents, self.obs_dim), dtype=np.float32
        )
        self.states = np.empty((self.capacity, self.state_dim), dtype=np.float32)
        self.actions = np.empty((self.capacity, self.n_agents), dtype=np.int64)
        self.rewards = np.empty(self.capacity, dtype=np.float32)
        self.next_observations = np.empty_like(self.observations)
        self.next_states = np.empty_like(self.states)
        self.dones = np.empty(self.capacity, dtype=np.float32)
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(int(seed))

    def __len__(self) -> int:
        return self.size

    def add(
        self,
        *,
        observations: np.ndarray,
        state: np.ndarray,
        actions: np.ndarray,
        reward: float,
        next_observations: np.ndarray,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        index = self.position
        self.observations[index] = observations
        self.states[index] = state
        self.actions[index] = actions
        self.rewards[index] = float(reward)
        self.next_observations[index] = next_observations
        self.next_states[index] = next_state
        self.dones[index] = float(done)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, np.ndarray]:
        if self.size < 1:
            raise RuntimeError("Cannot sample from an empty replay buffer")
        indices = self.rng.integers(0, self.size, size=min(int(batch_size), self.size))
        return {
            "observations": self.observations[indices],
            "states": self.states[indices],
            "actions": self.actions[indices],
            "rewards": self.rewards[indices],
            "next_observations": self.next_observations[indices],
            "next_states": self.next_states[indices],
            "dones": self.dones[indices],
        }


class ValueDecompositionBaseline(nn.Module):
    """VDN sum mixer or QMIX state-conditioned monotonic mixer."""

    SUPPORTED = {"vdn", "qmix"}

    def __init__(
        self,
        *,
        algorithm: str,
        obs_dim: int,
        state_dim: int,
        n_agents: int,
        n_actions: int,
        config: ValueDecompositionConfig,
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
        self.agent_network = MLP(
            self.obs_dim + self.n_agents,
            self.n_actions,
            config.hidden_sizes,
        )
        self.target_agent_network = copy.deepcopy(self.agent_network)
        if self.algorithm == "qmix":
            self.mixer: QMixer | None = QMixer(
                self.n_agents,
                self.state_dim,
                config.mixer_embed_dim,
            )
            self.target_mixer: QMixer | None = copy.deepcopy(self.mixer)
        else:
            self.mixer = None
            self.target_mixer = None
        self.to(self.device)
        parameters = list(self.agent_network.parameters())
        if self.mixer is not None:
            parameters.extend(self.mixer.parameters())
        self.optimizer = torch.optim.Adam(parameters, lr=config.learning_rate)
        self.gradient_updates = 0

    def set_training_progress(self, progress: float) -> None:
        end = (
            self.config.learning_rate
            if self.config.learning_rate_end is None
            else float(self.config.learning_rate_end)
        )
        fraction = min(1.0, max(0.0, float(progress)))
        learning_rate = self.config.learning_rate + fraction * (
            end - self.config.learning_rate
        )
        for group in self.optimizer.param_groups:
            group["lr"] = float(learning_rate)

    @property
    def export_models(self) -> list[MLP]:
        return [self.agent_network]

    @property
    def role_conditioned_export(self) -> bool:
        return True

    def epsilon(self, environment_steps: int) -> float:
        fraction = min(
            1.0,
            max(0.0, float(environment_steps) / max(1, self.config.epsilon_decay_steps)),
        )
        return float(
            self.config.epsilon_start
            + fraction * (self.config.epsilon_end - self.config.epsilon_start)
        )

    def _network_inputs(self, observations: torch.Tensor) -> torch.Tensor:
        if observations.ndim != 3:
            raise ValueError(
                f"Expected observations [batch, agents, obs], got {observations.shape}"
            )
        batch_size = observations.shape[0]
        roles = torch.eye(self.n_agents, dtype=torch.float32, device=self.device)
        roles = roles.unsqueeze(0).expand(batch_size, -1, -1)
        return torch.cat((observations, roles), dim=-1)

    def _agent_q_values(self, network: MLP, observations: torch.Tensor) -> torch.Tensor:
        inputs = self._network_inputs(observations)
        return network(inputs.reshape(-1, self.obs_dim + self.n_agents)).reshape(
            observations.shape[0], self.n_agents, self.n_actions
        )

    def _mix(
        self,
        agent_values: torch.Tensor,
        states: torch.Tensor,
        *,
        target: bool = False,
    ) -> torch.Tensor:
        if self.algorithm == "vdn":
            return agent_values.sum(dim=-1)
        mixer = self.target_mixer if target else self.mixer
        assert mixer is not None
        return mixer(agent_values, states)

    @torch.no_grad()
    def act(
        self,
        observations: np.ndarray,
        state: np.ndarray | None = None,
        *,
        epsilon: float = 0.0,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        del state
        observation_tensor = torch.as_tensor(
            observations, dtype=torch.float32, device=self.device
        ).reshape(1, self.n_agents, self.obs_dim)
        q_values = self._agent_q_values(self.agent_network, observation_tensor)[0]
        actions = torch.argmax(q_values, dim=-1).cpu().numpy().astype(np.int64)
        if epsilon > 0.0:
            rng = rng or np.random.default_rng()
            explore = rng.random(self.n_agents) < float(epsilon)
            random_actions = rng.integers(0, self.n_actions, size=self.n_agents)
            actions = np.where(explore, random_actions, actions).astype(np.int64)
        return actions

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
        observations_tensor = torch.as_tensor(
            observations_array, dtype=torch.float32, device=self.device
        )
        actions_tensor = torch.as_tensor(
            actions_array, dtype=torch.long, device=self.device
        )
        count = observations_array.shape[0]
        minibatch_size = min(max(1, int(batch_size)), count)
        optimizer = torch.optim.Adam(
            self.agent_network.parameters(), lr=float(learning_rate)
        )
        losses: list[float] = []
        for _ in range(max(1, int(epochs))):
            permutation = torch.randperm(count, device=self.device)
            for start in range(0, count, minibatch_size):
                batch = permutation[start : start + minibatch_size]
                q_values = self._agent_q_values(
                    self.agent_network, observations_tensor[batch]
                )
                loss = F.cross_entropy(
                    q_values.reshape(-1, self.n_actions),
                    actions_tensor[batch].reshape(-1),
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    self.agent_network.parameters(), self.config.max_grad_norm
                )
                optimizer.step()
                losses.append(float(loss.detach().cpu()))
        self.update_targets()
        with torch.no_grad():
            q_values = self._agent_q_values(self.agent_network, observations_tensor)
            accuracy = (torch.argmax(q_values, dim=-1) == actions_tensor).float().mean()
        return {
            "loss": float(np.mean(losses)),
            "accuracy": float(accuracy.cpu()),
            "samples": float(actions_array.size),
        }

    def update(self, batch: dict[str, np.ndarray]) -> dict[str, float]:
        observations = torch.as_tensor(
            batch["observations"], dtype=torch.float32, device=self.device
        )
        states = torch.as_tensor(batch["states"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch["actions"], dtype=torch.long, device=self.device)
        rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
        next_observations = torch.as_tensor(
            batch["next_observations"], dtype=torch.float32, device=self.device
        )
        next_states = torch.as_tensor(
            batch["next_states"], dtype=torch.float32, device=self.device
        )
        dones = torch.as_tensor(batch["dones"], dtype=torch.float32, device=self.device)

        all_q_values = self._agent_q_values(self.agent_network, observations)
        chosen_q_values = torch.gather(
            all_q_values, dim=-1, index=actions.unsqueeze(-1)
        ).squeeze(-1)
        joint_q_value = self._mix(chosen_q_values, states)

        with torch.no_grad():
            online_next_q_values = self._agent_q_values(
                self.agent_network, next_observations
            )
            greedy_next_actions = torch.argmax(online_next_q_values, dim=-1, keepdim=True)
            target_next_q_values = self._agent_q_values(
                self.target_agent_network, next_observations
            )
            selected_target_q_values = torch.gather(
                target_next_q_values, dim=-1, index=greedy_next_actions
            ).squeeze(-1)
            joint_target_q_value = self._mix(
                selected_target_q_values, next_states, target=True
            )
            targets = rewards + self.config.gamma * (1.0 - dones) * joint_target_q_value

        loss = F.smooth_l1_loss(joint_q_value, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        parameters = list(self.agent_network.parameters())
        if self.mixer is not None:
            parameters.extend(self.mixer.parameters())
        gradient_norm = nn.utils.clip_grad_norm_(parameters, self.config.max_grad_norm)
        self.optimizer.step()
        self.gradient_updates += 1
        if self.gradient_updates % max(1, self.config.target_update_interval) == 0:
            self.update_targets()

        with torch.no_grad():
            td_error = torch.mean(torch.abs(joint_q_value - targets))
            mean_q = joint_q_value.mean()
        return {
            "loss": float(loss.detach().cpu()),
            "td_error": float(td_error.cpu()),
            "mean_joint_q": float(mean_q.cpu()),
            "gradient_norm": float(torch.as_tensor(gradient_norm).cpu()),
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
        }

    def update_targets(self) -> None:
        self.target_agent_network.load_state_dict(self.agent_network.state_dict())
        if self.mixer is not None and self.target_mixer is not None:
            self.target_mixer.load_state_dict(self.mixer.state_dict())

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
            "gradient_updates": self.gradient_updates,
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
        expected_config = asdict(self.config)
        if checkpoint_config != expected_config:
            raise ValueError(
                f"Checkpoint config {checkpoint_config!r} does not match runtime "
                f"{expected_config!r}"
            )
        self.load_state_dict(payload["model_state"])
        if load_optimizer and payload.get("optimizer_state"):
            self.optimizer.load_state_dict(payload["optimizer_state"])
        self.gradient_updates = int(payload.get("gradient_updates", 0))

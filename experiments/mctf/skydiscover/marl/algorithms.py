"""Reference IPPO, MAPPO, VDN, and QMIX implementations for cooperative MCTF."""

from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .models import MLPPolicy, QMixer, ValueNetwork, initialize_ppo_network


def resolve_device(requested: str) -> torch.device:
    name = str(requested).strip().lower()
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    return device


@dataclass(frozen=True)
class PPOHyperparameters:
    learning_rate: float = 3.0e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_ratio: float = 0.20
    value_clip: float = 0.20
    entropy_coef: float = 0.01
    value_coef: float = 0.50
    max_grad_norm: float = 0.50
    update_epochs: int = 10
    minibatch_size: int = 512
    hidden_sizes: tuple[int, ...] = (256, 256)
    activation: str = "tanh"


@dataclass(frozen=True)
class ValueDecompositionHyperparameters:
    learning_rate: float = 5.0e-4
    gamma: float = 0.99
    batch_size: int = 256
    replay_capacity: int = 100_000
    learning_starts: int = 5_000
    train_frequency: int = 4
    gradient_steps: int = 1
    target_update_interval: int = 2_000
    max_grad_norm: float = 10.0
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 250_000
    hidden_sizes: tuple[int, ...] = (256, 256)
    activation: str = "relu"
    mixer_embed_dim: int = 64


class PPORollout:
    """Fixed-horizon rollout storage with episode-aware GAE."""

    def __init__(self, n_agents: int) -> None:
        self.n_agents = int(n_agents)
        self.observations: list[np.ndarray] = []
        self.states: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.log_probs: list[np.ndarray] = []
        self.rewards: list[float] = []
        self.dones: list[bool] = []
        self.values: list[np.ndarray] = []
        self.next_values: list[np.ndarray] = []

    def __len__(self) -> int:
        return len(self.rewards)

    def add(
        self,
        *,
        observations: np.ndarray,
        state: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        reward: float,
        done: bool,
        values: np.ndarray,
        next_values: np.ndarray,
    ) -> None:
        expected = (self.n_agents,)
        for name, value in (("actions", actions), ("log_probs", log_probs), ("values", values)):
            if np.asarray(value).shape != expected:
                raise ValueError(f"{name} must have shape {expected}, got {np.asarray(value).shape}")
        self.observations.append(np.asarray(observations, dtype=np.float32))
        self.states.append(np.asarray(state, dtype=np.float32))
        self.actions.append(np.asarray(actions, dtype=np.int64))
        self.log_probs.append(np.asarray(log_probs, dtype=np.float32))
        self.rewards.append(float(reward))
        self.dones.append(bool(done))
        self.values.append(np.asarray(values, dtype=np.float32))
        self.next_values.append(np.asarray(next_values, dtype=np.float32))

    def arrays(self, gamma: float, gae_lambda: float) -> dict[str, np.ndarray]:
        if not self.rewards:
            raise RuntimeError("Cannot build a batch from an empty rollout")
        observations = np.stack(self.observations)
        states = np.stack(self.states)
        actions = np.stack(self.actions)
        old_log_probs = np.stack(self.log_probs)
        values = np.stack(self.values)
        next_values = np.stack(self.next_values)
        rewards = np.asarray(self.rewards, dtype=np.float32)
        dones = np.asarray(self.dones, dtype=np.float32)

        advantages = np.zeros_like(values, dtype=np.float32)
        running = np.zeros(self.n_agents, dtype=np.float32)
        for step in range(len(self.rewards) - 1, -1, -1):
            not_done = 1.0 - dones[step]
            delta = rewards[step] + gamma * next_values[step] * not_done - values[step]
            running = delta + gamma * gae_lambda * not_done * running
            advantages[step] = running
        returns = advantages + values
        return {
            "observations": observations,
            "states": states,
            "actions": actions,
            "old_log_probs": old_log_probs,
            "old_values": values,
            "advantages": advantages,
            "returns": returns,
        }


class PPOTrainer:
    """Parameter-shared IPPO or MAPPO with clipped PPO updates."""

    def __init__(
        self,
        *,
        algorithm: str,
        n_agents: int,
        observation_dim: int,
        state_dim: int,
        action_dim: int,
        hyperparameters: PPOHyperparameters | None = None,
        device: str = "auto",
    ) -> None:
        self.algorithm = str(algorithm).strip().lower()
        if self.algorithm not in {"ippo", "mappo"}:
            raise ValueError("PPOTrainer algorithm must be ippo or mappo")
        self.n_agents = int(n_agents)
        self.observation_dim = int(observation_dim)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.hp = hyperparameters or PPOHyperparameters()
        self.device = resolve_device(device)

        self.actor = MLPPolicy(
            self.observation_dim,
            self.action_dim,
            self.hp.hidden_sizes,
            self.hp.activation,
        ).to(self.device)
        critic_input_dim = self.observation_dim if self.algorithm == "ippo" else self.state_dim
        self.critic = ValueNetwork(
            critic_input_dim, self.hp.hidden_sizes, self.hp.activation
        ).to(self.device)
        initialize_ppo_network(self.actor, output_gain=0.01)
        initialize_ppo_network(self.critic, output_gain=1.0)
        self.optimizer = torch.optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=self.hp.learning_rate,
            eps=1.0e-5,
        )
        self.update_count = 0

    def _critic_inputs(self, observations: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        if self.algorithm == "ippo":
            return observations
        if states.ndim == 1:
            return states.unsqueeze(0).expand(self.n_agents, -1)
        if states.ndim == 2 and observations.ndim == 3:
            return states[:, None, :].expand(-1, self.n_agents, -1)
        return states

    @torch.no_grad()
    def act(
        self,
        observations: np.ndarray,
        state: np.ndarray,
        *,
        deterministic: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        obs_tensor = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        distribution = Categorical(logits=self.actor(obs_tensor))
        actions = torch.argmax(distribution.logits, dim=-1) if deterministic else distribution.sample()
        log_probs = distribution.log_prob(actions)
        values = self.critic(self._critic_inputs(obs_tensor, state_tensor))
        return (
            actions.cpu().numpy().astype(np.int64),
            log_probs.cpu().numpy().astype(np.float32),
            values.cpu().numpy().astype(np.float32),
        )

    @torch.no_grad()
    def values(self, observations: np.ndarray, state: np.ndarray) -> np.ndarray:
        obs_tensor = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        state_tensor = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        values = self.critic(self._critic_inputs(obs_tensor, state_tensor))
        return values.cpu().numpy().astype(np.float32)

    def update(self, rollout: PPORollout) -> dict[str, float]:
        arrays = rollout.arrays(self.hp.gamma, self.hp.gae_lambda)
        time_steps = arrays["observations"].shape[0]
        total_samples = time_steps * self.n_agents

        observations = torch.as_tensor(
            arrays["observations"].reshape(total_samples, self.observation_dim),
            dtype=torch.float32,
            device=self.device,
        )
        repeated_states = np.repeat(arrays["states"][:, None, :], self.n_agents, axis=1)
        states = torch.as_tensor(
            repeated_states.reshape(total_samples, self.state_dim),
            dtype=torch.float32,
            device=self.device,
        )
        actions = torch.as_tensor(
            arrays["actions"].reshape(total_samples), dtype=torch.int64, device=self.device
        )
        old_log_probs = torch.as_tensor(
            arrays["old_log_probs"].reshape(total_samples),
            dtype=torch.float32,
            device=self.device,
        )
        old_values = torch.as_tensor(
            arrays["old_values"].reshape(total_samples),
            dtype=torch.float32,
            device=self.device,
        )
        returns = torch.as_tensor(
            arrays["returns"].reshape(total_samples), dtype=torch.float32, device=self.device
        )
        advantages = torch.as_tensor(
            arrays["advantages"].reshape(total_samples),
            dtype=torch.float32,
            device=self.device,
        )
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1.0e-8)

        metrics: dict[str, list[float]] = {
            "policy_loss": [],
            "value_loss": [],
            "entropy": [],
            "approx_kl": [],
            "clip_fraction": [],
        }
        minibatch_size = min(int(self.hp.minibatch_size), total_samples)
        for _epoch in range(int(self.hp.update_epochs)):
            permutation = torch.randperm(total_samples, device=self.device)
            for start in range(0, total_samples, minibatch_size):
                indices = permutation[start : start + minibatch_size]
                distribution = Categorical(logits=self.actor(observations[indices]))
                new_log_probs = distribution.log_prob(actions[indices])
                entropy = distribution.entropy().mean()
                log_ratio = new_log_probs - old_log_probs[indices]
                ratio = log_ratio.exp()

                unclipped = -advantages[indices] * ratio
                clipped = -advantages[indices] * torch.clamp(
                    ratio, 1.0 - self.hp.clip_ratio, 1.0 + self.hp.clip_ratio
                )
                policy_loss = torch.maximum(unclipped, clipped).mean()

                critic_inputs = (
                    observations[indices] if self.algorithm == "ippo" else states[indices]
                )
                new_values = self.critic(critic_inputs)
                clipped_values = old_values[indices] + torch.clamp(
                    new_values - old_values[indices],
                    -self.hp.value_clip,
                    self.hp.value_clip,
                )
                value_loss_unclipped = (new_values - returns[indices]).pow(2)
                value_loss_clipped = (clipped_values - returns[indices]).pow(2)
                value_loss = 0.5 * torch.maximum(
                    value_loss_unclipped, value_loss_clipped
                ).mean()

                loss = (
                    policy_loss
                    + self.hp.value_coef * value_loss
                    - self.hp.entropy_coef * entropy
                )
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    self.hp.max_grad_norm,
                )
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_fraction = (
                        (torch.abs(ratio - 1.0) > self.hp.clip_ratio).float().mean()
                    )
                metrics["policy_loss"].append(float(policy_loss.detach().cpu()))
                metrics["value_loss"].append(float(value_loss.detach().cpu()))
                metrics["entropy"].append(float(entropy.detach().cpu()))
                metrics["approx_kl"].append(float(approx_kl.detach().cpu()))
                metrics["clip_fraction"].append(float(clip_fraction.detach().cpu()))

        self.update_count += 1
        return {name: float(np.mean(values)) for name, values in metrics.items()}

    def training_state(self) -> dict[str, Any]:
        return {
            "algorithm": self.algorithm,
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "update_count": self.update_count,
            "hyperparameters": asdict(self.hp),
        }

    def load_training_state(self, state: dict[str, Any]) -> None:
        if str(state.get("algorithm")) != self.algorithm:
            raise ValueError(
                f"Checkpoint algorithm {state.get('algorithm')!r} does not match {self.algorithm!r}"
            )
        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.optimizer.load_state_dict(state["optimizer"])
        _move_optimizer_state(self.optimizer, self.device)
        self.update_count = int(state.get("update_count", 0))


class ReplayBuffer:
    """Preallocated transition replay for feed-forward VDN/QMIX."""

    def __init__(
        self,
        capacity: int,
        n_agents: int,
        observation_dim: int,
        state_dim: int,
        seed: int,
    ) -> None:
        self.capacity = int(capacity)
        self.n_agents = int(n_agents)
        self.observation_dim = int(observation_dim)
        self.state_dim = int(state_dim)
        self.rng = np.random.default_rng(int(seed))
        self.position = 0
        self.size = 0
        self.observations = np.empty(
            (self.capacity, self.n_agents, self.observation_dim), dtype=np.float32
        )
        self.states = np.empty((self.capacity, self.state_dim), dtype=np.float32)
        self.actions = np.empty((self.capacity, self.n_agents), dtype=np.int64)
        self.rewards = np.empty(self.capacity, dtype=np.float32)
        self.next_observations = np.empty_like(self.observations)
        self.next_states = np.empty_like(self.states)
        self.dones = np.empty(self.capacity, dtype=np.float32)

    def __len__(self) -> int:
        return self.size

    def add(
        self,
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
        if self.size < batch_size:
            raise RuntimeError(f"Replay contains {self.size} transitions, need {batch_size}")
        indices = self.rng.integers(0, self.size, size=int(batch_size))
        return {
            "observations": self.observations[indices],
            "states": self.states[indices],
            "actions": self.actions[indices],
            "rewards": self.rewards[indices],
            "next_observations": self.next_observations[indices],
            "next_states": self.next_states[indices],
            "dones": self.dones[indices],
        }


class ValueDecompositionTrainer:
    """Shared-agent double-DQN with VDN summation or a QMIX mixer."""

    def __init__(
        self,
        *,
        algorithm: str,
        n_agents: int,
        observation_dim: int,
        state_dim: int,
        action_dim: int,
        hyperparameters: ValueDecompositionHyperparameters | None = None,
        device: str = "auto",
        seed: int = 42,
    ) -> None:
        self.algorithm = str(algorithm).strip().lower()
        if self.algorithm not in {"vdn", "qmix"}:
            raise ValueError("ValueDecompositionTrainer algorithm must be vdn or qmix")
        self.n_agents = int(n_agents)
        self.observation_dim = int(observation_dim)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.hp = hyperparameters or ValueDecompositionHyperparameters()
        self.device = resolve_device(device)
        self.rng = np.random.default_rng(int(seed))

        self.actor = MLPPolicy(
            self.observation_dim,
            self.action_dim,
            self.hp.hidden_sizes,
            self.hp.activation,
        ).to(self.device)
        self.target_actor = copy.deepcopy(self.actor).to(self.device).eval()
        if self.algorithm == "qmix":
            self.mixer: QMixer | None = QMixer(
                self.n_agents, self.state_dim, self.hp.mixer_embed_dim
            ).to(self.device)
            self.target_mixer: QMixer | None = copy.deepcopy(self.mixer).to(self.device).eval()
        else:
            self.mixer = None
            self.target_mixer = None

        parameters = list(self.actor.parameters())
        if self.mixer is not None:
            parameters += list(self.mixer.parameters())
        self.optimizer = torch.optim.Adam(parameters, lr=self.hp.learning_rate)
        self.replay = ReplayBuffer(
            self.hp.replay_capacity,
            self.n_agents,
            self.observation_dim,
            self.state_dim,
            seed,
        )
        self.environment_steps = 0
        self.update_count = 0

    def epsilon(self, step: int | None = None) -> float:
        current = self.environment_steps if step is None else int(step)
        fraction = min(1.0, max(0.0, current / max(1, self.hp.epsilon_decay_steps)))
        return float(
            self.hp.epsilon_start
            + fraction * (self.hp.epsilon_end - self.hp.epsilon_start)
        )

    @torch.no_grad()
    def act(self, observations: np.ndarray, *, deterministic: bool = False) -> np.ndarray:
        obs_tensor = torch.as_tensor(observations, dtype=torch.float32, device=self.device)
        greedy = self.actor(obs_tensor).argmax(dim=-1).cpu().numpy().astype(np.int64)
        if deterministic:
            return greedy
        epsilon = self.epsilon()
        explore = self.rng.random(self.n_agents) < epsilon
        random_actions = self.rng.integers(0, self.action_dim, size=self.n_agents)
        return np.where(explore, random_actions, greedy).astype(np.int64)

    def observe(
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
        self.replay.add(
            observations,
            state,
            actions,
            reward,
            next_observations,
            next_state,
            done,
        )
        self.environment_steps += 1

    def ready_to_update(self) -> bool:
        required = max(self.hp.learning_starts, self.hp.batch_size)
        return (
            len(self.replay) >= required
            and self.environment_steps % max(1, self.hp.train_frequency) == 0
        )

    def _mix(
        self,
        agent_qs: torch.Tensor,
        states: torch.Tensor,
        *,
        target: bool,
    ) -> torch.Tensor:
        if self.algorithm == "vdn":
            return agent_qs.sum(dim=-1)
        mixer = self.target_mixer if target else self.mixer
        assert mixer is not None
        return mixer(agent_qs, states)

    def update(self) -> dict[str, float]:
        losses: list[float] = []
        q_totals: list[float] = []
        targets: list[float] = []
        for _ in range(int(self.hp.gradient_steps)):
            batch = self.replay.sample(self.hp.batch_size)
            observations = torch.as_tensor(
                batch["observations"], dtype=torch.float32, device=self.device
            )
            states = torch.as_tensor(batch["states"], dtype=torch.float32, device=self.device)
            actions = torch.as_tensor(batch["actions"], dtype=torch.int64, device=self.device)
            rewards = torch.as_tensor(batch["rewards"], dtype=torch.float32, device=self.device)
            next_observations = torch.as_tensor(
                batch["next_observations"], dtype=torch.float32, device=self.device
            )
            next_states = torch.as_tensor(
                batch["next_states"], dtype=torch.float32, device=self.device
            )
            dones = torch.as_tensor(batch["dones"], dtype=torch.float32, device=self.device)

            batch_size = observations.shape[0]
            current_all = self.actor(observations.reshape(-1, self.observation_dim)).view(
                batch_size, self.n_agents, self.action_dim
            )
            chosen = current_all.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            total_q = self._mix(chosen, states, target=False)

            with torch.no_grad():
                online_next = self.actor(
                    next_observations.reshape(-1, self.observation_dim)
                ).view(batch_size, self.n_agents, self.action_dim)
                next_actions = online_next.argmax(dim=-1, keepdim=True)
                target_next = self.target_actor(
                    next_observations.reshape(-1, self.observation_dim)
                ).view(batch_size, self.n_agents, self.action_dim)
                next_chosen = target_next.gather(-1, next_actions).squeeze(-1)
                target_total = rewards + self.hp.gamma * (1.0 - dones) * self._mix(
                    next_chosen, next_states, target=True
                )

            loss = torch.nn.functional.smooth_l1_loss(total_q, target_total)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            parameters = list(self.actor.parameters())
            if self.mixer is not None:
                parameters += list(self.mixer.parameters())
            nn.utils.clip_grad_norm_(parameters, self.hp.max_grad_norm)
            self.optimizer.step()
            self.update_count += 1

            if self.update_count % max(1, self.hp.target_update_interval) == 0:
                self.target_actor.load_state_dict(self.actor.state_dict())
                if self.mixer is not None and self.target_mixer is not None:
                    self.target_mixer.load_state_dict(self.mixer.state_dict())

            losses.append(float(loss.detach().cpu()))
            q_totals.append(float(total_q.detach().mean().cpu()))
            targets.append(float(target_total.detach().mean().cpu()))

        return {
            "loss": float(np.mean(losses)),
            "q_total": float(np.mean(q_totals)),
            "target_total": float(np.mean(targets)),
            "epsilon": self.epsilon(),
        }

    def training_state(self) -> dict[str, Any]:
        state = {
            "algorithm": self.algorithm,
            "actor": self.actor.state_dict(),
            "target_actor": self.target_actor.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "environment_steps": self.environment_steps,
            "update_count": self.update_count,
            "hyperparameters": asdict(self.hp),
        }
        if self.mixer is not None and self.target_mixer is not None:
            state["mixer"] = self.mixer.state_dict()
            state["target_mixer"] = self.target_mixer.state_dict()
        return state

    def load_training_state(self, state: dict[str, Any]) -> None:
        if str(state.get("algorithm")) != self.algorithm:
            raise ValueError(
                f"Checkpoint algorithm {state.get('algorithm')!r} does not match {self.algorithm!r}"
            )
        self.actor.load_state_dict(state["actor"])
        self.target_actor.load_state_dict(state.get("target_actor", state["actor"]))
        if self.mixer is not None:
            self.mixer.load_state_dict(state["mixer"])
            assert self.target_mixer is not None
            self.target_mixer.load_state_dict(state.get("target_mixer", state["mixer"]))
        self.optimizer.load_state_dict(state["optimizer"])
        _move_optimizer_state(self.optimizer, self.device)
        self.environment_steps = int(state.get("environment_steps", 0))
        self.update_count = int(state.get("update_count", 0))


def _move_optimizer_state(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for parameter_state in optimizer.state.values():
        for name, value in parameter_state.items():
            if isinstance(value, torch.Tensor):
                parameter_state[name] = value.to(device)

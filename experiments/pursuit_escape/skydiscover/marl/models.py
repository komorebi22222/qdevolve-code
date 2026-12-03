"""Small PyTorch networks shared by the MCTF MARL baselines."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


def _activation(name: str) -> type[nn.Module]:
    normalized = str(name).strip().lower()
    if normalized == "tanh":
        return nn.Tanh
    if normalized == "relu":
        return nn.ReLU
    raise ValueError(f"Unsupported activation {name!r}; expected 'tanh' or 'relu'")


class MLPPolicy(nn.Module):
    """A parameter-shared feed-forward actor or per-agent Q network."""

    def __init__(
        self,
        input_dim: int,
        action_dim: int,
        hidden_sizes: Sequence[int] = (256, 256),
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        if input_dim < 1 or action_dim < 2:
            raise ValueError("input_dim must be positive and action_dim must be at least two")
        if not hidden_sizes or any(int(size) < 1 for size in hidden_sizes):
            raise ValueError("hidden_sizes must contain positive integers")

        activation_cls = _activation(activation)
        layers: list[nn.Module] = []
        previous = int(input_dim)
        for size in hidden_sizes:
            layers.extend((nn.Linear(previous, int(size)), activation_cls()))
            previous = int(size)
        layers.append(nn.Linear(previous, int(action_dim)))
        self.net = nn.Sequential(*layers)

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.net(observations)


class ValueNetwork(nn.Module):
    """Feed-forward scalar value function for IPPO or MAPPO."""

    def __init__(
        self,
        input_dim: int,
        hidden_sizes: Sequence[int] = (256, 256),
        activation: str = "tanh",
    ) -> None:
        super().__init__()
        self.value = MLPPolicy(input_dim, 2, hidden_sizes, activation).net[:-1]
        last_size = int(hidden_sizes[-1])
        self.head = nn.Linear(last_size, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.head(self.value(inputs)).squeeze(-1)


class QMixer(nn.Module):
    """QMIX monotonic mixing network conditioned on centralized state."""

    def __init__(self, n_agents: int, state_dim: int, embed_dim: int = 64) -> None:
        super().__init__()
        if n_agents < 1 or state_dim < 1 or embed_dim < 1:
            raise ValueError("QMixer dimensions must be positive")
        self.n_agents = int(n_agents)
        self.state_dim = int(state_dim)
        self.embed_dim = int(embed_dim)

        self.hyper_w1 = nn.Linear(self.state_dim, self.n_agents * self.embed_dim)
        self.hyper_b1 = nn.Linear(self.state_dim, self.embed_dim)
        self.hyper_w_final = nn.Linear(self.state_dim, self.embed_dim)
        self.value = nn.Sequential(
            nn.Linear(self.state_dim, self.embed_dim),
            nn.ReLU(),
            nn.Linear(self.embed_dim, 1),
        )

    def forward(self, agent_qs: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """Mix ``[batch, n_agents]`` utilities into one joint action value."""
        if agent_qs.ndim != 2 or agent_qs.shape[-1] != self.n_agents:
            raise ValueError(
                f"agent_qs must have shape [batch, {self.n_agents}], got {tuple(agent_qs.shape)}"
            )
        batch_size = agent_qs.shape[0]
        states = states.reshape(batch_size, self.state_dim)

        weights_1 = torch.abs(self.hyper_w1(states)).view(
            batch_size, self.n_agents, self.embed_dim
        )
        bias_1 = self.hyper_b1(states).view(batch_size, 1, self.embed_dim)
        hidden = torch.nn.functional.elu(
            torch.bmm(agent_qs.view(batch_size, 1, self.n_agents), weights_1) + bias_1
        )

        weights_final = torch.abs(self.hyper_w_final(states)).view(
            batch_size, self.embed_dim, 1
        )
        baseline = self.value(states).view(batch_size, 1, 1)
        total_q = torch.bmm(hidden, weights_final) + baseline
        return total_q.view(batch_size)


def initialize_ppo_network(module: nn.Module, output_gain: float | None = None) -> None:
    """Apply the orthogonal initialization convention used by PPO baselines."""
    linear_layers = [layer for layer in module.modules() if isinstance(layer, nn.Linear)]
    for layer in linear_layers:
        nn.init.orthogonal_(layer.weight, gain=torch.sqrt(torch.tensor(2.0)).item())
        nn.init.zeros_(layer.bias)
    if output_gain is not None and linear_layers:
        nn.init.orthogonal_(linear_layers[-1].weight, gain=float(output_gain))


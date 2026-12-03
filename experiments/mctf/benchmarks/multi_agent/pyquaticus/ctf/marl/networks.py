"""Small neural-network building blocks shared by the MARL baselines."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class MLP(nn.Module):
    """Tanh MLP with an exposed layer list for portable policy export."""

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_sizes: Iterable[int] = (128, 128),
    ) -> None:
        super().__init__()
        sizes = [int(input_dim), *(int(size) for size in hidden_sizes), int(output_dim)]
        if any(size < 1 for size in sizes):
            raise ValueError(f"All network dimensions must be positive, got {sizes}")
        self.layers = nn.ModuleList(
            nn.Linear(in_size, out_size)
            for in_size, out_size in zip(sizes[:-1], sizes[1:])
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for layer in self.layers:
            nn.init.orthogonal_(layer.weight, gain=np.sqrt(2.0))
            nn.init.zeros_(layer.bias)
        nn.init.orthogonal_(self.layers[-1].weight, gain=0.01)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:-1]:
            value = torch.tanh(layer(value))
        return self.layers[-1](value)

    def numpy_layers(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [
            (
                layer.weight.detach().cpu().numpy().astype(np.float32, copy=True),
                layer.bias.detach().cpu().numpy().astype(np.float32, copy=True),
            )
            for layer in self.layers
        ]


class QMixer(nn.Module):
    """QMIX monotonic mixing network conditioned on centralized state."""

    def __init__(self, n_agents: int, state_dim: int, embed_dim: int = 32) -> None:
        super().__init__()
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
        if agent_qs.ndim != 2 or agent_qs.shape[-1] != self.n_agents:
            raise ValueError(
                f"agent_qs must have shape [batch, {self.n_agents}], got {agent_qs.shape}"
            )
        batch_size = agent_qs.shape[0]
        states = states.reshape(batch_size, self.state_dim)
        weights_1 = torch.abs(self.hyper_w1(states)).view(
            batch_size, self.n_agents, self.embed_dim
        )
        bias_1 = self.hyper_b1(states).view(batch_size, 1, self.embed_dim)
        hidden = F.elu(torch.bmm(agent_qs.unsqueeze(1), weights_1) + bias_1)
        weights_final = torch.abs(self.hyper_w_final(states)).view(
            batch_size, self.embed_dim, 1
        )
        value = self.value(states).view(batch_size, 1, 1)
        return (torch.bmm(hidden, weights_final) + value).view(batch_size)


from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.multi_agent.pyquaticus.ctf.marl.export import export_solution
from benchmarks.multi_agent.pyquaticus.ctf.marl.ppo import (
    PPOBaseline,
    PPOConfig,
    generalized_advantage_estimate,
)
from benchmarks.multi_agent.pyquaticus.ctf.marl.value_decomposition import (
    ReplayBuffer,
    ValueDecompositionBaseline,
    ValueDecompositionConfig,
)


DEVICE = torch.device("cpu")


def _load_module(path: Path):
    spec = importlib.util.spec_from_file_location("exported_marl_policy", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gae_does_not_bootstrap_across_terminal() -> None:
    rewards = np.array([[1.0], [2.0]], dtype=np.float32)
    values = np.array([[0.5], [0.25]], dtype=np.float32)
    next_values = np.array([[0.25], [99.0]], dtype=np.float32)
    dones = np.array([False, True])
    advantages, returns = generalized_advantage_estimate(
        rewards,
        values,
        next_values,
        dones,
        gamma=1.0,
        gae_lambda=1.0,
    )
    np.testing.assert_allclose(advantages[:, 0], [2.5, 1.75])
    np.testing.assert_allclose(returns[:, 0], [3.0, 2.0])


def test_gae_bootstraps_time_limit_without_crossing_reset() -> None:
    rewards = np.array([[1.0], [2.0]], dtype=np.float32)
    values = np.array([[0.5], [0.25]], dtype=np.float32)
    next_values = np.array([[4.0], [5.0]], dtype=np.float32)
    boundaries = np.array([True, True])
    terminals = np.array([False, True])
    advantages, returns = generalized_advantage_estimate(
        rewards,
        values,
        next_values,
        boundaries,
        gamma=1.0,
        gae_lambda=1.0,
        terminals=terminals,
    )
    np.testing.assert_allclose(advantages[:, 0], [4.5, 1.75])
    np.testing.assert_allclose(returns[:, 0], [5.0, 2.0])


@pytest.mark.parametrize("algorithm", ["ippo", "mappo"])
def test_ppo_update_is_finite_and_changes_parameters(algorithm: str) -> None:
    rng = np.random.default_rng(3)
    n_agents, obs_dim, state_dim, n_actions, time_steps = 3, 7, 11, 5, 8
    model = PPOBaseline(
        algorithm=algorithm,
        obs_dim=obs_dim,
        state_dim=state_dim,
        n_agents=n_agents,
        n_actions=n_actions,
        config=PPOConfig(
            hidden_sizes=(16,), update_epochs=2, minibatch_size=8
        ),
        device=DEVICE,
    )
    observations = rng.normal(size=(time_steps, n_agents, obs_dim)).astype(np.float32)
    states = rng.normal(size=(time_steps, state_dim)).astype(np.float32)
    actions, log_probabilities, values = [], [], []
    for step in range(time_steps):
        action, log_probability, value = model.act(observations[step], states[step])
        actions.append(action)
        log_probabilities.append(log_probability)
        values.append(value)
    values_array = np.asarray(values)
    rewards = rng.normal(size=(time_steps, n_agents)).astype(np.float32)
    next_values = np.concatenate(
        (values_array[1:], np.zeros((1, n_agents), dtype=np.float32)), axis=0
    )
    dones = np.zeros(time_steps, dtype=bool)
    dones[-1] = True
    advantages, returns = generalized_advantage_estimate(
        rewards,
        values_array,
        next_values,
        dones,
        gamma=model.config.gamma,
        gae_lambda=model.config.gae_lambda,
    )
    before = [parameter.detach().clone() for parameter in model.parameters()]
    metrics = model.update(
        {
            "observations": observations,
            "states": states,
            "actions": np.asarray(actions),
            "log_probabilities": np.asarray(log_probabilities),
            "values": values_array,
            "advantages": advantages,
            "returns": returns,
        }
    )
    assert all(math.isfinite(value) for value in metrics.values())
    assert any(
        not torch.equal(previous, current.detach())
        for previous, current in zip(before, model.parameters())
    )


@pytest.mark.parametrize("algorithm", ["vdn", "qmix"])
def test_value_decomposition_update_and_checkpoint_roundtrip(algorithm: str) -> None:
    rng = np.random.default_rng(4)
    n_agents, obs_dim, state_dim, n_actions = 3, 7, 11, 5
    config = ValueDecompositionConfig(
        hidden_sizes=(16,),
        batch_size=8,
        replay_size=32,
        target_update_interval=1,
        mixer_embed_dim=8,
    )
    model = ValueDecompositionBaseline(
        algorithm=algorithm,
        obs_dim=obs_dim,
        state_dim=state_dim,
        n_agents=n_agents,
        n_actions=n_actions,
        config=config,
        device=DEVICE,
    )
    buffer = ReplayBuffer(
        capacity=32,
        n_agents=n_agents,
        obs_dim=obs_dim,
        state_dim=state_dim,
        seed=9,
    )
    for index in range(16):
        buffer.add(
            observations=rng.normal(size=(n_agents, obs_dim)),
            state=rng.normal(size=state_dim),
            actions=rng.integers(0, n_actions, size=n_agents),
            reward=float(rng.normal()),
            next_observations=rng.normal(size=(n_agents, obs_dim)),
            next_state=rng.normal(size=state_dim),
            done=index % 7 == 0,
        )
    metrics = model.update(buffer.sample(8))
    assert all(math.isfinite(value) for value in metrics.values())
    observations = rng.normal(size=(n_agents, obs_dim)).astype(np.float32)
    expected_actions = model.act(observations)
    restored = ValueDecompositionBaseline(
        algorithm=algorithm,
        obs_dim=obs_dim,
        state_dim=state_dim,
        n_agents=n_agents,
        n_actions=n_actions,
        config=config,
        device=DEVICE,
    )
    restored.load_checkpoint_state(model.checkpoint_state())
    np.testing.assert_array_equal(restored.act(observations), expected_actions)


def test_qmix_is_monotonic_in_agent_values() -> None:
    model = ValueDecompositionBaseline(
        algorithm="qmix",
        obs_dim=5,
        state_dim=9,
        n_agents=3,
        n_actions=4,
        config=ValueDecompositionConfig(hidden_sizes=(8,), mixer_embed_dim=8),
        device=DEVICE,
    )
    state = torch.randn(6, 9)
    values = torch.randn(6, 3)
    increased = values + torch.rand(6, 3)
    with torch.no_grad():
        base = model._mix(values, state)
        higher = model._mix(increased, state)
    assert torch.all(higher >= base - 1.0e-6)


def test_checkpoint_rejects_changed_hyperparameters() -> None:
    original = PPOBaseline(
        algorithm="mappo",
        obs_dim=5,
        state_dim=9,
        n_agents=3,
        n_actions=4,
        config=PPOConfig(hidden_sizes=(8,), gamma=0.7),
        device=DEVICE,
    )
    changed = PPOBaseline(
        algorithm="mappo",
        obs_dim=5,
        state_dim=9,
        n_agents=3,
        n_actions=4,
        config=PPOConfig(hidden_sizes=(8,), gamma=0.99),
        device=DEVICE,
    )
    with pytest.raises(ValueError, match="Checkpoint config"):
        changed.load_checkpoint_state(original.checkpoint_state())


def test_checkpoint_accepts_missing_new_schedule_defaults() -> None:
    ppo = PPOBaseline(
        algorithm="mappo",
        obs_dim=5,
        state_dim=9,
        n_agents=3,
        n_actions=4,
        config=PPOConfig(hidden_sizes=(8,)),
        device=DEVICE,
    )
    ppo_payload = ppo.checkpoint_state()
    for key in ("learning_rate_end", "entropy_coefficient_end", "target_kl"):
        ppo_payload["config"].pop(key)
    ppo.load_checkpoint_state(ppo_payload)

    value = ValueDecompositionBaseline(
        algorithm="vdn",
        obs_dim=5,
        state_dim=9,
        n_agents=3,
        n_actions=4,
        config=ValueDecompositionConfig(hidden_sizes=(8,)),
        device=DEVICE,
    )
    value_payload = value.checkpoint_state()
    value_payload["config"].pop("learning_rate_end")
    value.load_checkpoint_state(value_payload)


@pytest.mark.parametrize("algorithm", ["ippo", "mappo", "vdn", "qmix"])
def test_behavior_cloning_learns_role_conditioned_expert(algorithm: str) -> None:
    rng = np.random.default_rng(12)
    n_agents, obs_dim, state_dim, n_actions, steps = 3, 7, 11, 4, 48
    observations = rng.normal(size=(steps, n_agents, obs_dim)).astype(np.float32)
    actions = np.tile(np.arange(n_agents, dtype=np.int64), (steps, 1))
    if algorithm in {"ippo", "mappo"}:
        model = PPOBaseline(
            algorithm=algorithm,
            obs_dim=obs_dim,
            state_dim=state_dim,
            n_agents=n_agents,
            n_actions=n_actions,
            config=PPOConfig(hidden_sizes=(16,)),
            device=DEVICE,
        )
    else:
        model = ValueDecompositionBaseline(
            algorithm=algorithm,
            obs_dim=obs_dim,
            state_dim=state_dim,
            n_agents=n_agents,
            n_actions=n_actions,
            config=ValueDecompositionConfig(hidden_sizes=(16,), mixer_embed_dim=8),
            device=DEVICE,
        )
    metrics = model.behavior_clone(
        observations,
        actions,
        epochs=30,
        batch_size=24,
        learning_rate=1.0e-2,
    )
    assert metrics["accuracy"] > 0.95


def test_optimizer_schedules_reach_configured_endpoints() -> None:
    ppo = PPOBaseline(
        algorithm="mappo",
        obs_dim=5,
        state_dim=9,
        n_agents=3,
        n_actions=4,
        config=PPOConfig(
            hidden_sizes=(8,),
            learning_rate=3.0e-4,
            learning_rate_end=3.0e-5,
            entropy_coefficient=1.0e-2,
            entropy_coefficient_end=1.0e-3,
        ),
        device=DEVICE,
    )
    ppo.set_training_progress(1.0)
    assert ppo.optimizer.param_groups[0]["lr"] == pytest.approx(3.0e-5)
    assert ppo.current_entropy_coefficient == pytest.approx(1.0e-3)

    value = ValueDecompositionBaseline(
        algorithm="vdn",
        obs_dim=5,
        state_dim=9,
        n_agents=3,
        n_actions=4,
        config=ValueDecompositionConfig(
            hidden_sizes=(8,), learning_rate=5.0e-4, learning_rate_end=5.0e-5
        ),
        device=DEVICE,
    )
    value.set_training_progress(1.0)
    assert value.optimizer.param_groups[0]["lr"] == pytest.approx(5.0e-5)


@pytest.mark.parametrize("action_mode,n_actions", [("discrete", 17), ("afp", 4)])
def test_exported_policy_is_standalone_and_valid(
    tmp_path: Path, action_mode: str, n_actions: int
) -> None:
    model = PPOBaseline(
        algorithm="mappo",
        obs_dim=7,
        state_dim=11,
        n_agents=3,
        n_actions=n_actions,
        config=PPOConfig(hidden_sizes=(8,)),
        device=DEVICE,
    )
    labels = ["PB", "CB", "SB", "CF"] if action_mode == "afp" else None
    output = export_solution(
        tmp_path / "best_program.py",
        models=model.export_models,
        algorithm=model.algorithm,
        obs_dim=model.obs_dim,
        n_actions=model.n_actions,
        n_agents=model.n_agents,
        role_conditioned=model.role_conditioned_export,
        action_mode=action_mode,
        action_labels=labels,
        metadata={"action_repeat": 3},
    )
    source = output.read_text(encoding="utf-8")
    assert "import torch" not in source
    module = _load_module(output)
    policy = module.solution()
    full_observations = {
        f"agent_{index}": np.zeros(model.obs_dim, dtype=np.float32) for index in range(6)
    }
    blue_action = policy.compute_action("agent_0", full_observations, {}, {})
    repeated_blue_action = policy.compute_action("agent_0", full_observations, {}, {})
    red_action = policy.compute_action("agent_3", full_observations, {}, {})
    assert repeated_blue_action == blue_action
    assert policy._remaining_repeats["agent_0"] == 1
    if action_mode == "afp":
        assert blue_action in labels
        assert red_action in labels
        assert policy.supports_afp_actions is True
    else:
        assert 0 <= blue_action < n_actions
        assert 0 <= red_action < n_actions
        assert policy.supports_afp_actions is False

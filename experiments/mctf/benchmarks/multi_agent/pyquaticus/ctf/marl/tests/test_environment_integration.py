from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from benchmarks.multi_agent.pyquaticus.ctf.marl.environment import MCTFTrainingEnv


CTF_DIR = Path(__file__).resolve().parents[2]
BENCHMARK_CONFIG = CTF_DIR / "config_official_easy_2x4_qd.yaml"


@pytest.mark.integration
@pytest.mark.parametrize("action_mode", ["discrete", "afp"])
def test_real_environment_contract(action_mode: str) -> None:
    environment = MCTFTrainingEnv(
        benchmark_config=BENCHMARK_CONFIG,
        action_mode=action_mode,
        seed=7,
        max_episode_steps=2,
    )
    try:
        observations, state, info = environment.reset(opponent_index=0)
        assert observations.shape == (3, environment.obs_dim)
        assert state.shape == (environment.state_dim,)
        assert np.all(np.isfinite(observations))
        assert np.all(np.isfinite(state))
        assert environment.n_actions == (17 if action_mode == "discrete" else 45)
        actions = np.zeros(environment.n_agents, dtype=np.int64)
        next_observations, next_state, reward, done, step_info = environment.step(actions)
        assert next_observations.shape == observations.shape
        assert next_state.shape == state.shape
        assert np.isfinite(reward)
        assert done is False
        _next_observations, _next_state, _reward, done, step_info = environment.step(actions)
        assert done is True
        assert step_info["time_limit_reached"] is True
        assert info["action_mode"] == action_mode
    finally:
        environment.close()


@pytest.mark.integration
def test_every_official_opponent_can_take_a_step() -> None:
    environment = MCTFTrainingEnv(
        benchmark_config=BENCHMARK_CONFIG,
        action_mode="discrete",
        seed=11,
        max_episode_steps=1,
    )
    try:
        assert len(environment._pool_entries) == 4
        for opponent_index in range(4):
            observations, _state, info = environment.reset(opponent_index=opponent_index)
            actions = np.zeros(observations.shape[0], dtype=np.int64)
            _next_observations, _next_state, reward, done, step_info = environment.step(actions)
            assert np.isfinite(reward)
            assert done is True
            assert step_info["opponent"] == info["opponent"]
    finally:
        environment.close()


@pytest.mark.integration
def test_all_afp_labels_are_valid_for_red_team() -> None:
    environment = MCTFTrainingEnv(
        benchmark_config=BENCHMARK_CONFIG,
        action_mode="afp",
        seed=19,
        max_episode_steps=1,
    )
    try:
        environment.reset(opponent_index=0)
        _PyQuaticusEnv, Team = environment.evaluator._import_pyquaticus()
        red_agent = environment.env.agents_of_team[Team.RED_TEAM][0]
        assert len(environment.action_labels or []) == 45
        for label in environment.action_labels or []:
            speed, bearing = environment.env._afp_to_speed_relheading(label, red_agent)
            assert np.isfinite(speed)
            assert np.isfinite(bearing)
    finally:
        environment.close()


@pytest.mark.integration
def test_focused_afp_actions_and_repeat_share_one_decision() -> None:
    labels = ["SC", "CFX", "PC", "CF", "PM", "SM"]
    environment = MCTFTrainingEnv(
        benchmark_config=BENCHMARK_CONFIG,
        action_mode="afp",
        seed=23,
        max_episode_steps=2,
        action_repeat=5,
        afp_action_labels=labels,
    )
    try:
        observations, _state, _info = environment.reset(opponent_index=0)
        assert environment.n_actions == len(labels)
        assert environment.action_labels == labels
        actions = np.zeros(observations.shape[0], dtype=np.int64)
        _observations, _state, reward, done, info = environment.step(actions)
        assert np.isfinite(reward)
        assert done is True
        assert info["transition_steps"] == 2
        assert info["episode_steps"] == 2
        assert info["episode_decisions"] == 1
        assert "reward_tactical_potential" in info
    finally:
        environment.close()


@pytest.mark.integration
def test_opponent_curriculum_selects_the_active_stage() -> None:
    environment = MCTFTrainingEnv(
        benchmark_config=BENCHMARK_CONFIG,
        action_mode="afp",
        seed=29,
        opponent_curriculum={
            "enabled": True,
            "stages": [
                {"until_fraction": 0.2, "weights": {"official_noop": 1.0}},
                {
                    "until_fraction": 1.0,
                    "weights": {"official_heuristic_hard": 1.0},
                },
            ],
        },
    )
    try:
        environment.set_training_progress(0.1)
        assert environment._choose_opponent(None)["name"] == "official_noop"
        assert environment.current_curriculum_stage == 0
        environment.set_training_progress(0.9)
        assert environment._choose_opponent(None)["name"] == "official_heuristic_hard"
        assert environment.current_curriculum_stage == 1
    finally:
        environment.close()

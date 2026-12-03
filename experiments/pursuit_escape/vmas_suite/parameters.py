"""Numeric settings of the improved MARL profiles; no learner changes.

The paper specifies five million team steps per role, but does not publish these
hyperparameters. These are explicit implementation defaults from the existing
training configuration. A and B are parameter sets, not additional algorithms.
No validation scores, checkpoints or historical policies are embedded here.
"""
from skydiscover.marl.algorithms import PPOHyperparameters, ValueDecompositionHyperparameters

ROLE_PROFILES = {
    "ippo": {"runner": "A", "pursuer": "B"},
    "mappo": {"runner": "A", "pursuer": "B"},
    "vdn": {"runner": "A", "pursuer": "A"},
    "qmix": {"runner": "B", "pursuer": "A"},
}


def parameters(method, role):
    profile = ROLE_PROFILES[method][role]
    if method in ("ippo", "mappo"):
        options = {
            "A": dict(learning_rate=1e-4, gamma=.995, gae_lambda=.98,
                      entropy_coef=.02, update_epochs=5, minibatch_size=1024),
            "B": dict(learning_rate=3e-4, gamma=.999, gae_lambda=.98,
                      entropy_coef=.01, update_epochs=5, minibatch_size=1024),
        }
        return PPOHyperparameters(**options[profile])
    options = {
        "A": dict(learning_rate=1e-4, gamma=.995, replay_capacity=500000,
                  batch_size=512, learning_starts=20000, train_frequency=8,
                  epsilon_end=.10, epsilon_decay_steps=1000000,
                  target_update_interval=1000),
        "B": dict(learning_rate=3e-4, gamma=.995, replay_capacity=250000,
                  batch_size=256, learning_starts=10000, train_frequency=4,
                  epsilon_end=.05, epsilon_decay_steps=500000,
                  target_update_interval=2000),
    }
    return ValueDecompositionHyperparameters(**options[profile])

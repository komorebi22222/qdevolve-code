"""Identical, deliberately simple initial policy for every search algorithm."""
import numpy as np


def compute_velocities(observation, step_idx, config):
    p, v = observation[:, :2], observation[:, 2:4]
    delta = p[:, None, :] - p[None, :, :]
    distance = np.linalg.norm(delta, axis=-1)
    weights = np.where((distance > 1e-6) & (distance < .3),
                       (.3 - distance) / np.maximum(distance, 1e-6), 0)
    separation = (delta * weights[..., None]).sum(axis=1)
    actions = -1.5 * v + 2 * separation
    directions = np.column_stack((np.cos(np.arange(12) * np.pi / 6),
                                  np.sin(np.arange(12) * np.pi / 6)))
    proximity = np.maximum(0, .25 - observation[:, 49:61]) / .25
    return actions - proximity @ directions

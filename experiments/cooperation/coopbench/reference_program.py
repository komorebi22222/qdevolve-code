"""Transparent task-aware diagnostic controller; never used to initialize search."""
import numpy as np

targets = None
waypoint = None


def compute_velocities(observation, step_idx, config):
    global targets, waypoint
    p, v = observation[:, :2], observation[:, 2:4]
    task = config["task"]
    ids = np.arange(10)
    angles = 2 * np.pi * ids / 10
    if task == "aggregation":
        target = .32 * np.column_stack((np.cos(angles), np.sin(angles)))
    elif task in ("flocking", "pursuing"):
        target = .42 * np.column_stack((np.cos(angles), np.sin(angles)))
    elif task == "encircling":
        target = np.column_stack((np.cos(angles), np.sin(angles)))
    elif task == "shaping":
        target = np.array(config["shape_targets"])
    elif task == "bridging":
        target = np.array(config["bridge_targets"])
    elif task == "clustering":
        angle = (ids % 5) * 2 * np.pi / 5
        target = np.array(config["cluster_centers"])[np.array(config["classes"])]
        target = target + .26 * np.column_stack((np.cos(angle), np.sin(angle)))
    elif task == "coverage":
        target = np.array([[x, y] for y in (-1.65, 0., 1.65) for x in (-1.65, 0., 1.65)] + [[.8, .8]])
    elif task == "crossing":
        target = np.array(config["crossing_targets"])
        # Time slots route each agent through the opening, including opposite traffic.
        if waypoint is None:
            waypoint = np.zeros(10, dtype=int)
        for i in range(10):
            side = -1 if i < 5 else 1
            if side * p[i, 0] < -.3:
                waypoint[i] = 1
            if waypoint[i] == 0:
                target[i] = [side * .45, 0] if step_idx < i * 18 else [-side * .5, 0]
                if abs(p[i, 1]) > .22:
                    target[i] = [side * .5, 0]
    else:
        # Ten disjoint rows, swept repeatedly in opposite directions.
        if waypoint is None:
            waypoint = np.zeros(10, dtype=int)
        y = -2.25 + ids * .5
        target = np.column_stack((np.where(waypoint % 2 == 0, -2.25, 2.25), y))
        arrived = np.linalg.norm(p - target, axis=1) < .15
        waypoint[arrived] += 1
    delta = p[:, None] - p[None, :]
    distance = np.linalg.norm(delta, axis=-1)
    weights = np.where((distance > 1e-6) & (distance < .24),
                       (.24 - distance) / np.maximum(distance, 1e-6), 0)
    separation = (delta * weights[..., None]).sum(axis=1)
    action = 2.5 * (target - p) - 3.5 * v + 5 * separation
    directions = np.column_stack((np.cos(np.arange(12) * np.pi / 6), np.sin(np.arange(12) * np.pi / 6)))
    proximity = np.maximum(0, .18 - observation[:, 49:61]) / .18
    return action - 1.5 * proximity @ directions

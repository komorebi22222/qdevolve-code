"""Raw task thresholds plus explicit validity checks, independent of search."""
import math
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from coopbench.spec import bridge_targets, crossing_targets, grid_points, shape_targets


def rigid_error(positions, targets):
    """Mean Euclidean Procrustes error: translation/rotation, no scale/reflection.

    Vertices have fixed agent identities. In 2D the remaining rotation is one
    scalar; bracket all coarse local minima then refine them with scipy.
    """
    p = np.asarray(positions) - np.mean(positions, axis=0)
    q = np.asarray(targets) - np.mean(targets, axis=0)
    def error(angle):
        c, s = np.cos(angle), np.sin(angle)
        rotated = q @ np.array([[c, s], [-s, c]])
        return float(np.linalg.norm(p - rotated, axis=1).mean())
    angles = np.arange(64) * 2 * np.pi / 64
    values = np.array([error(a) for a in angles])
    minima = np.flatnonzero((values <= np.roll(values, 1)) & (values <= np.roll(values, -1)))
    best = float(values.min())
    if np.ptp(values) < 1e-10:
        return best
    for i in minima:
        fit = minimize_scalar(error, bounds=(angles[i] - np.pi / 32, angles[i] + np.pi / 32),
                              method="bounded", options={"xatol": 1e-7})
        best = min(best, float(fit.fun))
    return best


def dtw_distance(trajectory, reference):
    """Unnormalized Euclidean DTW on one sample per physical step."""
    distances = cdist(np.asarray(trajectory), np.asarray(reference))
    previous = np.full(len(reference) + 1, np.inf)
    previous[0] = 0.0
    for row in distances:
        current = np.full_like(previous, np.inf)
        for j, distance in enumerate(row, start=1):
            current[j] = distance + min(previous[j], current[j - 1], previous[j - 1])
        previous = current
    return float(previous[-1])


def instantaneous(settings, p, v, reference, reference_velocity, visited=None):
    p, v = np.asarray(p, dtype=float), np.asarray(v, dtype=float)
    distances = cdist(p, p)
    np.fill_diagonal(distances, np.inf)
    nearest = distances.min(axis=1)
    collisions = int(np.triu(distances < 2 * settings.radius - .002, 1).sum())
    wall_contacts = int((np.abs(p) > settings.half_extent - settings.radius + .002).any(axis=1).sum())
    if settings.task == "crossing":
        for y in (-1.475, 1.475):
            offset = np.abs(p - [0, y]) - [.075, 1.025]
            signed = np.linalg.norm(np.maximum(offset, 0), axis=1) + np.minimum(offset.max(axis=1), 0)
            wall_contacts += int((signed < settings.radius - .002).sum())
    adjacency = distances < 1.0
    components = int(connected_components(adjacency, directed=False, return_labels=False))
    variance = float(np.var(p, axis=0).sum())
    speed = np.linalg.norm(v, axis=1)
    direction = v / np.maximum(speed[:, None], 1e-8)
    alignment = float(np.linalg.norm(np.mean(direction, axis=0)))
    rel = p - reference
    radii = np.linalg.norm(rel, axis=1)
    common = dict(d_maxmin=float(nearest.max()), Var_spat=variance, Var_NND=float(np.var(nearest)),
                  connected_components=components, collision_pairs=collisions + wall_contacts,
                  motion_alignment=alignment, mean_speed=float(speed.mean()),
                  tracking_error=float(radii.mean()))
    task = settings.task
    if task == "aggregation":
        raw = common["d_maxmin"] < 1
        valid = raw and components == 1 and variance < 1
        quality = 1 / (1 + common["d_maxmin"] + math.sqrt(variance) + components - 1)
    elif task in {"flocking", "pursuing"}:
        raw = variance < 1 if task == "flocking" else radii.mean() < 1 and common["d_maxmin"] < 1
        velocity_error = float(np.linalg.norm(v - reference_velocity, axis=1).mean())
        common["velocity_error"] = velocity_error
        valid = raw and components == 1 and radii.mean() < 1
        if task == "flocking":
            valid = valid and alignment > .8 and speed.mean() > .15 and velocity_error < .3
        quality = 1 / (1 + radii.mean() + math.sqrt(variance) + velocity_error)
    elif task in {"shaping", "bridging"}:
        target = shape_targets() if task == "shaping" else bridge_targets()
        error = rigid_error(p, target)
        common["d_proc"] = error
        common["anchored_error"] = float(np.linalg.norm(p - target, axis=1).mean())
        common["center_error"] = float(np.linalg.norm(p.mean(axis=0)))
        raw = error < .1
        if task == "bridging":
            common["bridge_max_gap"] = float(np.linalg.norm(np.diff(p, axis=0), axis=1).max())
            common["bridge_endpoint_error"] = float(np.linalg.norm(p[[0, -1]] - target[[0, -1]], axis=1).max())
            valid = raw and common["anchored_error"] < .1 and common["bridge_max_gap"] < .55 and common["bridge_endpoint_error"] < .15
            quality = 1 / (1 + 4 * common["anchored_error"] + common["bridge_endpoint_error"])
        else:
            valid = raw and common["center_error"] < .2
            quality = 1 / (1 + 4 * error + common["center_error"])
    elif task == "encircling":
        error = float(np.abs(radii - 1).mean())
        angles = np.sort(np.mod(np.arctan2(rel[:, 1], rel[:, 0]), 2 * np.pi))
        gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
        ideal = 2 * np.pi / settings.n_agents
        common.update(d_error=error, max_angular_gap=float(gaps.max()))
        raw = error < .1
        valid = raw and gaps.max() < 1.8 * ideal
        quality = 1 / (1 + 4 * error + np.mean(np.abs(gaps - ideal)))
    elif task == "crossing":
        goal_distance = np.linalg.norm(p - crossing_targets(), axis=1)
        common["rho_reach"] = float(np.mean(goal_distance < .2))
        common["mean_goal_distance"] = float(goal_distance.mean())
        raw = common["rho_reach"] == 1
        valid = raw
        quality = .5 * common["rho_reach"] + .5 / (1 + goal_distance.mean())
    elif task in {"coverage", "exploration"}:
        nearest_grid = cdist(grid_points(settings), p).min(axis=1)
        common["rho_area"] = float(np.mean(nearest_grid <= settings.coverage_radius))
        common["rho_visit"] = float(np.mean(visited)) if visited is not None else 0.0
        if task == "coverage":
            raw = common["rho_area"] > .8 and common["Var_NND"] < .1
            valid = raw
            quality = common["rho_area"] / (1 + common["Var_NND"])
        else:
            raw = common["rho_visit"] == 1
            valid = raw
            quality = common["rho_visit"]
    else:
        classes = np.repeat([0, 1], 5)
        centers = np.array([[-1., 0], [1., 0]])
        near_own = np.linalg.norm(p - centers[classes], axis=1) < .5
        closer_to_own = np.argmin(cdist(p, centers), axis=1) == classes
        common["r_achieve"] = float(np.mean(near_own & closer_to_own))
        common["cluster_center_error"] = float(np.linalg.norm(p - centers[classes], axis=1).mean())
        raw = common["r_achieve"] == 1
        valid = raw
        quality = .5 * common["r_achieve"] + .5 / (1 + common["cluster_center_error"])
    common.update(raw_success=bool(raw), instantaneous_success=bool(valid and not common["collision_pairs"]),
                  quality=float(np.clip(quality, 0, 1)))
    return common


class Tracker:
    def __init__(self, settings):
        self.settings = settings
        self.visited = np.zeros(settings.grid_side**2, dtype=bool)
        self.positions, self.velocities, self.references, self.rows = [], [], [], []
        self.crossed = np.zeros(settings.n_agents, dtype=bool)
        self.illegal_crossing = False

    def update(self, p, v, reference, reference_velocity, initial=False, contact_pairs=None):
        p, v = p.copy(), v.copy()
        self.visited |= cdist(grid_points(self.settings), p).min(axis=1) <= self.settings.visit_radius
        if self.positions and self.settings.task == "crossing":
            previous = self.positions[-1]
            crosses = previous[:, 0] * p[:, 0] < 0
            fraction = -previous[:, 0] / np.where(abs(p[:, 0] - previous[:, 0]) > 1e-9,
                                                 p[:, 0] - previous[:, 0], 1.0)
            cross_y = previous[:, 1] + fraction * (p[:, 1] - previous[:, 1])
            legal = abs(cross_y) <= .45 - self.settings.radius
            self.crossed |= crosses & legal
            self.illegal_crossing |= bool((crosses & ~legal).any())
        self.positions.append(p)
        self.velocities.append(v)
        self.references.append(reference.copy())
        row = instantaneous(self.settings, p, v, reference, reference_velocity, self.visited)
        if contact_pairs is not None:
            row["collision_pairs"] = max(row["collision_pairs"], contact_pairs)
            row["instantaneous_success"] &= row["collision_pairs"] == 0
        if self.settings.task == "crossing":
            row["instantaneous_success"] &= bool(self.crossed.all() and not self.illegal_crossing)
        if not initial:
            self.rows.append(row)
        return row

    def summary(self):
        if not self.rows:
            raise ValueError("Cannot score a zero-step episode")
        hold = self.settings.hold_steps
        tail = self.rows[-hold:]
        success = len(tail) == hold and all(r["instantaneous_success"] for r in tail)
        final = dict(self.rows[-1])
        if self.settings.task == "flocking":
            final["d_DTW"] = dtw_distance(np.mean(self.positions, axis=1), self.references)
            final["raw_success"] &= final["d_DTW"] < 500
            success = success and final["d_DTW"] < 500
        if self.settings.task == "crossing":
            success = success and not any(r["collision_pairs"] for r in self.rows)
        collision_rate = float(np.mean([r["collision_pairs"] > 0 for r in self.rows]))
        p = np.array(self.positions[1:])
        v = np.array(self.velocities[1:])
        rel = p - p.mean(axis=1, keepdims=True)
        speed = np.linalg.norm(v, axis=-1)
        tangent = rel[..., 0] * v[..., 1] - rel[..., 1] * v[..., 0]
        angular = np.abs(tangent) / np.maximum(np.linalg.norm(rel, axis=-1) * speed, 1e-6)
        active = speed > .05
        descriptors = dict(dispersion=float(np.clip(np.mean(np.linalg.norm(rel, axis=-1)) / 2.5, 0, 1)),
                           motion_alignment=float(np.mean([r["motion_alignment"] for r in self.rows])),
                           speed_heterogeneity=float(np.clip(np.mean(np.std(speed, axis=1)) / .5, 0, 1)),
                           rotation=float(angular[active].mean()) if active.any() else 0.0)
        first = next((i + 1 for i in range(hold - 1, len(self.rows))
                      if all(r["instantaneous_success"] for r in self.rows[i - hold + 1:i + 1])), None)
        return dict(final, success=bool(success), collision_rate=collision_rate,
                    mean_quality=float(np.mean([r["quality"] for r in tail])),
                    first_success_step=first if success else None, first_held_geometry_step=first, descriptors=descriptors,
                    steps=len(self.rows), visited_cells=int(self.visited.sum()),
                    illegal_crossing=self.illegal_crossing,
                    keyframes=[dict(step=i, metrics=self.rows[i - 1])
                               for i in sorted({1, max(1, len(self.rows)//2), len(self.rows)})])

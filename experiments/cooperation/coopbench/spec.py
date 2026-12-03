"""Task geometry is public; episode seeds and simulator state are not."""
from dataclasses import asdict, dataclass
import numpy as np

TASKS = ("aggregation", "flocking", "shaping", "encircling", "crossing",
         "coverage", "exploration", "pursuing", "bridging", "clustering")
DESCRIPTORS = ("dispersion", "motion_alignment", "speed_heterogeneity", "rotation")
SPLITS = {"train": tuple(range(1000, 1008)),
          "validation": tuple(range(2000, 2032)), "test": tuple(range(3000, 3200))}


@dataclass(frozen=True)
class Settings:
    task: str
    n_agents: int = 10
    horizon: int = 300
    dt: float = 0.1
    radius: float = 0.06
    half_extent: float = 2.5
    max_speed: float = 1.0
    action_limit: float = 1.0
    visibility: float = 1.5
    hold_steps: int = 20
    grid_side: int = 12
    coverage_radius: float = 0.92
    visit_radius: float = 0.32

    def __post_init__(self):
        if self.task not in TASKS:
            raise ValueError(f"Unknown task {self.task}")
        if self.n_agents != 10:
            raise ValueError("This protocol fixes 10 agents and nine neighbor slots")
        if self.half_extent != 2.5:
            raise ValueError("Version 1 fixes the arena and wall geometry at [-2.5, 2.5]")
        if self.horizon < self.hold_steps or self.hold_steps < 1:
            raise ValueError("Horizon must accommodate the success hold window")
        if self.grid_side < 2 or min(self.dt, self.radius, self.visibility) <= 0:
            raise ValueError("Invalid physical or grid setting")


def shape_targets():
    # Ten equally spaced perimeter points of a square; no scale fitting is allowed.
    q = np.arange(10) * 0.8
    result = []
    for s in q:
        if s < 2: result.append([-1 + s, -1])
        elif s < 4: result.append([1, -1 + s - 2])
        elif s < 6: result.append([1 - (s - 4), 1])
        else: result.append([-1, 1 - (s - 6)])
    return np.array(result, dtype=float)


def bridge_targets():
    return np.column_stack((np.linspace(-1.8, 1.8, 10), np.zeros(10)))


def crossing_targets():
    return np.column_stack((np.repeat([1.8, -1.8], 5), np.tile(np.linspace(-1.6, 1.6, 5), 2)))


def public_config(settings):
    return dict(asdict(settings), observation_dim=61, self_state_dim=4,
                max_neighbor_slots=9, neighbor_feature_dim=5,
                n_lidar_rays=12, lidar_start_idx=49,
                reference_frame="position and velocity relative to task beacon",
                shape_targets=shape_targets().tolist(), bridge_targets=bridge_targets().tolist(),
                crossing_targets=crossing_targets().tolist(),
                classes=[0] * 5 + [1] * 5,
                cluster_centers=[[-1.0, 0.0], [1.0, 0.0]])


def grid_points(settings):
    edge = settings.half_extent - settings.half_extent / settings.grid_side
    axis = np.linspace(-edge, edge, settings.grid_side)
    x, y = np.meshgrid(axis, axis)
    return np.column_stack((x.ravel(), y.ravel()))

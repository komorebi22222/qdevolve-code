"""Shared VMAS physics, real obstacle lidar, and exactly 61 observations."""
import numpy as np
import torch
import vmas
from vmas.simulator.core import Agent, Box, Landmark, Sphere, World
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.sensors import Lidar
from vmas.simulator.utils import Color

from coopbench.spec import Settings


class AuditedWorld(World):
    """Count contacts after each complete physics substep, including short ones."""
    def _integrate_state(self, entity, substep):
        super()._integrate_state(entity, substep)
        if entity is self.entities[-1] and hasattr(self, "contact_audit"):
            self.contact_audit()


class Scenario(BaseScenario):
    def make_world(self, batch_dim, device, **kwargs):
        self.settings = Settings(**kwargs.pop("settings"))
        if kwargs:
            raise ValueError(f"Unexpected environment arguments {kwargs}")
        c = self.settings
        world = AuditedWorld(batch_dim, device, dt=c.dt, substeps=5, drag=0.1,
                             collision_force=600, x_semidim=c.half_extent, y_semidim=c.half_extent)
        self.obstacles = []
        wall_specs = [(0, -2.55, 5.2, .1), (0, 2.55, 5.2, .1),
                      (-2.55, 0, .1, 5.2), (2.55, 0, .1, 5.2)]
        if c.task == "crossing":
            wall_specs += [(0, 1.475, .15, 2.05), (0, -1.475, .15, 2.05)]
        self.wall_specs = wall_specs
        for i, (_, _, length, width) in enumerate(wall_specs):
            wall = Landmark(name=f"wall_{i}", collide=True, movable=False,
                            shape=Box(length=length, width=width), color=Color.GRAY)
            world.add_landmark(wall)
            self.obstacles.append(wall)
        for i in range(c.n_agents):
            agent = Agent(name=f"agent_{i}", shape=Sphere(radius=c.radius), collide=True,
                          max_speed=c.max_speed, u_range=c.action_limit, rotatable=False,
                          sensors=[Lidar(world, n_rays=12, max_range=c.visibility,
                                         entity_filter=lambda e: isinstance(e, Landmark))])
            world.add_agent(agent)
        self.time_index = torch.zeros(batch_dim, device=device, dtype=torch.long)
        self.reference_phase = torch.zeros(batch_dim, device=device)
        self.reference = torch.zeros(batch_dim, 2, device=device)
        self.reference_velocity = torch.zeros_like(self.reference)
        self.substep_contacts = torch.zeros(batch_dim, device=device, dtype=torch.long)
        self.audit_substeps = 0
        world.contact_audit = self._audit_contacts
        return world

    def pre_step(self):
        self.substep_contacts.zero_()
        self.audit_substeps = 0

    def _audit_contacts(self):
        p = torch.stack([a.state.pos for a in self.world.agents], dim=1)
        distance = torch.linalg.vector_norm(p[:, :, None] - p[:, None, :], dim=-1)
        contacts = torch.triu(distance < 2 * self.settings.radius - .002, diagonal=1).sum(dim=(1, 2))
        for x, y, length, width in self.wall_specs:
            relative = torch.abs(p - p.new_tensor([x, y])) - p.new_tensor([length / 2, width / 2])
            signed = torch.linalg.vector_norm(torch.clamp(relative, min=0), dim=-1) + torch.clamp(relative.amax(dim=-1), max=0)
            contacts += (signed < self.settings.radius - .002).sum(dim=1)
        self.substep_contacts = torch.maximum(self.substep_contacts, contacts)
        self.audit_substeps += 1

    def _update_reference(self):
        if self.settings.task in {"flocking", "pursuing"}:
            # Phase is randomized and hidden; the beacon is observable in the self block.
            phase = self.reference_phase + self.time_index * self.settings.dt * .25
            self.reference = 1.2 * torch.stack([torch.cos(phase), torch.sin(phase)], dim=-1)
            self.reference_velocity = .3 * torch.stack([-torch.sin(phase), torch.cos(phase)], dim=-1)
        else:
            self.reference.zero_()
            self.reference_velocity.zero_()

    def reset_world_at(self, env_index=None):
        indices = range(self.world.batch_dim) if env_index is None else [env_index]
        for b in indices:
            self.time_index[b] = 0
            self.reference_phase[b] = torch.rand((), device=self.world.device) * (2 * torch.pi)
            occupied = []
            for i, agent in enumerate(self.world.agents):
                for _ in range(10000):
                    pos = (torch.rand(2, device=self.world.device) * 2 - 1) * 2.15
                    if self.settings.task == "crossing":
                        pos[0] = (-1 if i < 5 else 1) * (1.25 + torch.rand((), device=self.world.device) * .9)
                    if not occupied or min(torch.linalg.vector_norm(pos - q).item() for q in occupied) > .20:
                        break
                else:
                    raise RuntimeError("Unable to sample a non-overlapping initial state")
                occupied.append(pos)
                agent.set_pos(pos, batch_index=b)
                agent.set_vel(torch.zeros(2, device=self.world.device), batch_index=b)
            for obstacle, (x, y, _, _) in zip(self.obstacles, self.wall_specs):
                obstacle.set_pos(torch.tensor([x, y], device=self.world.device), batch_index=b)
        self._update_reference()

    def post_step(self):
        self.time_index += 1
        self._update_reference()

    def observation(self, agent):
        others = [other for other in self.world.agents if other is not agent]
        p = torch.stack([other.state.pos - agent.state.pos for other in others], dim=1)
        v = torch.stack([other.state.vel - agent.state.vel for other in others], dim=1)
        d = torch.linalg.vector_norm(p, dim=-1)
        order = torch.argsort(d, dim=1, stable=True)
        index = order.unsqueeze(-1).expand(-1, -1, 2)
        mask = (d.gather(1, order) <= self.settings.visibility).float().unsqueeze(-1)
        neighbors = torch.cat([p.gather(1, index) * mask, v.gather(1, index) * mask, mask], dim=-1)
        lidar = agent.sensors[0].measure()
        return torch.cat([agent.state.pos - self.reference, agent.state.vel - self.reference_velocity,
                          neighbors.flatten(1), lidar], dim=-1)

    def reward(self, agent):
        # Authoritative rewards and termination metrics are computed once by CoopEnv.
        return torch.zeros(self.world.batch_dim, device=self.world.device)

    def done(self):
        return torch.zeros(self.world.batch_dim, dtype=torch.bool, device=self.world.device)


class CoopEnv:
    """Centralized team interface. All methods see the same stacked local matrix."""
    def __init__(self, settings, seed):
        from dataclasses import asdict
        from coopbench.metrics import Tracker
        self.settings = settings
        self.env = vmas.make_env(Scenario(), num_envs=1, device="cpu", continuous_actions=True,
                                 seed=seed, max_steps=settings.horizon, settings=asdict(settings))
        self.tracker = Tracker(settings)
        self.steps = 0
        self.last_quality = 0.0
        self.observation = self._observations(self.env.reset(seed=seed))
        self.last_quality = self.tracker.update(*self.state(), initial=True)["quality"]

    @staticmethod
    def _observations(obs):
        result = np.stack([o[0].detach().cpu().numpy() for o in obs])
        if result.shape != (10, 61) or not np.isfinite(result).all():
            raise RuntimeError(f"Invalid observation {result.shape}")
        return result

    def state(self):
        scenario = self.env.scenario
        p = np.stack([a.state.pos[0].detach().cpu().numpy() for a in self.env.agents])
        v = np.stack([a.state.vel[0].detach().cpu().numpy() for a in self.env.agents])
        return p, v, scenario.reference[0].cpu().numpy(), scenario.reference_velocity[0].cpu().numpy()

    def step(self, actions):
        actions = np.asarray(actions, dtype=np.float64)
        if actions.shape != (10, 2) or not np.isfinite(actions).all():
            raise ValueError("Policy must return finite actions of shape (10, 2)")
        if self.steps >= self.settings.horizon:
            raise RuntimeError("Episode has ended")
        norms = np.linalg.norm(actions, axis=1, keepdims=True)
        actions = actions / np.maximum(1, norms / self.settings.action_limit)
        obs, _, _, _ = self.env.step([torch.as_tensor(a[None], dtype=torch.float32) for a in actions])
        self.steps += 1
        self.observation = self._observations(obs)
        metrics = self.tracker.update(*self.state(), contact_pairs=int(self.env.scenario.substep_contacts[0]))
        reward = metrics["quality"] - self.last_quality - .01 * metrics["collision_pairs"]
        self.last_quality = metrics["quality"]
        return self.observation.copy(), float(reward), self.steps == self.settings.horizon, metrics

    def close(self):
        if getattr(self.env, "viewer", None) is not None:
            self.env.viewer.close()

"""VMAS physics; explicit mutually exclusive adversarial outcomes."""
from dataclasses import asdict, dataclass
import math
import yaml

import numpy as np
import torch
import vmas
from vmas.simulator.core import Agent, Landmark, Sphere, World
from vmas.simulator.scenario import BaseScenario
from vmas.simulator.sensors import Lidar
from vmas.simulator.utils import Color, ScenarioUtils
from vmas_suite import ROOT, TASK_NAME

SLOTS = 10
OBS_DIM = 122
ACTIONS = np.array([[0., 0.]] + [[speed*math.cos(k*math.pi/4), speed*math.sin(k*math.pi/4)]
                    for speed in (0.5, 1.0) for k in range(8)], dtype=np.float32)
DESCRIPTORS = ("route_side", "turning", "idle_fraction", "tangential_motion", "formation_width", "role_rotation")


@dataclass(frozen=True)
class Task:
    name: str
    n_pursuers: int
    horizon: int
    escape_mode: str
    world_size: float = 5.0
    radius: float = 0.1
    catch_radius: float = 0.3
    visibility: float = 1.2
    max_speed: float = 1.0
    runner_speed_scale: float = 1.0
    pursuer_speed_scale: float = 1.0
    extraction_radius: float = 0.45
    success_separation: float = 0.45
    hold_steps: int = 8
    gamma: float = 0.99
    shaping_scale: float = 0.05
    layout: int = 0

    def __post_init__(self):
        if self.name != TASK_NAME:
            raise ValueError("Use the unified pursuit_escape task; legacy tasks belong to the frozen v2 project")
        if self.escape_mode not in ("survival", "extraction"):
            raise ValueError("escape_mode must be survival or extraction")
        if not 1 <= self.n_pursuers <= SLOTS or self.horizon < 1:
            raise ValueError("Invalid team size or horizon")
        if self.hold_steps < 1 or self.success_separation < self.catch_radius:
            raise ValueError("Invalid extraction contract")


def task_config(name=TASK_NAME, **overrides):
    if name != TASK_NAME:
        raise ValueError("Only pursuit_escape is supported; runner/pursuer are roles, not separate tasks")
    defaults = yaml.safe_load((ROOT/"references/unified_environment.yaml").read_text())
    if defaults.get("name") != TASK_NAME:
        raise ValueError("Invalid unified environment specification")
    return Task(**(defaults | overrides))


def runner_wins(task, outcome):
    """One outcome definition shared by rewards, observations' info and reports."""
    return (outcome == 2) | ((outcome == 3) & (task.escape_mode == "survival"))


class CaptureWorld(World):
    def _integrate_state(self, entity, substep):
        super()._integrate_state(entity, substep)
        if entity is self.entities[-1]:
            self.capture_callback()


class Scenario(BaseScenario):
    def make_world(self, batch_dim, device, **kwargs):
        self.cfg = Task(**kwargs.pop("task"))
        self.seeds = list(kwargs.pop("episode_seeds"))
        ScenarioUtils.check_kwargs_consumed(kwargs)
        if not 1 <= self.cfg.n_pursuers <= SLOTS or len(self.seeds) != batch_dim:
            raise ValueError("Invalid team size or seed count")
        c = self.cfg
        world = CaptureWorld(batch_dim, device, x_semidim=c.world_size/2, y_semidim=c.world_size/2,
                             collision_force=500, substeps=5)
        self.obstacle_positions = ([(-.25, 1.2), (-.25, -1.2), (1.1, 0.)] if c.escape_mode == "extraction"
                                   else [(0., 2.), (0., -2.), (2., 0.), (-2., 0.)])
        if c.layout:
            rng = np.random.default_rng(c.layout)
            self.obstacle_positions = [(float(x+dx), float(y+dy)) for (x,y),(dx,dy) in
                                       zip(self.obstacle_positions, rng.uniform(-.25,.25,(len(self.obstacle_positions),2)))]
        obstacle_filter = lambda e: isinstance(e, Landmark) and e.name.startswith("obstacle")
        for i in range(len(self.obstacle_positions)):
            world.add_landmark(Landmark(name=f"obstacle_{i}", shape=Sphere(.18), collide=True, color=Color.GRAY))
        for i in range(c.n_pursuers+1):
            agent = Agent(name="runner" if i == 0 else f"pursuer_{i-1}", shape=Sphere(c.radius),
                          collide=True, max_speed=c.max_speed*(c.runner_speed_scale if i==0 else c.pursuer_speed_scale),
                          color=Color.GREEN if i == 0 else Color.BLUE,
                          sensors=[Lidar(world, n_rays=12, max_range=c.visibility, entity_filter=obstacle_filter)])
            world.add_agent(agent)
        self.goal = torch.tensor([c.world_size/2-.55, 0.], device=device).expand(batch_dim,2).clone()
        self.steps = torch.zeros(batch_dim, dtype=torch.long, device=device)
        self.hold = torch.zeros_like(self.steps)
        # 0 active, 1 captured, 2 extracted, 3 timed out.
        self.outcome = torch.zeros_like(self.steps)
        self.capture_seen = torch.zeros(batch_dim, dtype=torch.bool, device=device)
        self.runner_reward = torch.zeros(batch_dim, device=device)
        self.collisions = torch.zeros(batch_dim, device=device)
        world.capture_callback = self.check_capture
        return world

    def positions(self):
        return torch.stack([a.state.pos for a in self.world.agents], 1)

    def velocities(self):
        return torch.stack([a.state.vel for a in self.world.agents], 1)

    def separation(self):
        p = self.positions()
        return torch.linalg.vector_norm(p[:,1:]-p[:,:1], dim=-1).amin(-1)

    def potential(self):
        if self.cfg.escape_mode == "extraction":
            return -torch.linalg.vector_norm(self.goal-self.world.agents[0].state.pos, dim=-1)/self.cfg.world_size
        return self.separation()/self.cfg.world_size

    def reset_world_at(self, env_index=None):
        indices = range(self.world.batch_dim) if env_index is None else [env_index]
        for idx in indices:
            rng = np.random.default_rng(int(self.seeds[idx]))
            positions = []
            for i in range(self.cfg.n_pursuers+1):
                for attempt in range(10000):
                    p = rng.uniform(-2.15, 2.15, size=2)
                    if self.cfg.escape_mode == "extraction":
                        p[0] = rng.uniform(-1.9,-.7) if i == 0 else rng.uniform(-.2,1.9)
                    if any(np.linalg.norm(p-np.asarray(o)) < self.cfg.radius+.18+.05 for o in self.obstacle_positions):
                        continue
                    if any(np.linalg.norm(p-q)<.8 for q in positions):
                        continue
                    break
                else:
                    raise RuntimeError("Could not sample collision-free start")
                positions.append(p)
            for agent, p in zip(self.world.agents, positions):
                agent.set_pos(torch.tensor(p, dtype=torch.float32, device=self.world.device), batch_index=idx)
                agent.set_vel(torch.zeros(2, device=self.world.device), batch_index=idx)
            for lm, p in zip(self.world.landmarks, self.obstacle_positions):
                lm.set_pos(torch.tensor(p, dtype=torch.float32, device=self.world.device), batch_index=idx)
            self.steps[idx] = self.hold[idx] = self.outcome[idx] = 0
            self.capture_seen[idx] = False
            self.runner_reward[idx] = self.collisions[idx] = 0

    def pre_step(self):
        self.active_before = self.outcome == 0
        self.capture_seen.zero_()
        self.old_potential = self.potential()
        self.old_positions = self.positions().clone()
        self.old_velocities = self.velocities().clone()
        for agent in self.world.agents:
            agent.action.u[~self.active_before] = 0
        self.check_capture()

    def check_capture(self):
        self.capture_seen |= (self.separation() <= self.cfg.catch_radius) & (self.outcome == 0)

    def post_step(self):
        active = self.active_before
        for i,a in enumerate(self.world.agents):
            a.state.pos[~active] = self.old_positions[~active,i]
            a.state.vel[~active] = self.old_velocities[~active,i]
        self.steps += active.long()
        eligible = ((torch.linalg.vector_norm(self.goal-self.world.agents[0].state.pos,dim=-1) <= self.cfg.extraction_radius)
                    & (self.separation() >= self.cfg.success_separation) & active
                    & (self.cfg.escape_mode == "extraction"))
        self.hold = torch.where(active, torch.where(eligible, self.hold+1, torch.zeros_like(self.hold)), self.hold)
        caught = active & self.capture_seen
        escape = active & ~caught & (self.hold>=self.cfg.hold_steps) & (self.cfg.escape_mode == "extraction")
        timeout = active & ~caught & ~escape & (self.steps>=self.cfg.horizon)
        self.outcome[caught] = 1
        self.outcome[escape] = 2
        self.outcome[timeout] = 3
        ended = caught | escape | timeout
        runner_win = runner_wins(self.cfg, self.outcome)
        terminal = torch.where(runner_win, 1., -1.)*ended.float()
        phi = torch.where(ended, torch.zeros_like(self.old_potential), self.potential())
        self.runner_reward = (terminal + self.cfg.shaping_scale*(self.cfg.gamma*phi-self.old_potential))*active.float()
        p = self.positions()
        pair = torch.cdist(p,p)
        eye = torch.eye(p.shape[1],device=p.device,dtype=torch.bool).unsqueeze(0)
        events = ((pair<2*self.cfg.radius-.005)&~eye).sum((1,2)).float()/2
        for pos in self.obstacle_positions:
            events += (torch.linalg.vector_norm(p-torch.tensor(pos,device=p.device),dim=-1)<self.cfg.radius+.18-.005).sum(1)
        self.collisions += events*active.float()

    def reward(self, agent):
        return self.runner_reward if agent is self.world.agents[0] else -self.runner_reward

    def done(self):
        return self.outcome != 0

    def slots(self, i, indices):
        out = torch.zeros(self.world.batch_dim,SLOTS,5,device=self.world.device)
        if not indices:
            return out.flatten(1)
        p,v = self.positions(),self.velocities()
        delta = p[:,indices]-p[:,i:i+1]
        dist = torch.linalg.vector_norm(delta,dim=-1)
        order = dist.argsort(1)
        delta = delta.gather(1,order[:,:,None].expand(-1,-1,2))
        dv = (v[:,indices]-v[:,i:i+1]).gather(1,order[:,:,None].expand(-1,-1,2))
        mask = dist.gather(1,order)<=self.cfg.visibility
        out[:,:len(indices),:2] = delta/self.cfg.world_size*mask[:,:,None]
        out[:,:len(indices),2:4] = dv/2*mask[:,:,None]
        out[:,:len(indices),4] = mask
        return out.flatten(1)

    def observation(self, agent):
        i = self.world.agents.index(agent)
        enemies = list(range(1,len(self.world.agents))) if i==0 else [0]
        friends = [] if i==0 else [j for j in range(1,len(self.world.agents)) if j!=i]
        role = torch.full((self.world.batch_dim,1),float(i!=0),device=self.world.device)
        identity = torch.full_like(role,max(0,i-1)/max(1,self.cfg.n_pursuers-1))
        goal = (self.goal-agent.state.pos)/self.cfg.world_size if self.cfg.escape_mode=="extraction" else torch.zeros_like(agent.state.pos)
        return torch.cat([agent.state.pos/(self.cfg.world_size/2),agent.state.vel,goal,
                          (1-self.steps/self.cfg.horizon)[:,None],(self.hold/self.cfg.hold_steps)[:,None],role,identity,
                          self.slots(i,enemies),self.slots(i,friends),agent.sensors[0].measure()/self.cfg.visibility],dim=-1)

    def state(self):
        return torch.cat([self.positions().flatten(1)/(self.cfg.world_size/2),self.velocities().flatten(1),
                          self.goal/self.cfg.world_size,(self.steps/self.cfg.horizon)[:,None],
                          (self.hold/self.cfg.hold_steps)[:,None]],1)

    def info(self, agent):
        runner_win = runner_wins(self.cfg, self.outcome)
        win = runner_win if agent is self.world.agents[0] else ~runner_win
        return dict(outcome=self.outcome, win=win&(self.outcome!=0), steps=self.steps,
                    separation=self.separation(), collisions=self.collisions)


def make_env(task, seeds):
    cfg = asdict(task) if isinstance(task,Task) else task
    return vmas.make_env(Scenario(),num_envs=len(seeds),device="cpu",continuous_actions=True,
                         task=cfg,episode_seeds=list(seeds),seed=0,terminated_truncated=False)


def observations(env):
    return torch.stack([env.scenario.observation(a) for a in env.agents],1).numpy()


def step_actions(env, indices):
    indices = np.asarray(indices)
    if indices.shape != (env.num_envs,len(env.agents)) or not np.issubdtype(indices.dtype,np.integer):
        raise ValueError("Actions must be integer indices, one per environment and agent")
    if (indices<0).any() or (indices>=len(ACTIONS)).any():
        raise ValueError("Action outside 0..16")
    return env.step([torch.from_numpy(ACTIONS[indices[:,i]].copy()) for i in range(len(env.agents))])

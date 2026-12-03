"""Paired batched rollouts and passive event/behavior measurements."""
from collections import defaultdict
from dataclasses import asdict
import math
import time

import numpy as np
import torch

from vmas_suite.environment import DESCRIPTORS, make_env, observations, runner_wins, step_actions
from vmas_suite.policies import checked_action, load_policy, public_config
from vmas_suite.storage import digest, rng_state, restore_rng, seed_all


class PolicyFailure(RuntimeError):
    def __init__(self, role, name, error):
        self.role = role
        self.policy_name = name
        super().__init__(f"{role} policy {name}: {type(error).__name__}: {error}")


def play_batch(task, fixtures):
    saved_rng = rng_state()
    start = time.monotonic()
    cpu_start = time.process_time()
    env = make_env(task,[f["seed"] for f in fixtures])
    s = env.scenario
    configs = [public_config(task,"runner" if i==0 else "pursuer",max(0,i-1)) for i in range(len(env.agents))]
    policies = []
    for f in fixtures:
        seed_all(f["seed"])
        team=[]
        for i in range(len(env.agents)):
            role="runner" if i==0 else "pursuer"
            try:team.append(load_policy(f[role]))
            except Exception as exc:
                restore_rng(saved_rng)
                raise PolicyFailure(role,f[role]["name"],exc) from exc
        policies.append(team)
    initial_hashes = [digest(dict(state=s.state()[i].tolist(),
                                 obstacles=s.obstacle_positions,task=asdict(task)))
                      for i in range(len(fixtures))]
    traces = [[defaultdict(list),defaultdict(list)] for _ in fixtures]
    previous_vel = None
    nearest_history = [[] for _ in fixtures]
    contact_frames=np.zeros(len(fixtures),dtype=int)
    closest=np.full(len(fixtures),np.inf)
    interrupted=[defaultdict(int) for _ in fixtures]
    samples=[[] for _ in fixtures]
    try:
        for step in range(task.horizon):
            obs = observations(env)
            active = (s.outcome==0).numpy().copy()
            indices = np.zeros((len(fixtures),len(env.agents)),dtype=np.int64)
            pos,vel = s.positions().numpy(),s.velocities().numpy()
            for e,f in enumerate(fixtures):
                if not active[e]:continue
                gap=float(np.linalg.norm(pos[e,1:]-pos[e,:1],axis=-1).min())
                closest[e]=min(closest[e],gap)
                contact_frames[e]+=int(gap<=task.visibility)
                if step%25==0:
                    samples[e].append(dict(step=step,runner=pos[e,0].tolist(),
                                           nearest_separation=gap,hold=int(s.hold[e])))
                for i,policy in enumerate(policies[e]):
                    role = configs[i]["role"]
                    try:
                        indices[e,i] = checked_action(policy,obs[e,i],step,configs[i])
                    except Exception as exc:
                        raise PolicyFailure(role,f[role]["name"],exc) from exc
                nearest_history[e].append(int(np.linalg.norm(pos[e,1:]-pos[e,:1],axis=-1).argmin()))
                for side,mask in enumerate(([0],list(range(1,len(env.agents))))):
                    p,v = pos[e,mask],vel[e,mask]
                    t = traces[e][side]
                    t["route_side"].append(float(np.clip(.5+p[:,1].mean()/task.world_size,0,1)))
                    t["idle_fraction"].append(float((np.linalg.norm(v,axis=-1)<.08).mean()))
                    diff = p[:,None]-p[None,:]
                    t["formation_width"].append(float(np.clip(np.linalg.norm(diff,axis=-1).mean()/task.world_size,0,1)))
                    if previous_vel is not None:
                        old = previous_vel[e,mask]
                        good = (np.linalg.norm(v,axis=-1)>.08)&(np.linalg.norm(old,axis=-1)>.08)
                        if good.any():
                            cos = np.sum(v[good]*old[good],axis=-1)/(np.linalg.norm(v[good],axis=-1)*np.linalg.norm(old[good],axis=-1))
                            t["turning"].extend((np.arccos(np.clip(cos,-1,1))/np.pi).tolist())
                    enemies = pos[e,1:] if side==0 else pos[e,:1]
                    rel = enemies[None,:,:]-p[:,None,:]
                    distance = np.linalg.norm(rel,axis=-1)
                    near = distance.argmin(-1)
                    toward = rel[np.arange(len(p)),near]
                    d = distance[np.arange(len(p)),near]
                    speed = np.linalg.norm(v,axis=-1)
                    good = (d<=task.visibility)&(speed>.08)&(d>1e-6)
                    if good.any():
                        cross = np.abs(v[good,0]*toward[good,1]-v[good,1]*toward[good,0])/(speed[good]*d[good])
                        t["tangential_motion"].extend(cross.tolist())
            previous_vel = vel.copy()
            previous_hold=s.hold.numpy().copy()
            step_actions(env,indices)
            for e in np.flatnonzero((previous_hold>0)&(s.hold.numpy()==0)&active):
                gap=float(s.separation()[e])
                interrupted[e]["unsafe_separation" if gap<task.success_separation else "left_goal"]+=1
            if s.done().all():break
        rows = []
        for e,f in enumerate(fixtures):
            outcome = int(s.outcome[e])
            if not outcome:raise RuntimeError("Rollout ended without a terminal outcome")
            runner_win = runner_wins(task,outcome)
            metrics = {}
            for side,role in enumerate(("runner","pursuer")):
                values = {name:float(np.mean(traces[e][side][name])) if traces[e][side][name] else 0.
                          for name in DESCRIPTORS if name!="role_rotation"}
                counts = np.bincount(nearest_history[e],minlength=task.n_pursuers).astype(float)
                probs = counts[counts>0]/max(1,counts.sum())
                values["role_rotation"] = float(-np.sum(probs*np.log(probs))/math.log(task.n_pursuers)) if role=="pursuer" and task.n_pursuers>1 else 0.
                metrics[role] = dict(win=bool(runner_win if side==0 else not runner_win),descriptors=values,
                                     descriptor_samples={k:len(v) for k,v in traces[e][side].items()})
            rows.append(dict(seed=f["seed"],runner=f["runner"]["name"],pursuer=f["pursuer"]["name"],
                             initial_state_hash=initial_hashes[e],outcome=outcome,
                             terminal_event={1:"capture",2:"extraction",3:"timeout"}[outcome],
                             steps=int(s.steps[e]),collisions=float(s.collisions[e]),
                             terminal_separation=float(s.separation()[e]),hold_steps=int(s.hold[e]),
                             closest_separation=float(min(closest[e],float(s.separation()[e]))),
                             visible_contact_fraction=float(contact_frames[e]/max(1,int(s.steps[e]))),
                             hold_interruptions=dict(interrupted[e]),trajectory_samples=samples[e],
                             roles=metrics))
        return rows,dict(games=len(rows),team_env_steps=sum(r["steps"] for r in rows),
                         simulator_batch_steps=step+1,seconds=time.monotonic()-start,
                         cpu_seconds=time.process_time()-cpu_start)
    except PolicyFailure as exc:
        exc.cost=dict(games_started=len(fixtures),games=int((s.outcome!=0).sum()),
                      team_env_steps=int(s.steps.sum()),simulator_batch_steps=int(s.steps.max()),
                      seconds=time.monotonic()-start,cpu_seconds=time.process_time()-cpu_start)
        raise
    finally:
        restore_rng(saved_rng)


def fixtures_for(candidate, opponents, seeds):
    role = candidate["role"]
    other = "pursuer" if role=="runner" else "runner"
    if any(o["role"]!=other for o in opponents):raise ValueError("Wrong-role opponent")
    return [dict(seed=seed,**{role:candidate,other:opponent}) for opponent in opponents for seed in seeds]


def aggregate(rows, role, horizon):
    opponents = defaultdict(list)
    for r in rows:opponents[r["pursuer" if role=="runner" else "runner"]].append(float(r["roles"][role]["win"]))
    wins = [float(r["roles"][role]["win"]) for r in rows]
    speed = [float(r["roles"][role]["win"])*(1-(r["steps"]-1)/horizon) for r in rows]
    rate = float(np.mean(wins))
    worst = min(float(np.mean(v)) for v in opponents.values())
    return dict(combined_score=10000*rate+10*worst+float(np.mean(speed)),win_rate=rate,
                worst_opponent_win_rate=worst,mean_win_speed=float(np.mean(speed)),
                capture_rate=float(np.mean([r["outcome"]==1 for r in rows])),
                escape_rate=float(np.mean([r["outcome"]==2 for r in rows])),
                timeout_rate=float(np.mean([r["outcome"]==3 for r in rows])),
                mean_terminal_step=float(np.mean([r["steps"] for r in rows])),
                games=len(rows),mean_collisions=float(np.mean([r["collisions"] for r in rows])))

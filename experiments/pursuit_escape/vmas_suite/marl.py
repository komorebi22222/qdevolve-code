"""VMAS sampling adapter around the unchanged four native MARL learners."""
from dataclasses import asdict
from pathlib import Path
import os
import time

import cloudpickle
import numpy as np
import torch

from skydiscover.marl.algorithms import (
    PPOHyperparameters,PPOTrainer,PPORollout,
    ValueDecompositionHyperparameters,ValueDecompositionTrainer,
)
from skydiscover.marl.models import MLPPolicy
from vmas_suite import VERSION
from vmas_suite.protocol import validation_scenes
from vmas_suite.environment import OBS_DIM,make_env,observations,step_actions,task_config
from vmas_suite.policies import RulePolicy,checked_action,public_config
from vmas_suite.storage import append,atomic,file_hash,read,rng_state,restore_rng,runtime_versions,seed_all


class VectorRollout:
    def __init__(self,batch_size,n_agents):
        self.parts=[PPORollout(n_agents) for _ in range(batch_size)]

    def arrays(self,gamma,gae_lambda):
        # GAE is computed independently along each environment's time axis.
        arrays=[p.arrays(gamma,gae_lambda) for p in self.parts]
        return {k:np.concatenate([a[k] for a in arrays],axis=0) for k in arrays[0]}


class TrainingEnv:
    def __init__(self,task,role,seed,batch_size):
        self.task,self.role,self.batch_size=task,role,batch_size
        self.rng=np.random.default_rng(seed)
        self.env=make_env(task,self.rng.integers(1000,1100,size=batch_size).tolist())
        self.own=[0] if role=="runner" else list(range(1,task.n_pursuers+1))
        self.other=list(range(1,task.n_pursuers+1)) if role=="runner" else [0]
        self.opponent_role="pursuer" if role=="runner" else "runner"
        self.policies=[]
        self.episode_rewards=np.zeros(batch_size)
        self.episodes=0
        for b in range(batch_size):self.policies.append(self.new_opponents())
        self.obs=observations(self.env)

    def new_opponents(self):
        style=int(self.rng.integers(4))
        return [RulePolicy(style) for _ in self.other]

    def inputs(self):
        return self.obs[:,self.own].copy(),self.env.scenario.state().numpy().copy()

    def step(self,actions):
        full=np.zeros((self.batch_size,self.task.n_pursuers+1),dtype=np.int64)
        full[:,self.own]=actions
        for b in range(self.batch_size):
            for policy,i in zip(self.policies[b],self.other):
                full[b,i]=checked_action(policy,self.obs[b,i],int(self.env.scenario.steps[b]),
                            public_config(self.task,self.opponent_role,max(0,i-1)))
        obs,rewards,dones,infos=step_actions(self.env,full)
        self.obs=np.stack([o.numpy() for o in obs],axis=1)
        next_obs,next_state=self.inputs()
        reward=rewards[self.own[0]].numpy().copy()
        done=dones.numpy().copy()
        self.episode_rewards+=reward
        completed=[]
        for b in np.flatnonzero(done):
            completed.append(dict(win=bool(infos[self.own[0]]["win"][b]),
                                  reward=float(self.episode_rewards[b]),steps=int(self.env.scenario.steps[b]),
                                  seed=self.env.scenario.seeds[b]))
            self.env.scenario.seeds[b]=int(self.rng.integers(1000,1100))
            self.env.reset_at(int(b))
            self.policies[b]=self.new_opponents()
            self.episode_rewards[b]=0
            self.episodes+=1
        if done.any():self.obs=observations(self.env)
        return next_obs,next_state,reward,done,completed


def create_trainer(algorithm,task,role,device,seed,smoke=False):
    params=dict(algorithm=algorithm,n_agents=1 if role=="runner" else task.n_pursuers,
                observation_dim=OBS_DIM,state_dim=(task.n_pursuers+1)*4+4,action_dim=17,device=device)
    if not smoke:
        from vmas_suite.parameters import parameters
        hp=parameters(algorithm,role)
        if algorithm in ("ippo","mappo"):
            return PPOTrainer(**params,hyperparameters=hp)
        return ValueDecompositionTrainer(**params,hyperparameters=hp,seed=seed)
    if algorithm in ("ippo","mappo"):
        hp=PPOHyperparameters(update_epochs=2 if smoke else 10,minibatch_size=256 if smoke else 512)
        return PPOTrainer(**params,hyperparameters=hp)
    hp=ValueDecompositionHyperparameters(learning_starts=32 if smoke else 5000,
          batch_size=32 if smoke else 256,replay_capacity=1024 if smoke else 100000)
    return ValueDecompositionTrainer(**params,hyperparameters=hp,seed=seed)


@torch.no_grad()
def value_actions(trainer,obs):
    greedy=trainer.actor(torch.as_tensor(obs,device=trainer.device)).argmax(-1).cpu().numpy()
    explore=trainer.rng.random(greedy.shape)<trainer.epsilon()
    return np.where(explore,trainer.rng.integers(0,17,size=greedy.shape),greedy).astype(np.int64)


def atomic_torch(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+".tmp")
    torch.save(payload,temporary)
    os.replace(temporary,path)


def export(trainer,path,role,steps):
    atomic_torch(path,dict(actor={k:v.detach().cpu() for k,v in trainer.actor.state_dict().items()},
                           observation_dim=OBS_DIM,action_dim=17,hidden_sizes=trainer.hp.hidden_sizes,
                           activation=trainer.hp.activation,algorithm=trainer.algorithm,role=role,steps=steps))
    return dict(kind="marl",program=str(Path(path).resolve()),sha256=file_hash(path),
                name=f"{trainer.algorithm}_{role}_{steps}",role=role)


class NeuralPolicy:
    def __init__(self,spec):
        data=torch.load(spec["program"],map_location="cpu",weights_only=False)
        self.actor=MLPPolicy(data["observation_dim"],data["action_dim"],tuple(data["hidden_sizes"]),data["activation"])
        self.actor.load_state_dict(data["actor"])
        self.actor.eval()

    @torch.no_grad()
    def act(self,observation,step,config):
        return int(self.actor(torch.as_tensor(observation,dtype=torch.float32)).argmax())


def save_training(trainer,adapter,path,steps,source):
    payload=dict(trainer=trainer.training_state(),env=cloudpickle.dumps(adapter),
                 rng=rng_state(),steps=steps,source_hash=source)
    if trainer.device.type=="cuda":payload["cuda_rng"]=torch.cuda.get_rng_state(trainer.device)
    if isinstance(trainer,ValueDecompositionTrainer):
        replay=trainer.replay
        payload["trainer_rng"]=trainer.rng.bit_generator.state
        payload["replay"]=dict(position=replay.position,size=replay.size,rng=replay.rng.bit_generator.state,
               arrays={k:getattr(replay,k)[:replay.size].copy() for k in
                       ("observations","states","actions","rewards","next_observations","next_states","dones")})
    atomic_torch(path,payload)


def load_training(trainer,path,source):
    payload=torch.load(path,map_location="cpu",weights_only=False)
    if payload["source_hash"]!=source:raise RuntimeError("MARL source fingerprint mismatch")
    trainer.load_training_state(payload["trainer"])
    restore_rng(payload["rng"])
    if "cuda_rng" in payload:torch.cuda.set_rng_state(payload["cuda_rng"],trainer.device)
    if "replay" in payload:
        saved=payload["replay"];replay=trainer.replay
        replay.size,replay.position=saved["size"],saved["position"]
        replay.rng.bit_generator.state=saved["rng"]
        trainer.rng.bit_generator.state=payload["trainer_rng"]
        for k,v in saved["arrays"].items():getattr(replay,k)[:replay.size]=v
    return cloudpickle.loads(payload["env"]),payload["steps"]


def train_role(algorithm,task,role,seed,output,source,steps,batch_size,device,smoke=False):
    from vmas_suite.experiments import validate
    directory=Path(output)/role;directory.mkdir(parents=True,exist_ok=True)
    if read(directory/"complete.json",{}).get("steps",0)>=steps:return
    seed_all(seed)
    trainer=create_trainer(algorithm,task,role,device,seed,smoke)
    adapter=TrainingEnv(task,role,seed,batch_size)
    # VMAS seeds torch in make_env; restore the independent learner seed afterwards.
    seed_all(seed)
    current=0
    checkpoint=directory/"training_last.pt"
    if checkpoint.exists():adapter,current=load_training(trainer,checkpoint,source)
    atomic(directory/"config.json",dict(algorithm=algorithm,task=asdict(task),role=role,seed=seed,
           batch_size=batch_size,steps=steps,hyperparameters=asdict(trainer.hp),source_hash=source,device=device))
    milestones=sorted(set([min(500000,steps),min(1000000,steps),steps]))
    if current in milestones and not (directory/"validations"/f"step_{current}.json").exists():
        spec=export(trainer,directory/"actors"/f"step_{current}.pt",role,current)
        validate(spec,task,directory,f"step_{current}",seeds=[2000] if smoke else validation_scenes())
    started=time.monotonic();start_step=current;updates=[];episode_log=[]
    ppo=isinstance(trainer,PPOTrainer)
    while current<steps:
        boundary=min([x for x in milestones if x>current]+[((current//100000)+1)*100000,steps])
        rollout=VectorRollout(batch_size,trainer.n_agents) if ppo else None
        horizon=min(128 if not smoke else 8,max(1,(boundary-current+batch_size-1)//batch_size))
        for _ in range(horizon):
            obs,state=adapter.inputs()
            if ppo:actions,log_probs,values=trainer.act(obs,state)
            else:actions=value_actions(trainer,obs)
            next_obs,next_state,rewards,dones,completed=adapter.step(actions)
            episode_log.extend(completed)
            if ppo:
                next_values=trainer.values(next_obs,next_state)
                for b,part in enumerate(rollout.parts):
                    part.add(observations=obs[b],state=state[b],actions=actions[b],log_probs=log_probs[b],
                             reward=rewards[b],done=dones[b],values=values[b],next_values=next_values[b])
            else:
                # Keep the native one-update-per-four-team-transitions schedule.
                for b in range(batch_size):
                    trainer.observe(observations=obs[b],state=state[b],actions=actions[b],reward=rewards[b],
                                    next_observations=next_obs[b],next_state=next_state[b],done=dones[b])
                    if trainer.ready_to_update():updates.append(trainer.update())
            current+=batch_size
        if ppo:updates.append(trainer.update(rollout))
        row=dict(steps=current,team_env_steps=current,agent_steps=current*trainer.n_agents,
                 update_count=trainer.update_count,episodes=adapter.episodes,
                 steps_per_second=(current-start_step)/max(1e-6,time.monotonic()-started),
                 recent_win_rate=float(np.mean([e["win"] for e in episode_log[-100:]])) if episode_log else None,
                 last_update=updates[-1] if updates else None)
        if not updates or not all(np.isfinite(v) for v in updates[-1].values()):
            if updates:raise RuntimeError("Non-finite learner update")
        atomic(directory/"status.json",row)
        append(directory/"progress.jsonl",row)
        print(f"{algorithm} {role}: {current}/{steps} team steps; "
              f"updates={trainer.update_count}; episodes={adapter.episodes}; "
              f"speed={row['steps_per_second']:.1f}/s; win={row['recent_win_rate']}",flush=True)
        episode_log=episode_log[-100:];updates=updates[-1:]
        if current>=boundary:
            save_training(trainer,adapter,checkpoint,current,source)
            if boundary in milestones:
                spec=export(trainer,directory/"actors"/f"step_{current}.pt",role,current)
                validate(spec,task,directory,f"step_{current}",seeds=[2000] if smoke else validation_scenes())
    candidates=[read(p) for p in (directory/"validations").glob("step_*.json")]
    best=max(candidates,key=lambda p:(p["metrics"]["win_rate"],p["metrics"]["worst_opponent_win_rate"],p["metrics"]["mean_win_speed"]))
    atomic(directory/"selected.json",dict(**best,selection="fixed validation rules and declared validation scenes"))
    atomic(directory/"complete.json",dict(steps=current,updates=trainer.update_count))


def train_pair(algorithm,task_name,seed,output,source,steps=5000000,batch_size=32,device="cpu",smoke=False,extend=False):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    task=task_config(task_name)
    manifest=dict(version=VERSION,method=algorithm,task=asdict(task),seed=seed,source_hash=source,steps=steps,
                  batch_size=batch_size,device=device,smoke=smoke,validation_scene_seeds=validation_scenes(),runtime=runtime_versions())
    existing=read(output/"manifest.json")
    if existing and existing!=manifest:
        expected=dict(existing,steps=5000000)
        if not (extend and existing["steps"]==2000000 and manifest==expected):
            raise RuntimeError("MARL manifest changed")
        atomic(output/"primary_2m_manifest.json",existing)
        for role in ("runner","pursuer"):
            atomic(output/role/"selected_2m.json",read(output/role/"selected.json"))
    atomic(output/"manifest.json",manifest)
    for role in ("runner","pursuer"):
        train_role(algorithm,task,role,seed,output,source,steps,batch_size,device,smoke)
    atomic(output/"complete.json",dict(manifest=manifest,finished=time.time()))

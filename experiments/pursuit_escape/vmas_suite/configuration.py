from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import os
import yaml

from vmas_suite import ROOT, VERSION
from vmas_suite.environment import DESCRIPTORS, task_config

OBJECTIVES = ["win_rate","worst_opponent_win_rate","mean_win_speed"]
STYLES = [
    "Use persistent left-side routes and explicit obstacle avoidance.",
    "Use persistent right-side routes and explicit obstacle avoidance.",
    "Prefer direct motion and low turning; predict visible opponent motion.",
    "Use tangential approaches around threats instead of direct radial movement.",
    "Alternate short motion bursts and deliberate observation pauses.",
    "Use smooth continuous turns and retain the last visible opponent location.",
    "Switch direction reactively based on nearest visible threat and obstacle rays.",
    "Use time and agent identity to create staggered search or interception routes.",
    "Choose stable waypoints with separate search and contact phases.",
    "Use a compact local response with strong damping near the objective.",
    "Maintain separation from visible teammates while exploring distinct lanes.",
    "Use aggressive interception or goal progress with a separate close-contact evasion rule.",
]


def prompt(task,role):
    outcome = (f"The runner wins by surviving {task.horizon} steps; pursuers win by capture. There is no extraction goal."
               if task.escape_mode == "survival" else
               f"The runner wins by staying within {task.extraction_radius} of the extraction goal AND at least "
               f"{task.success_separation} from every pursuer for {task.hold_steps} consecutive steps. "
               f"Pursuers win by capture or by timeout at {task.horizon} steps.")
    return f"""Optimize a {role} policy in the versioned VMAS {task.name} task.
Implement class Policy with __init__(self) and act(self, observation, step, config)->int.
Each agent gets a NEW separate module and Policy instance each episode. Only its own
122-dimensional local observation is supplied. No access to other agents' observations,
environment objects, RNG seeds, opponent files, files or network. numpy and math are available.
Use deterministic logic. Only math and numpy imports are allowed; no I/O, random,
reflection, dynamic code execution or access to private/dunder attributes.
Actions are 0 (idle), 1..8 (magnitude .5 at angles k*pi/4), 9..16 (magnitude 1 at angles k*pi/4).
Return a Python or numpy integer, not a continuous vector. These are forces in VMAS,
not velocities: motion has inertia and a speed cap of 1. All agents have radius .1.
Physical world bounds are [-2.5,2.5]^2, with HARD walls, not an OOB failure condition.
There is one runner and {task.n_pursuers} pursuers. Any pursuer within .30 of the runner
captures it, checked at physics substeps. Capture takes priority over extraction.
{outcome}
Both roles execute in this same game. No draws are possible under this protocol.
Neither role can see opponents beyond radius {task.visibility}; rule opponents use the same observations.
Observation layout (all dimensions are fixed):
0:2 self position /2.5; 2:4 self velocity; 4:6 extraction goal relative position /5
(zero in survival mode); 6 remaining horizon fraction; 7 runner hold fraction (zero in survival mode);
8 role bit (runner=0,pursuer=1); 9 normalized own agent identity.
10:60 ten opponent slots, each [relative x/5,y/5,relative vx/2,vy/2,valid].
60:110 ten teammate slots with the same layout (excluding self).
Slots are nearest-first; invalid slots are all zero. Opponent identity is not provided.
110:122 obstacle lidar distance /{task.visibility}, directions k*pi/6.
Public config has task, role, agent_id, team_size, horizon, world_size, visibility,
catch_radius, action_count, escape_mode. No hidden physical state is in config.
Quality maximizes win_rate, then worst_opponent_win_rate, then mean_win_speed.
Success/capture/timeout are mutually exclusive; dense shaping is not a win.
Use only the supplied evidence to explain failures. Preserve the interface and finite valid actions.
"""


def configuration(method,task_name,role,seed,run_dir,schedule_path,source,*,total=100,pilot=30,smoke=False):
    reference=ROOT/"references"/("ada.yaml" if method=="ada" else "adaptive_qwen.yaml")
    native=yaml.safe_load(reference.read_text())
    raw={k:deepcopy(native[k]) for k in ("language","diff_based_generation","max_solution_length","llm","search","evaluator")}
    task=task_config(task_name)
    raw.update(max_iterations=total,checkpoint_interval=10,monitor={"enabled":False},
               prompt={"system_message":prompt(task,role)})
    raw["search"]["database"]["random_seed"]=seed
    llm=raw["llm"]
    api_base=os.environ.get("PURSUIT_API_BASE","http://127.0.0.1:8001/v1")
    llm.update(temperature=.7,top_p=.95,api_base=api_base,api_key=os.environ.get("QDEVOLVE_API_KEY","local-vllm"),
               models=[dict(name="qwen3.6-27b",weight=1.,api_base=api_base,api_key=os.environ.get("QDEVOLVE_API_KEY","local-vllm"))])
    llm.setdefault("extra_body",{})["seed"]=seed
    llm["request_metrics"]=dict(path=str(Path(run_dir)/"llm_requests.jsonl"),reasoning_start_token_id=248068,reasoning_end_token_id=248069)
    if method=="ada":
        llm["extra_body"]={"chat_template_kwargs":{"enable_thinking":True},"return_token_ids":True,"seed":seed}
    else:
        db=raw["search"]["database"]
        candidates=list(DESCRIPTORS if role=="pursuer" else DESCRIPTORS[:4])
        db.update(behavior_descriptor_space=VERSION,behavior_descriptor_names=candidates[:2],
                  behavior_descriptor_ranges={n:[0.,1.] for n in candidates},
                  behavior_descriptor_bins=3,behavior_descriptor_pilot_size=pilot+1,
                  adaptive_descriptor_pilot_max_size=pilot+1,adaptive_descriptor_candidates=candidates,
                  adaptive_descriptor_fallback=candidates[:2],adaptive_descriptor_families={n:n for n in candidates},
                  adaptive_descriptor_quality_metrics=OBJECTIVES,adaptive_pilot_style_prompts=STYLES,
                  quality_objectives=OBJECTIVES,behavior_descriptor_pilot_seed_program_paths=[],
                  behavior_descriptor_pilot_targets=[],behavior_descriptor_pilot_target_ranges=[])
    if smoke:
        raw["diff_based_generation"]=False
        raw["checkpoint_interval"]=1
    if method!="ada":
        raw["evaluator"]["timeout"]=300
        raw["evaluator"]["max_retries"]=1
    raw["vmas_task"]=dict(task=asdict(task),role=role,run_dir=str(run_dir),schedule_path=str(schedule_path),
                          source_hash=source,descriptors=method!="ada",probe_seeds=[1700,1701],
                          pilot=pilot if method!="ada" else 0,smoke=smoke)
    return raw

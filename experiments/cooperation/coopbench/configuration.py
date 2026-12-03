"""Common experiment settings; only the search mechanism varies."""
from copy import deepcopy
from dataclasses import asdict
import json
import os
import yaml

from coopbench import ROOT, VERSION
from coopbench.spec import DESCRIPTORS, SPLITS, Settings, public_config

METHODS = ("ada", "qd", "hqd", "adaptive_hqd")
DEFAULT_METHODS = ("qd", "adaptive_hqd")
DEFAULT_TOTAL = 100
DEFAULT_PILOT = 30
SEARCH_TYPES = dict(ada="adaevolve", qd="multiagent_qd", hqd="hqd", adaptive_hqd="adaptive_hqd")
OBJECTIVES = ["success_count", "worst_quality_bin", "mean_quality_bin", "safety_bin"]
STYLES = ["Use stable agent roles and separated assigned lanes.",
          "Use a compact moving formation with explicit separation forces.",
          "Use a wide formation with distributed spatial responsibility.",
          "Use sequential activation and time-staggered movements.",
          "Use synchronized motion with strong velocity alignment.",
          "Use clockwise tangential motion during approach, then settle.",
          "Use counterclockwise approaches with smooth damping.",
          "Use staged waypoints and explicit approach/settling transitions.",
          "Use reactive local neighbor interactions and obstacle clearance.",
          "Use heterogeneous agent speeds and explicit waiting/yielding.",
          "Use smooth continuous low-turn motion and strong terminal braking.",
          "Use systematic area partitioning with deterministic role rotation."]

TASK_RULES = {
    "aggregation": "d_maxmin=max nearest-other-agent distance <1; additionally one connected component at radius1 and spatial variance<1.",
    "flocking": "Spatial variance<1 and centroid-vs-beacon DTW<500. Also mean beacon distance<1, alignment>.8, mean speed>.15, mean velocity error<.3, connected team. DTW is unnormalized Euclidean cost over all physical steps, including reset.",
    "shaping": "Ten labeled vertices form the public square perimeter. Mean Euclidean rigid Procrustes error<.1, center distance from origin<.2. Rotation/translation fitting allowed, scaling/reflection/permutation prohibited.",
    "encircling": "Mean absolute radial error from beacon at radius1 <.1 AND maximum angular gap <1.8*(2*pi/10).",
    "crossing": "All robots finish within .2 of their public assigned targets on the other side. Barrier x in [-.075,.075], opening |y|<.45. Each robot must actually cross through the opening; no contacts anywhere in the episode.",
    "coverage": "Fraction of 12x12 cell centers within .92 of any robot >.8 AND nearest-neighbor distance variance<.1. Coverage is instantaneous, not accumulated.",
    "exploration": "Visit every center of the 12x12 grid in [-2.5,2.5]^2, within radius .32, at least once. Visits accumulate from reset. The visited bitmap is private to the evaluator: maintain policy memory if useful.",
    "pursuing": "Cooperatively follow the moving beacon: mean distance<1, maximum nearest-neighbor distance<1, and one connected team. There is no adversary or capture objective.",
    "bridging": "Ten labeled robots form the public line from (-1.8,0) to (1.8,0): Procrustes error<.1, anchored mean error<.1, endpoint error<.15 and consecutive gaps<.55. A translated or rotated bridge is insufficient.",
    "clustering": "Classes are agents0..4 and5..9. Every robot must be within .5 of its own center (-1,0) or (1,0), respectively, and nearer its own center than the other. Classes/centers are public and fixed.",
}


def prompt(settings):
    return f"""Optimize a cooperative team controller for {settings.task}.
Return a complete Python file defining compute_velocities(observation, step_idx, config).
Input is a numpy matrix of shape(10,61), in stable agent-ID row order. The centralized
controller receives all ten rows; all compared algorithms have exactly the same information.
0:2 = own position relative to the task beacon, in meters.
2:4 = own velocity minus beacon velocity, in meters/second.
4:49 = nine nearest-first teammate slots, each [relative x,y,relative vx,vy,valid].
Only teammates within {settings.visibility} are visible in a row; invalid slots are all zero.
49:61 = obstacle lidar in meters, directions k*pi/6, max range {settings.visibility}.
The beacon is at origin except in flocking/pursuing, where it moves on a radius1.2 circle
at angular speed .25rad/s. Its initial phase is hidden and randomized. No extra target slot.
Return finite numpy actions of shape(10,2). These are forces, NOT velocities. Each action
is norm-clipped to1; dt=.1, five substeps, drag=.1, max speed1, radius .06, hard walls at +/-2.5.
Only deterministic numpy and math are allowed. No file/network/environment access, RNG,
reflection or hidden state. A fresh module is loaded every episode; module memory can
persist within that episode. Never assume or infer train/test seed IDs.
Task rules: {TASK_RULES[settings.task]}
Success must hold for the FINAL {settings.hold_steps} consecutive steps without contacts.
Crossing additionally requires an entirely contact-free episode. Horizon={settings.horizon}.
The same eight fixed randomized training scenes score every candidate in every method.
Maximize success count, then worst quality bin, mean quality bin, safety bin. All quality
bins have precision .01. Dense quality does not count as a success. Validation/test are hidden.
Public config (same for all methods; no hidden physics state or episode seed):
{json.dumps(public_config(settings), sort_keys=True)}
Use measured per-scene feedback. State a testable change; do not invent a cause for failure.
"""


def configuration(method, model, seed, output, source, *, task, total=DEFAULT_TOTAL, pilot=DEFAULT_PILOT, smoke=False,
                  api_base="http://127.0.0.1:8001/v1", allow_no_pilot=False):
    if method not in METHODS or model not in {"oss", "qwen"}:
        raise ValueError("Unknown method or model")
    if seed < 0 or total < 1:
        raise ValueError("Invalid seed or total budget")
    if method in {"hqd", "adaptive_hqd"} and not (2 <= pilot < total or (allow_no_pilot and pilot == 0)):
        raise ValueError("Hierarchical methods need at least two exploration slots and a formal slot")
    settings = Settings(task, horizon=20, hold_steps=5) if smoke else Settings(task)
    ada = yaml.safe_load((ROOT / "references/ada_native.yaml").read_text())
    native = yaml.safe_load((ROOT / "references/adaptive_native.yaml").read_text())
    db = deepcopy(ada["search"]["database"] if method == "ada" else native["search"]["database"])
    db.update(random_seed=seed, population_size=40, num_islands=3, archive_size=100)
    if method != "ada":
        db.update(behavior_descriptor_space=VERSION, behavior_descriptor_names=list(DESCRIPTORS[:2]),
                  behavior_descriptor_ranges={name: [0., 1.] for name in DESCRIPTORS},
                  behavior_descriptor_partition="fixed", behavior_descriptor_bins=3,
                  behavior_descriptor_pilot_seed_program_paths=[], behavior_descriptor_pilot_targets=[],
                  behavior_descriptor_pilot_target_ranges=[], exclude_pilot_from_search_budget=False,
                  quality_objectives=OBJECTIVES, hqd_exploration_min_iterations=pilot,
                  hqd_exploration_max_iterations=pilot,
                  adaptive_descriptor_candidates=list(DESCRIPTORS), adaptive_descriptor_fallback=list(DESCRIPTORS[:2]),
                  adaptive_descriptor_families={name: name for name in DESCRIPTORS},
                  adaptive_descriptor_quality_metrics=OBJECTIVES,
                  adaptive_pilot_style_prompts=STYLES,
                  behavior_descriptor_pilot_size=pilot + 1, adaptive_descriptor_pilot_max_size=pilot + 1,
                  adaptive_descriptor_start_refinement_when_covered=False)
        if method == "adaptive_hqd":
            db["behavior_descriptor_partition"] = "pilot_quantile"
    llm = deepcopy(native["llm"])
    llm.update(api_base=api_base, api_key=os.environ.get("QDEVOLVE_API_KEY", "local-vllm"), max_tokens=16000, timeout=1800,
               retries=0, temperature=.7, top_p=.95)
    llm["models"] = [dict(name="gpt_oss" if model == "oss" else "qwen3.6-27b",
                          weight=1., api_base=api_base, api_key=os.environ.get("QDEVOLVE_API_KEY", "local-vllm"))]
    llm["request_metrics"] = {"path": str(output / "llm_requests.jsonl")}
    if model == "qwen":
        llm["request_metrics"].update(reasoning_start_token_id=248068, reasoning_end_token_id=248069)
        llm["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True}, "return_token_ids": True}
    else:
        llm["extra_body"] = {"return_token_ids": True, "seed": seed}
        llm["reasoning_effort"] = "medium"
    return dict(language="python", diff_based_generation=False, max_iterations=total,
                max_solution_length=20000, checkpoint_interval=1,
                checkpoint_pilot_every_candidate=True,
                max_parallel_iterations=1, monitor={"enabled": False},
                llm=llm, search=dict(type=SEARCH_TYPES[method], num_context_programs=5, database=db),
                prompt={"system_message": prompt(settings)},
                evaluator=dict(timeout=660, max_retries=0, cascade_evaluation=False),
                coopbench=dict(settings=asdict(settings), train_seeds=list(SPLITS["train"][:1] if smoke else SPLITS["train"]),
                               source_hash=source, output=str(output), total=total,
                               pilot=pilot if method in {"hqd", "adaptive_hqd"} else 0,
                               method=method, smoke=smoke, timeout=600))

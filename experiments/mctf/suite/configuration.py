"""One AdaptiveHQD baseline, with an explicitly unaligned, preserved Ada arm."""
from copy import deepcopy
import hashlib
import os
from importlib.metadata import version
from pathlib import Path

import yaml

from suite import ROOT
from controlled_coevo.protocol import INITIAL, INITIAL_HASH, reference

LEGACY_METHODS = ("ada", "qd", "hqd", "adaptive_hqd", "coevolve")
from suite.ablation import METHODS as ABLATION_METHODS
METHODS = LEGACY_METHODS + ABLATION_METHODS
MODELS = ("oss", "qwen")
SEARCH_TYPES = dict(ada="adaevolve", qd="multiagent_qd", hqd="hqd",
                    adaptive_hqd="adaptive_hqd", coevolve="adaptive_hqd")
SEARCH_TYPES.update({method: "adaptive_hqd" for method in ABLATION_METHODS})
REFERENCES = ROOT / "suite/references"


def ada_reference():
    return yaml.safe_load((REFERENCES / "ada.yaml").read_text())


def source_hash():
    paths = []
    for name in ("suite", "skydiscover", "controlled_coevo", "league",
                 "benchmarks/multi_agent", "pyquaticus/pyquaticus"):
        paths.extend(p for p in (ROOT / name).rglob("*")
                     if p.is_file() and p.suffix in {".py", ".yaml", ".txt"})
    paths.append(ROOT / "run.sh")
    hasher = hashlib.sha256()
    for path in sorted(paths):
        hasher.update(str(path.relative_to(ROOT)).encode())
        hasher.update(path.read_bytes())
    from controlled_coevo.protocol import digest
    hasher.update(digest(runtime_versions()).encode())
    return hasher.hexdigest()


def runtime_versions():
    return {name: version(name) for name in
            ("numpy", "scipy", "torch", "gymnasium", "pettingzoo", "pygame", "openai", "PyYAML")}


def configuration(method, model, seed, output, *, iterations=None, pilot=None,
                  api_base="http://127.0.0.1:8001/v1", smoke=False, feedback="stable"):
    if method in ABLATION_METHODS:
        from suite.ablation import configure
        return configure(method, model, seed, output, iterations=iterations, pilot=pilot,
                         api_base=api_base, smoke=smoke, feedback=feedback)
    pilot = 30 if pilot is None else pilot
    if method not in METHODS or model not in MODELS:
        raise ValueError("Unknown algorithm or model")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError("Seed must be a nonnegative integer")
    if feedback not in {"stable", "legacy"}:
        raise ValueError("Feedback must be stable or legacy")
    total = 100 if iterations is None else iterations
    if total < 1 or pilot < 2:
        raise ValueError("Positive iterations and pilot >= 2 required")
    if method in {"adaptive_hqd", "coevolve"} and pilot >= total and not smoke:
        raise ValueError("Total budget must leave at least one formal iteration")
    raw = deepcopy(ada_reference() if method == "ada" else reference(model))
    # Paper Appendix B.3: four officials x one training scene, for every method.
    raw["num_eval_episodes"] = 1
    if method == "ada":
        text = raw["prompt"]["system_message"]
        text = text.replace("With num_eval_episodes=2 and sample_size=4, one candidate plays exactly\n  2 x 4 = 8 games: every baseline once at each of seeds 42 and 43.",
                            "With num_eval_episodes=1 and sample_size=4, one candidate plays exactly\n  four games: every baseline once at environment seed 42.")
        raw["prompt"]["system_message"] = text
    if method != "ada":
        from suite.feedback_prompt import DEFAULTS
        raw["qd_feedback"] = dict(DEFAULTS, enabled=feedback == "stable", mode=feedback)
    raw["max_iterations"] = total
    raw["search"]["type"] = SEARCH_TYPES[method]
    db = raw["search"]["database"]
    db["random_seed"] = seed
    llm = raw["llm"]
    key = os.environ.get("OPENAI_API_KEY", "local-vllm")
    llm.update(api_base=api_base, api_key=key)
    llm.update(temperature=0.7, top_p=0.95,
               max_tokens=32000 if method == "ada" else 16000)
    llm["models"] = [{"name": "gpt_oss" if model == "oss" else os.environ.get("QDEVOLVE_MODEL_NAME", "qwen3.6-27b"),
                      "weight": 1.0, "api_base": api_base, "api_key": key}]
    telemetry = deepcopy(llm.get("request_metrics") or {})
    telemetry["path"] = str(Path(output).resolve() / "llm_requests.jsonl")
    if method == "ada" and model == "qwen":
        # Provider adaptation only; Ada's generation limits, retries and timeout stay intact.
        llm["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True},
                             "return_token_ids": True}
        telemetry.update(reasoning_start_token_id=248068, reasoning_end_token_id=248069)
    llm["request_metrics"] = telemetry
    if method in {"qd", "hqd"}:
        calibration = yaml.safe_load((REFERENCES / "qd_calibration.yaml").read_text())
        for key, value in calibration["search"]["database"].items():
            if key.startswith("behavior_descriptor_pilot_"):
                db[key] = deepcopy(value)
        db["behavior_descriptor_space"] = "mctf_posture_rotation_v7"
        db["behavior_descriptor_names"] = ["team_forward_depth", "anchor_role_rotation"]
        db["behavior_descriptor_pilot_seed_program_paths"] = [
            str(ROOT / p) for p in db["behavior_descriptor_pilot_seed_program_paths"]]
        # Calibration is not an LLM generation phase and cannot request extra proposals.
        db["exclude_pilot_from_search_budget"] = True
    elif method in {"adaptive_hqd", "coevolve"}:
        # The original initial policy is extra; reserve exactly `pilot` proposal slots.
        db["behavior_descriptor_pilot_size"] = pilot + 1
        db["adaptive_descriptor_pilot_max_size"] = pilot + 1
    if smoke:
        raw.update(max_iterations=5, checkpoint_interval=1, diff_based_generation=False)
        raw["monitor"] = {"enabled": False}
        raw["pyquaticus_config"]["max_time"] = 4.0
        if method in {"qd", "hqd"}:
            db["behavior_descriptor_pilot_seed_program_paths"] = db[
                "behavior_descriptor_pilot_seed_program_paths"][:2]
            db["behavior_descriptor_pilot_size"] = 3
            db["behavior_descriptor_pilot_seed_max_parallel_evaluations"] = 1
        elif method != "ada":
            db["behavior_descriptor_pilot_size"] = 3
            db["adaptive_descriptor_pilot_max_size"] = 3
    return raw


def protocol(method, config, *, pilot=30, smoke=False):
    if method in ABLATION_METHODS:
        settings = config["mctf_ablation"]
        return dict(group="mctf_qd_single_factor_ablation", total_iterations=config["max_iterations"],
                    pilot_proposal_slots=settings["pilot_proposal_slots"],
                    generation_attempts_per_iteration=3,
                    budget_unit="outer proposal slots, including failures and adaptive pilot",
                    extra_costs="initial evaluation and globally synchronized archive refresh",
                    strictly_equal_tokens_or_simulator_cost=False, initial_hash=INITIAL_HASH,
                    quality=list(config["search"]["database"]["quality_objectives"]),
                    games_per_evaluation=4 * config["num_eval_episodes"],
                    llm_feedback=deepcopy(config["qd_feedback"]),
                    ablation=deepcopy(settings), runtime_versions=runtime_versions())
    return {
        "group": "preserved_ada_reference" if method == "ada" else "adaptive_hqd_aligned",
        "total_iterations": config["max_iterations"],
        "pilot_proposal_slots": (2 if smoke else pilot)
        if method in {"adaptive_hqd", "coevolve"} else 0,
        "generation_attempts_per_iteration": 3,
        "budget_unit": "outer proposal slots, including failures and adaptive pilot",
        "extra_costs": "QD/HQD preset calibration, Ada paradigm calls, Coevolve archive refresh",
        "strictly_equal_tokens_or_simulator_cost": False,
        "initial_hash": INITIAL_HASH,
        "quality": ["combined_score"] if method == "ada" else config["search"]["database"]["quality_objectives"],
        "games_per_evaluation": 4 * config["num_eval_episodes"],
        "llm_feedback": deepcopy(config.get("qd_feedback", {"mode": "ada_native"})),
    }


def flatten(value, prefix=""):
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            result.update(flatten(item, f"{prefix}.{key}" if prefix else key))
        return result
    return {prefix: value}


def differences(left, right):
    a, b = flatten(left), flatten(right)
    return {key: {"left": a.get(key), "right": b.get(key)}
            for key in sorted(a.keys() | b.keys()) if a.get(key) != b.get(key)}

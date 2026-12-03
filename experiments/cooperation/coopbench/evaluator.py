"""One paired seed panel for all methods, with bounded subprocess evaluation."""
from dataclasses import asdict
from pathlib import Path
import multiprocessing as mp
import time
import traceback
import numpy as np

from coopbench import VERSION
from coopbench.environment import CoopEnv
from coopbench.policy import load_policy
from coopbench.spec import DESCRIPTORS, Settings, public_config
from coopbench.storage import append, atomic, digest


def aggregate(episodes):
    if not episodes:
        raise ValueError("Empty evaluation panel")
    success_count = sum(e["success"] for e in episodes)
    quality = [e["mean_quality"] for e in episodes]
    # Finite integer packing exactly preserves the common lexicographic order.
    # Success count > worst quality (1% precision) > mean (1%) > safety (1%).
    worst_bin = int(np.floor(min(quality) * 100 + 1e-8))
    mean_bin = int(np.floor(np.mean(quality) * 100 + 1e-8))
    safety_bin = int(np.floor((1 - np.mean([e["collision_rate"] for e in episodes])) * 100 + 1e-8))
    score = ((success_count * 101 + worst_bin) * 101 + mean_bin) * 101 + safety_bin
    metrics = dict(combined_score=float(score), validity=1, success_count=success_count,
                   success_rate=success_count / len(episodes), raw_success_rate=float(np.mean([e["raw_success"] for e in episodes])),
                   worst_quality=float(min(quality)), mean_quality=float(np.mean(quality)),
                   collision_rate=float(np.mean([e["collision_rate"] for e in episodes])),
                   worst_quality_bin=worst_bin, mean_quality_bin=mean_bin, safety_bin=safety_bin)
    for name in DESCRIPTORS:
        values = [e["descriptors"][name] for e in episodes]
        metrics[name] = float(np.mean(values))
        metrics[name + "_std"] = float(np.std(values))
    return metrics


def evaluate_source(source, settings, seeds):
    started = time.monotonic()
    cpu_started = time.process_time()
    episodes = []
    for seed in seeds:
        policy = load_policy(source)
        env = CoopEnv(settings, seed)
        try:
            for step in range(settings.horizon):
                actions = policy(env.observation.copy(), step, public_config(settings))
                env.step(actions)
            episodes.append(dict(seed=seed, **env.tracker.summary()))
        finally:
            env.close()
    return dict(metrics=aggregate(episodes), episodes=episodes,
                cost=dict(seconds=time.monotonic() - started, cpu_seconds=time.process_time() - cpu_started,
                          episodes=len(episodes), team_env_steps=len(episodes) * settings.horizon,
                          agent_steps=len(episodes) * settings.horizon * settings.n_agents))


def worker(pipe, source, settings, seeds):
    import torch
    torch.set_num_threads(1)
    started = time.monotonic()
    try:
        pipe.send(evaluate_source(source, Settings(**settings), seeds))
    except BaseException as exc:
        pipe.send(dict(metrics=dict(combined_score=-1., validity=0, error=f"{type(exc).__name__}: {exc}"),
                       failure=dict(traceback=traceback.format_exc(), seconds=time.monotonic() - started)))
    finally:
        pipe.close()


def isolated_evaluate(source, settings, seeds, timeout=600):
    context = mp.get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    # Native evaluator loads this file under a temporary name; use the importable worker.
    from coopbench.evaluator import worker as spawn_worker
    process = context.Process(target=spawn_worker, args=(child, source, asdict(settings), list(seeds)))
    process.start()
    child.close()
    try:
        if not parent.poll(timeout):
            return dict(metrics=dict(combined_score=-1., validity=0, error="Policy evaluation timeout"))
        try:
            return parent.recv()
        except EOFError:
            return dict(metrics=dict(combined_score=-1., validity=0, error="Policy worker exited without result"))
    finally:
        if process.is_alive():
            process.terminate()
        process.join(5)
        if process.is_alive():
            process.kill()
            process.join()
        parent.close()


def evaluate(program_path, config=None):
    cfg = config["coopbench"]
    source = Path(program_path).read_text()
    settings = Settings(**cfg["settings"])
    signature = digest(dict(version=VERSION, source_hash=cfg["source_hash"], settings=cfg["settings"], seeds=cfg["train_seeds"]))
    key = digest(dict(signature=signature, candidate=source))
    directory = Path(cfg["output"])
    path = directory / "evaluations" / (key + ".json")
    cached = path.exists()
    if cached:
        import json
        result = json.loads(path.read_text())
    else:
        result = isolated_evaluate(source, settings, cfg["train_seeds"], cfg.get("timeout", 600))
        if not result["metrics"].get("error"):
            atomic(path, result)
    append(directory / "evaluation_costs.jsonl", dict(key=key, cached=cached, signature=signature,
           cost={} if cached else result.get("cost", {}), error=result["metrics"].get("error")))
    # Avoid leaking the seed IDs to generated policies; evidence is bounded and shared.
    evidence = []
    for i, episode in enumerate(result.get("episodes", [])):
        evidence.append({"scenario": i, **{k: v for k, v in episode.items() if k not in {"seed", "descriptors"}}})
    columns = ["d_maxmin", "Var_spat", "d_proc", "d_error", "rho_reach", "rho_area",
               "rho_visit", "tracking_error", "r_achieve", "anchored_error", "max_angular_gap"]
    lines = ["Same frozen scene panel. Values are observations, not causal diagnoses."]
    for episode in evidence:
        detail = ", ".join(f"{k}={episode[k]:.3f}" for k in columns if k in episode)
        lines.append(f"Scene {episode['scenario']}: success={int(episode['success'])}, "
                     f"quality={episode['mean_quality']:.3f}, contact_fraction={episode['collision_rate']:.3f}; {detail}")
    artifacts = dict(task_feedback="\n".join(lines), evaluation_signature=signature,
                     failure=result.get("failure", {}))
    if cfg.get("optimization"):
        from coopbench.feedback import diagnostics
        artifacts["cooperative_diagnostics"] = diagnostics(result)
    return dict(metrics=result["metrics"], artifacts=artifacts)

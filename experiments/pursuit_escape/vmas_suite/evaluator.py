"""Isolated candidate evaluation on a frozen roster plus fixed style probes."""
from pathlib import Path
import multiprocessing as mp
import time
import traceback

import numpy as np
from vmas_suite import VERSION
from vmas_suite.environment import DESCRIPTORS, Task
from vmas_suite.policies import policy_spec, rule_specs
from vmas_suite.rollout import PolicyFailure, aggregate, fixtures_for, play_batch
from vmas_suite.storage import append, atomic, digest, read


def _evaluate(path, cfg):
    task = Task(**cfg["task"])
    role = cfg["role"]
    candidate = policy_spec(path,role)
    schedule = read(cfg["schedule_path"])
    if schedule["role"]!=role:raise ValueError("Schedule role differs")
    result_rows,cost = play_batch(task,fixtures_for(candidate,schedule["opponents"],schedule["seeds"]))
    metrics = aggregate(result_rows,role,task.horizon)
    if cfg.get("descriptors",True):
        probe_opponents = rule_specs("pursuer" if role=="runner" else "runner")
        try:
            probe_rows,probe_cost = play_batch(task,fixtures_for(candidate,probe_opponents,cfg.get("probe_seeds",[1700,1701])))
        except PolicyFailure as exc:
            partial=getattr(exc,"cost",{})
            exc.cost={k:cost.get(k,0)+partial.get(k,0) for k in set(cost)|set(partial)}
            raise
        for key in ("games","team_env_steps","simulator_batch_steps","seconds","cpu_seconds"):cost[key]+=probe_cost[key]
        for name in DESCRIPTORS:
            values = [r["roles"][role]["descriptors"][name] for r in probe_rows]
            metrics[name] = float(np.mean(values))
            metrics[name+"_std"] = float(np.std(values))
        metrics["tangential_motion_valid_probe_fraction"] = float(np.mean([
            r["roles"][role]["descriptor_samples"].get("tangential_motion",0)>=10 for r in probe_rows]))
    else:
        probe_rows=[]
    evidence = dict(version=VERSION,evaluation_signature=digest(dict(task=cfg["task"],schedule=schedule)),
                    role=role,games=result_rows,style_probes=probe_rows,
                    task_cost=cost,candidate_sha256=candidate["sha256"])
    return dict(metrics=metrics,artifacts={"vmas_evidence":evidence})


def _worker(pipe,path,cfg):
    import torch
    torch.set_num_threads(1)
    try:
        pipe.send(_evaluate(path,cfg))
    except BaseException as exc:
        pipe.send(dict(metrics={"combined_score":-1.,"validity":0,"error":str(exc)},
                       artifacts={"failure":dict(kind=type(exc).__name__,role=getattr(exc,"role",None),
                                                  policy=getattr(exc,"policy_name",None),traceback=traceback.format_exc()),
                                  "failed_task_cost":getattr(exc,"cost",{})}))
    finally:pipe.close()


def evaluate(program_path,config=None):
    cfg = dict(config["vmas_task"])
    schedule = read(cfg["schedule_path"])
    candidate = policy_spec(program_path,cfg["role"])
    key = digest(dict(version=VERSION,source=cfg["source_hash"],candidate=candidate["sha256"],
                      task=cfg["task"],schedule=schedule,descriptors=cfg.get("descriptors",True),
                      probe_seeds=cfg.get("probe_seeds",[1700,1701])))
    cache = Path(cfg["run_dir"])/"evaluation_cache"/(key+".json")
    result = read(cache)
    started=time.monotonic()
    cached=result is not None
    if not cached:
        context=mp.get_context("spawn")
        parent,child=context.Pipe(duplex=False)
        # The native loader uses evaluation_module; spawn needs an importable module.
        from vmas_suite.evaluator import _worker as spawn_worker
        process=context.Process(target=spawn_worker,args=(child,str(program_path),cfg))
        process.start();child.close()
        try:
            if parent.poll(cfg.get("evaluation_timeout",240)):
                try:result=parent.recv()
                except EOFError:result=dict(metrics={"combined_score":-1.,"validity":0,"error":"Evaluation worker exited without result"})
            else:
                result=dict(metrics={"combined_score":-1.,"validity":0,"error":"Evaluation worker timed out"})
        finally:
            if process.is_alive():process.terminate()
            process.join(10)
            if process.is_alive():process.kill();process.join()
            parent.close()
        if not result["metrics"].get("error"):atomic(cache,result)
    cost=result.get("artifacts",{}).get("vmas_evidence",{}).get("task_cost",result.get("artifacts",{}).get("failed_task_cost",{}))
    append(Path(cfg["run_dir"])/"evaluation_costs.jsonl",dict(candidate_sha256=candidate["sha256"],
           purpose=cfg.get("purpose","candidate"),cached=cached,seconds=time.monotonic()-started,
           team_env_steps=0 if cached else cost.get("team_env_steps",0),games=0 if cached else cost.get("games",0),
           rollout_cpu_seconds=0 if cached else cost.get("cpu_seconds",0),
           error=result["metrics"].get("error"),cost_incomplete=bool(result["metrics"].get("error") and not cost),
           schedule_hash=digest(schedule)))
    return result

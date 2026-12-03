"""Paired-role experiments; opponents never cross run or seed boundaries."""
import argparse
import asyncio
import multiprocessing as mp
import os
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import shutil
import time

import numpy as np
import yaml

from skydiscover.config import Config
from skydiscover.search.registry import _CONTROLLER_REGISTRY,register_database
from vmas_suite import ROOT, VERSION, TASK_NAME
from vmas_suite.ablation import METHODS, AblationQDDatabase, configure as configuration, objectives
from vmas_suite.budget import TOTAL_SLOTS, PILOT_SLOTS, STAGE_TARGETS
from vmas_suite.controllers import VMASAdaptive, VMASAda, VMASRunner, VMASAdaptiveDatabase, verify_checkpoint
from vmas_suite.environment import task_config
from vmas_suite.policies import policy_spec, rule_specs
from vmas_suite.rollout import aggregate, fixtures_for, play_batch
from vmas_suite.storage import append, atomic, digest, file_hash, read, runtime_versions, seed_all, source_hash

from vmas_suite.protocol import validation_scenes

ROLES = ("runner","pursuer")


def fixture_worker(pipe,task,fixtures):
    import torch
    torch.set_num_threads(1)
    try:pipe.send(dict(result=play_batch(task,fixtures)))
    except BaseException as exc:pipe.send(dict(error=repr(exc)))
    finally:pipe.close()


def isolated_fixtures(task,fixtures,timeout=240):
    ctx=mp.get_context("spawn");parent,child=ctx.Pipe(duplex=False)
    process=ctx.Process(target=fixture_worker,args=(child,task,fixtures))
    process.start();child.close()
    try:
        if not parent.poll(timeout):raise TimeoutError("Fixture worker timed out")
        result=parent.recv()
        if "error" in result:raise RuntimeError(result["error"])
        return result["result"]
    finally:
        if process.is_alive():process.terminate()
        process.join(10)
        if process.is_alive():process.kill();process.join()
        parent.close()


def evaluate_fixtures(task,fixtures,output,purpose,batch_size=16):
    rows=[]
    for start in range(0,len(fixtures),batch_size):
        part,cost=isolated_fixtures(task,fixtures[start:start+batch_size])
        rows.extend(part)
        append(Path(output)/"external_costs.jsonl",dict(purpose=purpose,**cost))
    return rows


def validate(spec,task,output,label,seeds=None):
    seeds=validation_scenes() if seeds is None else seeds
    path=Path(output)/"validations"/(label+".json")
    role=spec["role"]
    seeds=list(seeds)
    opponents=rule_specs("pursuer" if role=="runner" else "runner")
    if file_hash(spec["program"]) != spec["sha256"]:
        raise RuntimeError("Validation policy snapshot changed")
    protocol=dict(version=VERSION,source_hash=source_hash(),task=asdict(task),
                  policy=spec,opponents=opponents,seeds=seeds)
    signature=digest(protocol)
    existing=read(path)
    if existing:
        if existing.get("signature")!=signature or existing.get("protocol")!=protocol:
            raise RuntimeError("Validation protocol differs: policy, environment, seeds or source changed")
        if existing.get("result_hash") != digest({k:v for k,v in existing.items() if k!="result_hash"}):
            raise RuntimeError("Validation record is corrupt")
        return existing
    fixtures=fixtures_for(spec,opponents,seeds)
    rows=evaluate_fixtures(task,fixtures,output,"validation")
    if file_hash(spec["program"]) != spec["sha256"]:
        raise RuntimeError("Validation policy changed during evaluation")
    result=dict(policy=spec,metrics=aggregate(rows,role,task.horizon),games=rows,
                protocol=protocol,signature=signature)
    result["result_hash"]=digest(result)
    atomic(path,result)
    return result


def choose_schedule(method,role,task,seed,stage,history,champions,output,smoke=False):
    if method not in METHODS:raise ValueError("Unknown ablation condition")
    other="pursuer" if role=="runner" else "runner"
    seeds=[1000+stage]
    opponents=rule_specs(other)
    selection={}
    if method!="qd_no_curriculum" and stage>0:
        candidates=history[other]
        champion=champions[other]
        pool=[p for p in candidates if p["sha256"]!=champion["sha256"]]
        if not pool:
            opponents=[opponents[0],opponents[2],champion,opponents[1]]
            return dict(version=VERSION,run_id=str(Path(output).resolve()),role=role,stage=stage,
                        seeds=seeds[:1] if smoke else seeds,opponents=opponents,
                        pfsp=dict(fallback="rule_1_no_distinct_history"))
        profile=evaluate_fixtures(task,fixtures_for(champions[role],pool,seeds),output,"pfsp_selection")
        rates=[]
        for p in pool:
            matched=[r for r in profile if r[other]==p["name"]]
            rates.append(float(np.mean([r["roles"][role]["win"] for r in matched])))
        weights=np.maximum(.025,(1.-np.asarray(rates))**2)
        rng=np.random.default_rng(seed*1000+stage*10+ROLES.index(role))
        chosen=pool[int(rng.choice(len(pool),p=weights/weights.sum()))]
        opponents=[opponents[0],opponents[2],champion,chosen]
        selection=dict(pool=[p["sha256"] for p in pool],win_rates=rates,weights=weights.tolist(),
                       duplicate_history=chosen["sha256"]==champion["sha256"])
    return dict(version=VERSION,run_id=str(Path(output).resolve()),role=role,stage=stage,
                seeds=seeds[:1] if smoke else seeds,opponents=opponents,pfsp=selection)


def publish(db,role,stage,output):
    best=db.get_best_program()
    if best is None:
        raise RuntimeError("No valid champion")
    selected=[best]
    if hasattr(db,"_persistent_elite_ids"):
        elites=[db.programs[p] for p in db._persistent_elite_ids()]
        seen={tuple((best.metadata or {}).get("behavior_descriptor_coords",[]))}
        for p in sorted(elites,key=db._quality_key,reverse=True):
            niche=tuple((p.metadata or {}).get("behavior_descriptor_coords",[]))
            if niche not in seen:
                selected.append(p);seen.add(niche)
            if len(selected)>=3:break
    specs=[]
    for p in selected:
        sha=digest(p.solution)
        path=Path(output)/"history"/role/(sha+".py")
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists() and path.read_text()!=p.solution:
            raise RuntimeError("Published immutable policy changed")
        path.write_text(p.solution)
        specs.append(policy_spec(path,role,stage=stage,iteration=p.iteration_found,program_id=p.id))
    return specs


async def evolve_role(method,task_name,role,seed,output,schedule_path,stop_at,source,pilot=PILOT_SLOTS,total=TOTAL_SLOTS,smoke=False):
    directory=Path(output)/role
    directory.mkdir(parents=True,exist_ok=True)
    latest=read(directory/"latest.json")
    checkpoint=latest["checkpoint"] if latest else None
    if checkpoint:
        state=verify_checkpoint(checkpoint,source)
        if state["completed"]>stop_at:
            raise RuntimeError("Stage target is older than checkpoint")
    raw=configuration(method,task_name,role,seed,directory,schedule_path,source,total=total,pilot=pilot,smoke=smoke)
    raw["vmas_task"].update(resume_checkpoint=checkpoint,stop_at=stop_at,quality_objectives=objectives(method))
    if smoke:
        raw["vmas_task"]["probe_seeds"]=[1700]
    atomic(directory/"configs"/f"target_{stop_at}.json",raw)
    config=Config.from_dict(deepcopy(raw))
    controllers=[]
    base=VMASAdaptive
    def factory(controller_input):
        instance=base(controller_input)
        controllers.append(instance)
        return instance
    _CONTROLLER_REGISTRY[config.search.type]=factory
    register_database(config.search.type,AblationQDDatabase)
    runner=VMASRunner(str(ROOT/"vmas_suite/evaluator.py"),str(ROOT/"vmas_suite/initial_program.py"),
                      config=config,output_dir=str(directory))
    seed_all(seed)
    try:
        await runner.run(iterations=stop_at-(latest["completed"] if latest else 0),checkpoint_path=checkpoint)
        if read(directory/"latest.json")["completed"]!=stop_at:
            raise RuntimeError("Search interrupted before the stage boundary")
        return runner.database
    finally:
        # Native Runner releases its controller reference; close pools explicitly.
        for controller in controllers:
            for key in ("llms","guide_llms"):
                pool=getattr(controller,key,None)
                for model in getattr(pool,"models",[]):
                    client=getattr(model,"client",None)
                    if client and hasattr(client,"close"):
                        closed=client.close()
                        if asyncio.iscoroutine(closed):await closed


def selection_key(metrics,method):
    return tuple(metrics[key] for key in objectives(method))


async def evolve_pair(method,task_name,seed,output,source,smoke=False,*,mock=False):
    if method not in METHODS or seed < 0:
        raise ValueError("Ablations require a recognized condition and nonnegative seed")
    if mock and not smoke:raise ValueError("Mock generation is only permitted in diagnostic smoke runs")
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    task=task_config(task_name)
    pilot=0 if method=="qd_no_pilot" else (3 if smoke else PILOT_SLOTS)
    total=4 if smoke else TOTAL_SLOTS
    targets=[3,4] if smoke else list(STAGE_TARGETS)
    manifest=dict(version=VERSION,method=method,task=asdict(task),seed=seed,source_hash=source,
                  variant=method,pilot=pilot,total=total,slots_per_role=total,formal_slots_per_role=total-pilot,
                  stage_targets=targets,smoke=bool(smoke),mock=bool(mock),training_completed_here=True,
                  quality_objectives=objectives(method),llm_sampling_seed=seed,
                  curriculum="fixed_four_rules" if method=="qd_no_curriculum" else "anchors_champion_pfsp",
                  validation_scene_seeds=validation_scenes(),runtime=runtime_versions(),api_base=os.environ.get("PURSUIT_API_BASE","http://127.0.0.1:8001/v1"))
    prior=read(output/"manifest.json")
    if prior and prior!=manifest:raise RuntimeError("Experiment manifest differs")
    atomic(output/"manifest.json",manifest)
    history={r:[] for r in ROLES};champions={}
    for stage,target in enumerate(targets):
        stage_file=output/"stages"/f"stage_{stage}.json"
        completed=read(stage_file)
        if completed:
            history,champions=completed["history"],completed["champions"]
            continue
        schedules={}
        for role in ROLES:
            path=output/"schedules"/f"{role}_stage_{stage}.json"
            if not path.exists():
                atomic(path,choose_schedule(method,role,task,seed,stage,history,champions,output,smoke))
            schedules[role]=path
        published={}
        for role in ROLES:
            record_path=output/"stages"/f"stage_{stage}_{role}.json"
            role_record=read(record_path)
            if not role_record:
                db=await evolve_role(method,task_name,role,seed,output,schedules[role],target,source,
                                     pilot=pilot,total=total,smoke=smoke)
                specs=publish(db,role,stage,output)
                validation=validate(specs[0],task,output/role,f"stage_{stage}",
                                    seeds=[2000] if smoke else validation_scenes())
                # Every published opponent must execute on independent validation scenes.
                for index,spec in enumerate(specs[1:],1):
                    validate(spec,task,output/role,f"stage_{stage}_elite_{index}",seeds=[2000,2001])
                role_record=dict(published=specs,validation=validation)
                atomic(record_path,role_record)
            published[role]=role_record["published"]
        for role in ROLES:
            unique={p["sha256"]:p for p in history[role]}
            for p in published[role]:unique.setdefault(p["sha256"],p)
            history[role]=list(unique.values())
            champions[role]=published[role][0]
        atomic(stage_file,dict(target=target,history=history,champions=champions))
    for role in ROLES:
        candidates=[read(output/"stages"/f"stage_{s}_{role}.json")["validation"] for s in range(len(targets))]
        best=max(candidates,key=lambda p:selection_key(p["metrics"],method))
        atomic(output/role/"selected.json",dict(**best,selection="fixed validation rules and declared validation scenes; "
                                              +" > ".join(objectives(method))+"; ties keep earlier stage"))
    atomic(output/"complete.json",dict(manifest=manifest,finished=time.time()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--method",choices=METHODS,required=True)
    parser.add_argument("--task",choices=[TASK_NAME],default=TASK_NAME)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--source")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--marl-steps",type=int,default=5_000_000)
    parser.add_argument("--batch-size",type=int,default=16)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--extend",action="store_true")
    args=parser.parse_args()
    import torch
    torch.set_num_threads(1)
    source=source_hash()
    if args.source and args.source!=source:raise RuntimeError("Source differs from frozen suite")
    asyncio.run(evolve_pair(args.method,args.task,args.seed,args.output,source,args.smoke))


if __name__=="__main__":main()

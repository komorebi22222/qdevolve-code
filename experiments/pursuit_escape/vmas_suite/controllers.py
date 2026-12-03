"""Budgeted native search with atomic, roster-consistent archive refresh."""
from copy import deepcopy
from pathlib import Path
import hashlib
import time
import shutil
import torch

from skydiscover.runner import Runner
from skydiscover.search.adaevolve.controller import AdaEvolveController
from skydiscover.search.adaptive_hqd.controller import AdaptiveHQDController
from skydiscover.search.adaptive_hqd.database import AdaptiveHQDDatabase
from skydiscover.evaluation.result_validation import get_evaluation_failure
from vmas_suite.feedback import FeedbackBuilder, evidence, quality, measured_delta
from vmas_suite.configuration import OBJECTIVES
from vmas_suite.storage import append, atomic, digest, read, rng_state, restore_rng


class VMASAdaptiveDatabase(AdaptiveHQDDatabase):
    def _dimension_report(self,name):
        report=super()._dimension_report(name)
        if name=="tangential_motion":
            valid=[]
            for record in self.adaptive_pilot_records:
                program=self.programs.get(record["program_id"])
                valid.append(bool(program and program.metrics.get(name+"_valid_probe_fraction",0)>=.75))
            fraction=sum(valid)/max(1,len(valid))
            report["pilot_policies_with_sufficient_contact"]=fraction
            if fraction<.8:
                report["failures"].append("insufficient_visible_contact_samples")
                report["passes"]=False
        return report


def freeze_at_budget(db):
    if db.behavior_descriptor_partition_frozen:
        return
    count = len(db.adaptive_pilot_records)
    if count < db.behavior_descriptor_bins:
        raise RuntimeError(f"Insufficient valid pilot policies: {count}")
    old = db.adaptive_descriptor_pilot_max_size, db.adaptive_next_selection_size
    try:
        db.adaptive_descriptor_pilot_max_size = count
        db.adaptive_next_selection_size = count
        db._freeze_pilot_partition()
        db.adaptive_selection_report.update(budget_limited=True, valid_pilot_policies=count)
    finally:
        db.adaptive_descriptor_pilot_max_size, db.adaptive_next_selection_size = old
    if not db.behavior_descriptor_partition_frozen:
        raise RuntimeError("Descriptor selection failed at the pilot budget boundary")


class AuditMixin:
    def __init__(self, controller_input):
        super().__init__(controller_input)
        self.settings = self.config.benchmark_config["vmas_task"]
        self.completed = 0
        self.memory = []
        self.schedule_hash = None
        checkpoint = self.settings.get("resume_checkpoint")
        if checkpoint:
            state = read(Path(checkpoint)/"suite_state.json")
            if state["source_hash"] != self.settings["source_hash"]:
                raise RuntimeError("Source fingerprint differs from checkpoint")
            self.completed = state["completed"]
            self.memory = state.get("memory", [])
            self.schedule_hash = state["schedule_hash"]
            restore_rng(torch.load(Path(checkpoint)/"rng.pt", weights_only=False))
        self.last_discovery_iteration = self.completed
        self.protocol_error=None
        native_evaluate=self.evaluator.evaluate_program
        async def checked_evaluate(*args,**kwargs):
            result=await native_evaluate(*args,**kwargs)
            if get_evaluation_failure(result.metrics):
                failure=result.artifacts.get("failure",{})
                if failure.get("kind")!="PolicyFailure" or failure.get("role")!=self.settings["role"]:
                    self.protocol_error=RuntimeError(f"Host/opponent failure, not a candidate loss: {result.metrics} {failure}")
            return result
        self.evaluator.evaluate_program=checked_evaluate

    def record(self, iteration, error, phase, callback):
        self.completed = self.last_discovery_iteration = self.database.last_iteration = iteration
        best = self.database.get_best_program()
        row = dict(iteration=iteration, phase=phase, error=error,time=time.time(),
                   retained_programs=len(self.database.programs),
                   best_id=best.id if best else None,
                   best_metrics=best.metrics if best else None,
                   schedule_hash=self.schedule_hash)
        append(Path(self.output_dir)/"progress.jsonl", row)
        atomic(Path(self.output_dir)/"status.json", row)
        if callback and (iteration % self.config.checkpoint_interval == 0
                         or iteration == self.settings.get("pilot")
                         or iteration == self.settings["stop_at"]):
            callback(iteration)

    def save_suite_state(self, checkpoint):
        path = Path(checkpoint)
        torch.save(rng_state(), path/"rng.pt")
        atomic(path/"suite_state.json", dict(completed=self.completed, memory=self.memory,
               schedule_hash=self.schedule_hash, source_hash=self.settings["source_hash"]))
        atomic(path/"seal.json", {str(p.relative_to(path)):hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in path.rglob("*") if p.is_file() and p.name!="seal.json"})
        atomic(Path(self.output_dir)/"latest.json", dict(checkpoint=str(path),completed=self.completed))


class VMASAdaptive(AuditMixin, AdaptiveHQDController):
    def _init_context_builder(self):
        self.context_builder = FeedbackBuilder(self.config)

    def _build_prompt(self, current_program, context_programs, failed_attempts):
        parent = next(iter(current_program.values())) if isinstance(current_program,dict) else current_program
        if self.pending is None:
            self.pending = deepcopy(parent)
        stats = self.database.get_statistics().get("multiagent_qd", {})
        self._prompt_context["vmas_feedback"] = dict(phase=self.phase,grid=stats,memory=self.memory)
        prompt = super()._build_prompt(current_program,context_programs,failed_attempts)
        append(Path(self.output_dir)/"feedback_prompts.jsonl", dict(
            self.context_builder.last_audit,iteration=self.current_iteration,**prompt))
        return prompt

    async def refresh(self, callback):
        schedule = read(self.settings["schedule_path"])
        signature = digest(schedule)
        if self.schedule_hash in (None,signature):
            self.schedule_hash = signature
            return
        saved_rng = rng_state()
        previous_checkpoint=read(Path(self.output_dir)/"latest.json")
        if previous_checkpoint:
            archive=Path(self.output_dir)/"pre_refresh"/f"checkpoint_{self.completed}_{self.schedule_hash}"
            if not archive.exists():
                archive.parent.mkdir(parents=True,exist_ok=True)
                shutil.copytree(previous_checkpoint["checkpoint"],archive)
        runtime = self.evaluator.config.runtime_config["vmas_task"]
        runtime["purpose"] = "archive_refresh"
        try:
            refreshed = deepcopy(self.database)
            quarantined = {}
            for pid, program in list(refreshed.programs.items()):
                first = await self.evaluator.evaluate_program(program.solution,pid)
                if get_evaluation_failure(first.metrics):
                    failure = first.artifacts.get("failure",{})
                    if failure.get("kind")!="PolicyFailure" or failure.get("role")!=self.settings["role"]:
                        raise RuntimeError(f"Host or opponent failure during refresh: {first}")
                    second = await self.evaluator.evaluate_program(program.solution,pid)
                    if (not get_evaluation_failure(second.metrics) or
                        second.metrics.get("error")!=first.metrics.get("error")):
                        raise RuntimeError("Nonreproducible archive failure; refresh not committed")
                    quarantined[pid] = dict(program=program.to_dict(),failure=failure)
                    refreshed.programs.pop(pid)
                    if refreshed.prompts_by_program:
                        refreshed.prompts_by_program.pop(pid,None)
                    continue
                program.metrics,program.artifacts = deepcopy(first.metrics),deepcopy(first.artifacts)
                program.metadata = dict(program.metadata or {})
                program.metadata.pop("behavior_descriptor",None)
                program.metadata.pop("behavior_descriptor_coords",None)
                refreshed._prepare_program_for_qd(program)
            if not refreshed.programs:
                raise RuntimeError("Archive refresh rejected every retained policy")
            if refreshed.initial_program_id in quarantined:
                refreshed.initial_program_id = None
                refreshed.initial_program_score = None
            refreshed._rebuild_feature_maps(include_all_programs=False)
            initial = refreshed.programs.get(refreshed.initial_program_id)
            if initial:
                refreshed.initial_program_score = initial.metrics["combined_score"]
            atomic(Path(self.output_dir)/"refresh_reports"/(signature+".json"),
                   dict(schedule=schedule,evaluated=len(refreshed.programs),quarantined=quarantined))
            self.database.__dict__.update(refreshed.__dict__)
            self.schedule_hash = signature
        finally:
            runtime["purpose"] = "candidate"
            restore_rng(saved_rng)
        # Commit roster and refreshed scores together before the next proposal.
        if callback:
            callback(self.completed)

    async def run_discovery(self,start_iteration,max_iterations,checkpoint_callback=None,**kwargs):
        await self.refresh(checkpoint_callback)
        pilot = self.settings["pilot"]
        if checkpoint_callback and not self.completed:
            checkpoint_callback(0)
        for iteration in range(self.completed+1,self.settings["stop_at"]+1):
            if self.shutdown_event.is_set():
                break
            if iteration>pilot:
                freeze_at_budget(self.database)
            self.current_iteration = iteration
            self.phase = "pilot" if iteration<=pilot else "formal"
            self.pending = None
            objectives=self.settings.get("quality_objectives",OBJECTIVES)
            best_before = quality(self.database.get_best_program(),objectives)
            result = await self._run_iteration(iteration,retry_times=3)
            if self.protocol_error:raise self.protocol_error
            self._process_iteration_result(result,iteration,checkpoint_callback=None)
            if iteration==pilot:
                freeze_at_budget(self.database)
            entry = dict(iteration=iteration,phase=self.phase,error=result.error,
                         signature=evidence(self.pending).get("evaluation_signature") if self.pending else None,
                         parent_id=self.pending.id if self.pending else None,
                         changes=(result.child_program_dict or {}).get("metadata",{}).get("changes", ""),
                         measured_delta=measured_delta(self.pending,result.child_program_dict,self.settings["role"],objectives),
                         improved=quality(self.database.get_best_program(),objectives)>best_before)
            self.memory = (self.memory+[entry])[-40:]
            append(Path(self.output_dir)/"feedback_history.jsonl",entry)
            self.record(iteration,result.error,self.phase,checkpoint_callback)
        return self.database.get_best_program()


class VMASAda(AuditMixin,AdaEvolveController):
    async def _run_iteration(self,iteration,checkpoint_callback):
        self.iteration_error = "no accepted child"
        return await super()._run_iteration(iteration,None)

    def _process_result(self,result,iteration,checkpoint_callback):
        super()._process_result(result,iteration,None)
        self.iteration_error = result.error

    async def run_discovery(self,start_iteration,max_iterations,checkpoint_callback=None):
        signature = digest(read(self.settings["schedule_path"]))
        if self.schedule_hash not in (None,signature):
            raise RuntimeError("Ada must retain its fixed training roster")
        self.schedule_hash = signature
        original_end = self.database.end_iteration
        def observed_end(iteration):
            original_end(iteration)
            if self.protocol_error:raise self.protocol_error
            self.record(iteration,self.iteration_error,"search",checkpoint_callback)
        self.database.end_iteration = observed_end
        try:
            if checkpoint_callback and not self.completed:
                checkpoint_callback(0)
            return await super().run_discovery(self.completed+1,self.settings["stop_at"]-self.completed,None)
        finally:
            self.database.end_iteration = original_end


class VMASRunner(Runner):
    async def _add_initial_program(self,start_iteration):
        await super()._add_initial_program(start_iteration)
        if not self.database.programs or any(get_evaluation_failure(p.metrics) for p in self.database.programs.values()):
            raise RuntimeError("Initial policy failed evaluation; refusing to start search")

    def _save_checkpoint(self,iteration):
        path = Path(self.output_dir)/"checkpoints"/f"checkpoint_{iteration}"
        # Native saving does not remove quarantined JSON files in an existing checkpoint.
        if path.exists():
            for p in (path/"programs").glob("*.json"):
                if p.stem not in self.database.programs:
                    p.unlink()
        super()._save_checkpoint(iteration)
        if self.discovery_controller:
            self.discovery_controller.save_suite_state(path)


def verify_checkpoint(path,source):
    path = Path(path)
    state = read(path/"suite_state.json")
    if not state or state["source_hash"]!=source:
        raise RuntimeError("Checkpoint source or state mismatch")
    for name,sha in read(path/"seal.json").items():
        if hashlib.sha256((path/name).read_bytes()).hexdigest()!=sha:
            raise RuntimeError(f"Checkpoint file changed: {name}")
    return state

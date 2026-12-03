"""Budget accounting around native algorithms, without changing Ada's search."""
from pathlib import Path
from copy import deepcopy
import hashlib

from controlled_coevo.controller import ControlledController, restore_rng, rng_snapshot
from controlled_coevo.protocol import atomic_json, digest, read_json
from skydiscover.search.adaevolve.controller import AdaEvolveController
from skydiscover.search.adaptive_hqd.controller import AdaptiveHQDController
from skydiscover.search.default_discovery_controller import DiscoveryController
from skydiscover.search.hqd.controller import HQDController
from suite.storage import append_json
from suite.feedback_capture import feedback_enabled
from suite.feedback_prompt import QDFeedbackBuilder, memory_entry
from skydiscover.search.base_database import Program


class AuditMixin:
    def __init__(self, controller_input):
        super().__init__(controller_input)
        settings = self.config.benchmark_config["controlled_coevo"]
        self.suite_manifest = read_json(settings["manifest_path"])
        self.completed = 0
        checkpoint = settings.get("resume_checkpoint")
        if checkpoint:
            saved = read_json(Path(checkpoint) / "suite_state.json")
            self.completed = saved["completed"]
            restore_rng(saved["rng"])
        self.stop_after = settings.get("stop_after")
        self.last_discovery_iteration = self.completed

    def record_iteration(self, iteration, error, phase, checkpoint_callback):
        self.completed = iteration
        self.last_discovery_iteration = iteration
        self.database.last_iteration = iteration
        best = self.database.get_best_program()
        append_json(Path(self.output_dir) / "progress.jsonl", {
            "iteration": iteration, "phase": phase, "error": error,
            "retained_programs": len(self.database.programs),
            "best_id": best.id if best else None,
            "best_metrics": best.metrics if best else None,
            "stage": getattr(self, "state", {}).get("stage", 0),
        })
        stop = self.stop_after is not None and iteration >= self.stop_after
        pilot = self.suite_manifest["protocol"]["pilot_proposal_slots"]
        ablation = self.suite_manifest["config"].get("mctf_ablation", {}) if "config" in self.suite_manifest else {}
        boundary = iteration in ablation.get("global_stage_boundaries", [])
        if boundary:
            self.save_champion(iteration)
        if checkpoint_callback and (iteration % self.config.checkpoint_interval == 0
                                    or iteration == pilot or boundary or stop):
            checkpoint_callback(iteration)
        if stop:
            self.shutdown_event.set()

    def save_champion(self, iteration):
        """Freeze boundary champions for later independent validation, never test selection."""
        if not self.suite_manifest.get("config", {}).get("mctf_ablation"):
            return
        best = self.database.get_best_program()
        if best is None:
            raise RuntimeError("Cannot freeze a boundary champion without a valid program")
        directory = Path(self.output_dir) / "champions"
        directory.mkdir(parents=True, exist_ok=True)
        code_path = directory / f"iteration_{iteration:03d}.py"
        record_path = code_path.with_suffix(".json")
        source = best.solution.encode("utf-8")
        state = getattr(self, "state", {})
        record = dict(iteration=iteration, program_id=best.id,
                      iteration_found=best.iteration_found,
                      program_path=str(code_path.resolve()),
                      sha256=hashlib.sha256(source).hexdigest(),
                      metrics=deepcopy(best.metrics),
                      stage=state.get("stage", 0),
                      schedule_hash=digest(state.get("schedule", {})),
                      manifest_hash=digest(self.suite_manifest),
                      selection="training archive champion; independent validation pending")
        if code_path.exists() and code_path.read_bytes() != source:
            raise RuntimeError("Frozen boundary champion source changed")
        if record_path.exists() and read_json(record_path) != record:
            raise RuntimeError("Frozen boundary champion metadata changed")
        if not code_path.exists():
            code_path.write_bytes(source)
        if not record_path.exists():
            atomic_json(record_path, record)

    def save_suite_state(self, checkpoint):
        atomic_json(Path(checkpoint) / "suite_state.json", {
            "manifest_hash": digest(self.suite_manifest), "completed": self.completed,
            "rng": rng_snapshot(),
        })
        if isinstance(self, ControlledController):
            self.save_control_state(checkpoint)


def freeze_at_budget(database):
    """Freeze using collected measurements; never silently add pilot proposals."""
    if database.behavior_descriptor_partition_frozen:
        return
    count = len(database.adaptive_pilot_records)
    if count < database.behavior_descriptor_bins:
        raise RuntimeError(f"Pilot budget exhausted with only {count} valid policies")
    previous_max = database.adaptive_descriptor_pilot_max_size
    previous_next = database.adaptive_next_selection_size
    try:
        database.adaptive_descriptor_pilot_max_size = count
        database.adaptive_next_selection_size = count
        database._freeze_pilot_partition()
        database.adaptive_selection_report["budget_limited"] = True
        database.adaptive_selection_report["valid_pilot_policies"] = count
    finally:
        database.adaptive_descriptor_pilot_max_size = previous_max
        database.adaptive_next_selection_size = previous_next
    if not database.behavior_descriptor_partition_frozen:
        raise RuntimeError("Pilot failed to freeze at its budget boundary")


class BudgetMixin(AuditMixin):
    def __init__(self, controller_input):
        super().__init__(controller_input)
        self.feedback_memory = []
        self.feedback_pending = None
        self.feedback_iteration = self.completed
        self.feedback_attempt = 0
        settings = self.config.benchmark_config["controlled_coevo"]
        checkpoint = settings.get("resume_checkpoint")
        if checkpoint and feedback_enabled(self.config.benchmark_config):
            saved = read_json(Path(checkpoint) / "suite_state.json")
            self.feedback_memory = saved.get("qd_feedback_memory", [])

    def _init_context_builder(self):
        if feedback_enabled(self.config.benchmark_config):
            self.context_builder = QDFeedbackBuilder(self.config)
        else:
            super()._init_context_builder()

    async def _run_iteration(self, iteration, retry_times=1):
        self.feedback_iteration = iteration
        self.feedback_attempt = 0
        self.feedback_pending = None
        return await super()._run_iteration(iteration, retry_times=retry_times)

    def _build_prompt(self, current_program, context_programs, failed_attempts):
        if not feedback_enabled(self.config.benchmark_config):
            return super()._build_prompt(current_program, context_programs, failed_attempts)
        parent = next(iter(current_program.values())) if isinstance(current_program, dict) else current_program
        stats = self.database.get_statistics().get("multiagent_qd", {})
        if not stats.get("partition_frozen", True) and hasattr(self.database, "adaptive_descriptor_candidates"):
            stats = dict(stats, descriptor_names=list(self.database.adaptive_descriptor_candidates))
        best = self.database.get_best_program()
        self.feedback_attempt += 1
        if self.feedback_pending is None:
            self.feedback_pending = dict(parent=deepcopy(parent), best_before=deepcopy(best.metrics if best else {}),
                                         coverage_before=stats.get("occupied_niches", 0))
        self._prompt_context["qd_feedback_context"] = dict(stats, memory=self.feedback_memory)
        prompt = super()._build_prompt(current_program, context_programs, failed_attempts)
        self.feedback_pending["phase"] = self.context_builder.last_audit["phase"]
        if self.config.benchmark_config["qd_feedback"]["audit_prompts"]:
            append_json(Path(self.output_dir) / "feedback_prompts.jsonl", dict(
                self.context_builder.last_audit, iteration=self.feedback_iteration,
                attempt=self.feedback_attempt, system=prompt["system"], user=prompt["user"]))
        return prompt

    def _process_iteration_result(self, result, iteration, checkpoint_callback=None, verbose=True):
        super()._process_iteration_result(result, iteration, checkpoint_callback, verbose)
        if not feedback_enabled(self.config.benchmark_config) or not self.feedback_pending:
            return
        pending = self.feedback_pending
        child = Program(**result.child_program_dict) if result.child_program_dict else None
        best = self.database.get_best_program()
        stats = self.database.get_statistics().get("multiagent_qd", {})
        entry = memory_entry(
            pending["parent"], child, iteration=iteration, phase=pending["phase"], error=result.error,
            objectives=self.database.quality_objectives, best_before=pending["best_before"],
            best_after=best.metrics if best else {}, coverage_before=pending["coverage_before"],
            coverage_after=stats.get("occupied_niches", 0))
        self.feedback_memory.append(entry)
        limit = self.config.benchmark_config["qd_feedback"]["memory_entries"]
        self.feedback_memory = self.feedback_memory[-limit:]
        append_json(Path(self.output_dir) / "feedback_history.jsonl", entry)

    def save_suite_state(self, checkpoint):
        super().save_suite_state(checkpoint)
        if feedback_enabled(self.config.benchmark_config):
            path = Path(checkpoint) / "suite_state.json"
            saved = read_json(path)
            saved["qd_feedback_memory"] = self.feedback_memory
            atomic_json(path, saved)

    async def run_discovery(self, start_iteration, max_iterations, checkpoint_callback=None, **kwargs):
        pilot = self.suite_manifest["protocol"]["pilot_proposal_slots"]
        if isinstance(self, ControlledController):
            self.boundary_checkpoint = checkpoint_callback
        if not pilot and not self.database.behavior_descriptor_partition_frozen:
            raise RuntimeError("QD/HQD preset calibration incomplete; refusing an LLM pilot")
        if not self.completed:
            self.save_champion(0)
        if checkpoint_callback and not self.completed:
            checkpoint_callback(0)
        for iteration in range(self.completed + 1, self.completed + max_iterations + 1):
            if self.shutdown_event.is_set():
                break
            if pilot and iteration > pilot:
                freeze_at_budget(self.database)
            result = await self._run_iteration(iteration, retry_times=3)
            self._process_iteration_result(result, iteration, checkpoint_callback=None)
            if pilot and iteration == pilot:
                freeze_at_budget(self.database)
            self.record_iteration(iteration, result.error,
                                  "pilot" if iteration <= pilot else "formal",
                                  checkpoint_callback)
        return self.database.get_best_program()


class SuiteQD(BudgetMixin, DiscoveryController):
    pass


class SuiteHQD(BudgetMixin, HQDController):
    pass


class SuiteAdaptiveHQD(BudgetMixin, AdaptiveHQDController):
    pass


class SuiteCoevolve(BudgetMixin, ControlledController):
    pass


class SuiteAda(AuditMixin, AdaEvolveController):
    async def _run_iteration(self, iteration, checkpoint_callback):
        self.iteration_error = "no accepted child"
        try:
            # Native Ada handles proposal retries, UCB, islands and breakthroughs.
            # Checkpointing is deferred until its native end_iteration has committed.
            await super()._run_iteration(iteration, None)
        except Exception as exc:
            self.iteration_error = repr(exc)
            raise

    def _process_result(self, result, iteration, checkpoint_callback):
        super()._process_result(result, iteration, checkpoint_callback)
        self.iteration_error = result.error

    async def run_discovery(self, start_iteration, max_iterations, checkpoint_callback=None):
        original_end = self.database.end_iteration

        def observed_end(iteration):
            original_end(iteration)
            self.record_iteration(iteration, self.iteration_error, "search", checkpoint_callback)

        self.database.end_iteration = observed_end
        try:
            if checkpoint_callback and not self.completed:
                checkpoint_callback(0)
            return await super().run_discovery(self.completed + 1, max_iterations, None)
        finally:
            self.database.end_iteration = original_end


CONTROLLERS = dict(ada=SuiteAda, qd=SuiteQD, hqd=SuiteHQD,
                   adaptive_hqd=SuiteAdaptiveHQD, coevolve=SuiteCoevolve)
from suite.ablation import METHODS as ABLATION_METHODS
CONTROLLERS.update({method: SuiteCoevolve for method in ABLATION_METHODS})

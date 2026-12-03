"""Preserve native searches; count failed proposals and pilot inside one budget."""
from pathlib import Path
import json
import time

from skydiscover.search.adaevolve.controller import AdaEvolveController
from skydiscover.search.adaptive_hqd.controller import AdaptiveHQDController
from skydiscover.search.adaptive_hqd.database import AdaptiveHQDDatabase
from skydiscover.search.hqd.controller import HQDController
from skydiscover.search.default_discovery_controller import DiscoveryController
from coopbench.storage import append, atomic, source_hash


def freeze_at_budget(db):
    if db.behavior_descriptor_partition_frozen:
        return
    count = len(db.adaptive_pilot_records)
    if count < db.behavior_descriptor_bins:
        raise RuntimeError("Pilot budget exhausted with fewer than three valid policies; do not silently extend")
    db.adaptive_descriptor_pilot_max_size = count
    db.adaptive_next_selection_size = count
    db._freeze_pilot_partition()
    if not db.behavior_descriptor_partition_frozen:
        raise RuntimeError("Adaptive descriptor partition did not freeze")
    db.adaptive_selection_report["budget_limited_valid_policies"] = count


class AuditMixin:
    def record(self, iteration, phase, error, callback):
        if source_hash() != self.config.benchmark_config["coopbench"]["source_hash"]:
            raise RuntimeError("Benchmark source changed during the experiment; stopping")
        self.last_discovery_iteration = self.database.last_iteration = iteration
        best = self.database.get_best_program()
        row = dict(iteration=iteration, phase=phase, error=error, time=time.time(),
                   best_id=best.id if best else None, best_metrics=best.metrics if best else None)
        append(Path(self.output_dir) / "progress.jsonl", row)
        atomic(Path(self.output_dir) / "status.json", row)
        if callback and (iteration % self.config.checkpoint_interval == 0 or
                         iteration in {self.config.benchmark_config["coopbench"]["pilot"], self.config.max_iterations}):
            callback(iteration)

    async def _call_llm(self, system_message, user_message, **kwargs):
        append(Path(self.output_dir) / "prompts.jsonl", dict(time=time.time(), system=system_message, user=user_message))
        return await super()._call_llm(system_message, user_message, **kwargs)


class BudgetQD(AuditMixin, DiscoveryController):
    async def run_discovery(self, start_iteration, max_iterations, checkpoint_callback=None, **kwargs):
        cfg = self.config.benchmark_config["coopbench"]
        for iteration in range(start_iteration, start_iteration + max_iterations):
            if self.shutdown_event.is_set():
                break
            if cfg["method"] == "adaptive_hqd" and iteration > cfg["pilot"]:
                freeze_at_budget(self.database)
                if not self.database.hqd_refinement_started:
                    self.database._start_refinement(iteration, self.database._global_coverage_ratio())
            result = await self._run_iteration(iteration, retry_times=3)
            self._process_iteration_result(result, iteration, checkpoint_callback=None)
            if cfg["method"] == "adaptive_hqd" and iteration == cfg["pilot"]:
                freeze_at_budget(self.database)
            phase = "search" if cfg["method"] == "qd" else "exploration" if iteration <= cfg["pilot"] else "refinement"
            self.record(iteration, phase, result.error, checkpoint_callback)
        return self.database.get_best_program()


class BudgetHQD(BudgetQD, HQDController):
    pass


class BudgetAdaptive(BudgetQD, AdaptiveHQDController):
    pass


class CoopAdaptiveDatabase(AdaptiveHQDDatabase):
    def set_search_iteration(self, iteration):
        self.hqd_active_iteration = iteration if self.behavior_descriptor_partition_frozen else 0


class BudgetAda(AuditMixin, AdaEvolveController):
    async def run_discovery(self, start_iteration, max_iterations, checkpoint_callback=None):
        native_end = self.database.end_iteration
        def end(iteration):
            native_end(iteration)
            self.record(iteration, "search", getattr(self, "iteration_error", None), checkpoint_callback)
        self.database.end_iteration = end
        try:
            return await super().run_discovery(start_iteration, max_iterations, checkpoint_callback=None)
        finally:
            self.database.end_iteration = native_end

    async def _run_iteration(self, iteration, checkpoint_callback):
        self.iteration_error = "no accepted candidate"
        return await super()._run_iteration(iteration, checkpoint_callback)

    def _process_result(self, result, iteration, checkpoint_callback):
        super()._process_result(result, iteration, checkpoint_callback)
        self.iteration_error = result.error


def register():
    from skydiscover.search.registry import register_controller, register_database
    for key, value in dict(adaevolve=BudgetAda, multiagent_qd=BudgetQD,
                           hqd=BudgetHQD, adaptive_hqd=BudgetAdaptive).items():
        register_controller(key, value)
    register_database("adaptive_hqd", CoopAdaptiveDatabase)

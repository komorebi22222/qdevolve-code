"""Single-factor QD ablations on the frozen, shared pursuit/escape game.

Success-only changes performance ordering, not descriptor diversity, metrics or
the enabled pilot's descriptor-selection statistics. No-pilot fixes the public
grid before the initial policy and retains the normal HQD exploration schedule.
"""
from hashlib import sha256
import json
from pathlib import Path

from vmas_suite.configuration import OBJECTIVES, configuration
from vmas_suite.controllers import VMASAdaptiveDatabase
from vmas_suite.budget import TOTAL_SLOTS, PILOT_SLOTS


METHODS = ("qd_full", "qd_success_only", "qd_no_pilot", "qd_no_curriculum")
FIXED_DESCRIPTORS = ("route_side", "turning")
FIXED_EDGES = (1.0 / 3.0, 2.0 / 3.0)
SUCCESS_INSTRUCTION = (
    "The ONLY performance objective is win_rate. Equal win_rate is a performance "
    "tie: worst_opponent_win_rate, mean_win_speed, combined_score and all other "
    "metrics are diagnostic evidence only. They never rank candidates, break "
    "performance ties or justify rejecting an equal-win-rate policy. Preserve "
    "the behavior descriptor archive and use measured failures to propose changes "
    "that increase win_rate."
)


def objectives(method):
    if method not in METHODS:
        raise ValueError(f"Unknown ablation variant: {method}")
    return ["win_rate"] if method == "qd_success_only" else list(OBJECTIVES)


def configure(method, task_name, role, seed, run_dir, schedule_path, source, *,
              total=TOTAL_SLOTS, pilot=PILOT_SLOTS, smoke=False):
    objectives(method)  # Validate before creating an effective configuration.
    success_only = method == "qd_success_only"
    no_pilot = method == "qd_no_pilot"
    effective_pilot = 0 if no_pilot else pilot
    if not smoke and (total != TOTAL_SLOTS or effective_pilot != (0 if no_pilot else PILOT_SLOTS)):
        raise ValueError("Formal ablations require 100 slots per role and 30 pilot slots (0 for no-pilot)")
    raw = configuration("coevolve", task_name, role, seed, run_dir, schedule_path,
                        source, total=total, pilot=effective_pilot, smoke=smoke)
    db = raw["search"]["database"]
    db.update(ablation_success_only=success_only, ablation_no_pilot=no_pilot,
              quality_objectives=objectives(method))
    # This remains the original three-metric pilot selection criterion. It is
    # distinct from candidate performance ordering and is not this ablation.
    if success_only:
        previous = "Quality maximizes win_rate, then worst_opponent_win_rate, then mean_win_speed."
        if previous not in raw["prompt"]["system_message"]:
            raise RuntimeError("Native quality instruction changed; re-audit the ablation prompt")
        raw["prompt"]["system_message"] = raw["prompt"]["system_message"].replace(
            previous, SUCCESS_INSTRUCTION)
    if no_pilot:
        db.update(behavior_descriptor_names=list(FIXED_DESCRIPTORS),
                  adaptive_descriptor_fallback=list(FIXED_DESCRIPTORS),
                  behavior_descriptor_partition="fixed", behavior_descriptor_bins=3,
                  behavior_descriptor_pilot_size=0, adaptive_descriptor_pilot_max_size=0,
                  behavior_descriptor_pilot_seed_program_paths=[],
                  behavior_descriptor_pilot_targets=[], behavior_descriptor_pilot_target_ranges=[])
    raw["llm"].setdefault("extra_body", {})["seed"] = seed
    raw["vmas_task"]["pilot"] = effective_pilot
    raw["vmas_task"]["quality_objectives"] = objectives(method)
    raw["vmas_task"]["ablation"] = dict(
        variant=method, success_only=success_only, no_pilot=no_pilot,
        no_curriculum=method == "qd_no_curriculum",
        score_mode="success_only" if success_only else "lexicographic_quality",
        fixed_descriptors=list(FIXED_DESCRIPTORS) if no_pilot else None,
        fixed_edges={name: list(FIXED_EDGES) for name in FIXED_DESCRIPTORS} if no_pilot else None,
        pilot_selection="disabled_fixed_grid" if no_pilot else "original_adaptive_pilot",
        formal_hqd_exploration="unchanged",
        adaptive_descriptor_quality_metrics="unchanged_when_pilot_enabled",
    )
    return raw


class AblationQDDatabase(VMASAdaptiveDatabase):
    def __init__(self, name, config, **kwargs):
        self.ablation_success_only = bool(getattr(config, "ablation_success_only", False))
        self.ablation_no_pilot = bool(getattr(config, "ablation_no_pilot", False))
        self._adding_no_pilot_initial = False
        if self.ablation_success_only and list(config.quality_objectives) != ["win_rate"]:
            raise ValueError("Success-only requires exactly quality_objectives=['win_rate']")
        super().__init__(name, config, **kwargs)
        if self.ablation_no_pilot:
            # AdaptiveHQD forces a quantile pilot in its constructor. Undo only
            # that initialization, before any initial policy can enter the DB.
            self.behavior_descriptor_partition = config.behavior_descriptor_partition = "fixed"
            self.behavior_descriptor_partition_frozen = True
            self.behavior_descriptor_pilot_size = config.behavior_descriptor_pilot_size = 0
            self.adaptive_descriptor_pilot_min_size = 0
            self.adaptive_descriptor_pilot_max_size = config.adaptive_descriptor_pilot_max_size = 0
            self.adaptive_next_selection_size = 0
            self._set_active_descriptors(FIXED_DESCRIPTORS, self._fixed_edges())
            self.adaptive_selection_reason = "no_pilot_predeclared_fixed_grid"
            self.adaptive_selection_report = dict(
                pilot_disabled=True, selected_descriptors=list(FIXED_DESCRIPTORS),
                selected_edges=self._fixed_edges(), source="predeclared_public_unit_ranges",
                adaptive_selection_performed=False, quantiles_computed=False)
            self._assert_no_pilot()

    @staticmethod
    def _fixed_edges():
        return {name: list(FIXED_EDGES) for name in FIXED_DESCRIPTORS}

    def _assert_no_pilot(self, *, check_edges=True):
        if (self.behavior_descriptor_partition != "fixed" or
                not self.behavior_descriptor_partition_frozen or
                not self.adaptive_descriptor_selected or
                self.adaptive_selected_descriptors != list(FIXED_DESCRIPTORS) or
                self.behavior_descriptor_names != list(FIXED_DESCRIPTORS) or
                self.behavior_descriptor_ranges != {name: (0., 1.) for name in FIXED_DESCRIPTORS} or
                self.behavior_descriptor_bins != 3 or self.behavior_descriptor_pilot_size != 0 or
                self.adaptive_descriptor_pilot_min_size != 0 or
                self.adaptive_descriptor_pilot_max_size != 0 or self.adaptive_next_selection_size != 0 or
                self.adaptive_pilot_records or self.adaptive_selection_attempts or
                self.adaptive_pilot_style_attempts or self.behavior_descriptor_pilot_samples or
                self.behavior_descriptor_pilot_program_ids or
                (check_edges and self.behavior_descriptor_bin_edges != self._fixed_edges())):
            raise RuntimeError("No-pilot invariant violated; refusing execution or resume")

    def _quality_key(self, program):
        key = super()._quality_key(program)
        if not self.ablation_success_only:
            return key
        # The native first two entries are win_rate and negative creation time.
        # A numeric source digest makes equal-time ordering deterministic without
        # adding any performance tiebreak. HQD also negates each tuple element.
        return key + (-int(sha256(program.solution.encode()).hexdigest(), 16),)

    def _fitness_key(self, program):
        return self._quality_key(program) if self.ablation_success_only else super()._fitness_key(program)

    def get_best_program(self, metric=None):
        if not self.ablation_success_only:
            return super().get_best_program(metric)
        best = max(self.programs.values(), key=self._quality_key, default=None)
        self.best_program_id = best.id if best else None
        return best

    def get_top_programs(self, n=10, metric=None):
        if not self.ablation_success_only:
            return super().get_top_programs(n, metric)
        return sorted(self.programs.values(), key=self._quality_key, reverse=True)[:n]

    def _record_pilot_sample(self, program_id, descriptor):
        if self.ablation_no_pilot:
            self._assert_no_pilot()
            return
        return super()._record_pilot_sample(program_id, descriptor)

    def _attempt_adaptive_selection(self):
        if self.ablation_no_pilot:
            raise RuntimeError("Adaptive descriptor selection is disabled for no-pilot")
        return super()._attempt_adaptive_selection()

    def _freeze_pilot_partition(self):
        if self.ablation_no_pilot:
            self._assert_no_pilot()
            return
        return super()._freeze_pilot_partition()

    def _should_migrate(self):
        return False if self._adding_no_pilot_initial else super()._should_migrate()

    def add(self, program, iteration=None, **kwargs):
        initial = (self.ablation_no_pilot and not self.programs and
                   iteration in (None, 0) and not kwargs.get("_is_migration", False))
        before = list(self.island_generations) if initial else None
        self._adding_no_pilot_initial = initial
        try:
            result = super().add(program, iteration=iteration, **kwargs)
        finally:
            self._adding_no_pilot_initial = False
        if initial:
            # The initial policy is available in the fixed grid, but it is not
            # a proposal. The first formal HQD slot must therefore remain one.
            self.island_generations[:] = before
        if self.ablation_no_pilot:
            self._assert_no_pilot()
        return result

    def sample(self, num_context_programs=4, **kwargs):
        if self.ablation_no_pilot:
            self._assert_no_pilot()
        return super().sample(num_context_programs=num_context_programs, **kwargs)

    def save(self, path=None, iteration=0):
        if self.ablation_no_pilot:
            self._assert_no_pilot()
        return super().save(path=path, iteration=iteration)

    def load(self, path):
        if self.ablation_no_pilot:
            # Validate raw state before native loaders can normalize or discard
            # malformed pilot records or overwrite the predeclared descriptor pair.
            metadata = json.loads((Path(path) / "openevolve_native_metadata.json").read_text())
            adaptive = metadata.get("adaptive_hqd", {})
            qd = metadata.get("multiagent_qd", {})
            if (not adaptive.get("selected") or
                    adaptive.get("selected_descriptors") != list(FIXED_DESCRIPTORS) or
                    adaptive.get("selected_edges") != self._fixed_edges() or
                    any(adaptive.get(k) for k in ("pilot_records", "selection_attempts", "pilot_style_attempts")) or
                    adaptive.get("next_selection_size") != 0 or qd.get("partition") != "fixed" or
                    not qd.get("partition_frozen") or
                    any(qd.get(k) for k in ("pilot_samples", "pilot_program_ids"))):
                raise RuntimeError("Checkpoint contains a pilot or a different fixed grid")
        super().load(path)
        if self.ablation_no_pilot:
            self._assert_no_pilot(check_edges=False)
            # Native fixed grids derive coordinates from ranges, so the loader
            # clears these redundant display edges. Keep the audit representation.
            self.behavior_descriptor_bin_edges = self._fixed_edges()
            self._assert_no_pilot()

"""Single-factor MCTF ablations; preserved scoring and shared course boundaries."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from skydiscover.search.adaptive_hqd.database import AdaptiveHQDDatabase

METHODS = ("qd_full", "qd_success_only", "qd_no_pilot", "qd_no_curriculum")
FIXED_DESCRIPTORS = ("team_forward_depth", "anchor_role_rotation")
FIXED_EDGES = (1.0 / 3.0, 2.0 / 3.0)
SUCCESS_INSTRUCTION = (
    "The ONLY performance objective is official_opponent_wins. Equal counts are "
    "performance ties: capture margins, grab margins, combined_score and dense "
    "tie-break metrics are diagnostic only, never secondary ranking objectives. "
    "The existing score-win predicate (combined_score > 0) is unchanged; this "
    "training count is distinct from capture-based final evaluation points. "
    "Keep the behavior archive and diagnose failures to increase this win count."
)


def configure(method, model, seed, output, *, iterations=None, pilot=None,
              api_base="http://127.0.0.1:8001/v1", smoke=False, feedback="stable"):
    from suite.configuration import configuration
    if method not in METHODS:
        raise ValueError("Unknown MCTF ablation")
    if feedback != "stable":
        raise ValueError("Ablations require stable feedback to isolate quality ordering")
    success_only, no_pilot = method == "qd_success_only", method == "qd_no_pilot"
    if not smoke and (iterations not in (None, 100) or pilot not in (None, 30, 0) or
                      (pilot == 0 and not no_pilot)):
        raise ValueError("Paper ablations require 100 total slots and 30 pilot slots (0 for no-pilot)")
    total = 6 if smoke else 100
    enabled_pilot = 2 if smoke else 30
    raw = configuration("coevolve", model, seed, output, iterations=total,
                        pilot=enabled_pilot, api_base=api_base, smoke=smoke, feedback=feedback)
    raw["max_iterations"] = total
    db = raw["search"]["database"]
    db.update(ablation_success_only=success_only, ablation_no_pilot=no_pilot)
    if success_only:
        db["quality_objectives"] = ["official_opponent_wins"]
        prompt = raw["prompt"]["system_message"]
        before, after = prompt.split("SCORING:", 1)
        _, after = after.split("ADAPTIVE HQD:", 1)
        raw["prompt"]["system_message"] = before + "SCORING:\n" + SUCCESS_INSTRUCTION + "\n\nADAPTIVE HQD:" + after
    if no_pilot:
        db.update(behavior_descriptor_names=list(FIXED_DESCRIPTORS),
                  adaptive_descriptor_fallback=list(FIXED_DESCRIPTORS),
                  behavior_descriptor_partition="fixed", behavior_descriptor_bins=3,
                  behavior_descriptor_pilot_size=0, adaptive_descriptor_pilot_max_size=0,
                  behavior_descriptor_pilot_seed_program_paths=[],
                  behavior_descriptor_pilot_targets=[], behavior_descriptor_pilot_target_ranges=[])
        prompt = raw["prompt"]["system_message"]
        before, after = prompt.split("ADAPTIVE HQD:", 1)
        _, after = after.split("REQUIREMENTS:", 1)
        raw["prompt"]["system_message"] = (before + "FIXED-GRID HQD:\n"
            "There is no pilot or calibration. The archive starts with the public fixed "
            "team_forward_depth / anchor_role_rotation descriptors, each split at 1/3 and 2/3. "
            "Follow the supplied exploration/refinement niche while improving game quality.\n\n"
            "REQUIREMENTS:" + after)
    raw["llm"].setdefault("extra_body", {})["seed"] = seed
    raw["mctf_ablation"] = dict(
        version="mctf_qd_ablation_v1", variant=method, success_only=success_only,
        no_pilot=no_pilot, no_curriculum=method == "qd_no_curriculum",
        score_mode="success_only" if success_only else "lexicographic_quality",
        pilot_proposal_slots=0 if no_pilot else enabled_pilot,
        total_proposal_slots=total,
        global_stage_boundaries=([0, 2, 4, 6] if no_pilot else [2, 4, 6]) if smoke
                                else ([0, 30, 60, 90, 100] if no_pilot else [30, 60, 90, 100]),
        quality_objectives=list(db["quality_objectives"]),
        training_win_predicate="combined_score > 0 (historical definition, unchanged)",
        final_points="capture-margin win=1, draw=0.5, loss=0; independent evaluation",
        fixed_descriptors=list(FIXED_DESCRIPTORS) if no_pilot else None,
        fixed_edges={name: list(FIXED_EDGES) for name in FIXED_DESCRIPTORS} if no_pilot else None,
        pilot_selection="disabled_fixed_grid" if no_pilot else "original_adaptive_pilot",
        adaptive_descriptor_quality_metrics="unchanged_when_pilot_enabled",
        formal_hqd_exploration="unchanged",
    )
    return raw


def register_database():
    from skydiscover.search.registry import register_database as register
    register("adaptive_hqd", AblationQDDatabase)


class AblationQDDatabase(AdaptiveHQDDatabase):
    def __init__(self, name, config, **kwargs):
        self.ablation_success_only = bool(getattr(config, "ablation_success_only", False))
        self.ablation_no_pilot = bool(getattr(config, "ablation_no_pilot", False))
        self._adding_no_pilot_initial = False
        if self.ablation_success_only and list(config.quality_objectives) != ["official_opponent_wins"]:
            raise ValueError("Success-only requires exactly quality_objectives=['official_opponent_wins']")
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
        # The native first two entries are official_opponent_wins and negative creation time.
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

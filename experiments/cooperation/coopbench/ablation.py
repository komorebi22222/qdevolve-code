"""Factorial ablations of candidate quality ranking and the descriptor pilot.

All physics, metrics, diagnostic feedback, proposal slots and QD cells remain
native. Success-only replaces performance ordering, not the behavior archive.
The pilot's descriptor-selection statistics remain unchanged when enabled.
"""
import hashlib
import re

from coopbench import ROOT
from coopbench.optimization import (
    CooperativeQDController, CooperativeQDDatabase, configure as native_configure,
)
from skydiscover.context_builder.default import DefaultContextBuilder
from skydiscover.context_builder.utils import prog_attr

METHODS = ("qd_full", "qd_success_only", "qd_no_pilot", "qd_success_only_no_pilot")
FIXED_DESCRIPTORS = ("dispersion", "motion_alignment")
FIXED_EDGES = [1.0 / 3.0, 2.0 / 3.0]
SUCCESS_INSTRUCTION = (
    "Success count (equivalently success rate on the common scene panel) is the ONLY "
    "performance objective. Quality, safety and continuous metrics are diagnostic "
    "evidence only: they never rank candidates, break performance ties, or reject "
    "equal-success candidates. Use them to understand failures and propose mechanisms "
    "that increase success. Preserve the public definition of a successful scene."
)


def configure(method, model, seed, output, source, *, task, total=100, pilot=30,
              smoke=False, api_base="http://127.0.0.1:8001/v1"):
    if method not in METHODS:
        raise ValueError(f"Unknown ablation variant: {method}")
    no_pilot = method in {"qd_no_pilot", "qd_success_only_no_pilot"}
    success_only = method in {"qd_success_only", "qd_success_only_no_pilot"}
    if no_pilot and pilot != 0:
        raise ValueError("No-pilot variants require pilot=0")
    if not smoke and (model != "qwen" or total != 100 or pilot != (0 if no_pilot else 30)):
        raise ValueError("Formal ablations require Qwen, 100 slots, and pilot30 or pilot0")
    raw = native_configure("adaptive_hqd", model, seed, output, source, task=task,
                           total=total, pilot=pilot, smoke=smoke, api_base=api_base,
                           allow_no_pilot=no_pilot)
    raw["llm"]["extra_body"]["seed"] = seed
    db = raw["search"]["database"]
    db.update(coop_success_only=success_only, coop_no_pilot=no_pilot)
    if success_only:
        db["quality_objectives"] = ["success_count"]
        raw["prompt"]["system_message"] = raw["prompt"]["system_message"].replace(
            "Maximize success count, then worst quality bin, mean quality bin, safety bin. All quality\n"
            "bins have precision .01. Dense quality does not count as a success.",
            SUCCESS_INSTRUCTION + " Dense quality does not count as a success.",
        )
    if no_pilot:
        db.update(behavior_descriptor_names=list(FIXED_DESCRIPTORS),
                  behavior_descriptor_partition="fixed", behavior_descriptor_bins=3,
                  behavior_descriptor_pilot_size=0, adaptive_descriptor_pilot_max_size=0,
                  behavior_descriptor_pilot_seed_program_paths=[],
                  behavior_descriptor_pilot_targets=[], behavior_descriptor_pilot_target_ranges=[],
                  hqd_exploration_min_iterations=0, hqd_exploration_max_iterations=0)
    wrapper = ROOT / "paper.py"
    raw["coopbench"]["ablation"] = dict(
        variant=method, success_only=success_only, no_pilot=no_pilot,
        score_mode="success_only" if success_only else "lexicographic_quality",
        wrapper_sha256=hashlib.sha256(wrapper.read_bytes()).hexdigest(),
        pilot_selection="disabled_fixed_grid" if no_pilot else "original_adaptive_pilot",
        fixed_descriptors=list(FIXED_DESCRIPTORS) if no_pilot else None,
        fixed_ranges={name: [0.0, 1.0] for name in FIXED_DESCRIPTORS} if no_pilot else None,
        fixed_edges={name: list(FIXED_EDGES) for name in FIXED_DESCRIPTORS} if no_pilot else None,
        metrics_and_diagnostic_feedback="unchanged",
        adaptive_descriptor_quality_metrics="unchanged_when_pilot_enabled",
    )
    return raw


def selection_key(result, method):
    if method not in METHODS:
        raise ValueError(f"Unknown ablation variant: {method}")
    if method in {"qd_success_only", "qd_success_only_no_pilot"}:
        return (result["metrics"]["success_count"],)
    from coopbench.run import selection_key as native_selection_key
    return native_selection_key(result)


class AblationQDDatabase(CooperativeQDDatabase):
    def __init__(self, name, config, **kwargs):
        self.coop_success_only = bool(getattr(config, "coop_success_only", False))
        self.coop_no_pilot = bool(getattr(config, "coop_no_pilot", False))
        super().__init__(name, config, **kwargs)
        if self.coop_no_pilot:
            # AdaptiveHQD initializes pilot machinery unconditionally. Disable it
            # before any initial policy is evaluated/added; no pilot is executed.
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
                adaptive_selection_performed=False, quantiles_computed=False,
            )
            self._assert_no_pilot()

    @staticmethod
    def _fixed_edges():
        return {name: list(FIXED_EDGES) for name in FIXED_DESCRIPTORS}

    def _assert_no_pilot(self):
        if (not self.behavior_descriptor_partition_frozen or
                self.behavior_descriptor_partition != "fixed" or
                self.behavior_descriptor_names != list(FIXED_DESCRIPTORS) or
                self.behavior_descriptor_bins != 3 or
                self.behavior_descriptor_ranges != {name: (0.0, 1.0) for name in FIXED_DESCRIPTORS} or
                self.adaptive_pilot_records or self.adaptive_selection_attempts or
                self.adaptive_pilot_style_attempts or self.behavior_descriptor_pilot_samples or
                self.behavior_descriptor_pilot_program_ids):
            raise RuntimeError("No-pilot invariant violated; cannot execute or resume this run")

    def _freeze_pilot_partition(self):
        if self.coop_no_pilot:
            self._assert_no_pilot()
            return
        return super()._freeze_pilot_partition()

    def load(self, path):
        super().load(path)
        if self.coop_no_pilot:
            self._assert_no_pilot()
            # Native fixed-grid load derives boundaries from ranges and drops
            # this redundant display field. Restore it solely for audit output.
            self.behavior_descriptor_bin_edges = self._fixed_edges()

    def _fitness_key(self, program):
        if self.coop_success_only:
            return self._quality_key(program)
        return super()._fitness_key(program)

    def get_best_program(self, metric=None):
        if not self.coop_success_only:
            return super().get_best_program(metric)
        best = max(self.programs.values(), key=self._quality_key, default=None)
        self.best_program_id = best.id if best else None
        return best

    def get_top_programs(self, n=10, metric=None):
        if not self.coop_success_only:
            return super().get_top_programs(n, metric)
        return sorted(self.programs.values(), key=self._quality_key, reverse=True)[:n]

    def sample(self, num_context_programs=2, **kwargs):
        parent, context = super().sample(num_context_programs, **kwargs)
        if self.coop_no_pilot:
            parent = {label.replace("The diversity pilot is complete", "The predeclared fixed archive is ready"): p
                      for label, p in parent.items()}
            context = {label.replace("Complementary pilot elites", "Complementary archive elites"): programs
                       for label, programs in context.items()}
        if self.coop_success_only:
            parent = {label.replace(
                "after all scenes succeed, improve continuous quality without losing success.",
                "after all scenes succeed, preserve success; equal-success candidates are tied.",
            ).replace("when it improves task quality", "when it improves success count"): p
                for label, p in parent.items()}
        return parent, context


class SuccessOnlyContextBuilder(DefaultContextBuilder):
    """Keep full diagnostic evidence; rank and interpret history by success."""
    def __init__(self, config):
        super().__init__(config)
        # Rewrite only this builder's private template prose BEFORE rendering.
        # Case-insensitive matching covers full/diff/from-scratch/system/image
        # templates; inserted diagnostic metrics and candidate code stay exact.
        # The normal/full-profile builder keeps the original template strings.
        for name, template in self.template_manager.templates.items():
            template = re.sub(r"\bcombined[ _]+score\b", "success_count", template,
                              flags=re.IGNORECASE)
            template = template.replace(
                "The system maintains diversity across these dimensions: score, complexity.",
                "The system maintains diversity across the configured behavior descriptor dimensions.",
            ).replace(
                "Different solutions with similar success_count but different features are valuable.",
                "Different solutions with equal success_count but different behavior descriptors are valuable.",
            ).replace(
                "Different prompts with similar success_count but different strategies are valuable.",
                "Different prompts with equal success_count but different strategies are valuable.",
            )
            self.template_manager.templates[name] = template

    def _previous_attempt_key(self, program):
        return (float(prog_attr(program, "metrics", {}).get("success_count", 0)),
                -float(prog_attr(program, "timestamp", 0)))

    def _identify_improvement_areas(self, current_program, metrics, previous_programs):
        current = float(metrics.get("success_count", 0))
        areas = []
        if previous_programs:
            previous = float(prog_attr(previous_programs[-1], "metrics", {}).get("success_count", 0))
            if current > previous:
                areas.append(f"Success count improved: {previous:g} -> {current:g}")
            elif current < previous:
                areas.append(f"Success count declined: {previous:g} -> {current:g}. Consider revising recent changes.")
            else:
                areas.append(f"Success count unchanged at {current:g}; dense metric changes do not break this tie.")
        threshold = self.context_config.suggest_simplification_after_chars
        if threshold and len(current_program) > threshold:
            areas.append(f"Consider simplifying - solution length exceeds {threshold} characters")
        if not areas:
            areas.append("Focus on improving success_count, the sole performance objective")
        return "\n".join(f"- {area}" for area in areas)

    @staticmethod
    def _determine_outcome(program_metrics, parent_metrics):
        current = program_metrics.get("success_count")
        previous = parent_metrics.get("success_count", 0)
        if isinstance(current, (int, float)) and isinstance(previous, (int, float)):
            if current > previous:
                return "Improvement in success_count"
            if current < previous:
                return "Regression in success_count"
        return "No change in success_count"


class AblationQDController(CooperativeQDController):
    def _init_context_builder(self):
        if self._success_only():
            self.context_builder = SuccessOnlyContextBuilder(self.config)
        else:
            super()._init_context_builder()

    def _success_only(self):
        return bool(getattr(self.database, "coop_success_only", False))

    def _candidate_rejection(self, parent, child_metrics):
        if not self._success_only():
            return super()._candidate_rejection(parent, child_metrics)
        sample = getattr(self.database, "coop_sample", {})
        operator = sample.get("operator")
        if operator in {None, "structural_pilot", "diverse"} or (
                operator == "feasibility" and sample.get("beam") == "restart"):
            return None
        child_success = float(child_metrics.get("success_count", 0))
        parent_success = float(parent.metrics.get("success_count", 0))
        if child_success < parent_success:
            return ("SUCCESS_GATE: candidate regressed in the sole performance objective; "
                    f"parent success_count={parent_success}, candidate={child_success}. "
                    "Repair the measured success regression.")
        # Equal success is always a performance tie, irrespective of all dense
        # quality, raw reachability, safety bins, or collision diagnostics.
        return None

    def _build_prompt(self, current_program, context_programs, failed_attempts):
        prompt = super()._build_prompt(current_program, context_programs, failed_attempts)
        if not self._success_only():
            return prompt
        replacements = {
            "QUALITY-PRESERVING QD REFINEMENT:": "SUCCESS-ONLY QD REFINEMENT:",
            "Success count remains the first objective. Preserve it before reducing geometric/tracking error.":
                SUCCESS_INSTRUCTION,
            "Success count dominates every dense metric.": SUCCESS_INSTRUCTION,
            "Continuous progress is measured by": "Diagnostic continuous progress is measured by",
            "Continuous quality is": "Diagnostic continuous quality is",
        }
        for key, value in replacements.items():
            prompt["system"] = prompt["system"].replace(key, value)
        # Pilot prose can describe diversity, but never create a second
        # performance objective. Keep its measured feedback and style prompts.
        prompt["system"] += "\n" + SUCCESS_INSTRUCTION + "\n"
        return prompt


def register():
    from skydiscover.search.registry import register_controller, register_database
    register_database("adaptive_hqd", AblationQDDatabase)
    register_controller("adaptive_hqd", AblationQDController)

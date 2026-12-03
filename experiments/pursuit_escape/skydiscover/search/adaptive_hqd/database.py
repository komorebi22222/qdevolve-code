"""Descriptor-adaptive hierarchical quality-diversity search.

The pilot records a broad behavior vector without committing the archive to a
particular two-dimensional projection.  Once enough valid policies have been
observed, the database selects a stable, interpretable descriptor pair,
freezes quantile bins, rebuilds the archive, and delegates subsequent search
to the regular two-layer HQD implementation.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import os
from bisect import bisect_right
from collections import Counter
from statistics import median
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from skydiscover.config import DatabaseConfig
from skydiscover.search.base_database import Program
from skydiscover.search.hqd.database import HierarchicalQDDatabase

logger = logging.getLogger(__name__)

_TARGET_ISLAND_INFO_PREFIX = "multiagent_qd_target_island:"
_ADAPTIVE_STYLE_FIELD = "adaptive_hqd_pilot_style="

_DEFAULT_STYLE_PROMPTS = (
    "Use fixed roles with one attacker and two defenders.",
    "Use fixed roles with two attackers and one defender.",
    "Use coordinated three-agent forward pressure while preserving valid returns.",
    "Use a home-biased defense with explicit counterattack transitions.",
    "Rotate the rear anchor deliberately among all three agents.",
    "Use a fixed rear anchor while the other agents exchange attack and support roles.",
    "Use synchronized incursions in which multiple attackers cross together.",
    "Use staggered or decoy incursions rather than synchronized movement.",
    "Maintain a territorial split with one home-side anchor and forward agents.",
    "Use a compact formation whose agents stay close while advancing or retreating.",
    "Use a deliberately wide formation with distinct lanes and responsibilities.",
    "Reassign roles reactively when agents are tagged, carry the flag, or lose position.",
)


class AdaptiveHQDDatabase(HierarchicalQDDatabase):
    """Discover a descriptor pair during a diversity-first pilot, then run HQD."""

    def __init__(self, name: str, config: DatabaseConfig, **kwargs: Any):
        candidates = [
            str(value).strip()
            for value in (getattr(config, "adaptive_descriptor_candidates", None) or [])
            if str(value).strip()
        ]
        if len(set(candidates)) < 2:
            raise ValueError("adaptive_descriptor_candidates must contain at least two names")
        if len(candidates) != len(set(candidates)):
            raise ValueError("adaptive_descriptor_candidates must not contain duplicates")
        self.adaptive_descriptor_candidates = candidates

        fallback = [
            str(value).strip()
            for value in (
                getattr(config, "adaptive_descriptor_fallback", None)
                or getattr(config, "behavior_descriptor_names", None)
                or []
            )
            if str(value).strip()
        ]
        if len(fallback) != 2 or len(set(fallback)) != 2 or not set(fallback) <= set(candidates):
            raise ValueError("adaptive_descriptor_fallback must contain two candidate descriptors")
        self.adaptive_descriptor_fallback = fallback

        # MultiAgentQD needs a temporary pair before adaptive selection.  It is
        # replaced atomically when the pilot freezes.
        config.behavior_descriptor_names = list(fallback)
        config.behavior_descriptor_partition = "pilot_quantile"

        configured_bins = max(2, int(getattr(config, "behavior_descriptor_bins", 3)))
        self.adaptive_descriptor_pilot_min_size = max(
            configured_bins, int(getattr(config, "behavior_descriptor_pilot_size", 36))
        )
        config.behavior_descriptor_pilot_size = self.adaptive_descriptor_pilot_min_size
        self.adaptive_descriptor_pilot_max_size = max(
            self.adaptive_descriptor_pilot_min_size,
            int(getattr(config, "adaptive_descriptor_pilot_max_size", 60)),
        )
        self.adaptive_descriptor_pilot_batch_size = max(
            1, int(getattr(config, "adaptive_descriptor_pilot_batch_size", 12))
        )

        self.adaptive_descriptor_min_middle_width = max(
            0.0, float(getattr(config, "adaptive_descriptor_min_middle_width", 0.08))
        )
        self.adaptive_descriptor_min_robust_span = max(
            0.0, float(getattr(config, "adaptive_descriptor_min_robust_span", 0.15))
        )
        self.adaptive_descriptor_min_unique_ratio = self._unit_interval(
            getattr(config, "adaptive_descriptor_min_unique_ratio", 0.50)
        )
        self.adaptive_descriptor_max_dominant_fraction = self._unit_interval(
            getattr(config, "adaptive_descriptor_max_dominant_fraction", 0.30)
        )
        self.adaptive_descriptor_max_noise_to_width = max(
            0.0, float(getattr(config, "adaptive_descriptor_max_noise_to_width", 0.50))
        )
        self.adaptive_descriptor_max_abs_correlation = self._unit_interval(
            getattr(config, "adaptive_descriptor_max_abs_correlation", 0.80)
        )
        self.adaptive_descriptor_min_joint_cells = max(
            1, int(getattr(config, "adaptive_descriptor_min_joint_cells", 7))
        )
        self.adaptive_descriptor_require_distinct_families = bool(
            getattr(config, "adaptive_descriptor_require_distinct_families", True)
        )
        self.adaptive_descriptor_families = {
            str(key): str(value).strip()
            for key, value in (getattr(config, "adaptive_descriptor_families", None) or {}).items()
        }
        if self.adaptive_descriptor_require_distinct_families:
            missing_families = [
                name
                for name in self.adaptive_descriptor_candidates
                if not self.adaptive_descriptor_families.get(name)
            ]
            if missing_families:
                raise ValueError(
                    "Adaptive descriptor family labels are required for all candidates: "
                    f"missing={missing_families}"
                )
        self.adaptive_descriptor_quality_metrics = [
            str(value)
            for value in (getattr(config, "adaptive_descriptor_quality_metrics", None) or [])
            if str(value).strip()
        ]
        self.adaptive_descriptor_retain_pilot_elites = bool(
            getattr(config, "adaptive_descriptor_retain_pilot_elites", True)
        )
        self.adaptive_descriptor_start_refinement_when_covered = bool(
            getattr(config, "adaptive_descriptor_start_refinement_when_covered", True)
        )
        self.adaptive_pilot_context_size = max(
            0, int(getattr(config, "adaptive_pilot_context_size", 2))
        )
        configured_styles = [
            str(value).strip()
            for value in (getattr(config, "adaptive_pilot_style_prompts", None) or [])
            if str(value).strip()
        ]
        self.adaptive_pilot_style_prompts = configured_styles or list(_DEFAULT_STYLE_PROMPTS)

        raw_ranges = getattr(config, "behavior_descriptor_ranges", None) or {}
        self.adaptive_descriptor_ranges: Dict[str, Tuple[float, float]] = {}
        for candidate in self.adaptive_descriptor_candidates:
            raw_range = raw_ranges.get(candidate, (0.0, 1.0))
            if not isinstance(raw_range, (list, tuple)) or len(raw_range) != 2:
                raise ValueError(f"Adaptive descriptor {candidate!r} requires a two-value range")
            lo, hi = float(raw_range[0]), float(raw_range[1])
            if not math.isfinite(lo) or not math.isfinite(hi) or hi <= lo:
                raise ValueError(
                    f"Invalid adaptive descriptor range for {candidate!r}: {raw_range}"
                )
            self.adaptive_descriptor_ranges[candidate] = (lo, hi)

        self.adaptive_descriptor_selected = False
        self.adaptive_selected_descriptors: List[str] = []
        self.adaptive_pilot_records: List[Dict[str, Any]] = []
        self.adaptive_next_selection_size = self.adaptive_descriptor_pilot_min_size
        self.adaptive_selection_attempts: List[Dict[str, Any]] = []
        self.adaptive_selection_report: Dict[str, Any] = {}
        self.adaptive_selection_reason: Optional[str] = None
        self.adaptive_pilot_style_attempts: Counter[str] = Counter()

        super().__init__(name, config, **kwargs)

        total_cells = self.behavior_descriptor_bins ** 2
        self.adaptive_descriptor_min_joint_cells = min(
            total_cells, self.adaptive_descriptor_min_joint_cells
        )
        logger.info(
            "AdaptiveHQDDatabase: candidates=%s, pilot=%d..%d batch=%d, "
            "fallback=%s, selected=%s",
            self.adaptive_descriptor_candidates,
            self.adaptive_descriptor_pilot_min_size,
            self.adaptive_descriptor_pilot_max_size,
            self.adaptive_descriptor_pilot_batch_size,
            self.adaptive_descriptor_fallback,
            self.adaptive_selected_descriptors or None,
        )

    @staticmethod
    def _unit_interval(value: Any) -> float:
        return min(1.0, max(0.0, float(value)))

    def set_search_iteration(self, iteration: int) -> None:
        """Expose a formal iteration that excludes adaptive pilot attempts."""
        del iteration
        if not self.behavior_descriptor_partition_frozen:
            self.hqd_active_iteration = 0
            return
        self.hqd_active_iteration = sum(self.island_generations) + 1

    def sample(
        self, num_context_programs: Optional[int] = 4, **kwargs: Any
    ) -> Tuple[Dict[str, Program], Dict[str, List[Program]]]:
        """Use diversity-oriented prompts until a descriptor pair is frozen."""
        if self.behavior_descriptor_partition_frozen:
            return super().sample(num_context_programs=num_context_programs, **kwargs)
        if not self.programs:
            raise ValueError("Cannot sample: no programs in database")

        target_island = self.current_island
        self.current_island = (target_island + 1) % self.num_islands
        parent = self._adaptive_pilot_parent()
        style_index = min(
            range(len(self.adaptive_pilot_style_prompts)),
            key=lambda index: (self.adaptive_pilot_style_attempts[str(index)], index),
        )
        style = self.adaptive_pilot_style_prompts[style_index]
        self.adaptive_pilot_style_attempts[str(style_index)] += 1

        requested_context = 0 if num_context_programs is None else int(num_context_programs)
        context_limit = min(max(0, requested_context), self.adaptive_pilot_context_size)
        context = self._adaptive_pilot_context(parent, context_limit)
        machine_header = (
            f"{_TARGET_ISLAND_INFO_PREFIX}{target_island} | "
            f"{_ADAPTIVE_STYLE_FIELD}{style_index}"
        )
        instruction = (
            "## IMPORTANT: ADAPTIVE HQD DIVERSITY PILOT\n"
            "This pilot discovers behaviorally different, viable team strategies before "
            "choosing the final archive descriptors. Diversity is the primary objective; "
            "do not merely tune numeric constants or maximize the current score. Make a "
            "structural change to roles, coordination, switching, formation, or timing, "
            "while keeping the policy deterministic and competition-capable.\n"
            f"Requested structural style: {style}"
        )
        return (
            {f"{machine_header}\n\n{instruction}": parent},
            {"Adaptive HQD diverse pilot references": context},
        )

    def _adaptive_pilot_parent(self) -> Program:
        if self.initial_program_id and self.initial_program_id in self.programs:
            return self.programs[self.initial_program_id]
        if self.behavior_descriptor_pilot_program_ids:
            program_id = self.behavior_descriptor_pilot_program_ids[0]
            if program_id in self.programs:
                return self.programs[program_id]
        return min(
            self.programs.values(),
            key=lambda program: (program.iteration_found, program.timestamp, program.id),
        )

    def _adaptive_pilot_context(self, parent: Program, limit: int) -> List[Program]:
        if limit <= 0:
            return []
        novelty = self._pilot_novelty_by_program()
        candidates = [
            self.programs[record["program_id"]]
            for record in self.adaptive_pilot_records
            if record["program_id"] != parent.id and record["program_id"] in self.programs
        ]
        candidates.sort(
            key=lambda program: (-novelty.get(program.id, 0.0), program.iteration_found, program.id)
        )
        return candidates[:limit]

    def _pilot_novelty_by_program(self) -> Dict[str, float]:
        records = self.adaptive_pilot_records
        if len(records) <= 1:
            return {record["program_id"]: 0.0 for record in records}
        vectors = {
            record["program_id"]: self._normalized_vector(record["values"]) for record in records
        }
        novelty: Dict[str, float] = {}
        for program_id, vector in vectors.items():
            distances = [
                self._euclidean(vector, other)
                for other_id, other in vectors.items()
                if other_id != program_id
            ]
            novelty[program_id] = min(distances) if distances else 0.0
        return novelty

    def _normalized_vector(self, values: Dict[str, float]) -> List[float]:
        normalized = []
        for name in self.adaptive_descriptor_candidates:
            lo, hi = self.adaptive_descriptor_ranges[name]
            normalized.append((float(values[name]) - lo) / (hi - lo))
        return normalized

    @staticmethod
    def _euclidean(left: Sequence[float], right: Sequence[float]) -> float:
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))

    def _prepare_program_for_qd(self, program: Program) -> Dict[str, float]:
        if not self.adaptive_descriptor_selected:
            values, noise = self._extract_adaptive_vector(program)
            program.metadata = dict(program.metadata or {})
            program.metadata["adaptive_behavior_vector"] = values
            program.metadata["adaptive_behavior_noise"] = noise
        return super()._prepare_program_for_qd(program)

    def _extract_adaptive_vector(
        self, program: Program
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        metadata = program.metadata if isinstance(program.metadata, dict) else {}
        cached = metadata.get("adaptive_behavior_vector")
        cached_noise = metadata.get("adaptive_behavior_noise")
        if isinstance(cached, dict) and all(
            self._finite_number(cached.get(name)) for name in self.adaptive_descriptor_candidates
        ):
            return (
                {
                    name: self._clip_adaptive_value(name, float(cached[name]))
                    for name in self.adaptive_descriptor_candidates
                },
                {
                    name: max(0.0, float((cached_noise or {}).get(name, 0.0)))
                    for name in self.adaptive_descriptor_candidates
                },
            )

        artifacts = program.artifacts if isinstance(program.artifacts, dict) else {}
        raw_artifact = artifacts.get(self.behavior_descriptor_key)
        artifact_values: Dict[str, Any] = {}
        if isinstance(raw_artifact, dict):
            artifact_values = (
                raw_artifact.get("values", {})
                if isinstance(raw_artifact.get("values"), dict)
                else raw_artifact
            )

        values: Dict[str, float] = {}
        noise: Dict[str, float] = {}
        missing = []
        for name in self.adaptive_descriptor_candidates:
            raw_value = artifact_values.get(name, program.metrics.get(name))
            if not self._finite_number(raw_value):
                missing.append(name)
                continue
            values[name] = self._clip_adaptive_value(name, float(raw_value))
            raw_noise = program.metrics.get(f"{name}_std", 0.0)
            noise[name] = max(0.0, float(raw_noise)) if self._finite_number(raw_noise) else 0.0
        if missing:
            raise ValueError(
                f"Program {program.id} is missing adaptive descriptor candidate(s) "
                f"{missing}. Available metric keys: {sorted(program.metrics)}"
            )
        return values, noise

    @staticmethod
    def _finite_number(value: Any) -> bool:
        return isinstance(value, (int, float)) and math.isfinite(float(value))

    def _clip_adaptive_value(self, name: str, value: float) -> float:
        lo, hi = self.adaptive_descriptor_ranges[name]
        return min(hi, max(lo, float(value)))

    def _record_pilot_sample(self, program_id: str, descriptor: Dict[str, float]) -> None:
        del descriptor
        if (
            self.behavior_descriptor_partition_frozen
            or program_id in self.behavior_descriptor_pilot_program_ids
        ):
            return
        program = self.programs.get(program_id)
        if program is None:
            return

        values, noise = self._extract_adaptive_vector(program)
        style_index = self._pilot_style_index(program)
        record = {
            "program_id": program_id,
            "values": values,
            "noise": noise,
            "style_index": style_index,
        }
        self.adaptive_pilot_records.append(record)
        self.behavior_descriptor_pilot_program_ids.append(program_id)
        self.behavior_descriptor_pilot_samples.append(
            {name: values[name] for name in self.behavior_descriptor_names}
        )
        program.metadata = dict(program.metadata or {})
        program.metadata["adaptive_hqd_pilot"] = True
        program.metadata["adaptive_hqd_pilot_style"] = style_index

        if len(self.adaptive_pilot_records) >= self.adaptive_next_selection_size:
            self._attempt_adaptive_selection()

    @staticmethod
    def _pilot_style_index(program: Program) -> Optional[int]:
        parent_info = program.parent_info
        if not isinstance(parent_info, (list, tuple)) or not parent_info:
            return None
        first_line = str(parent_info[0]).splitlines()[0]
        for part in first_line.split("|"):
            part = part.strip()
            if part.startswith(_ADAPTIVE_STYLE_FIELD):
                try:
                    return int(part[len(_ADAPTIVE_STYLE_FIELD) :])
                except ValueError:
                    return None
        return None

    def get_additional_search_iterations(self) -> int:
        """Request enough valid warm-up candidates for the next selection attempt."""
        if not self.exclude_pilot_from_search_budget or self.behavior_descriptor_partition_frozen:
            return 0
        return max(0, self.adaptive_next_selection_size - len(self.adaptive_pilot_records))

    def _freeze_pilot_partition(self) -> None:
        """Replace fixed-pair pilot freezing with adaptive pair selection."""
        if self.behavior_descriptor_partition_frozen:
            return
        if len(self.adaptive_pilot_records) < self.adaptive_next_selection_size:
            return
        self._attempt_adaptive_selection()

    def _attempt_adaptive_selection(self) -> None:
        report = self._build_selection_report()
        valid_pairs = [pair for pair in report["pairs"] if pair["passes"]]
        if valid_pairs:
            selected = list(valid_pairs[0]["descriptors"])
            reason = "criteria_passed"
        elif len(self.adaptive_pilot_records) < self.adaptive_descriptor_pilot_max_size:
            report["selected_descriptors"] = None
            report["selection_reason"] = "collect_more_pilot_samples"
            self.adaptive_selection_attempts.append(report)
            self.adaptive_next_selection_size = min(
                self.adaptive_descriptor_pilot_max_size,
                len(self.adaptive_pilot_records) + self.adaptive_descriptor_pilot_batch_size,
            )
            logger.info(
                "Adaptive HQD found no descriptor pair after %d pilot policies; "
                "collecting until %d",
                len(self.adaptive_pilot_records),
                self.adaptive_next_selection_size,
            )
            return
        else:
            selected = list(self.adaptive_descriptor_fallback)
            reason = "fallback_at_pilot_limit"

        report["selected_descriptors"] = selected
        report["selection_reason"] = reason
        self.adaptive_selection_attempts.append(report)
        self.adaptive_selection_report = report
        self.adaptive_selection_reason = reason
        self._activate_selected_descriptors(selected, report)

    def _build_selection_report(self) -> Dict[str, Any]:
        dimension_reports = {
            name: self._dimension_report(name) for name in self.adaptive_descriptor_candidates
        }
        pair_reports = [
            self._pair_report(left, right, dimension_reports)
            for left, right in itertools.combinations(self.adaptive_descriptor_candidates, 2)
        ]
        pair_reports.sort(
            key=lambda pair: (
                not pair["passes"],
                -float(pair["selection_score"]),
                tuple(pair["descriptors"]),
            )
        )
        return {
            "pilot_count": len(self.adaptive_pilot_records),
            "criteria": self._selection_criteria(),
            "dimensions": dimension_reports,
            "pairs": pair_reports,
        }

    def _selection_criteria(self) -> Dict[str, Any]:
        return {
            "min_middle_width": self.adaptive_descriptor_min_middle_width,
            "min_robust_span": self.adaptive_descriptor_min_robust_span,
            "min_unique_ratio": self.adaptive_descriptor_min_unique_ratio,
            "max_dominant_fraction": self.adaptive_descriptor_max_dominant_fraction,
            "max_noise_to_width": self.adaptive_descriptor_max_noise_to_width,
            "max_abs_correlation": self.adaptive_descriptor_max_abs_correlation,
            "min_joint_cells": self.adaptive_descriptor_min_joint_cells,
            "require_distinct_families": (self.adaptive_descriptor_require_distinct_families),
        }

    def _dimension_report(self, name: str) -> Dict[str, Any]:
        values = [float(record["values"][name]) for record in self.adaptive_pilot_records]
        noises = [float(record["noise"].get(name, 0.0)) for record in self.adaptive_pilot_records]
        q10 = self._quantile(values, 0.10)
        q33 = self._quantile(values, 1.0 / 3.0)
        q67 = self._quantile(values, 2.0 / 3.0)
        q90 = self._quantile(values, 0.90)
        middle_width = q67 - q33
        robust_span = q90 - q10
        lo, hi = self.adaptive_descriptor_ranges[name]
        descriptor_span = hi - lo
        rounded_counts = Counter(round(value, 8) for value in values)
        unique_ratio = len(rounded_counts) / max(1, len(values))
        dominant_fraction = max(rounded_counts.values(), default=0) / max(1, len(values))
        median_noise = median(noises) if noises else 0.0
        noise_to_width = median_noise / middle_width if middle_width > 1.0e-12 else 1.0e12

        failures = []
        if middle_width < self.adaptive_descriptor_min_middle_width * descriptor_span:
            failures.append("middle_width")
        if robust_span < self.adaptive_descriptor_min_robust_span * descriptor_span:
            failures.append("robust_span")
        if unique_ratio < self.adaptive_descriptor_min_unique_ratio:
            failures.append("unique_ratio")
        if dominant_fraction > self.adaptive_descriptor_max_dominant_fraction:
            failures.append("dominant_fraction")
        if noise_to_width > self.adaptive_descriptor_max_noise_to_width:
            failures.append("noise_to_width")

        stability = 1.0 / (1.0 + max(0.0, noise_to_width))
        selection_score = (
            middle_width / descriptor_span
            + robust_span / descriptor_span
            + unique_ratio
            + stability
        )
        return {
            "q10": q10,
            "q33": q33,
            "q67": q67,
            "q90": q90,
            "middle_width": middle_width,
            "robust_span": robust_span,
            "unique_ratio": unique_ratio,
            "dominant_fraction": dominant_fraction,
            "median_noise": median_noise,
            "noise_to_width": noise_to_width,
            "selection_score": selection_score,
            "passes": not failures,
            "failures": failures,
        }

    def _pair_report(
        self, left: str, right: str, dimensions: Dict[str, Dict[str, Any]]
    ) -> Dict[str, Any]:
        left_values = [float(record["values"][left]) for record in self.adaptive_pilot_records]
        right_values = [float(record["values"][right]) for record in self.adaptive_pilot_records]
        correlation = abs(self._pearson(left_values, right_values))
        edges = {
            left: self._candidate_edges(left, left_values),
            right: self._candidate_edges(right, right_values),
        }
        occupancy = Counter(
            (bisect_right(edges[left], left_value), bisect_right(edges[right], right_value))
            for left_value, right_value in zip(left_values, right_values)
        )
        total_cells = self.behavior_descriptor_bins ** 2
        occupied_cells = len(occupancy)
        grid_entropy = self._normalized_entropy(occupancy.values(), total_cells)
        distance_fidelity = self._distance_fidelity(left, right, dimensions)
        quality_correlation = self._quality_correlation(left_values, right_values)
        families = (
            self.adaptive_descriptor_families.get(left),
            self.adaptive_descriptor_families.get(right),
        )

        failures = []
        if not dimensions[left]["passes"] or not dimensions[right]["passes"]:
            failures.append("dimension_criteria")
        if correlation > self.adaptive_descriptor_max_abs_correlation:
            failures.append("correlation")
        if occupied_cells < self.adaptive_descriptor_min_joint_cells:
            failures.append("joint_coverage")
        if (
            self.adaptive_descriptor_require_distinct_families
            and families[0]
            and families[1]
            and families[0] == families[1]
        ):
            failures.append("same_family")

        dimension_score = 0.5 * (
            dimensions[left]["selection_score"] + dimensions[right]["selection_score"]
        )
        selection_score = (
            1.5 * occupied_cells / total_cells
            + grid_entropy
            + max(0.0, distance_fidelity)
            + (1.0 - correlation)
            + 0.25 * dimension_score
            - 0.25 * quality_correlation
        )
        return {
            "descriptors": [left, right],
            "families": list(families),
            "edges": edges,
            "abs_correlation": correlation,
            "occupied_cells": occupied_cells,
            "total_cells": total_cells,
            "occupancy": {
                f"{coords[0]}-{coords[1]}": count for coords, count in sorted(occupancy.items())
            },
            "grid_entropy": grid_entropy,
            "distance_fidelity": distance_fidelity,
            "max_quality_correlation": quality_correlation,
            "selection_score": selection_score,
            "passes": not failures,
            "failures": failures,
        }

    def _candidate_edges(self, name: str, values: Sequence[float]) -> List[float]:
        ordered = sorted(self._clip_adaptive_value(name, value) for value in values)
        edges = [
            self._quantile(ordered, index / self.behavior_descriptor_bins)
            for index in range(1, self.behavior_descriptor_bins)
        ]
        lo, hi = self.adaptive_descriptor_ranges[name]
        tolerance = max(1.0e-12, (hi - lo) * 1.0e-9)
        if all(right - left > tolerance for left, right in zip(edges, edges[1:])):
            return edges

        observed_lo = ordered[0] if ordered else lo
        observed_hi = ordered[-1] if ordered else hi
        min_span = max(
            tolerance * self.behavior_descriptor_bins,
            (hi - lo) * self.behavior_descriptor_pilot_min_span_fraction,
        )
        support_span = min(hi - lo, max(observed_hi - observed_lo, min_span))
        center = 0.5 * (observed_lo + observed_hi)
        support_lo = min(max(lo, center - 0.5 * support_span), hi - support_span)
        return [
            support_lo + support_span * index / self.behavior_descriptor_bins
            for index in range(1, self.behavior_descriptor_bins)
        ]

    @classmethod
    def _quantile(cls, values: Sequence[float], quantile: float) -> float:
        return cls._linear_quantile(sorted(float(value) for value in values), quantile)

    @staticmethod
    def _pearson(left: Sequence[float], right: Sequence[float]) -> float:
        if len(left) != len(right) or len(left) < 2:
            return 0.0
        left_mean = sum(left) / len(left)
        right_mean = sum(right) / len(right)
        numerator = sum(
            (left_value - left_mean) * (right_value - right_mean)
            for left_value, right_value in zip(left, right)
        )
        left_scale = math.sqrt(sum((value - left_mean) ** 2 for value in left))
        right_scale = math.sqrt(sum((value - right_mean) ** 2 for value in right))
        denominator = left_scale * right_scale
        return numerator / denominator if denominator > 1.0e-15 else 0.0

    @staticmethod
    def _normalized_entropy(counts: Iterable[int], total_cells: int) -> float:
        counts = [int(count) for count in counts if int(count) > 0]
        total = sum(counts)
        if total <= 0 or total_cells <= 1:
            return 0.0
        entropy = -sum((count / total) * math.log(count / total) for count in counts)
        return entropy / math.log(total_cells)

    def _distance_fidelity(
        self, left: str, right: str, dimensions: Dict[str, Dict[str, Any]]
    ) -> float:
        usable = [
            name
            for name in self.adaptive_descriptor_candidates
            if dimensions[name]["robust_span"] > 1.0e-12
        ]
        if len(self.adaptive_pilot_records) < 3 or len(usable) < 2:
            return 0.0

        full_vectors = []
        pair_vectors = []
        for record in self.adaptive_pilot_records:
            full_vectors.append(
                [
                    (record["values"][name] - dimensions[name]["q10"])
                    / dimensions[name]["robust_span"]
                    for name in usable
                ]
            )
            pair_vectors.append(
                [
                    (record["values"][name] - dimensions[name]["q10"])
                    / max(dimensions[name]["robust_span"], 1.0e-12)
                    for name in (left, right)
                ]
            )

        full_distances = []
        pair_distances = []
        for first, second in itertools.combinations(range(len(full_vectors)), 2):
            full_distances.append(self._euclidean(full_vectors[first], full_vectors[second]))
            pair_distances.append(self._euclidean(pair_vectors[first], pair_vectors[second]))
        return self._pearson(full_distances, pair_distances)

    def _quality_correlation(
        self, left_values: Sequence[float], right_values: Sequence[float]
    ) -> float:
        maximum = 0.0
        for metric in self.adaptive_descriptor_quality_metrics:
            quality_values = []
            valid = True
            for record in self.adaptive_pilot_records:
                program = self.programs.get(record["program_id"])
                value = program.metrics.get(metric) if program is not None else None
                if not self._finite_number(value):
                    valid = False
                    break
                quality_values.append(float(value))
            if not valid:
                continue
            maximum = max(
                maximum,
                abs(self._pearson(left_values, quality_values)),
                abs(self._pearson(right_values, quality_values)),
            )
        return maximum

    def _activate_selected_descriptors(
        self, selected: Sequence[str], report: Dict[str, Any]
    ) -> None:
        pair = next(
            (
                candidate
                for candidate in report["pairs"]
                if list(candidate["descriptors"]) == list(selected)
            ),
            None,
        )
        edges = (
            {name: list(pair["edges"][name]) for name in selected}
            if pair is not None
            else {
                name: self._candidate_edges(
                    name, [record["values"][name] for record in self.adaptive_pilot_records]
                )
                for name in selected
            }
        )
        self._set_active_descriptors(selected, edges)

        self.behavior_descriptor_pilot_samples = [
            {name: float(record["values"][name]) for name in selected}
            for record in self.adaptive_pilot_records
        ]
        self.behavior_descriptor_pilot_program_ids = [
            str(record["program_id"]) for record in self.adaptive_pilot_records
        ]
        self.behavior_descriptor_partition_frozen = True

        for program in self.programs.values():
            program.metadata = dict(program.metadata or {})
            program.metadata.pop("behavior_descriptor", None)
            program.metadata.pop("behavior_descriptor_coords", None)
            program.metadata["adaptive_hqd_selected_descriptors"] = list(selected)
        self._rebuild_feature_maps(include_all_programs=True)

        if not self.adaptive_descriptor_retain_pilot_elites:
            self._exclude_adaptive_pilot_from_search()

        coverage = self._global_coverage_ratio()
        if (
            self.adaptive_descriptor_start_refinement_when_covered
            and coverage >= self.hqd_exploration_target_coverage
            and not self.hqd_refinement_started
        ):
            self._start_refinement(0, coverage)

        self.adaptive_selection_report["selected_edges"] = edges
        self.adaptive_selection_report["coverage_after_rebuild"] = coverage
        logger.info(
            "Adaptive HQD selected descriptors=%s reason=%s edges=%s coverage=%.3f",
            list(selected),
            self.adaptive_selection_reason,
            edges,
            coverage,
        )

    def _set_active_descriptors(
        self, selected: Sequence[str], edges: Optional[Dict[str, List[float]]] = None
    ) -> None:
        self.adaptive_descriptor_selected = True
        self.adaptive_selected_descriptors = list(selected)
        self.behavior_descriptor_names = list(selected)
        self.behavior_descriptor_ranges = {
            name: self.adaptive_descriptor_ranges[name] for name in selected
        }
        self.feature_dimensions = list(selected)
        self.feature_bins = self.behavior_descriptor_bins
        self.feature_bins_per_dim = {name: self.behavior_descriptor_bins for name in selected}
        if hasattr(self.config, "feature_dimensions"):
            self.config.feature_dimensions = list(selected)
        if hasattr(self.config, "feature_bins"):
            self.config.feature_bins = self.behavior_descriptor_bins
        if hasattr(self.config, "behavior_descriptor_names"):
            self.config.behavior_descriptor_names = list(selected)
        if edges is not None:
            self.behavior_descriptor_bin_edges = {
                name: [float(value) for value in edges[name]] for name in selected
            }

    def _exclude_adaptive_pilot_from_search(self) -> None:
        retained_initial = {self.initial_program_id} if self.initial_program_id else set()
        pilot_ids = set(self.behavior_descriptor_pilot_program_ids) - retained_initial
        self.breeding_population.difference_update(pilot_ids)
        for island in self.islands:
            island.difference_update(pilot_ids)
        for feature_map in self.island_feature_maps:
            for feature_key, program_id in list(feature_map.items()):
                if program_id in pilot_ids:
                    feature_map.pop(feature_key, None)
        self._rebuild_feature_maps(include_all_programs=False)

    def save(self, path: Optional[str] = None, iteration: int = 0) -> None:
        super().save(path=path, iteration=iteration)
        save_path = path or getattr(self.config, "db_path", None)
        if not save_path:
            return
        metadata_path = os.path.join(save_path, "openevolve_native_metadata.json")
        metadata: Dict[str, Any] = {}
        if os.path.exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as handle:
                metadata = json.load(handle)
        adaptive_state = self._serialize_adaptive_state()
        metadata["adaptive_hqd"] = adaptive_state
        with open(metadata_path, "w", encoding="utf-8") as handle:
            json.dump(metadata, handle)

        if self.adaptive_selection_report:
            report_path = os.path.join(save_path, "adaptive_descriptor_selection.json")
            audit_report = dict(self.adaptive_selection_report)
            audit_report["selection_attempts"] = self.adaptive_selection_attempts
            audit_report["pilot_records"] = self.adaptive_pilot_records
            with open(report_path, "w", encoding="utf-8") as handle:
                json.dump(audit_report, handle, indent=2, sort_keys=True)

    def load(self, path: str) -> None:
        metadata_path = os.path.join(path, "openevolve_native_metadata.json")
        adaptive_state: Optional[Dict[str, Any]] = None
        if os.path.exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as handle:
                metadata = json.load(handle)
            raw_state = metadata.get("adaptive_hqd")
            if isinstance(raw_state, dict):
                adaptive_state = raw_state
                self._preload_adaptive_state(raw_state)

        super().load(path)
        if adaptive_state is None:
            if self.programs:
                raise ValueError(
                    "The checkpoint has no adaptive_hqd state; start from a fresh "
                    "output directory instead of resuming a QD or HQD run."
                )
            return
        self._restore_adaptive_state(adaptive_state)

    def _preload_adaptive_state(self, state: Dict[str, Any]) -> None:
        self.adaptive_pilot_records = self._valid_pilot_records(state.get("pilot_records", []))
        self.adaptive_next_selection_size = int(
            state.get("next_selection_size", self.adaptive_descriptor_pilot_min_size)
        )
        selected = state.get("selected_descriptors")
        edges = state.get("selected_edges")
        if isinstance(selected, list) and len(selected) == 2 and isinstance(edges, dict):
            normalized_edges = {
                str(name): [float(value) for value in edges.get(name, [])] for name in selected
            }
            self._set_active_descriptors([str(name) for name in selected], normalized_edges)

    def _serialize_adaptive_state(self) -> Dict[str, Any]:
        return {
            "state_version": 1,
            "selected": self.adaptive_descriptor_selected,
            "selected_descriptors": list(self.adaptive_selected_descriptors),
            "selected_edges": {
                name: list(self.behavior_descriptor_bin_edges.get(name, []))
                for name in self.adaptive_selected_descriptors
            },
            "selection_reason": self.adaptive_selection_reason,
            "selection_report": self.adaptive_selection_report,
            "selection_attempts": self.adaptive_selection_attempts,
            "pilot_records": self.adaptive_pilot_records,
            "next_selection_size": self.adaptive_next_selection_size,
            "pilot_style_attempts": dict(self.adaptive_pilot_style_attempts),
            "config": {
                "candidates": list(self.adaptive_descriptor_candidates),
                "fallback": list(self.adaptive_descriptor_fallback),
                "pilot_min_size": self.adaptive_descriptor_pilot_min_size,
                "pilot_max_size": self.adaptive_descriptor_pilot_max_size,
                "pilot_batch_size": self.adaptive_descriptor_pilot_batch_size,
                "criteria": self._selection_criteria(),
                "retain_pilot_elites": self.adaptive_descriptor_retain_pilot_elites,
                "start_refinement_when_covered": (
                    self.adaptive_descriptor_start_refinement_when_covered
                ),
                "pilot_style_prompts": list(self.adaptive_pilot_style_prompts),
            },
        }

    def _restore_adaptive_state(self, state: Dict[str, Any]) -> None:
        if int(state.get("state_version", 0)) != 1:
            raise ValueError(
                "Unsupported adaptive_hqd checkpoint state version: "
                f"{state.get('state_version')}"
            )
        saved_config = state.get("config") or {}
        expected = self._serialize_adaptive_state()["config"]
        for key in (
            "candidates",
            "fallback",
            "pilot_min_size",
            "pilot_max_size",
            "pilot_batch_size",
            "retain_pilot_elites",
            "start_refinement_when_covered",
            "pilot_style_prompts",
        ):
            if key in saved_config and saved_config[key] != expected[key]:
                raise ValueError(
                    f"Checkpoint adaptive_hqd setting {key!r} does not match "
                    f"the active config: saved={saved_config[key]!r}, "
                    f"active={expected[key]!r}"
                )

        self.adaptive_pilot_records = self._valid_pilot_records(state.get("pilot_records", []))
        self.adaptive_next_selection_size = max(
            len(self.adaptive_pilot_records),
            int(state.get("next_selection_size", self.adaptive_descriptor_pilot_min_size)),
        )
        self.adaptive_selection_attempts = list(state.get("selection_attempts", []))
        self.adaptive_selection_report = dict(state.get("selection_report") or {})
        self.adaptive_selection_reason = state.get("selection_reason")
        self.adaptive_pilot_style_attempts = Counter(
            {
                str(key): max(0, int(value))
                for key, value in (state.get("pilot_style_attempts") or {}).items()
            }
        )

        selected = state.get("selected_descriptors")
        if bool(state.get("selected", False)):
            if not isinstance(selected, list) or len(selected) != 2:
                raise ValueError("Adaptive HQD checkpoint has invalid selected descriptors")
            selected = [str(name) for name in selected]
            if selected != self.behavior_descriptor_names:
                raise ValueError(
                    "Adaptive HQD selected descriptors disagree with QD state: "
                    f"adaptive={selected}, qd={self.behavior_descriptor_names}"
                )
            self.adaptive_descriptor_selected = True
            self.adaptive_selected_descriptors = selected
        else:
            self.adaptive_descriptor_selected = False
            self.adaptive_selected_descriptors = []

    def _valid_pilot_records(self, raw_records: Any) -> List[Dict[str, Any]]:
        records = []
        if not isinstance(raw_records, list):
            return records
        for raw_record in raw_records:
            if not isinstance(raw_record, dict):
                continue
            values = raw_record.get("values")
            if not isinstance(values, dict) or not all(
                self._finite_number(values.get(name))
                for name in self.adaptive_descriptor_candidates
            ):
                continue
            raw_noise = raw_record.get("noise") or {}
            records.append(
                {
                    "program_id": str(raw_record.get("program_id", "")),
                    "values": {
                        name: self._clip_adaptive_value(name, float(values[name]))
                        for name in self.adaptive_descriptor_candidates
                    },
                    "noise": {
                        name: (
                            max(0.0, float(raw_noise.get(name, 0.0)))
                            if self._finite_number(raw_noise.get(name, 0.0))
                            else 0.0
                        )
                        for name in self.adaptive_descriptor_candidates
                    },
                    "style_index": raw_record.get("style_index"),
                }
            )
        return records

    def get_statistics(
        self, num_recent_iterations: int = 100, k: int = 20, improvement_threshold: float = 0.10
    ) -> Dict[str, Any]:
        stats = super().get_statistics(
            num_recent_iterations=num_recent_iterations,
            k=k,
            improvement_threshold=improvement_threshold,
        )
        stats["adaptive_hqd"] = {
            "phase": ("selected" if self.adaptive_descriptor_selected else "descriptor_discovery"),
            "pilot_count": len(self.adaptive_pilot_records),
            "next_selection_size": self.adaptive_next_selection_size,
            "pilot_max_size": self.adaptive_descriptor_pilot_max_size,
            "selected_descriptors": list(self.adaptive_selected_descriptors),
            "selection_reason": self.adaptive_selection_reason,
            "pilot_style_attempts": dict(self.adaptive_pilot_style_attempts),
        }
        return stats

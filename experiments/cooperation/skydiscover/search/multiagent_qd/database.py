"""Multi-agent quality-diversity database built on OpenEvolve Native."""

from __future__ import annotations

import copy
import json
import logging
import math
import os
import random
from bisect import bisect_right
from typing import Any, Dict, List, Optional, Set, Tuple

from skydiscover.config import DatabaseConfig
from skydiscover.search.base_database import Program
from skydiscover.search.openevolve_native.database import (
    OpenEvolveNativeDatabase,
    _get_fitness,
)

logger = logging.getLogger(__name__)

_TARGET_ISLAND_INFO_PREFIX = "multiagent_qd_target_island:"


class MultiAgentQDDatabase(OpenEvolveNativeDatabase):
    """MAP-Elites archive specialized for multi-agent coordination descriptors."""

    def __init__(self, name: str, config: DatabaseConfig, **kwargs: Any):
        self.behavior_descriptor_key: str = getattr(
            config, "behavior_descriptor_key", "behavior_descriptor"
        )
        self.behavior_descriptor_space: Optional[str] = getattr(
            config, "behavior_descriptor_space", None
        )
        self.behavior_descriptor_names: List[str] = list(
            getattr(
                config,
                "behavior_descriptor_names",
                ["task_progress", "team_dispersion", "safety_margin"],
            )
        )
        self.behavior_descriptor_bins: int = max(
            2, int(getattr(config, "behavior_descriptor_bins", 8))
        )
        self.behavior_descriptor_ranges: Dict[str, Tuple[float, float]] = {}
        raw_ranges = getattr(config, "behavior_descriptor_ranges", {}) or {}
        for name in self.behavior_descriptor_names:
            raw_range = raw_ranges.get(name, (0.0, 1.0))
            if isinstance(raw_range, (list, tuple)) and len(raw_range) == 2:
                lo, hi = float(raw_range[0]), float(raw_range[1])
            else:
                lo, hi = 0.0, 1.0
            if hi <= lo:
                lo, hi = 0.0, 1.0
            self.behavior_descriptor_ranges[name] = (lo, hi)

        self.behavior_descriptor_partition: str = str(
            getattr(config, "behavior_descriptor_partition", "fixed")
        ).strip().lower()
        if self.behavior_descriptor_partition not in {"fixed", "pilot_quantile"}:
            raise ValueError(
                "behavior_descriptor_partition must be 'fixed' or 'pilot_quantile', "
                f"got {self.behavior_descriptor_partition!r}"
            )
        self.behavior_descriptor_pilot_size: int = max(
            self.behavior_descriptor_bins,
            int(getattr(config, "behavior_descriptor_pilot_size", 20)),
        )
        self.behavior_descriptor_pilot_min_span_fraction: float = min(
            1.0,
            max(
                0.0,
                float(
                    getattr(
                        config,
                        "behavior_descriptor_pilot_min_span_fraction",
                        0.05,
                    )
                ),
            ),
        )
        self.behavior_descriptor_pilot_targets: List[str] = [
            str(target).strip()
            for target in (
                getattr(config, "behavior_descriptor_pilot_targets", None) or []
            )
            if str(target).strip()
        ]
        self.behavior_descriptor_pilot_target_ranges: List[
            Dict[str, Tuple[float, float]]
        ] = []
        for target_index, raw_target in enumerate(
            getattr(config, "behavior_descriptor_pilot_target_ranges", None) or []
        ):
            if not isinstance(raw_target, dict):
                raise ValueError(
                    "Each behavior_descriptor_pilot_target_ranges entry must be "
                    f"a mapping, got {raw_target!r} at index {target_index}"
                )
            normalized_target: Dict[str, Tuple[float, float]] = {}
            for name in self.behavior_descriptor_names:
                raw_range = raw_target.get(name)
                if not isinstance(raw_range, (list, tuple)) or len(raw_range) != 2:
                    raise ValueError(
                        f"Pilot target {target_index} is missing a two-value range "
                        f"for descriptor {name!r}"
                    )
                lo, hi = float(raw_range[0]), float(raw_range[1])
                descriptor_lo, descriptor_hi = self.behavior_descriptor_ranges[name]
                if not (
                    math.isfinite(lo)
                    and math.isfinite(hi)
                    and descriptor_lo <= lo <= hi <= descriptor_hi
                ):
                    raise ValueError(
                        f"Invalid pilot target range for {name!r}: {(lo, hi)}; "
                        f"descriptor range is {(descriptor_lo, descriptor_hi)}"
                    )
                normalized_target[name] = (lo, hi)
            self.behavior_descriptor_pilot_target_ranges.append(normalized_target)
        if self.behavior_descriptor_pilot_target_ranges and (
            len(self.behavior_descriptor_pilot_target_ranges)
            != len(self.behavior_descriptor_pilot_targets)
        ):
            raise ValueError(
                "behavior_descriptor_pilot_target_ranges must have one entry per "
                "behavior_descriptor_pilot_targets entry"
            )
        self.behavior_descriptor_pilot_parent_mode = str(
            getattr(config, "behavior_descriptor_pilot_parent_mode", "search")
        ).strip().lower()
        if self.behavior_descriptor_pilot_parent_mode not in {"search", "initial"}:
            raise ValueError(
                "behavior_descriptor_pilot_parent_mode must be 'search' or "
                f"'initial', got {self.behavior_descriptor_pilot_parent_mode!r}"
            )
        self.behavior_descriptor_bin_edges: Dict[str, List[float]] = {}
        self.behavior_descriptor_pilot_samples: List[Dict[str, float]] = []
        self.behavior_descriptor_pilot_program_ids: List[str] = []
        self.behavior_descriptor_partition_frozen: bool = (
            self.behavior_descriptor_partition == "fixed"
        )

        self.require_behavior_descriptors: bool = bool(
            getattr(config, "require_behavior_descriptors", True)
        )
        self.include_global_best_context: bool = bool(
            getattr(config, "include_global_best_context", True)
        )
        self.niche_neighbor_context_radius: int = max(
            0, int(getattr(config, "niche_neighbor_context_radius", 1))
        )
        self.niche_neighbor_sample_size: int = max(
            0, int(getattr(config, "niche_neighbor_sample_size", 2))
        )
        self.global_best_parent_ratio: float = float(
            min(1.0, max(0.0, getattr(config, "global_best_parent_ratio", 0.0)))
        )
        self.force_global_best_context: bool = bool(
            getattr(config, "force_global_best_context", False)
        )
        self.exclude_pilot_from_search_budget: bool = bool(
            getattr(config, "exclude_pilot_from_search_budget", False)
        )
        self.quality_objectives: List[str] = [
            str(name)
            for name in (getattr(config, "quality_objectives", None) or [])
            if str(name).strip()
        ]
        # ``programs`` remains the durable object store. This set is the
        # short-lived parent population capped by ``population_size``.
        self.breeding_population: Set[str] = set()
        if hasattr(config, "feature_dimensions"):
            config.feature_dimensions = list(self.behavior_descriptor_names)
        if hasattr(config, "feature_bins"):
            config.feature_bins = self.behavior_descriptor_bins
        super().__init__(name, config, **kwargs)

        self.feature_dimensions = list(self.behavior_descriptor_names)
        self.feature_bins = self.behavior_descriptor_bins
        self.feature_bins_per_dim = {
            name: self.behavior_descriptor_bins for name in self.behavior_descriptor_names
        }

        logger.info(
            "MultiAgentQDDatabase: descriptors=%s, bins=%d, ranges=%s, "
            "partition=%s, pilot=%d, frozen=%s",
            self.behavior_descriptor_names,
            self.behavior_descriptor_bins,
            self.behavior_descriptor_ranges,
            self.behavior_descriptor_partition,
            self.behavior_descriptor_pilot_size,
            self.behavior_descriptor_partition_frozen,
        )

    def _sample_parent(self) -> Program:
        if (
            self.global_best_parent_ratio > 0.0
            and self.best_program_id
            and self.best_program_id in self.programs
            and random.random() < self.global_best_parent_ratio
        ):
            return self.programs[self.best_program_id]
        return super()._sample_parent()

    def _active_pilot_target_index(self) -> Optional[int]:
        if (
            self.behavior_descriptor_partition != "pilot_quantile"
            or self.behavior_descriptor_partition_frozen
            or not self.behavior_descriptor_pilot_targets
            or not self.behavior_descriptor_pilot_samples
        ):
            return None
        return max(0, len(self.behavior_descriptor_pilot_samples) - 1) % len(
            self.behavior_descriptor_pilot_targets
        )

    def sample(
        self,
        num_context_programs: Optional[int] = 4,
        **kwargs: Any,
    ) -> Tuple[Dict[str, Program], List[Program]]:
        """Sample from one island while keeping that island as the child target."""
        if not self.programs:
            raise ValueError("Cannot sample: no programs in database")

        target_island = self.current_island
        use_initial_pilot_parent = bool(
            self.behavior_descriptor_partition == "pilot_quantile"
            and not self.behavior_descriptor_partition_frozen
            and self.behavior_descriptor_pilot_parent_mode == "initial"
            and self.behavior_descriptor_pilot_program_ids
        )
        initial_program_id = (
            self.behavior_descriptor_pilot_program_ids[0]
            if use_initial_pilot_parent
            else None
        )
        parent = (
            self.programs[initial_program_id]
            if initial_program_id in self.programs
            else self._sample_parent()
        )
        context_parent = copy.copy(parent)
        context_parent.metadata = dict(parent.metadata or {})
        context_parent.metadata["island"] = target_island
        if num_context_programs is None:
            num_context_programs = 4
        context = self._sample_other_context_programs(
            context_parent,
            n=num_context_programs,
        )

        logger.debug(
            "Sampled QD parent %s from island %s for target island %d",
            parent.id,
            parent.metadata.get("island"),
            target_island,
        )
        self.current_island = (target_island + 1) % self.num_islands
        sample_key = f"{_TARGET_ISLAND_INFO_PREFIX}{target_island}"
        if (
            self.behavior_descriptor_partition == "pilot_quantile"
            and not self.behavior_descriptor_partition_frozen
            and self.behavior_descriptor_pilot_targets
        ):
            # The initial program is the first pilot sample. Descendants then
            # cycle through explicit calibration targets until the grid freezes.
            target_index = self._active_pilot_target_index()
            if target_index is None:
                return {sample_key: parent}, context
            behavior_target = self.behavior_descriptor_pilot_targets[target_index]
            sample_key += f" | PILOT BEHAVIOR TARGET: {behavior_target}"
        return {sample_key: parent}, context

    def add(
        self,
        program: Program,
        iteration: Optional[int] = None,
        **kwargs: Any,
    ) -> str:
        descriptor = self._prepare_program_for_qd(program)
        target_island = self._resolve_target_island(program, kwargs.get("target_island"))
        is_migration = bool(kwargs.get("_is_migration", False))
        pilot_was_frozen = self.behavior_descriptor_partition_frozen

        if iteration is not None:
            program.iteration_found = iteration
            self.last_iteration = max(self.last_iteration, iteration)

        program.metadata = dict(program.metadata or {})
        program.metadata["island"] = target_island
        self.programs[program.id] = program
        self.breeding_population.add(program.id)
        self.islands[target_island].add(program.id)

        feature_coords = self._calculate_feature_coords(program)
        feature_key = self._feature_coords_to_key(feature_coords)
        island_feature_map = self.island_feature_maps[target_island]
        incumbent_id = island_feature_map.get(feature_key)
        if (
            incumbent_id is None
            or incumbent_id not in self.programs
            or self._is_better(program, self.programs[incumbent_id])
        ):
            island_feature_map[feature_key] = program.id

        if not is_migration:
            self._record_pilot_sample(program.id, descriptor)

        self._sync_archive_from_feature_maps()
        self._update_best_program(program)
        self._recalculate_island_bests()
        self._enforce_population_limit(exclude_program_id=program.id)
        self._prune_unreferenced_programs()

        if self.config.db_path and program.id in self.programs:
            self._save_program(program)

        count_as_formal = (
            pilot_was_frozen or not self.exclude_pilot_from_search_budget
        )
        if not is_migration and count_as_formal:
            self.island_generations[target_island] += 1
            if self._should_migrate():
                self._migrate_programs()

        logger.debug(
            "Added QD program %s to target island %d (parent island=%s)",
            program.id,
            target_island,
            self._program_island(program.parent_id),
        )
        return program.id

    def _program_island(self, program_id: Optional[str]) -> Optional[int]:
        parent = self.programs.get(program_id) if program_id else None
        if parent is None:
            return None
        raw_island = (parent.metadata or {}).get("island")
        try:
            return int(raw_island) if raw_island is not None else None
        except (TypeError, ValueError):
            return None

    def _resolve_target_island(
        self,
        program: Program,
        explicit_target: Any,
    ) -> int:
        if explicit_target is not None:
            return int(explicit_target) % self.num_islands

        parent_info = program.parent_info
        if isinstance(parent_info, (list, tuple)) and parent_info:
            label = str(parent_info[0])
            if label.startswith(_TARGET_ISLAND_INFO_PREFIX):
                raw_target = label[len(_TARGET_ISLAND_INFO_PREFIX) :].split("|", 1)[0]
                try:
                    return int(raw_target.strip()) % self.num_islands
                except ValueError:
                    logger.warning("Ignoring invalid QD target-island label %r", label)

        metadata_target = (program.metadata or {}).get("target_island")
        if metadata_target is not None:
            return int(metadata_target) % self.num_islands

        if program.parent_id:
            parent = self.programs.get(program.parent_id)
            if parent is not None and "island" in parent.metadata:
                return int(parent.metadata["island"]) % self.num_islands
        return self.current_island % self.num_islands

    def _prepare_program_for_qd(self, program: Program) -> Dict[str, float]:
        descriptor = self._extract_behavior_descriptor(program)
        self._validate_quality_objectives(program)
        metadata = program.metadata or {}
        metadata["behavior_descriptor"] = descriptor
        metadata["behavior_descriptor_coords"] = self._descriptor_to_coords(descriptor)
        if self.behavior_descriptor_space:
            metadata["behavior_descriptor_space"] = self.behavior_descriptor_space
        program.metadata = metadata

        for name, value in descriptor.items():
            if name not in program.metrics:
                program.metrics[name] = float(value)

        return descriptor

    def _validate_quality_objectives(self, program: Program) -> None:
        missing = []
        for objective in self.quality_objectives:
            value = program.metrics.get(objective)
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                missing.append(objective)
        if missing:
            raise ValueError(
                f"Program {program.id} is missing finite QD quality objective(s) "
                f"{missing}. Available metric keys: {sorted(program.metrics)}"
            )

    def _extract_behavior_descriptor(self, program: Program) -> Dict[str, float]:
        metadata = program.metadata if isinstance(program.metadata, dict) else {}
        cached = metadata.get("behavior_descriptor")
        if isinstance(cached, dict) and all(
            name in cached
            and isinstance(cached[name], (int, float))
            and math.isfinite(float(cached[name]))
            for name in self.behavior_descriptor_names
        ):
            return {
                name: self._clip_descriptor_value(name, float(cached[name]))
                for name in self.behavior_descriptor_names
            }

        artifact_values: Dict[str, Any] = {}
        artifacts = program.artifacts if isinstance(program.artifacts, dict) else {}
        raw_artifact = artifacts.get(self.behavior_descriptor_key)
        if isinstance(raw_artifact, dict):
            if isinstance(raw_artifact.get("values"), dict):
                artifact_values = raw_artifact["values"]
            else:
                artifact_values = raw_artifact

        descriptor: Dict[str, float] = {}
        missing: List[str] = []
        for name in self.behavior_descriptor_names:
            value = artifact_values.get(name, program.metrics.get(name))
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                descriptor[name] = self._clip_descriptor_value(name, float(value))
            else:
                missing.append(name)

        if missing and self.require_behavior_descriptors:
            raise ValueError(
                "Missing required behavior descriptor(s) "
                f"{missing} for program {program.id}. "
                f"Available metric keys: {sorted(program.metrics.keys())}. "
                f"Available artifact keys: {sorted(artifact_values.keys()) if artifact_values else []}."
            )

        return descriptor

    def _clip_descriptor_value(self, name: str, value: float) -> float:
        lo, hi = self.behavior_descriptor_ranges.get(name, (0.0, 1.0))
        return float(min(hi, max(lo, value)))

    def _descriptor_to_coords(self, descriptor: Dict[str, float]) -> List[int]:
        coords: List[int] = []
        for name in self.behavior_descriptor_names:
            if name not in descriptor:
                raise ValueError(f"Descriptor '{name}' is missing from behavior descriptor")
            if (
                self.behavior_descriptor_partition == "pilot_quantile"
                and self.behavior_descriptor_partition_frozen
            ):
                edges = self.behavior_descriptor_bin_edges.get(name, [])
                if len(edges) != self.behavior_descriptor_bins - 1:
                    raise ValueError(
                        f"Frozen descriptor '{name}' has {len(edges)} bin edges; "
                        f"expected {self.behavior_descriptor_bins - 1}"
                    )
                coords.append(bisect_right(edges, descriptor[name]))
                continue

            lo, hi = self.behavior_descriptor_ranges.get(name, (0.0, 1.0))
            if hi <= lo:
                hi = lo + 1.0
            scaled = (descriptor[name] - lo) / (hi - lo)
            scaled = min(1.0, max(0.0, scaled))
            coord = min(
                self.behavior_descriptor_bins - 1,
                int(math.floor(scaled * self.behavior_descriptor_bins)),
            )
            coords.append(coord)
        return coords

    def _record_pilot_sample(self, program_id: str, descriptor: Dict[str, float]) -> None:
        if (
            self.behavior_descriptor_partition != "pilot_quantile"
            or self.behavior_descriptor_partition_frozen
            or program_id in self.behavior_descriptor_pilot_program_ids
        ):
            return

        sample = {name: float(descriptor[name]) for name in self.behavior_descriptor_names}
        target_index = self._active_pilot_target_index()
        if (
            target_index is not None
            and self.behavior_descriptor_pilot_target_ranges
        ):
            expected = self.behavior_descriptor_pilot_target_ranges[target_index]
            misses = {
                name: {
                    "value": sample[name],
                    "accepted_range": list(expected[name]),
                }
                for name in self.behavior_descriptor_names
                if not expected[name][0] <= sample[name] <= expected[name][1]
            }
            if misses:
                program = self.programs.get(program_id)
                if program is not None:
                    program.metadata = dict(program.metadata or {})
                    program.metadata["pilot_target_rejection"] = {
                        "target_index": target_index,
                        "misses": misses,
                    }
                logger.info(
                    "Pilot candidate %s missed measured target %d and will not "
                    "consume a calibration slot: %s",
                    program_id,
                    target_index,
                    misses,
                )
                return
        self.behavior_descriptor_pilot_program_ids.append(program_id)
        self.behavior_descriptor_pilot_samples.append(sample)
        if len(self.behavior_descriptor_pilot_samples) >= self.behavior_descriptor_pilot_size:
            self._freeze_pilot_partition()

    def get_additional_search_iterations(self) -> int:
        """Return the valid warm-up candidates still needed before formal search."""
        if (
            not self.exclude_pilot_from_search_budget
            or self.behavior_descriptor_partition != "pilot_quantile"
            or self.behavior_descriptor_partition_frozen
        ):
            return 0
        return max(
            0,
            self.behavior_descriptor_pilot_size
            - len(self.behavior_descriptor_pilot_samples),
        )

    def _freeze_pilot_partition(self) -> None:
        if self.behavior_descriptor_partition_frozen:
            return
        if len(self.behavior_descriptor_pilot_samples) < self.behavior_descriptor_pilot_size:
            return

        self.behavior_descriptor_bin_edges = {
            name: self._pilot_edges_for_dimension(
                name,
                [sample[name] for sample in self.behavior_descriptor_pilot_samples],
            )
            for name in self.behavior_descriptor_names
        }
        self.behavior_descriptor_partition_frozen = True
        self._rebuild_feature_maps(include_all_programs=True)
        logger.info(
            "Frozen pilot-quantile behavior grid after %d programs: %s",
            len(self.behavior_descriptor_pilot_samples),
            self.behavior_descriptor_bin_edges,
        )

    def _pilot_edges_for_dimension(self, name: str, values: List[float]) -> List[float]:
        ordered = sorted(self._clip_descriptor_value(name, value) for value in values)
        if not ordered:
            raise ValueError(f"Cannot calibrate descriptor '{name}' without pilot values")

        edges = [
            self._linear_quantile(ordered, index / self.behavior_descriptor_bins)
            for index in range(1, self.behavior_descriptor_bins)
        ]
        lo, hi = self.behavior_descriptor_ranges[name]
        tolerance = max(1e-12, (hi - lo) * 1e-9)
        if all(right - left > tolerance for left, right in zip(edges, edges[1:])):
            return edges

        observed_lo, observed_hi = ordered[0], ordered[-1]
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

    @staticmethod
    def _linear_quantile(ordered: List[float], quantile: float) -> float:
        if len(ordered) == 1:
            return float(ordered[0])
        position = (len(ordered) - 1) * min(1.0, max(0.0, quantile))
        lower = int(math.floor(position))
        upper = int(math.ceil(position))
        if lower == upper:
            return float(ordered[lower])
        fraction = position - lower
        return float(ordered[lower] + fraction * (ordered[upper] - ordered[lower]))

    def _quality_key(self, program: Program) -> Tuple[float, ...]:
        if not self.quality_objectives:
            return (
                float(_get_fitness(program.metrics, self.feature_dimensions)),
                -float(program.timestamp),
            )

        values: List[float] = []
        for objective in self.quality_objectives:
            raw_value = program.metrics.get(objective)
            try:
                value = float(raw_value)
            except (TypeError, ValueError, OverflowError):
                value = float("-inf")
            if not math.isfinite(value):
                value = float("-inf")
            values.append(value)
        values.append(-float(program.timestamp))
        return tuple(values)

    def _is_better(self, program1: Program, program2: Program) -> bool:
        if not program1.metrics and not program2.metrics:
            return program1.timestamp > program2.timestamp
        if program1.metrics and not program2.metrics:
            return True
        if not program1.metrics and program2.metrics:
            return False
        return self._quality_key(program1) > self._quality_key(program2)

    def _rebuild_feature_maps(self, *, include_all_programs: bool) -> None:
        self.breeding_population = {
            program_id
            for program_id in self.breeding_population
            if program_id in self.programs
        }
        rebuilt_islands = [set() for _ in range(self.num_islands)]
        for fallback_island, program_id in enumerate(sorted(self.breeding_population)):
            program = self.programs[program_id]
            raw_island = program.metadata.get("island", fallback_island)
            try:
                island_idx = int(raw_island) % self.num_islands
            except (TypeError, ValueError):
                island_idx = fallback_island % self.num_islands
            program.metadata["island"] = island_idx
            rebuilt_islands[island_idx].add(program_id)
        self.islands = rebuilt_islands

        candidate_ids: Set[str] = set(self.breeding_population)
        if include_all_programs:
            candidate_ids.update(self.programs)
        else:
            for island_map in self.island_feature_maps:
                candidate_ids.update(island_map.values())
        rebuilt_maps: List[Dict[str, str]] = [{} for _ in range(self.num_islands)]
        for fallback_island, program_id in enumerate(sorted(candidate_ids)):
            program = self.programs.get(program_id)
            if program is None:
                continue
            raw_island = program.metadata.get("island", fallback_island)
            try:
                island_idx = int(raw_island) % self.num_islands
            except (TypeError, ValueError):
                island_idx = fallback_island % self.num_islands
            program.metadata["island"] = island_idx
            coords = self._calculate_feature_coords(program)
            feature_key = self._feature_coords_to_key(coords)
            incumbent_id = rebuilt_maps[island_idx].get(feature_key)
            if incumbent_id is None or self._is_better(
                program, self.programs[incumbent_id]
            ):
                rebuilt_maps[island_idx][feature_key] = program_id
        self.island_feature_maps = rebuilt_maps
        self._sync_archive_from_feature_maps()
        self._recalculate_island_bests()
        self._recalculate_global_best()
        self._prune_unreferenced_programs()

    def _recalculate_island_bests(self) -> None:
        self.island_best_programs = [None] * self.num_islands
        for island_idx in range(self.num_islands):
            elite_ids = set(self.island_feature_maps[island_idx].values())
            programs = [self.programs[pid] for pid in elite_ids if pid in self.programs]
            if programs:
                self.island_best_programs[island_idx] = max(
                    programs,
                    key=self._quality_key,
                ).id

    def _recalculate_global_best(self) -> None:
        candidates = [
            self.programs[program_id]
            for program_id in (set(self.breeding_population) | self._persistent_elite_ids())
            if program_id in self.programs
        ]
        if candidates:
            self.best_program_id = max(candidates, key=self._quality_key).id
        elif self.best_program_id not in self.programs:
            self.best_program_id = None

    def _persistent_elite_ids(self) -> Set[str]:
        return {
            program_id
            for island_map in self.island_feature_maps
            for program_id in island_map.values()
            if program_id in self.programs
        }

    def _sync_archive_from_feature_maps(self) -> None:
        self.archive = self._persistent_elite_ids()
        if len(self.archive) > self.archive_size:
            logger.warning(
                "QD archive contains %d protected niche elites, exceeding archive_size=%d; "
                "retaining all elites",
                len(self.archive),
                self.archive_size,
            )

    def exclude_pilot_seed_programs_from_search(self) -> None:
        """Keep pilot measurements for audit without seeding formal QD coverage."""
        calibration_ids = {
            program_id
            for program_id in self.behavior_descriptor_pilot_program_ids
            if program_id in self.programs
            and bool(
                (self.programs[program_id].metadata or {}).get(
                    "pilot_seed_program_path"
                )
            )
        }
        if not calibration_ids:
            return
        self.breeding_population.difference_update(calibration_ids)
        for island in self.islands:
            island.difference_update(calibration_ids)
        for feature_map in self.island_feature_maps:
            for feature_key, program_id in list(feature_map.items()):
                if program_id in calibration_ids:
                    feature_map.pop(feature_key, None)
        self._rebuild_feature_maps(include_all_programs=False)
        logger.info(
            "Excluded %d calibration-only pilot programs from breeding and archive; "
            "retained their measurements for checkpoint audit",
            len(calibration_ids),
        )

    def _enforce_population_limit(self, exclude_program_id: Optional[str] = None) -> None:
        self.breeding_population.intersection_update(self.programs)
        if len(self.breeding_population) <= self.population_size:
            return

        num_to_remove = len(self.breeding_population) - self.population_size
        candidates = [
            self.programs[program_id]
            for program_id in self.breeding_population
            if program_id in self.programs
        ]
        persistent_elites = self._persistent_elite_ids()
        candidates.sort(
            key=lambda program: (
                program.id in persistent_elites,
                self._quality_key(program),
            )
        )
        to_remove = candidates[:num_to_remove]

        for program in to_remove:
            self.breeding_population.discard(program.id)
            for island in self.islands:
                island.discard(program.id)

        self._prune_unreferenced_programs()
        self._cleanup_stale_island_bests()
        logger.info(
            "QD breeding limit: removed %d active members, breeding=%d, archive=%d, stored=%d",
            len(to_remove),
            len(self.breeding_population),
            len(self.archive),
            len(self.programs),
        )

    def _prune_unreferenced_programs(self) -> None:
        retained = (
            set(self.breeding_population)
            | set(self.archive)
            | self._persistent_elite_ids()
        )
        retained.update(
            program_id
            for program_id in (self.best_program_id, self.initial_program_id)
            if program_id is not None
        )
        retained.update(
            program_id
            for program_id in self.behavior_descriptor_pilot_program_ids
            if program_id in self.programs
        )
        for program_id in list(self.programs):
            if program_id not in retained:
                self.programs.pop(program_id, None)

    def _cleanup_stale_island_bests(self) -> None:
        self._sync_archive_from_feature_maps()
        self._recalculate_island_bests()

    def _sample_random_parent(self) -> Program:
        valid = [pid for pid in self.breeding_population if pid in self.programs]
        if valid:
            return self.programs[random.choice(valid)]
        return self.programs[random.choice(list(self.programs))]

    def _seed_empty_island(self, island_idx: int) -> Program:
        if self.best_program_id and self.best_program_id in self.programs:
            return self.programs[self.best_program_id]
        if self.archive:
            valid = [pid for pid in self.archive if pid in self.programs]
            if valid:
                return self.programs[random.choice(valid)]
        return next(iter(self.programs.values()))

    def _calculate_feature_coords(self, program: Program) -> List[int]:
        descriptor = self._extract_behavior_descriptor(program)
        coords = self._descriptor_to_coords(descriptor)
        program.metadata = program.metadata or {}
        program.metadata["behavior_descriptor"] = descriptor
        program.metadata["behavior_descriptor_coords"] = coords
        return coords

    def _sample_other_context_programs(self, parent: Program, n: int = 4) -> List[Program]:
        if n <= 0:
            return []

        merged: List[Program] = []
        seen = {parent.id}

        if self.force_global_best_context:
            self._append_global_best_context(merged, seen, limit=n)

        for prog in self._sample_neighbor_elites(
            parent, n=min(self.niche_neighbor_sample_size, max(0, n - len(merged)))
        ):
            if prog.id not in seen:
                merged.append(prog)
                seen.add(prog.id)

        remaining = max(0, n - len(merged))
        for prog in super()._sample_other_context_programs(parent, n=remaining):
            if prog.id not in seen:
                merged.append(prog)
                seen.add(prog.id)
            if len(merged) >= n:
                return merged[:n]

        if self.include_global_best_context:
            self._append_global_best_context(merged, seen, limit=n)

        return merged[:n]

    def _append_global_best_context(self, merged: List[Program], seen: set, *, limit: int) -> None:
        if (
            len(merged) >= limit
            or not self.best_program_id
            or self.best_program_id not in self.programs
            or self.best_program_id in seen
        ):
            return
        merged.append(self.programs[self.best_program_id])
        seen.add(self.best_program_id)

    def _sample_neighbor_elites(self, parent: Program, n: int) -> List[Program]:
        if n <= 0:
            return []

        parent_island = int(parent.metadata.get("island", self.current_island))
        if parent_island >= len(self.island_feature_maps):
            return []

        parent_coords = parent.metadata.get("behavior_descriptor_coords")
        if not isinstance(parent_coords, list):
            parent_coords = self._calculate_feature_coords(parent)

        candidates: List[Tuple[int, Program]] = []
        for feature_key, program_id in self.island_feature_maps[parent_island].items():
            if program_id == parent.id or program_id not in self.programs:
                continue
            coords = [int(part) for part in feature_key.split("-") if part]
            if len(coords) != len(parent_coords):
                continue
            distance = max(abs(a - b) for a, b in zip(coords, parent_coords))
            if distance == 0 or distance > self.niche_neighbor_context_radius:
                continue
            candidates.append((distance, self.programs[program_id]))

        candidates.sort(
            key=lambda item: (
                item[0],
                tuple(-value for value in self._quality_key(item[1])),
                item[1].id,
            )
        )
        return [program for _, program in candidates[:n]]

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
        metadata["multiagent_qd"] = self._serialize_partition_state()
        with open(metadata_path, "w", encoding="utf-8") as handle:
            json.dump(metadata, handle)

    def load(self, path: str) -> None:
        super().load(path)
        metadata_path = os.path.join(path, "openevolve_native_metadata.json")
        qd_metadata: Optional[Dict[str, Any]] = None
        if os.path.exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as handle:
                metadata = json.load(handle)
            raw_qd_metadata = metadata.get("multiagent_qd")
            if isinstance(raw_qd_metadata, dict):
                qd_metadata = raw_qd_metadata

        if qd_metadata is not None:
            self._restore_partition_state(qd_metadata)
        elif self.behavior_descriptor_partition == "pilot_quantile":
            self._bootstrap_pilot_from_programs()

        self._restore_breeding_population(qd_metadata)

        if (
            self.behavior_descriptor_partition == "pilot_quantile"
            and not self.behavior_descriptor_partition_frozen
            and len(self.behavior_descriptor_pilot_samples)
            >= self.behavior_descriptor_pilot_size
        ):
            self._freeze_pilot_partition()
        else:
            self._rebuild_feature_maps(include_all_programs=False)
        self._enforce_population_limit()
        self._prune_unreferenced_programs()

    def _serialize_partition_state(self) -> Dict[str, Any]:
        return {
            "state_version": 2,
            "initial_program_id": self.initial_program_id,
            "initial_program_score": self.initial_program_score,
            "descriptor_space": self.behavior_descriptor_space,
            "descriptor_names": list(self.behavior_descriptor_names),
            "descriptor_ranges": {
                name: list(self.behavior_descriptor_ranges[name])
                for name in self.behavior_descriptor_names
            },
            "bins": self.behavior_descriptor_bins,
            "grid_shape": [self.behavior_descriptor_bins]
            * len(self.behavior_descriptor_names),
            "total_cells": self.behavior_descriptor_bins
            ** len(self.behavior_descriptor_names),
            "partition": self.behavior_descriptor_partition,
            "partition_frozen": self.behavior_descriptor_partition_frozen,
            "bin_edges": self.behavior_descriptor_bin_edges,
            "pilot_size": self.behavior_descriptor_pilot_size,
            "pilot_min_span_fraction": (
                self.behavior_descriptor_pilot_min_span_fraction
            ),
            "pilot_targets": list(self.behavior_descriptor_pilot_targets),
            "pilot_target_ranges": [
                {name: list(target[name]) for name in self.behavior_descriptor_names}
                for target in self.behavior_descriptor_pilot_target_ranges
            ],
            "pilot_parent_mode": self.behavior_descriptor_pilot_parent_mode,
            "pilot_seed_program_paths": list(
                getattr(
                    self.config,
                    "behavior_descriptor_pilot_seed_program_paths",
                    None,
                )
                or []
            ),
            "pilot_seed_retain_in_search": bool(
                getattr(
                    self.config,
                    "behavior_descriptor_pilot_seed_retain_in_search",
                    True,
                )
            ),
            "pilot_program_ids": list(self.behavior_descriptor_pilot_program_ids),
            "pilot_samples": list(self.behavior_descriptor_pilot_samples),
            "exclude_pilot_from_search_budget": self.exclude_pilot_from_search_budget,
            "quality_objectives": list(self.quality_objectives),
            "breeding_population": sorted(self.breeding_population),
            "archive_semantics": "persistent_island_niche_elites",
        }

    def _restore_partition_state(self, metadata: Dict[str, Any]) -> None:
        self.initial_program_id = metadata.get("initial_program_id", self.initial_program_id)
        self.initial_program_score = metadata.get("initial_program_score", self.initial_program_score)
        saved_space = metadata.get("descriptor_space")
        if saved_space and saved_space != self.behavior_descriptor_space:
            raise ValueError(
                "Checkpoint behavior descriptor space does not match the active config: "
                f"saved={saved_space!r}, active={self.behavior_descriptor_space!r}"
            )
        saved_names = metadata.get("descriptor_names")
        if isinstance(saved_names, list) and saved_names != self.behavior_descriptor_names:
            raise ValueError(
                "Checkpoint behavior descriptors do not match the active config: "
                f"saved={saved_names}, active={self.behavior_descriptor_names}"
            )
        saved_ranges = metadata.get("descriptor_ranges")
        if isinstance(saved_ranges, dict):
            normalized_saved_ranges = {
                name: tuple(float(value) for value in saved_ranges.get(name, []))
                for name in self.behavior_descriptor_names
            }
            if normalized_saved_ranges != self.behavior_descriptor_ranges:
                raise ValueError(
                    "Checkpoint behavior descriptor ranges do not match the active config: "
                    f"saved={normalized_saved_ranges}, "
                    f"active={self.behavior_descriptor_ranges}"
                )
        saved_bins = metadata.get("bins")
        if saved_bins is not None and int(saved_bins) != self.behavior_descriptor_bins:
            raise ValueError(
                "Checkpoint behavior descriptor bins do not match the active config: "
                f"saved={saved_bins}, active={self.behavior_descriptor_bins}"
            )
        saved_partition = metadata.get("partition")
        if saved_partition and saved_partition != self.behavior_descriptor_partition:
            raise ValueError(
                "Checkpoint behavior descriptor partition does not match the active config: "
                f"saved={saved_partition!r}, active={self.behavior_descriptor_partition!r}"
            )
        saved_pilot_size = metadata.get("pilot_size")
        if (
            saved_pilot_size is not None
            and int(saved_pilot_size) != self.behavior_descriptor_pilot_size
        ):
            raise ValueError(
                "Checkpoint pilot size does not match the active config: "
                f"saved={saved_pilot_size}, "
                f"active={self.behavior_descriptor_pilot_size}"
            )
        saved_min_span = metadata.get("pilot_min_span_fraction")
        if saved_min_span is not None and not math.isclose(
            float(saved_min_span),
            self.behavior_descriptor_pilot_min_span_fraction,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "Checkpoint pilot minimum span does not match the active config: "
                f"saved={saved_min_span}, "
                f"active={self.behavior_descriptor_pilot_min_span_fraction}"
            )
        saved_pilot_targets = metadata.get("pilot_targets")
        if (
            isinstance(saved_pilot_targets, list)
            and [str(target) for target in saved_pilot_targets]
            != self.behavior_descriptor_pilot_targets
        ):
            raise ValueError(
                "Checkpoint pilot behavior targets do not match the active config: "
                f"saved={saved_pilot_targets}, "
                f"active={self.behavior_descriptor_pilot_targets}"
            )
        saved_pilot_parent_mode = metadata.get("pilot_parent_mode")
        if (
            saved_pilot_parent_mode is not None
            and str(saved_pilot_parent_mode)
            != self.behavior_descriptor_pilot_parent_mode
        ):
            raise ValueError(
                "Checkpoint pilot parent mode does not match the active config: "
                f"saved={saved_pilot_parent_mode!r}, "
                f"active={self.behavior_descriptor_pilot_parent_mode!r}"
            )
        saved_pilot_target_ranges = metadata.get("pilot_target_ranges")
        if isinstance(saved_pilot_target_ranges, list):
            normalized_saved_target_ranges = [
                {
                    name: tuple(float(value) for value in target.get(name, []))
                    for name in self.behavior_descriptor_names
                }
                for target in saved_pilot_target_ranges
                if isinstance(target, dict)
            ]
            if (
                normalized_saved_target_ranges
                != self.behavior_descriptor_pilot_target_ranges
            ):
                raise ValueError(
                    "Checkpoint pilot target ranges do not match the active config: "
                    f"saved={normalized_saved_target_ranges}, "
                    f"active={self.behavior_descriptor_pilot_target_ranges}"
                )

        state_version = int(metadata.get("state_version", 1))
        if state_version < 2 and (
            self.quality_objectives or self.exclude_pilot_from_search_budget
        ):
            raise ValueError(
                "This checkpoint predates persistent QD archives and robust quality "
                "objectives. Start a fresh run with the active QD config instead of "
                "resuming incompatible search state."
            )
        if state_version >= 2:
            saved_objectives = metadata.get("quality_objectives")
            if (
                isinstance(saved_objectives, list)
                and [str(name) for name in saved_objectives] != self.quality_objectives
            ):
                raise ValueError(
                    "Checkpoint QD quality objectives do not match the active config: "
                    f"saved={saved_objectives}, active={self.quality_objectives}"
                )
            saved_pilot_budget = metadata.get("exclude_pilot_from_search_budget")
            if (
                saved_pilot_budget is not None
                and bool(saved_pilot_budget) != self.exclude_pilot_from_search_budget
            ):
                raise ValueError(
                    "Checkpoint pilot-budget semantics do not match the active config: "
                    f"saved={bool(saved_pilot_budget)}, "
                    f"active={self.exclude_pilot_from_search_budget}"
                )

        restored_samples: List[Dict[str, float]] = []
        for raw_sample in metadata.get("pilot_samples", []):
            if not isinstance(raw_sample, dict):
                continue
            if not all(
                isinstance(raw_sample.get(name), (int, float))
                and math.isfinite(float(raw_sample[name]))
                for name in self.behavior_descriptor_names
            ):
                continue
            restored_samples.append(
                {
                    name: self._clip_descriptor_value(name, float(raw_sample[name]))
                    for name in self.behavior_descriptor_names
                }
            )
        self.behavior_descriptor_pilot_samples = restored_samples

        restored_ids = [
            str(program_id)
            for program_id in metadata.get("pilot_program_ids", [])
            if isinstance(program_id, str)
        ]
        restored_ids = restored_ids[: len(restored_samples)]
        while len(restored_ids) < len(restored_samples):
            restored_ids.append(f"restored-pilot-{len(restored_ids)}")
        self.behavior_descriptor_pilot_program_ids = restored_ids

        self.behavior_descriptor_partition_frozen = bool(
            metadata.get(
                "partition_frozen",
                self.behavior_descriptor_partition == "fixed",
            )
        )
        if self.behavior_descriptor_partition == "fixed":
            self.behavior_descriptor_partition_frozen = True
            self.behavior_descriptor_bin_edges = {}
            return

        raw_edges = metadata.get("bin_edges", {})
        restored_edges: Dict[str, List[float]] = {}
        if isinstance(raw_edges, dict):
            for name in self.behavior_descriptor_names:
                values = raw_edges.get(name)
                if isinstance(values, list):
                    restored_edges[name] = [float(value) for value in values]
        self.behavior_descriptor_bin_edges = restored_edges
        if self.behavior_descriptor_partition_frozen:
            for name in self.behavior_descriptor_names:
                edges = self.behavior_descriptor_bin_edges.get(name, [])
                if (
                    len(edges) != self.behavior_descriptor_bins - 1
                    or not all(math.isfinite(edge) for edge in edges)
                    or any(right <= left for left, right in zip(edges, edges[1:]))
                ):
                    raise ValueError(
                        f"Checkpoint has invalid frozen bin edges for descriptor '{name}': "
                        f"{edges}"
                    )

    def _restore_breeding_population(
        self,
        metadata: Optional[Dict[str, Any]],
    ) -> None:
        raw_ids = metadata.get("breeding_population") if metadata else None
        if isinstance(raw_ids, list):
            restored = {
                str(program_id)
                for program_id in raw_ids
                if str(program_id) in self.programs
            }
        else:
            # Version-1 checkpoints used the island sets as the active population.
            restored = {
                program_id
                for island in self.islands
                for program_id in island
                if program_id in self.programs
            }
            if not restored:
                restored = set(self.programs)
        self.breeding_population = restored

    def _bootstrap_pilot_from_programs(self) -> None:
        ordered_programs = sorted(
            self.programs.values(),
            key=lambda program: (
                program.iteration_found,
                program.timestamp,
                program.id,
            ),
        )
        for program in ordered_programs:
            if self.behavior_descriptor_partition_frozen:
                break
            try:
                descriptor = self._extract_behavior_descriptor(program)
            except ValueError:
                continue
            self._record_pilot_sample(program.id, descriptor)

    def get_statistics(
        self, num_recent_iterations: int = 100, k: int = 20, improvement_threshold: float = 0.10
    ) -> Dict[str, Any]:
        stats = super().get_statistics(
            num_recent_iterations=num_recent_iterations,
            k=k,
            improvement_threshold=improvement_threshold,
        )

        global_elites: Dict[str, Program] = {}
        for island_map in self.island_feature_maps:
            for feature_key, program_id in island_map.items():
                if program_id not in self.programs:
                    continue
                program = self.programs[program_id]
                incumbent = global_elites.get(feature_key)
                if incumbent is None or self._is_better(program, incumbent):
                    global_elites[feature_key] = program

        total_niches = self.behavior_descriptor_bins ** max(1, len(self.behavior_descriptor_names))
        top_niches = sorted(
            global_elites.items(),
            key=lambda item: self._quality_key(item[1]),
            reverse=True,
        )[: min(10, len(global_elites))]

        stats["population_size"] = len(self.breeding_population)
        pilot_target_rejection_count = sum(
            1
            for program in self.programs.values()
            if isinstance((program.metadata or {}).get("pilot_target_rejection"), dict)
        )
        stats["multiagent_qd"] = {
            "descriptor_names": list(self.behavior_descriptor_names),
            "descriptor_ranges": {
                name: list(self.behavior_descriptor_ranges[name])
                for name in self.behavior_descriptor_names
            },
            "behavior_descriptor_space": self.behavior_descriptor_space,
            "partition": self.behavior_descriptor_partition,
            "partition_frozen": self.behavior_descriptor_partition_frozen,
            "coverage_is_provisional": not self.behavior_descriptor_partition_frozen,
            "pilot_count": len(self.behavior_descriptor_pilot_samples),
            "pilot_size": self.behavior_descriptor_pilot_size,
            "pilot_target_count": len(self.behavior_descriptor_pilot_targets),
            "pilot_target_ranges_enabled": bool(
                self.behavior_descriptor_pilot_target_ranges
            ),
            "pilot_target_rejection_count": pilot_target_rejection_count,
            "pilot_parent_mode": self.behavior_descriptor_pilot_parent_mode,
            "pilot_excluded_from_search_budget": self.exclude_pilot_from_search_budget,
            "additional_pilot_candidates_required": self.get_additional_search_iterations(),
            "grid_shape": [self.behavior_descriptor_bins]
            * len(self.behavior_descriptor_names),
            "bin_edges": {
                name: list(self.behavior_descriptor_bin_edges.get(name, []))
                for name in self.behavior_descriptor_names
            },
            "occupied_niches": len(global_elites),
            "total_niches": total_niches,
            "coverage_ratio": float(len(global_elites) / max(1, total_niches)),
            "island_occupied_niches": [
                len(island_map) for island_map in self.island_feature_maps
            ],
            "island_generations": list(self.island_generations),
            "breeding_population_size": len(self.breeding_population),
            "persistent_archive_size": len(self.archive),
            "stored_program_count": len(self.programs),
            "quality_objectives": list(self.quality_objectives),
            "top_niches": [
                {
                    "niche": feature_key,
                    "score": float(_get_fitness(program.metrics, self.feature_dimensions)),
                    "descriptor": program.metadata.get("behavior_descriptor", {}),
                    "program_id": program.id,
                }
                for feature_key, program in top_niches
            ],
        }
        return stats

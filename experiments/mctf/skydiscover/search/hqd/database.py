"""Two-layer hierarchical quality-diversity search.

Layer one directs generation toward under-covered behavior niches. Layer two
freezes the discovered style portfolio and refines its niche elites without
collapsing all search budget onto the global-best lineage.
"""

from __future__ import annotations

import itertools
import json
import logging
import math
import os
import random
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from skydiscover.config import DatabaseConfig
from skydiscover.search.base_database import Program
from skydiscover.search.multiagent_qd.database import MultiAgentQDDatabase

logger = logging.getLogger(__name__)

_TARGET_ISLAND_INFO_PREFIX = "multiagent_qd_target_island:"
_HQD_PHASE_FIELD = "hqd_phase="
_HQD_TARGET_FIELD = "hqd_target_niche="


class HierarchicalQDDatabase(MultiAgentQDDatabase):
    """Phase-aware QD database that explores styles before refining them."""

    def __init__(self, name: str, config: DatabaseConfig, **kwargs: Any):
        self.hqd_exploration_min_iterations = int(
            getattr(config, "hqd_exploration_min_iterations", 30)
        )
        self.hqd_exploration_max_iterations = int(
            getattr(config, "hqd_exploration_max_iterations", 50)
        )
        self.hqd_exploration_target_coverage = float(
            getattr(config, "hqd_exploration_target_coverage", 0.8)
        )
        self.hqd_refinement_top_niches = int(
            getattr(config, "hqd_refinement_top_niches", 4)
        )
        self.hqd_refinement_focus_ratio = float(
            getattr(config, "hqd_refinement_focus_ratio", 0.75)
        )
        self._validate_hqd_config()

        self.hqd_active_iteration: Optional[int] = None
        self.hqd_refinement_started = False
        self.hqd_transition_iteration: Optional[int] = None
        self.hqd_transition_coverage: Optional[float] = None
        self.hqd_refinement_niches: List[str] = []
        self.hqd_target_attempts: Dict[str, Counter[str]] = {
            "exploration": Counter(),
            "refinement": Counter(),
        }
        self.hqd_target_hits: Dict[str, Counter[str]] = {
            "exploration": Counter(),
            "refinement": Counter(),
        }

        super().__init__(name, config, **kwargs)
        logger.info(
            "HierarchicalQDDatabase: exploration=%d..%d, target_coverage=%.2f, "
            "refinement_top_niches=%d, focus_ratio=%.2f",
            self.hqd_exploration_min_iterations,
            self.hqd_exploration_max_iterations,
            self.hqd_exploration_target_coverage,
            self.hqd_refinement_top_niches,
            self.hqd_refinement_focus_ratio,
        )

    def _validate_hqd_config(self) -> None:
        if self.hqd_exploration_min_iterations < 0:
            raise ValueError("hqd_exploration_min_iterations must be >= 0")
        if (
            self.hqd_exploration_max_iterations
            < self.hqd_exploration_min_iterations
        ):
            raise ValueError(
                "hqd_exploration_max_iterations must be >= "
                "hqd_exploration_min_iterations"
            )
        if not 0.0 <= self.hqd_exploration_target_coverage <= 1.0:
            raise ValueError("hqd_exploration_target_coverage must be in [0, 1]")
        if self.hqd_refinement_top_niches < 1:
            raise ValueError("hqd_refinement_top_niches must be >= 1")
        if not 0.0 <= self.hqd_refinement_focus_ratio <= 1.0:
            raise ValueError("hqd_refinement_focus_ratio must be in [0, 1]")

    def set_search_iteration(self, iteration: int) -> None:
        """Set the formal iteration about to be sampled by the controller."""
        self.hqd_active_iteration = max(0, int(iteration))

    def sample(
        self,
        num_context_programs: Optional[int] = 4,
        **kwargs: Any,
    ) -> Tuple[Dict[str, Program], Dict[str, List[Program]]]:
        """Sample a phase-specific parent, target niche, and prompt context."""
        if not self.programs:
            raise ValueError("Cannot sample: no programs in database")

        if (
            self.behavior_descriptor_partition == "pilot_quantile"
            and not self.behavior_descriptor_partition_frozen
        ):
            parent, context = super().sample(
                num_context_programs=num_context_programs,
                **kwargs,
            )
            if isinstance(context, dict):
                return parent, context
            return parent, {"HQD pilot context": context}

        context_limit = 4 if num_context_programs is None else max(
            0, int(num_context_programs)
        )
        phase = self._ensure_phase()
        target_island = self.current_island

        if phase == "exploration":
            target_niche = self._select_exploration_niche()
            parent = self._select_nearest_elite(target_niche, target_island)
            context = self._exploration_context(
                parent,
                target_niche,
                context_limit,
            )
            context_label = "HQD style-diversity references"
        else:
            target_niche = self._select_refinement_niche()
            parent = self._select_refinement_parent(target_niche)
            context = self._refinement_context(
                parent,
                target_niche,
                context_limit,
            )
            context_label = "HQD same-style and neighboring elites"

        self.hqd_target_attempts[phase][target_niche] += 1
        sample_label = self._build_sample_label(
            target_island=target_island,
            phase=phase,
            target_niche=target_niche,
        )
        self.current_island = (target_island + 1) % self.num_islands

        logger.info(
            "HQD %s iteration=%d target=%s island=%d parent=%s source_island=%s",
            phase,
            self._formal_iteration(),
            target_niche,
            target_island,
            parent.id,
            (parent.metadata or {}).get("island"),
        )
        return {sample_label: parent}, {context_label: context}

    def add(
        self,
        program: Program,
        iteration: Optional[int] = None,
        **kwargs: Any,
    ) -> str:
        """Record HQD target outcomes while retaining normal QD insertion."""
        is_migration = bool(kwargs.get("_is_migration", False))
        phase, target_niche = self._parse_parent_label(program)
        if not is_migration and phase and target_niche:
            program.metadata = dict(program.metadata or {})
            program.metadata.update(
                {
                    "hqd_phase": phase,
                    "hqd_target_niche": target_niche,
                    "hqd_iteration": int(
                        iteration if iteration is not None else self._formal_iteration()
                    ),
                }
            )

        program_id = super().add(program, iteration=iteration, **kwargs)

        if not is_migration and phase and target_niche:
            raw_coords = (program.metadata or {}).get("behavior_descriptor_coords")
            if isinstance(raw_coords, list):
                actual_niche = self._feature_coords_to_key(
                    [int(value) for value in raw_coords]
                )
                target_hit = actual_niche == target_niche
                program.metadata["hqd_actual_niche"] = actual_niche
                program.metadata["hqd_target_hit"] = target_hit
                if target_hit:
                    self.hqd_target_hits[phase][target_niche] += 1
                if self.config.db_path and program.id in self.programs:
                    self._save_program(program)

        return program_id

    def _formal_iteration(self) -> int:
        if self.hqd_active_iteration is not None:
            return self.hqd_active_iteration
        return max(1, int(self.last_iteration) + 1)

    def _ensure_phase(self) -> str:
        if self.hqd_refinement_started:
            return "refinement"

        iteration = self._formal_iteration()
        coverage = self._global_coverage_ratio()
        reached_coverage = (
            iteration > self.hqd_exploration_min_iterations
            and coverage >= self.hqd_exploration_target_coverage
        )
        reached_limit = iteration > self.hqd_exploration_max_iterations
        if reached_coverage or reached_limit:
            self._start_refinement(iteration, coverage)
            return "refinement"
        return "exploration"

    def _start_refinement(self, iteration: int, coverage: float) -> None:
        global_elites = self._global_elites_by_niche()
        self.hqd_refinement_niches = [
            niche
            for niche, _program in sorted(
                global_elites.items(),
                key=lambda item: self._quality_key(item[1]),
                reverse=True,
            )
        ]
        if not self.hqd_refinement_niches:
            raise RuntimeError("HQD cannot enter refinement without a niche elite")
        self.hqd_refinement_started = True
        self.hqd_transition_iteration = int(iteration)
        self.hqd_transition_coverage = float(coverage)
        logger.info(
            "HQD transition to refinement at iteration %d: coverage=%.3f, styles=%s",
            iteration,
            coverage,
            self.hqd_refinement_niches,
        )

    def _all_niche_keys(self) -> List[str]:
        return [
            self._feature_coords_to_key(list(coords))
            for coords in itertools.product(
                range(self.behavior_descriptor_bins),
                repeat=len(self.behavior_descriptor_names),
            )
        ]

    def _global_niche_occupancy(self) -> Counter[str]:
        return Counter(
            niche
            for island_map in self.island_feature_maps
            for niche, program_id in island_map.items()
            if program_id in self.programs
        )

    def _global_coverage_ratio(self) -> float:
        occupied = len(self._global_niche_occupancy())
        return float(occupied / max(1, len(self._all_niche_keys())))

    def _global_elites_by_niche(self) -> Dict[str, Program]:
        elites: Dict[str, Program] = {}
        for island_map in self.island_feature_maps:
            for niche, program_id in island_map.items():
                program = self.programs.get(program_id)
                if program is None:
                    continue
                incumbent = elites.get(niche)
                if incumbent is None or self._is_better(program, incumbent):
                    elites[niche] = program
        return elites

    def _select_exploration_niche(self) -> str:
        occupancy = self._global_niche_occupancy()
        attempts = self.hqd_target_attempts["exploration"]
        all_niches = self._all_niche_keys()
        minimum_occupancy = min(occupancy.get(niche, 0) for niche in all_niches)
        least_occupied = [
            niche
            for niche in all_niches
            if occupancy.get(niche, 0) == minimum_occupancy
        ]
        minimum_attempts = min(attempts.get(niche, 0) for niche in least_occupied)
        candidates = sorted(
            niche
            for niche in least_occupied
            if attempts.get(niche, 0) == minimum_attempts
        )
        return random.choice(candidates)

    def _select_refinement_niche(self) -> str:
        global_elites = self._global_elites_by_niche()
        available = {
            niche: global_elites[niche]
            for niche in self.hqd_refinement_niches
            if niche in global_elites
        }
        if not available:
            available = global_elites
        if not available:
            raise RuntimeError("HQD refinement has no available niche elite")

        global_best = self.programs.get(self.best_program_id or "")
        if (
            global_best is not None
            and random.random() < self.global_best_parent_ratio
        ):
            best_niche = self._program_niche(global_best)
            if best_niche in available:
                return best_niche

        ranked_niches = sorted(
            available,
            key=lambda niche: self._quality_key(available[niche]),
            reverse=True,
        )
        top_count = min(self.hqd_refinement_top_niches, len(ranked_niches))
        if random.random() < self.hqd_refinement_focus_ratio:
            pool = ranked_niches[:top_count]
        else:
            pool = ranked_niches

        attempts = self.hqd_target_attempts["refinement"]
        minimum_attempts = min(attempts.get(niche, 0) for niche in pool)
        for niche in pool:
            if attempts.get(niche, 0) == minimum_attempts:
                return niche
        return pool[0]

    def _candidate_elites(self) -> List[Program]:
        candidate_ids = self._persistent_elite_ids() | set(self.breeding_population)
        candidates = [
            self.programs[program_id]
            for program_id in candidate_ids
            if program_id in self.programs
            and not bool(
                (self.programs[program_id].metadata or {}).get(
                    "pilot_seed_program_path"
                )
            )
        ]
        if candidates:
            return candidates
        return list(self.programs.values())

    def _select_nearest_elite(self, target_niche: str, target_island: int) -> Program:
        target_coords = self._niche_to_coords(target_niche)
        candidates = self._candidate_elites()
        candidates.sort(
            key=lambda program: (
                self._niche_distance(self._program_coords(program), target_coords),
                int((program.metadata or {}).get("island", -1) != target_island),
                tuple(-value for value in self._quality_key(program)),
                program.id,
            )
        )
        return candidates[0]

    def _select_refinement_parent(self, target_niche: str) -> Program:
        exact_elites = self._elites_for_niche(target_niche)
        if exact_elites:
            return max(exact_elites, key=self._quality_key)
        return self._select_nearest_elite(target_niche, self.current_island)

    def _elites_for_niche(self, target_niche: str) -> List[Program]:
        seen = set()
        elites: List[Program] = []
        for island_map in self.island_feature_maps:
            program_id = island_map.get(target_niche)
            if program_id and program_id not in seen and program_id in self.programs:
                seen.add(program_id)
                elites.append(self.programs[program_id])
        return elites

    def _exploration_context(
        self,
        parent: Program,
        target_niche: str,
        limit: int,
    ) -> List[Program]:
        if limit <= 0:
            return []
        target_coords = self._niche_to_coords(target_niche)
        global_elites = list(self._global_elites_by_niche().values())
        nearest = sorted(
            global_elites,
            key=lambda program: (
                self._niche_distance(self._program_coords(program), target_coords),
                tuple(-value for value in self._quality_key(program)),
            ),
        )
        farthest = sorted(
            global_elites,
            key=lambda program: (
                -self._niche_distance(self._program_coords(program), target_coords),
                tuple(-value for value in self._quality_key(program)),
            ),
        )
        merged: List[Program] = []
        self._append_unique_programs(merged, nearest, parent.id, limit=max(1, limit // 2))
        self._append_unique_programs(merged, farthest, parent.id, limit=limit)
        self._append_unique_programs(
            merged,
            self._candidate_elites(),
            parent.id,
            limit=limit,
        )
        return merged[:limit]

    def _refinement_context(
        self,
        parent: Program,
        target_niche: str,
        limit: int,
    ) -> List[Program]:
        if limit <= 0:
            return []
        merged: List[Program] = []
        same_niche = sorted(
            self._elites_for_niche(target_niche),
            key=self._quality_key,
            reverse=True,
        )
        self._append_unique_programs(merged, same_niche, parent.id, limit=limit)

        target_coords = self._niche_to_coords(target_niche)
        neighbors = [
            program
            for niche, program in self._global_elites_by_niche().items()
            if niche != target_niche
            and self._niche_distance(self._niche_to_coords(niche), target_coords) == 1
        ]
        neighbors.sort(key=self._quality_key, reverse=True)
        self._append_unique_programs(merged, neighbors, parent.id, limit=limit)

        if self.best_program_id and self.best_program_id in self.programs:
            self._append_unique_programs(
                merged,
                [self.programs[self.best_program_id]],
                parent.id,
                limit=limit,
            )
        fallback = super()._sample_other_context_programs(
            parent,
            n=max(0, limit - len(merged)),
        )
        self._append_unique_programs(merged, fallback, parent.id, limit=limit)
        return merged[:limit]

    @staticmethod
    def _append_unique_programs(
        destination: List[Program],
        candidates: Iterable[Program],
        parent_id: str,
        *,
        limit: int,
    ) -> None:
        seen = {parent_id, *(program.id for program in destination)}
        for program in candidates:
            if len(destination) >= limit:
                return
            if program.id in seen:
                continue
            destination.append(program)
            seen.add(program.id)

    def _program_coords(self, program: Program) -> List[int]:
        raw_coords = (program.metadata or {}).get("behavior_descriptor_coords")
        if isinstance(raw_coords, list) and len(raw_coords) == len(
            self.behavior_descriptor_names
        ):
            return [int(value) for value in raw_coords]
        return self._calculate_feature_coords(program)

    def _program_niche(self, program: Program) -> str:
        return self._feature_coords_to_key(self._program_coords(program))

    @staticmethod
    def _niche_distance(left: Sequence[int], right: Sequence[int]) -> int:
        return sum(abs(int(a) - int(b)) for a, b in zip(left, right))

    @staticmethod
    def _niche_to_coords(niche: str) -> List[int]:
        return [int(part) for part in niche.split("-") if part != ""]

    def _descriptor_bounds(self, name: str, bin_index: int) -> Tuple[float, float]:
        lo, hi = self.behavior_descriptor_ranges[name]
        if (
            self.behavior_descriptor_partition == "pilot_quantile"
            and self.behavior_descriptor_partition_frozen
        ):
            boundaries = [lo, *self.behavior_descriptor_bin_edges[name], hi]
        else:
            width = (hi - lo) / self.behavior_descriptor_bins
            boundaries = [
                lo + width * index
                for index in range(self.behavior_descriptor_bins + 1)
            ]
        return float(boundaries[bin_index]), float(boundaries[bin_index + 1])

    def _niche_prompt(self, target_niche: str) -> str:
        coords = self._niche_to_coords(target_niche)
        parts = []
        for name, bin_index in zip(self.behavior_descriptor_names, coords):
            lower, upper = self._descriptor_bounds(name, bin_index)
            center = 0.5 * (lower + upper)
            upper_relation = "<=" if bin_index == self.behavior_descriptor_bins - 1 else "<"
            parts.append(
                f"- {name}: aim near {center:.4f}; remain in "
                f"[{lower:.4f}, {upper:.4f}] ({lower:.4f} <= value "
                f"{upper_relation} {upper:.4f})"
            )
        return "\n".join(parts)

    def _build_sample_label(
        self,
        *,
        target_island: int,
        phase: str,
        target_niche: str,
    ) -> str:
        machine_header = (
            f"{_TARGET_ISLAND_INFO_PREFIX}{target_island} | "
            f"{_HQD_PHASE_FIELD}{phase} | {_HQD_TARGET_FIELD}{target_niche}"
        )
        target = self._niche_prompt(target_niche)
        if phase == "exploration":
            instruction = (
                "## IMPORTANT: HQD STYLE EXPLORATION\n"
                "This is hierarchy layer 1. Create a structurally distinct but valid "
                "team strategy aimed at the measured behavior cell below. Change role "
                "assignment, coordination, switching logic, or tactical organization; "
                "do not rely only on small constant changes. Preserve basic competition "
                "competence, but filling the target style cell is the primary objective.\n"
                f"Target behavior niche {target_niche}:\n{target}"
            )
        else:
            objectives = " -> ".join(self.quality_objectives) or "combined_score"
            instruction = (
                "## IMPORTANT: HQD NICHE REFINEMENT\n"
                "This is hierarchy layer 2. Keep the policy in the same high-level "
                "behavior style while making focused tactical or implementation changes. "
                "Improve quality in the stated lexicographic order and avoid collapsing "
                "into a different style merely to imitate the global best.\n"
                f"Quality order: {objectives}\n"
                f"Target behavior niche {target_niche}:\n{target}"
            )
        return f"{machine_header}\n\n{instruction}"

    @staticmethod
    def _parse_parent_label(program: Program) -> Tuple[Optional[str], Optional[str]]:
        parent_info = program.parent_info
        if not isinstance(parent_info, (list, tuple)) or not parent_info:
            return None, None
        first_line = str(parent_info[0]).splitlines()[0]
        phase: Optional[str] = None
        target: Optional[str] = None
        for raw_part in first_line.split("|"):
            part = raw_part.strip()
            if part.startswith(_HQD_PHASE_FIELD):
                candidate = part[len(_HQD_PHASE_FIELD) :].strip()
                if candidate in {"exploration", "refinement"}:
                    phase = candidate
            elif part.startswith(_HQD_TARGET_FIELD):
                target = part[len(_HQD_TARGET_FIELD) :].strip()
        return phase, target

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
        metadata["hqd"] = self._serialize_hqd_state()
        with open(metadata_path, "w", encoding="utf-8") as handle:
            json.dump(metadata, handle)

    def load(self, path: str) -> None:
        super().load(path)
        metadata_path = os.path.join(path, "openevolve_native_metadata.json")
        hqd_metadata: Optional[Dict[str, Any]] = None
        if os.path.exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as handle:
                metadata = json.load(handle)
            raw_hqd_metadata = metadata.get("hqd")
            if isinstance(raw_hqd_metadata, dict):
                hqd_metadata = raw_hqd_metadata
        if hqd_metadata is None:
            if self.last_iteration > 0:
                raise ValueError(
                    "The checkpoint has QD state but no HQD phase state; start HQD "
                    "from a fresh output directory instead of resuming a QD/Ada run."
                )
            return
        self._restore_hqd_state(hqd_metadata)

    def _serialize_hqd_state(self) -> Dict[str, Any]:
        if not self.behavior_descriptor_partition_frozen:
            phase = "pilot"
        else:
            phase = "refinement" if self.hqd_refinement_started else "exploration"
        return {
            "state_version": 1,
            "phase": phase,
            "active_iteration": self.hqd_active_iteration,
            "refinement_started": self.hqd_refinement_started,
            "transition_iteration": self.hqd_transition_iteration,
            "transition_coverage": self.hqd_transition_coverage,
            "refinement_niches": list(self.hqd_refinement_niches),
            "target_attempts": {
                phase_name: dict(counter)
                for phase_name, counter in self.hqd_target_attempts.items()
            },
            "target_hits": {
                phase_name: dict(counter)
                for phase_name, counter in self.hqd_target_hits.items()
            },
            "config": {
                "exploration_min_iterations": self.hqd_exploration_min_iterations,
                "exploration_max_iterations": self.hqd_exploration_max_iterations,
                "exploration_target_coverage": self.hqd_exploration_target_coverage,
                "refinement_top_niches": self.hqd_refinement_top_niches,
                "refinement_focus_ratio": self.hqd_refinement_focus_ratio,
            },
        }

    def _restore_hqd_state(self, metadata: Dict[str, Any]) -> None:
        if int(metadata.get("state_version", 0)) != 1:
            raise ValueError(
                f"Unsupported HQD checkpoint state version: {metadata.get('state_version')}"
            )
        saved_config = metadata.get("config") or {}
        expected_config = self._serialize_hqd_state()["config"]
        for key, expected in expected_config.items():
            if key not in saved_config:
                continue
            saved = saved_config[key]
            if isinstance(expected, float):
                matches = math.isclose(
                    float(saved), expected, rel_tol=0.0, abs_tol=1e-12
                )
            else:
                matches = int(saved) == expected
            if not matches:
                raise ValueError(
                    f"Checkpoint HQD setting {key!r} does not match active config: "
                    f"saved={saved}, active={expected}"
                )

        self.hqd_refinement_started = bool(metadata.get("refinement_started", False))
        transition_iteration = metadata.get("transition_iteration")
        self.hqd_transition_iteration = (
            int(transition_iteration) if transition_iteration is not None else None
        )
        transition_coverage = metadata.get("transition_coverage")
        self.hqd_transition_coverage = (
            float(transition_coverage) if transition_coverage is not None else None
        )
        valid_niches = set(self._all_niche_keys())
        self.hqd_refinement_niches = [
            str(niche)
            for niche in metadata.get("refinement_niches", [])
            if str(niche) in valid_niches
        ]
        self.hqd_target_attempts = self._restore_phase_counters(
            metadata.get("target_attempts"), valid_niches
        )
        self.hqd_target_hits = self._restore_phase_counters(
            metadata.get("target_hits"), valid_niches
        )
        self.hqd_active_iteration = None
        if self.hqd_refinement_started and not self.hqd_refinement_niches:
            self.hqd_refinement_niches = list(self._global_elites_by_niche())

    @staticmethod
    def _restore_phase_counters(
        raw_counters: Any,
        valid_niches: set[str],
    ) -> Dict[str, Counter[str]]:
        restored = {"exploration": Counter(), "refinement": Counter()}
        if not isinstance(raw_counters, dict):
            return restored
        for phase in restored:
            raw_phase = raw_counters.get(phase)
            if not isinstance(raw_phase, dict):
                continue
            restored[phase].update(
                {
                    str(niche): max(0, int(count))
                    for niche, count in raw_phase.items()
                    if str(niche) in valid_niches
                }
            )
        return restored

    def get_statistics(
        self,
        num_recent_iterations: int = 100,
        k: int = 20,
        improvement_threshold: float = 0.10,
    ) -> Dict[str, Any]:
        stats = super().get_statistics(
            num_recent_iterations=num_recent_iterations,
            k=k,
            improvement_threshold=improvement_threshold,
        )
        if not self.behavior_descriptor_partition_frozen:
            phase = "pilot"
        else:
            phase = "refinement" if self.hqd_refinement_started else "exploration"
        stats["hqd"] = {
            "phase": phase,
            "formal_iteration": self._formal_iteration(),
            "transition_iteration": self.hqd_transition_iteration,
            "transition_coverage": self.hqd_transition_coverage,
            "current_coverage": self._global_coverage_ratio(),
            "refinement_niches": list(self.hqd_refinement_niches),
            "target_attempts": {
                name: dict(counter) for name, counter in self.hqd_target_attempts.items()
            },
            "target_hits": {
                name: dict(counter) for name, counter in self.hqd_target_hits.items()
            },
        }
        return stats

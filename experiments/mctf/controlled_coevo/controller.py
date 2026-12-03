"""Preserve AdaptiveHQD search; refresh scores when historical rivals change."""
from __future__ import annotations

from copy import deepcopy
import json
import hashlib
import logging
from pathlib import Path
import random

import numpy as np

from controlled_coevo.protocol import (
    atomic_json,
    digest,
    frozen_official_schedule,
    next_schedule,
    profile_path,
    prompt_for_schedule,
    publish,
    read_json,
    save_schedule,
    verify_schedule,
)
from skydiscover.evaluation.result_validation import get_evaluation_failure
from skydiscover.search.adaptive_hqd.controller import AdaptiveHQDController
from controlled_coevo.refresh_failures import REFRESH_FAILURE_POLICY, candidate_failure

logger = logging.getLogger(__name__)


def rng_snapshot():
    state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": [state[0], state[1].tolist(), state[2], state[3], state[4]],
    }


def restore_rng(state):
    def tuples(value):
        return tuple(tuples(v) for v in value) if isinstance(value, (list, tuple)) else value

    random.setstate(tuples(state["python"]))
    name, values, pos, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.asarray(values, dtype=np.uint32), pos, gaussian, cached))


def refreshed_database(database, evaluations, quarantined=()):
    quarantined = set(quarantined)
    if (quarantined - set(database.programs) or quarantined & set(evaluations)
            or set(evaluations) | quarantined != set(database.programs)):
        raise ValueError("All retained programs need scores from the new roster")
    if not evaluations:
        raise ValueError("Archive refresh cannot quarantine every retained program")
    refreshed = deepcopy(database)
    for program_id in quarantined:
        refreshed.programs.pop(program_id)
        if refreshed.prompts_by_program:
            refreshed.prompts_by_program.pop(program_id, None)
    if refreshed.initial_program_id in quarantined:
        refreshed.initial_program_id = None
        refreshed.initial_program_score = None
    for program_id, result in evaluations.items():
        failure = get_evaluation_failure(result.metrics)
        if failure:
            raise ValueError(f"Archive re-evaluation failed: {failure}")
        program = refreshed.programs[program_id]
        program.metrics = deepcopy(result.metrics)
        program.artifacts = deepcopy(result.artifacts)
        program.metadata = dict(program.metadata or {})
        program.metadata.pop("behavior_descriptor", None)
        program.metadata.pop("behavior_descriptor_coords", None)
        refreshed._prepare_program_for_qd(program)
    refreshed._rebuild_feature_maps(include_all_programs=False)
    if refreshed.best_program_id is None:
        raise ValueError("Archive refresh left no valid breeding or archive parent")
    initial = refreshed.programs.get(refreshed.initial_program_id)
    if initial is not None:
        refreshed.initial_program_score = initial.metrics["combined_score"]
    return refreshed


class ControlledController(AdaptiveHQDController):
    def __init__(self, controller_input):
        super().__init__(controller_input)
        self.control_settings = self.config.benchmark_config["controlled_coevo"]
        self.manifest = read_json(self.control_settings["manifest_path"])
        self.output = Path(self.output_dir)
        self.reference_prompt = self.manifest["config"]["prompt"]["system_message"]
        self.protocol_error = None
        self.boundary_checkpoint = None
        self.state = {
            "run_id": self.manifest["run_id"],
            "formal_completed": 0,
            "history": [],
            "stage": 0,
            "schedule": frozen_official_schedule(self.manifest["config"], self.manifest["run_id"]),
        }
        checkpoint = self.control_settings.get("resume_checkpoint")
        if checkpoint:
            stored = read_json(Path(checkpoint) / "controlled_state.json")
            if stored["manifest_hash"] != digest(self.manifest):
                raise ValueError("Checkpoint belongs to a different controlled experiment")
            self.state = stored["state"]
            restore_rng(stored["rng"])
        if self.state["run_id"] != self.manifest["run_id"]:
            raise ValueError("History state belongs to another run")
        self._activate(self.state["schedule"])

    async def run_discovery(
        self, start_iteration, max_iterations, checkpoint_callback=None, **kwargs
    ):
        self.boundary_checkpoint = checkpoint_callback
        return await super().run_discovery(
            start_iteration, max_iterations, checkpoint_callback=checkpoint_callback, **kwargs
        )

    def _activate(self, schedule, purpose="candidate"):
        verify_schedule(schedule, self.manifest["config"], self.output, self.manifest["run_id"])
        path = save_schedule(self.output, schedule)
        runtime = self.evaluator.config.runtime_config["controlled_coevo"]
        runtime.update(schedule_path=str(path), schedule_hash=digest(schedule), purpose=purpose)
        self.config.context_builder.system_message = prompt_for_schedule(
            self.reference_prompt, schedule, self.manifest["config"].get("mctf_ablation")
        )

    def _publication(self, stage):
        best = self.database.get_best_program()
        if best is None:
            raise ValueError("Cannot select historical rivals without a valid champion")
        records = [publish(best, self.output, self.manifest["run_id"], stage)]
        seen = {records[0]["sha256"]}
        niches = {tuple((best.metadata or {}).get("behavior_descriptor_coords", []))}
        elites = [
            self.database.programs[pid] for pid in sorted(self.database._persistent_elite_ids())
        ]
        for program in sorted(elites, key=self.database._quality_key, reverse=True):
            niche = tuple((program.metadata or {}).get("behavior_descriptor_coords", []))
            if niche in niches:
                continue
            item = publish(program, self.output, self.manifest["run_id"], stage)
            if item["sha256"] not in seen:
                records.append(item)
                seen.add(item["sha256"])
                niches.add(niche)
            if len(records) >= 3:
                break
        return best, records

    async def _transition(self, stage):
        previous_state = deepcopy(self.state)
        random_state = rng_snapshot()
        try:
            parent_hash = digest(
                {
                    "state": self.state,
                    "programs": {
                        pid: digest(program.solution)
                        for pid, program in self.database.programs.items()
                    },
                }
            )
            plan_path = self.output / "transitions" / f"stage_{stage:03d}.json"
            if plan_path.exists():
                plan = read_json(plan_path)
                if plan["parent_hash"] != parent_hash:
                    raise ValueError("Pending transition belongs to a different checkpoint")
                schedule, history = plan["schedule"], plan["history"]
            else:
                best, published = self._publication(stage)
                unique = {p["sha256"]: p for p in self.state["history"]}
                for policy in published:
                    unique.setdefault(policy["sha256"], policy)
                history = list(unique.values())
                path = profile_path(
                    self.output,
                    hashlib.sha256(best.solution.encode()).hexdigest(),
                    self.state["schedule"],
                )
                profile = read_json(path) if path.exists() else []
                rates = {row["sha256"]: row["points"] for row in profile if row["sha256"]}
                schedule = next_schedule(
                    self.manifest["config"],
                    self.output,
                    self.manifest["run_id"],
                    stage,
                    self.manifest["seed"],
                    history,
                    published[0]["sha256"],
                    rates,
                )
                atomic_json(
                    plan_path,
                    {"parent_hash": parent_hash, "schedule": schedule, "history": history},
                )
            self._activate(schedule, purpose="archive_refresh")
            evaluations = {}
            quarantined = {}
            for program_id, program in self.database.programs.items():
                if self.shutdown_event.is_set():
                    raise InterruptedError(
                        "Stopped during archive refresh; old scores remain intact"
                    )
                evaluation_rng = rng_snapshot()
                evaluation = await self.evaluator.evaluate_program(program.solution, program_id)
                if get_evaluation_failure(evaluation.metrics):
                    first = candidate_failure(evaluation)
                    if (self.manifest.get("refresh_failure_policy") != REFRESH_FAILURE_POLICY
                            or first is None):
                        raise RuntimeError(f"Archive refresh rejected program {program_id}")
                    sha = hashlib.sha256(program.solution.encode()).hexdigest()
                    if any(p.get("sha256") == sha for p in schedule["opponents"]):
                        raise RuntimeError("Failed candidate is a scheduled opponent; refusing to change the roster")
                    restore_rng(evaluation_rng)
                    self._activate(schedule, purpose="archive_refresh_confirmation")
                    try:
                        confirmation = await self.evaluator.evaluate_program(program.solution, program_id)
                    finally:
                        self._activate(schedule, purpose="archive_refresh")
                    second = candidate_failure(confirmation)
                    if not get_evaluation_failure(confirmation.metrics) or second != first:
                        raise RuntimeError(f"Archive failure was not consistently reproduced for {program_id}")
                    quarantined[program_id] = {"sha256": sha, "stage": stage,
                                               "evidence": first, "confirmed_evaluations": 2,
                                               "program": program.to_dict()}
                    logger.warning("Quarantining program %s after two matching candidate errors: %s",
                                   program_id, first["message"])
                    continue
                evaluations[program_id] = evaluation
            refreshed = refreshed_database(self.database, evaluations, quarantined)
            excluded_hashes = {record["sha256"] for record in quarantined.values()}
            history = [item for item in history if item["sha256"] not in excluded_hashes]
            report = {"stage": stage, "schedule_hash": digest(schedule), "parent_hash": parent_hash,
                      "policy": self.manifest.get("refresh_failure_policy", "abort"),
                      "evaluated_programs": len(evaluations), "quarantined": quarantined,
                      "status": "validated_for_commit"}
            report_path = self.output / "refresh_reports" / f"stage_{stage:03d}.json"
            atomic_json(report_path, report)
            # Commit only after every score and descriptor validates. Database identity,
            # RNG, island clocks and HQD phase survive the roster transition.
            self._activate(schedule)
            self.database.__dict__.update(refreshed.__dict__)
            self.state.update(stage=stage, schedule=schedule, history=history)
            self.state.setdefault("quarantined_programs", {}).update({
                pid: {k: v for k, v in item.items() if k != "program"}
                for pid, item in quarantined.items()
            })
            logger.info("Committed roster stage %s: %s evaluated, %s quarantined",
                        stage, len(evaluations), len(quarantined))
        except BaseException:
            self.state = previous_state
            self._activate(previous_state["schedule"])
            raise
        finally:
            restore_rng(random_state)

    async def _run_iteration(self, iteration, retry_times=1):
        formal = bool(self.database.behavior_descriptor_partition_frozen)
        ablation = self.manifest["config"].get("mctf_ablation")
        if (formal or ablation) and self.manifest["arm"] == "coevo":
            # Stage boundaries are explicit in the frozen configuration.
            # Without Pilot, historical opponents begin before Refine slot1.
            stage = (sum(iteration > boundary for boundary in ablation["global_stage_boundaries"][:-1])
                     if ablation else self.state["formal_completed"] // self.manifest["stage_length"] + 1)
            if stage != self.state["stage"]:
                try:
                    # A hard exit during refresh needs the exact pre-roster archive,
                    # including updates since the last regular checkpoint.
                    if self.boundary_checkpoint:
                        self.boundary_checkpoint(iteration - 1)
                    await self._transition(stage)
                except Exception as exc:
                    self.protocol_error = exc
                    self.shutdown_event.set()
                    self.last_discovery_iteration = iteration - 1
                    raise
        # Deliberately retain the original controller's iteration/HQD phase convention.
        result = await super()._run_iteration(iteration, retry_times=retry_times)
        if formal:
            self.state["formal_completed"] += 1
        with (self.output / "iterations.jsonl").open("a") as handle:
            handle.write(
                json.dumps(
                    {
                        "iteration": iteration,
                        "pilot": not formal,
                        "formal_completed": self.state["formal_completed"],
                        "stage": self.state["stage"],
                        "error": result.error,
                    }
                )
                + "\n"
            )
        return result

    async def _run_discovery_sequential(self, *args, **kwargs):
        result = await super()._run_discovery_sequential(*args, **kwargs)
        if self.protocol_error:
            raise RuntimeError(
                "Stopped before sampling with stale archive scores"
            ) from self.protocol_error
        return result

    def save_control_state(self, checkpoint):
        atomic_json(
            Path(checkpoint) / "controlled_state.json",
            {"manifest_hash": digest(self.manifest), "state": self.state, "rng": rng_snapshot()},
        )

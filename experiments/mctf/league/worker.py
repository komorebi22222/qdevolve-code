"""One resumable AdaptiveHQD stage; old fitness never crosses stage boundaries."""

from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
import logging
from pathlib import Path
import random
import shutil
import uuid

import numpy as np

from league.common import (ROOT, RUN_KIND, SCHEMA_VERSION, atomic_json, digest,
                           read_json, snapshot, verify_owned_policy)
from skydiscover.config import Config
from skydiscover.evaluation.result_validation import get_evaluation_failure
from skydiscover.llm.base import LLMResponse
from skydiscover.runner import Runner
from skydiscover.search.adaptive_hqd.controller import AdaptiveHQDController
from skydiscover.search.default_discovery_controller import DiscoveryController, DiscoveryControllerInput
from skydiscover.search.registry import get_program


class LeagueController(AdaptiveHQDController):
    formal_iteration = 1

    async def _run_iteration(self, iteration, retry_times=1):
        self.database.hqd_active_iteration = (
            self.formal_iteration if self.database.behavior_descriptor_partition_frozen else 0)
        return await DiscoveryController._run_iteration(self, iteration, retry_times)


def geometry(database):
    if not database.behavior_descriptor_partition_frozen:
        raise ValueError("Pilot did not finish; no frozen geometry to publish")
    return {"names": list(database.behavior_descriptor_names),
            "edges": deepcopy(database.behavior_descriptor_bin_edges),
            "selection_report": deepcopy(database.adaptive_selection_report),
            "selection_reason": database.adaptive_selection_reason,
            "measurement": "fixed_official_only"}


def restore_geometry(database, frozen):
    if database.programs or frozen["measurement"] != "fixed_official_only":
        raise ValueError("Geometry can only initialize a fresh, compatible database")
    names = frozen["names"]
    edges = frozen["edges"]
    if len(names) != 2 or any(name not in database.adaptive_descriptor_candidates for name in names):
        raise ValueError("Incompatible descriptor names")
    for name in names:
        values = edges[name]
        if len(values) != database.behavior_descriptor_bins - 1 or values != sorted(set(values)):
            raise ValueError("Invalid frozen descriptor boundaries")
    database._set_active_descriptors(names, edges)
    database.behavior_descriptor_partition_frozen = True
    database.adaptive_selection_report = deepcopy(frozen["selection_report"])
    database.adaptive_selection_reason = "inherited_fixed_official_geometry"


def close_controller(controller):
    for pool_name in ("llms", "evaluator_llms", "guide_llms"):
        for model in getattr(getattr(controller, pool_name), "models", []):
            client = getattr(model, "client", None)
            if client is not None:
                client.close()


def rng_snapshot():
    state = np.random.get_state()
    return {"python": random.getstate(),
            "numpy": [state[0], state[1].tolist(), state[2], state[3], state[4]]}


def restore_rng(state):
    def tuples(value):
        return tuple(tuples(v) for v in value) if isinstance(value, (list, tuple)) else value
    random.setstate(tuples(state["python"]))
    numpy = state["numpy"]
    np.random.set_state((numpy[0], np.array(numpy[1], dtype=np.uint32), *numpy[2:]))


async def run_job(job_path, stop_after_attempts=None):
    job = read_json(job_path)
    if (job.get("schema_version") != SCHEMA_VERSION or job.get("run_kind") != RUN_KIND
            or not job.get("run_id") or job.get("side") != "main"):
        raise ValueError("Only same-run historical-self-play jobs can be executed")
    for policy in job["warm_start"]:
        verify_owned_policy(policy, job["run_id"], job["policy_store"])
    identity = digest(job)
    output = Path(job["output"])
    output.mkdir(parents=True, exist_ok=True)
    progress_path = output / "progress.json"
    if (output / "complete.json").exists():
        complete = read_json(output / "complete.json")
        if complete["job_hash"] != identity:
            raise ValueError("Completed stage has a different job identity")
        return complete
    progress = read_json(progress_path) if progress_path.exists() else {
        "job_hash": identity, "warm_started": 0, "attempts": 0,
        "formal_attempts": 0, "formal_valid": 0, "pilot_attempts": 0,
        "errors": 0, "consecutive_errors": 0, "checkpoint": None,
    }
    if progress["job_hash"] != identity:
        raise ValueError("Refusing to restore fitness under a changed objective/schedule")
    config = Config.from_dict(deepcopy(job["config"]))
    runner = Runner(evaluation_file=str(ROOT / "league/evaluator.py"), config=config,
                    initial_program_path=job["warm_start"][0]["program_path"], output_dir=str(output))
    controller = LeagueController(DiscoveryControllerInput(
        config=config, evaluation_file=runner.evaluation_file, database=runner.database,
        file_suffix=".py", output_dir=str(output)))
    runner.discovery_controller = controller
    database = runner.database
    if progress["checkpoint"]:
        database.load(progress["checkpoint"])
    elif job.get("geometry"):
        restore_geometry(database, job["geometry"])
    if progress.get("rng_state"):
        restore_rng(progress["rng_state"])

    def checkpoint():
        old = progress["checkpoint"]
        directory = output / "checkpoints" / f"state_{uuid.uuid4().hex}"
        database.save(str(directory), iteration=progress["attempts"])
        progress["checkpoint"] = str(directory)
        progress["rng_state"] = rng_snapshot()
        atomic_json(progress_path, progress)
        if old:
            # Only remove our superseded checkpoint after committing its successor.
            previous = Path(old)
            if previous.parent == directory.parent and previous.name.startswith("state_"):
                shutil.rmtree(previous)

    if job.get("smoke"):
        bank = job["proposal_bank"]
        async def smoke_proposal(system_message, user_message, **kwargs):
            path = bank[progress["attempts"] % len(bank)]
            code = Path(path).read_text() + f"\n# Offline smoke proposal {progress['attempts']}\n"
            return LLMResponse(text=code)
        controller._call_llm = smoke_proposal

    try:
        for index in range(progress["warm_started"], len(job["warm_start"])):
            seed = job["warm_start"][index]
            verify_owned_policy(seed, job["run_id"], job["policy_store"])
            code = Path(seed["program_path"]).read_text()
            program_id = str(uuid.uuid4())
            evaluation = await controller.evaluator.evaluate_program(code, program_id)
            failure = get_evaluation_failure(evaluation.metrics)
            if failure:
                raise RuntimeError(f"Warm-start evaluation failed: {failure}")
            program = get_program(config, code, program_id, evaluation.metrics, 0)
            program.artifacts = evaluation.artifacts
            program.metadata = {"league_revalidated": True, "source_snapshot": seed["id"],
                                "league_schedule_hash": job["schedule_hash"]}
            # Revalidation is not a new formal offspring or a migration reward.
            generations = list(database.island_generations)
            database.add(program, iteration=0, target_island=index % database.num_islands,
                         _is_migration=bool(job.get("geometry")))
            database.island_generations = generations
            if index == 0:
                database.initial_program_id = program_id
                database.initial_program_score = evaluation.metrics["combined_score"]
            progress["warm_started"] = index + 1
            checkpoint()

        while not database.behavior_descriptor_partition_frozen or progress["formal_attempts"] < job["formal_budget"]:
            pilot = not database.behavior_descriptor_partition_frozen
            if pilot and progress["pilot_attempts"] >= job["pilot_attempt_limit"]:
                raise RuntimeError("Pilot exhausted its explicit attempt limit without freezing")
            controller.formal_iteration = job["formal_offset"] + progress["formal_attempts"] + 1
            iteration = progress["attempts"] + 1
            result = await controller._run_iteration(iteration, retry_times=1)
            if result.error:
                progress["errors"] += 1
                progress["consecutive_errors"] += 1
                logging.error("Proposal %d rejected: %s", iteration, result.error)
            else:
                controller._process_iteration_result(result, iteration, checkpoint_callback=None)
                progress["consecutive_errors"] = 0
                if not pilot:
                    progress["formal_valid"] += 1
            progress["attempts"] = iteration
            progress["pilot_attempts" if pilot else "formal_attempts"] += 1
            checkpoint()
            with (output / "iterations.jsonl").open("a") as handle:
                import json
                handle.write(json.dumps({"iteration": iteration, "pilot": pilot,
                                         "error": result.error, "formal_attempts": progress["formal_attempts"],
                                         "schedule_hash": job["schedule_hash"]}) + "\n")
            if progress["consecutive_errors"] >= job["max_consecutive_errors"]:
                raise RuntimeError("Repeated generation/evaluation failures; stopped without publishing")
            if stop_after_attempts is not None and progress["attempts"] >= stop_after_attempts:
                raise InterruptedError("Requested checkpoint-boundary interruption for recovery testing")

        best = database.get_best_program()
        if best is None:
            raise RuntimeError("No valid best program")
        ordered = sorted(database.programs.values(), key=database._quality_key, reverse=True)
        elites = set(database._persistent_elite_ids())
        keep = {p.id for p in ordered[:job["breeding_carry"]]} | elites | {best.id}
        carry, publication = [], []
        seen = set()
        best_policy = None
        for program in [best] + [p for p in ordered if p.id != best.id]:
            if program.id not in keep:
                continue
            source = output / "exported" / f"{program.id}.py"
            source.parent.mkdir(exist_ok=True)
            source.write_text(program.solution)
            item = snapshot(source, job["policy_store"], label=job["side"], epoch=job["epoch"],
                            run_id=job["run_id"])
            source.unlink()
            if item["id"] in seen:
                continue
            seen.add(item["id"])
            item.update(metrics=program.metrics,
                        descriptor=program.metadata.get("behavior_descriptor"),
                        niche=program.metadata.get("behavior_descriptor_coords"))
            carry.append(item)
            if program.id == best.id:
                best_policy = item
        # Publish the champion plus elites from distinct behavior niches.
        seen_niches = set()
        for item in carry:
            niche = tuple(item.get("niche") or [])
            if not publication or niche not in seen_niches:
                publication.append(item)
                seen_niches.add(niche)
            if len(publication) >= job["publish_count"]:
                break
        complete = {"job_hash": identity, "schedule_hash": job["schedule_hash"], "run_id": job["run_id"],
                    "epoch": job["epoch"], "side": job["side"], "best": best_policy,
                    "carry": carry, "published": publication, "geometry": geometry(database),
                    "progress": progress, "coverage": database._global_coverage_ratio(),
                    "island_generations": database.island_generations,
                    "smoke": bool(job.get("smoke"))}
        atomic_json(output / "complete.json", complete)
        return complete
    finally:
        close_controller(controller)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--stop-after-attempts", type=int, help="Checkpoint recovery test only")
    args = parser.parse_args()
    asyncio.run(run_job(args.job, args.stop_after_attempts))


if __name__ == "__main__":
    main()

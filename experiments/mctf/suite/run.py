"""Prepare, audit, launch and resume one isolated experiment."""
import argparse
import asyncio
from copy import deepcopy
from datetime import datetime, timezone
from dataclasses import asdict
import json
import os
from pathlib import Path
import random
import shlex
import shutil
import subprocess
import sys
import urllib.request
import uuid

import numpy as np
import yaml

from suite import ROOT
from suite.configuration import (METHODS, MODELS, INITIAL, configuration, protocol,
                                 source_hash, differences)
from suite.controllers import CONTROLLERS
from suite.storage import (atomic_json, checkpoint_files, cost_summary, digest,
                           file_hash, read_json, verify_checkpoint)
from controlled_coevo.protocol import frozen_official_schedule, save_schedule
from controlled_coevo.refresh_failures import REFRESH_FAILURE_POLICY
from league.common import exclusive_run
from skydiscover.config import Config
from skydiscover.evaluation.result_validation import get_evaluation_failure
from skydiscover.llm.base import LLMResponse
from skydiscover.runner import Runner
from skydiscover.search.registry import _CONTROLLER_REGISTRY

KIND = "mctf_qd_ablation_v1"
ABLATION_METHODS = ("qd_full", "qd_success_only", "qd_no_pilot", "qd_no_curriculum")


def prepare(output, method, model, seed, **options):
    output = Path(output).resolve()
    raw = configuration(method, model, seed, output, **options)
    effective = Config.from_dict(deepcopy(raw))
    if file_hash(INITIAL) != protocol(method, raw)["initial_hash"]:
        raise ValueError("Initial program differs from pinned reference")
    output.mkdir(parents=True, exist_ok=False)
    (output / "initial_program.py").write_bytes(INITIAL.read_bytes())
    smoke = options.get("smoke", False)
    manifest = dict(kind=KIND, run_id=uuid.uuid4().hex, method=method, model=model, seed=seed,
                    created_at=datetime.now(timezone.utc).isoformat(), smoke=smoke,
                    arm="coevo" if method == "coevolve" or method in ABLATION_METHODS and method != "qd_no_curriculum" else "adaptive_hqd",
                    stage_length=2 if smoke else 30, config=raw,
                    source_hash=source_hash(), options=options,
                    protocol=protocol(method, raw, pilot=options.get("pilot", 30), smoke=smoke))
    if method == "coevolve" or method in ABLATION_METHODS:
        manifest["refresh_failure_policy"] = REFRESH_FAILURE_POLICY
    atomic_json(output / "manifest.json", manifest)
    (output / "config_used.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
    (output / "config_effective.yaml").write_text(yaml.safe_dump(asdict(effective), sort_keys=False))
    save_schedule(output, frozen_official_schedule(raw, manifest["run_id"]))
    atomic_json(output / "status.json", dict(status="prepared", completed=0, latest_checkpoint=None))
    return manifest


def validate(output, manifest):
    if manifest["kind"] != KIND or manifest["source_hash"] != source_hash():
        raise ValueError("Protocol or source changed; create a new run")
    if file_hash(output / "initial_program.py") != manifest["protocol"]["initial_hash"]:
        raise ValueError("Initial policy snapshot changed")
    if yaml.safe_load((output / "config_used.yaml").read_text()) != manifest["config"]:
        raise ValueError("Frozen configuration changed")
    expected = configuration(manifest["method"], manifest["model"], manifest["seed"],
                             output, **manifest["options"])
    if expected != manifest["config"]:
        raise ValueError("Reference settings changed")
    expected_policy = REFRESH_FAILURE_POLICY if manifest["method"] == "coevolve" or manifest["method"] in ABLATION_METHODS else None
    if manifest.get("refresh_failure_policy") != expected_policy:
        raise ValueError("Archive refresh failure policy changed")


class SuiteRunner(Runner):
    async def _add_initial_program(self, start_iteration):
        runtime = self.discovery_controller.evaluator.config.runtime_config["controlled_coevo"]
        runtime["purpose"] = "initial"
        try:
            await super()._add_initial_program(start_iteration)
            for program in self.database.programs.values():
                if get_evaluation_failure(program.metrics):
                    raise RuntimeError(f"Initial policy failed: {program.metrics}")
        finally:
            runtime["purpose"] = "candidate"

    async def _add_pilot_seed_programs(self, start_iteration):
        runtime = self.discovery_controller.evaluator.config.runtime_config["controlled_coevo"]
        runtime["purpose"] = "preset_calibration"
        try:
            await super()._add_pilot_seed_programs(start_iteration)
        finally:
            runtime["purpose"] = "candidate"

    def _save_checkpoint(self, iteration):
        iteration = self.discovery_controller.completed
        super()._save_checkpoint(iteration)
        path = Path(self.output_dir) / "checkpoints" / f"checkpoint_{iteration}"
        self.discovery_controller.save_suite_state(path)
        state = getattr(self.discovery_controller, "state", {})
        for program_id in state.get("quarantined_programs", {}):
            if program_id in self.database.programs:
                raise ValueError("Quarantined program returned to the active database")
            (path / "programs" / f"{program_id}.json").unlink(missing_ok=True)
        atomic_json(path / "suite_seal.json", checkpoint_files(path))
        status_path = Path(self.output_dir) / "status.json"
        status = read_json(status_path)
        status.update(latest_checkpoint=str(path), completed=iteration)
        atomic_json(status_path, status)


async def run(output, *, resume=False, stop_after=None):
    output = Path(output).resolve()
    manifest = read_json(output / "manifest.json")
    validate(output, manifest)
    if manifest["method"] in ABLATION_METHODS:
        from suite.ablation import register_database
        register_database()
    status = read_json(output / "status.json")
    if status["status"] == "completed":
        return status
    checkpoint = status.get("latest_checkpoint")
    if (status["status"] != "prepared" or checkpoint) and not resume:
        raise ValueError("Use --resume for an existing run")
    completed = verify_checkpoint(checkpoint, manifest)["completed"] if checkpoint else 0
    random.seed(manifest["seed"])
    np.random.seed(manifest["seed"])
    raw = deepcopy(manifest["config"])
    schedule = frozen_official_schedule(raw, manifest["run_id"])
    raw["controlled_coevo"] = dict(manifest_path=str(output / "manifest.json"),
                                    schedule_path=str(output / "schedules/stage_000.json"),
                                    schedule_hash=digest(schedule), resume_checkpoint=checkpoint,
                                    stop_after=stop_after)
    config = Config.from_dict(raw)
    controllers = []

    def factory(controller_input):
        controller = CONTROLLERS[manifest["method"]](controller_input)
        controllers.append(controller)
        if manifest["smoke"]:
            async def proposal(*args, **kwargs):
                return LLMResponse(text=INITIAL.read_text() + f"\n# smoke {controller.completed}\n")
            # Includes Ada's guide pool: a smoke run must never contact a real model.
            for pool in (controller.llms, controller.guide_llms, controller.evaluator_llms):
                pool.generate = proposal
            controller._call_llm = proposal
        return controller

    search_type = config.search.type
    previous = _CONTROLLER_REGISTRY.get(search_type)
    _CONTROLLER_REGISTRY[search_type] = factory
    status.update(status="running")
    atomic_json(output / "status.json", status)
    try:
        runner = SuiteRunner(evaluation_file=str(ROOT / "suite/evaluator.py"),
                             initial_program_path=str(output / "initial_program.py"),
                             config=config, output_dir=str(output))
        remaining = config.max_iterations - completed
        if remaining < 0:
            raise ValueError("Budget already exceeded")
        await runner.run(iterations=remaining, checkpoint_path=checkpoint)
        status = read_json(output / "status.json")
        status["status"] = "completed" if status["completed"] == config.max_iterations else "interrupted"
        status.pop("error", None)
    except BaseException as exc:
        status = read_json(output / "status.json")
        status.update(status="failed", error=repr(exc))
        raise
    finally:
        atomic_json(output / "status.json", status)
        if previous is None:
            _CONTROLLER_REGISTRY.pop(search_type, None)
        else:
            _CONTROLLER_REGISTRY[search_type] = previous
        for controller in controllers:
            for pool in (controller.llms, controller.guide_llms, controller.evaluator_llms):
                for model in pool.models:
                    client = getattr(model, "client", None)
                    if client is not None:
                        client.close()
        cost_summary(output)
    return status


def verify_model(manifest):
    cfg = manifest["config"]["llm"]
    request = urllib.request.Request(cfg["api_base"].rstrip("/") + "/models",
                                     headers={"Authorization": "Bearer " + cfg["api_key"]})
    with urllib.request.urlopen(request, timeout=10) as response:
        ids = {item["id"] for item in json.load(response)["data"]}
    expected = cfg["models"][0]["name"]
    if expected not in ids:
        raise RuntimeError(f"Expected {expected}, endpoint serves {sorted(ids)}; no server was stopped")


def launch_tmux(output, manifest):
    verify_model(manifest)
    name = f"unified_{manifest['model']}_{manifest['method']}_s{manifest['seed']}_{manifest['run_id'][:8]}"
    command = shlex.join([str(ROOT / "run.sh"), "--output-dir", str(output), "--resume"])
    command += " >> " + shlex.quote(str(output / "tmux.log")) + " 2>&1"
    subprocess.run([shutil.which("tmux") or "tmux", "new-session", "-d", "-s", name, "-c", str(ROOT),
                    "bash", "-c", command], check=True)
    atomic_json(output / "tmux_session.json", {"name": name})
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=METHODS)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--iterations", type=int, default=None, help="Total outer slots; MCTF ablations use 100")
    parser.add_argument("--pilot", type=int, default=30)
    parser.add_argument("--api-base", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tmux", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--feedback", choices=["stable", "legacy"], default=None,
                        help="QD-series feedback, stable by default; Ada always uses its native prompt")
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.resume:
        manifest = read_json(output / "manifest.json")
        validate(output, manifest)
        if args.algorithm and args.algorithm != manifest["method"]:
            parser.error("Cannot change algorithm when resuming")
        if args.model and args.model != manifest["model"]:
            parser.error("Cannot change model when resuming")
        if args.iterations is not None:
            parser.error("Cannot change the frozen budget when resuming")
        if args.feedback is not None and args.feedback != manifest["options"].get("feedback", "stable"):
            parser.error("Cannot change feedback mode when resuming")
    else:
        if not args.algorithm or not args.model:
            parser.error("New runs require --algorithm and --model")
        manifest = prepare(output, args.algorithm, args.model, args.seed,
                           iterations=args.iterations, pilot=args.pilot,
                           api_base=args.api_base, smoke=args.smoke, feedback=args.feedback or "stable")
    if args.prepare_only:
        print(json.dumps({"output": str(output), "protocol": manifest["protocol"]}, indent=2))
        return
    if args.tmux:
        if manifest["smoke"]:
            parser.error("Smoke is local/offline, not a production tmux experiment")
        print(launch_tmux(output, manifest))
        return
    if not manifest["smoke"]:
        verify_model(manifest)
    with exclusive_run(output / ".run.lock"):
        print(json.dumps(asyncio.run(run(output, resume=args.resume)), indent=2))


if __name__ == "__main__":
    main()

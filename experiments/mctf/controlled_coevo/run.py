"""Run an opponent-only CoEvo ablation or its matched AdaptiveHQD control."""
from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import urllib.request
import uuid

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "1")
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYQUATICUS_REPO", str(Path(__file__).resolve().parents[1] / "pyquaticus"))

import yaml

from controlled_coevo.controller import ControlledController
from controlled_coevo.protocol import (
    INITIAL,
    INITIAL_HASH,
    KIND,
    PACKAGE,
    ROOT,
    STAGE_LENGTH,
    atomic_json,
    configuration,
    digest,
    file_hash,
    fingerprint,
    frozen_official_schedule,
    read_json,
    save_schedule,
)
from league.common import exclusive_run
from skydiscover.config import Config
from skydiscover.llm.base import LLMResponse
from skydiscover.runner import Runner
from skydiscover.search.registry import _CONTROLLER_REGISTRY, register_controller


def prepare(output, model, seed, arm="coevo", *, smoke=False):
    output = Path(output).resolve()
    if arm not in {"coevo", "adaptive_hqd"}:
        raise ValueError("Arm must be coevo or adaptive_hqd")
    if file_hash(INITIAL) != INITIAL_HASH:
        raise ValueError("Official AFP initial program differs from archived AdaptiveHQD")
    config = configuration(model, seed, output, smoke=smoke)
    if smoke:
        config["monitor"] = {"enabled": False}
    output.mkdir(parents=True, exist_ok=False)
    initial = output / "initial_program.py"
    initial.write_bytes(INITIAL.read_bytes())
    manifest = {
        "kind": KIND,
        "run_id": uuid.uuid4().hex,
        "model": model,
        "seed": seed,
        "arm": arm,
        "smoke": smoke,
        "stage_length": 2 if smoke else STAGE_LENGTH,
        "config": config,
        "source_hash": fingerprint(),
        "initial_hash": INITIAL_HASH,
        "reference_hash": file_hash(PACKAGE / f"reference_{model}.yaml"),
        "reference_run": "adaptive_hqd_stability_60p120f_20260907_221033"
        if model == "oss"
        else "adaptive_hqd_qwen_thinking_60p120f_20260910_131927",
        "alignment": {
            "same": [
                "initial program",
                "pilot and formal proposal budgets",
                "blue training role",
                "fixed starts",
                "environment seed 42",
                "four games per candidate",
                "native official action modes",
                "AdaptiveHQD search and descriptor selection",
                "quality ordering and original win predicate",
                "LLM and retry settings",
            ],
            "treatment": "Only opponent roster/history and the necessary opponent-specific prompt text change after pilot",
            "refresh": "Re-evaluate all retained programs on roster changes, with frozen pilot bins and continuous island/search state",
            "cost": "Archive refresh is extra simulation cost, separately logged; equal proposals are NOT equal simulator cost",
            "scores": "Stage scores and descriptor occupancy refer to that stage roster; do not take a best across stages",
            "control": "adaptive_hqd arm uses the same engine with the original four officials and unchanged prompt",
        },
    }
    atomic_json(output / "manifest.json", manifest)
    (output / "config_used.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    save_schedule(output, frozen_official_schedule(config, manifest["run_id"]))
    atomic_json(output / "status.json", {"status": "prepared", "latest_checkpoint": None})
    return manifest


def validate_run(output, manifest):
    if manifest.get("kind") != KIND:
        raise ValueError("Legacy league checkpoints cannot resume under the controlled protocol")
    if manifest["arm"] not in {"coevo", "adaptive_hqd"} or manifest["stage_length"] != (
        2 if manifest["smoke"] else STAGE_LENGTH
    ):
        raise ValueError("Controlled opponent protocol changed")
    if manifest["initial_hash"] != INITIAL_HASH:
        raise ValueError("Wrong initial policy identity")
    if manifest["source_hash"] != fingerprint():
        raise ValueError("Controlled source/reference changed; prepare a new experiment")
    if file_hash(Path(output) / "initial_program.py") != manifest["initial_hash"]:
        raise ValueError("Initial policy snapshot changed")
    if yaml.safe_load((Path(output) / "config_used.yaml").read_text()) != manifest["config"]:
        raise ValueError("Frozen run configuration changed")
    expected = configuration(
        manifest["model"], manifest["seed"], Path(output).resolve(), smoke=manifest["smoke"]
    )
    if manifest["smoke"]:
        expected["monitor"] = {"enabled": False}
    if expected != manifest["config"]:
        raise ValueError("Settings differ from the pinned AdaptiveHQD reference")


def checkpoint_files(path):
    return {
        str(p.relative_to(path)): file_hash(p)
        for p in sorted(Path(path).rglob("*"))
        if p.is_file() and p.name != "controlled_seal.json"
    }


def verify_checkpoint(path, manifest):
    path = Path(path)
    if checkpoint_files(path) != read_json(path / "controlled_seal.json"):
        raise ValueError("Checkpoint is incomplete or was modified")
    state = read_json(path / "controlled_state.json")
    if state["manifest_hash"] != digest(manifest):
        raise ValueError("Checkpoint belongs to another experiment")
    return state


class ControlledRunner(Runner):
    def _save_checkpoint(self, iteration):
        super()._save_checkpoint(iteration)
        checkpoint = Path(self.output_dir) / "checkpoints" / f"checkpoint_{iteration}"
        self.discovery_controller.save_control_state(checkpoint)
        atomic_json(checkpoint / "controlled_seal.json", checkpoint_files(checkpoint))
        status_path = Path(self.output_dir) / "status.json"
        status = read_json(status_path)
        state = self.discovery_controller.state
        status.update(
            latest_checkpoint=str(checkpoint),
            iteration=iteration,
            formal_completed=state["formal_completed"],
            stage=state["stage"],
        )
        atomic_json(status_path, status)


def cost_summary(output):
    totals = defaultdict(
        lambda: {
            "evaluations": 0,
            "games_completed": 0,
            "games_attempted": 0,
            "failed_evaluations": 0,
            "seconds": 0.0,
        }
    )
    journal = Path(output) / "evaluation_costs.jsonl"
    for line in journal.read_text().splitlines() if journal.exists() else []:
        record = json.loads(line)
        bucket = totals[record["purpose"]]
        bucket["evaluations"] += 1
        bucket["games_completed"] += record["games_completed"]
        bucket["games_attempted"] += record["games_attempted"]
        bucket["failed_evaluations"] += bool(record["error"])
        bucket["seconds"] += record["seconds"]
    atomic_json(Path(output) / "cost_summary.json", dict(totals))


async def run(output, *, resume=False, stop_after=None):
    output = Path(output).resolve()
    manifest = read_json(output / "manifest.json")
    validate_run(output, manifest)
    status = read_json(output / "status.json")
    if status["status"] == "completed":
        return status
    checkpoint = status.get("latest_checkpoint")
    if status["status"] != "prepared" and not resume:
        raise ValueError("Existing run requires --resume")
    if checkpoint and not resume:
        raise ValueError("Existing checkpoint requires --resume")
    completed = 0
    if checkpoint:
        saved = verify_checkpoint(checkpoint, manifest)
        completed = saved["state"]["formal_completed"]
    raw = deepcopy(manifest["config"])
    raw["controlled_coevo"] = {
        "manifest_path": str(output / "manifest.json"),
        "resume_checkpoint": checkpoint,
        "schedule_path": str(output / "schedules/stage_000.json"),
        "schedule_hash": digest(frozen_official_schedule(raw, manifest["run_id"])),
    }
    config = Config.from_dict(raw)
    remaining = config.max_iterations - completed
    if remaining < 0:
        raise ValueError("Formal budget already exceeded")
    runner = ControlledRunner(
        evaluation_file=str(PACKAGE / "evaluator.py"),
        initial_program_path=str(output / "initial_program.py"),
        config=config,
        output_dir=str(output),
    )
    controllers = []

    def factory(controller_input):
        controller = ControlledController(controller_input)
        controllers.append(controller)
        if manifest["smoke"]:

            async def proposal(system_message, user_message, **kwargs):
                code = (
                    INITIAL.read_text()
                    + f"\n# Controlled offline smoke {controller.last_discovery_iteration}\n"
                )
                return LLMResponse(text=code)

            controller._call_llm = proposal
        if stop_after is not None:
            process = controller._process_iteration_result

            def interrupted(result, iteration, checkpoint_callback=None, verbose=True):
                process(result, iteration, checkpoint_callback, verbose)
                if iteration >= stop_after:
                    controller.shutdown_event.set()

            controller._process_iteration_result = interrupted
        return controller

    previous = _CONTROLLER_REGISTRY["adaptive_hqd"]
    register_controller("adaptive_hqd", factory)
    status["status"] = "running"
    status.pop("error", None)
    atomic_json(output / "status.json", status)
    try:
        await runner.run(iterations=remaining, checkpoint_path=checkpoint)
        state = controllers[0].state
        status = read_json(output / "status.json")
        status.update(
            status="completed"
            if state["formal_completed"] == config.max_iterations
            else "interrupted",
            formal_completed=state["formal_completed"],
            stage=state["stage"],
        )
        atomic_json(output / "status.json", status)
        return status
    except BaseException as error:
        status = read_json(output / "status.json")
        status.update(status="failed", error=repr(error))
        atomic_json(output / "status.json", status)
        raise
    finally:
        register_controller("adaptive_hqd", previous)
        for controller in controllers:
            for pool in (controller.llms, controller.evaluator_llms, controller.guide_llms):
                for model in pool.models:
                    client = getattr(model, "client", None)
                    if client is not None:
                        client.close()
        cost_summary(output)


def verify_model(manifest):
    llm = manifest["config"]["llm"]
    request = urllib.request.Request(
        llm["api_base"].rstrip("/") + "/models",
        headers={"Authorization": f"Bearer {llm['api_key']}"},
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        available = {m["id"] for m in json.load(response)["data"]}
    expected = {m["name"] for m in llm["models"]}
    if not expected <= available:
        raise RuntimeError(f"Wrong local model: expected {expected}, available {available}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("oss", "qwen"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arm", choices=("coevo", "adaptive_hqd"), default="coevo")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--tmux",
        action="store_true",
        help="Launch this run in a detached, uniquely named tmux session",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Synthetic proposals, short games; never a scientific result",
    )
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if args.resume:
        manifest = read_json(output / "manifest.json")
        if (manifest["model"], manifest["seed"], manifest["arm"], manifest["smoke"]) != (
            args.model,
            args.seed,
            args.arm,
            args.smoke,
        ):
            parser.error("Resume flags differ from the frozen run")
    else:
        manifest = prepare(output, args.model, args.seed, args.arm, smoke=args.smoke)
    validate_run(output, manifest)
    print(f"Prepared {args.arm}: {args.model}, seed {args.seed}; {output}", flush=True)
    if args.prepare_only:
        return
    if not args.smoke:
        verify_model(manifest)
    if args.tmux:
        session = (
            f"mctf_aligned_{args.arm}_{args.model}_s{args.seed}_{datetime.now():%Y%m%d_%H%M%S}"
        )
        command = [
            sys.executable,
            "-m",
            "controlled_coevo.run",
            "--model",
            args.model,
            "--seed",
            str(args.seed),
            "--arm",
            args.arm,
            "--output-dir",
            str(output),
            "--resume",
        ]
        if args.smoke:
            command.append("--smoke")
        shell_command = (
            shlex.join(command) + " >> " + shlex.quote(str(output / "tmux.log")) + " 2>&1"
        )
        subprocess.run(
            ["tmux", "new-session", "-d", "-s", session, "-c", str(ROOT), shell_command], check=True
        )
        print(f"tmux attach -t {session}", flush=True)
        return
    with exclusive_run(output / ".controlled.lock"):
        print(json.dumps(asyncio.run(run(output, resume=args.resume)), indent=2), flush=True)


if __name__ == "__main__":
    main()

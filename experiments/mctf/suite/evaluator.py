"""Use original task evaluation unchanged; only Coevolve substitutes opponents."""
from pathlib import Path
import time

from suite import ROOT
from controlled_coevo import evaluator as coevo
from controlled_coevo.protocol import file_hash, read_json
from benchmarks.multi_agent.pyquaticus.ctf import evaluator as domain
from suite.storage import append_json
from suite.feedback_capture import ARTIFACT, capture_games, evidence, feedback_enabled
from suite.ablation import METHODS as ABLATION_METHODS


def evaluate(program_path, config=None):
    settings = config["controlled_coevo"]
    manifest = read_json(settings["manifest_path"])
    output = Path(settings["manifest_path"]).parent
    started = time.monotonic()
    result = {}
    enabled = manifest["method"] != "ada" and feedback_enabled(manifest["config"])
    with capture_games(enabled) as captured:
        try:
            if manifest["method"] == "coevolve" or manifest["method"] in ABLATION_METHODS:
                result = coevo.evaluate(program_path, config)
                schedule = read_json(settings["schedule_path"])
            else:
                result = domain.evaluate(program_path, config=manifest["config"])
                schedule = dict(stage=0, opponents=manifest["config"]["opponent_strategy_pool"]["strategies"])
            if enabled and "metrics" in result and not result["metrics"].get("error"):
                try:
                    feedback = evidence(captured.rows, manifest["config"], schedule["opponents"], schedule["stage"])
                    expected = manifest["config"]["num_eval_episodes"] * len(schedule["opponents"])
                    if len(feedback["games"]) != expected:
                        raise ValueError("Incomplete training evidence")
                except Exception as exc:
                    feedback = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
                result.setdefault("artifacts", {})[ARTIFACT] = feedback
            return result
        finally:
            if manifest["method"] != "coevolve" and manifest["method"] not in ABLATION_METHODS:
                append_json(output / "evaluation_costs.jsonl", {
                    "purpose": settings.get("purpose", "candidate"), "stage": 0,
                    "candidate_sha256": file_hash(program_path),
                    "games_completed": captured.completed, "games_attempted": captured.attempted,
                    "error": result.get("error"), "seconds": time.monotonic() - started,
                })

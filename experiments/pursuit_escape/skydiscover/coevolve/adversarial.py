"""Adversarial co-evolution orchestration built on top of existing runners."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

from skydiscover.config import apply_overrides, load_config
from skydiscover.runner import Runner
from skydiscover.search.adaevolve.controller import AdaEvolveController
from skydiscover.search.default_discovery_controller import DiscoveryControllerInput
from skydiscover.search.route import get_discovery_controller
from skydiscover.utils.metrics import get_score

logger = logging.getLogger(__name__)

SEARCH_ALIASES = {
    "qd": "multiagent_qd",
    "multiagent_qd": "multiagent_qd",
    "adaevolve": "adaevolve",
}

SEARCH_DISPLAY = {
    "multiagent_qd": "QD",
    "adaevolve": "AdaEvolve",
}

_TRUE_VALUES = {"1", "true", "yes", "on"}


def normalize_search_name(name: str) -> str:
    key = str(name).strip().lower()
    if key not in SEARCH_ALIASES:
        raise ValueError(f"Unsupported co-evolve search algorithm: {name}")
    return SEARCH_ALIASES[key]


def display_search_name(name: str) -> str:
    return SEARCH_DISPLAY.get(normalize_search_name(name), name)


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in _TRUE_VALUES


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning("Ignoring invalid integer override %s=%r", name, raw)
        return default


def _detect_model_name(config) -> Optional[str]:
    llm_config = getattr(config, "llm", None)
    if llm_config is None:
        return None

    for field_name in ("models", "guide_models", "evaluator_models"):
        models = getattr(llm_config, field_name, None) or []
        for model in models:
            model_name = getattr(model, "name", None)
            if model_name:
                return str(model_name)

    model_name = getattr(llm_config, "name", None)
    return str(model_name) if model_name else None


def _is_gpt_oss_model(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    normalized = str(model_name).strip().lower().replace("-", "_").replace("/", "_")
    return normalized.startswith("gpt_oss") or "gpt_oss" in normalized


def _apply_coevolve_stability_overrides(
    config,
    *,
    side_name: str,
    role: str,
    search_name: str,
) -> Dict[str, Any]:
    if not _env_flag("SKYDISCOVER_COEVOLVE_SAFE_MODE", True):
        return {}

    model_name = _detect_model_name(config)
    if not _is_gpt_oss_model(model_name):
        return {}

    reasoning_effort = os.environ.get(
        "SKYDISCOVER_COEVOLVE_GPTOSS_REASONING_EFFORT", "low"
    ).strip() or "low"
    llm_overrides = {
        "reasoning_effort": reasoning_effort,
        "max_tokens": max(256, _env_int("SKYDISCOVER_COEVOLVE_GPTOSS_MAX_TOKENS", 4096)),
        "timeout": max(30, _env_int("SKYDISCOVER_COEVOLVE_GPTOSS_TIMEOUT", 300)),
        "retries": max(0, _env_int("SKYDISCOVER_COEVOLVE_GPTOSS_RETRIES", 1)),
        "retry_delay": max(0, _env_int("SKYDISCOVER_COEVOLVE_GPTOSS_RETRY_DELAY", 3)),
        # Local gpt_oss behaves more predictably when we omit sampler knobs.
        "temperature": None,
        "top_p": None,
    }

    for key, value in llm_overrides.items():
        setattr(config.llm, key, value)
    config.llm.update_model_params(llm_overrides, overwrite=True)

    applied: Dict[str, Any] = {
        "safe_mode": True,
        "model": model_name,
        "side": side_name,
        "role": role,
        "api_base": getattr(config.llm, "api_base", None),
        "llm": dict(llm_overrides),
    }

    if search_name != "adaevolve":
        qd_context_limit = os.environ.get("SKYDISCOVER_COEVOLVE_QD_CONTEXT_PROGRAMS")
        if qd_context_limit:
            config.search.num_context_programs = max(
                1, _env_int("SKYDISCOVER_COEVOLVE_QD_CONTEXT_PROGRAMS", 3)
            )
            applied["qd"] = {"num_context_programs": config.search.num_context_programs}
        return applied

    db_config = config.search.database
    adaevolve_overrides = {
        "num_context_programs": max(
            1,
            _env_int(
                "SKYDISCOVER_COEVOLVE_ADAEVOLVE_CONTEXT_PROGRAMS",
                min(int(getattr(config.search, "num_context_programs", 4) or 4), 2),
            ),
        ),
        "sibling_context_limit": max(
            0, _env_int("SKYDISCOVER_COEVOLVE_ADAEVOLVE_SIBLING_LIMIT", 2)
        ),
        "max_error_retries": max(
            0, _env_int("SKYDISCOVER_COEVOLVE_ADAEVOLVE_ERROR_RETRIES", 1)
        ),
        "use_paradigm_breakthrough": _env_flag(
            "SKYDISCOVER_COEVOLVE_ADAEVOLVE_ENABLE_PARADIGM", False
        ),
        "feedback_context_max_chars": max(
            200, _env_int("SKYDISCOVER_COEVOLVE_ADAEVOLVE_FEEDBACK_MAX_CHARS", 1200)
        ),
        "error_context_max_chars": max(
            120, _env_int("SKYDISCOVER_COEVOLVE_ADAEVOLVE_ERROR_MAX_CHARS", 600)
        ),
    }
    adaevolve_overrides["enable_error_retry"] = adaevolve_overrides["max_error_retries"] > 0

    config.search.num_context_programs = adaevolve_overrides["num_context_programs"]
    for key, value in adaevolve_overrides.items():
        setattr(db_config, key, value)

    simplify_threshold = _env_int(
        "SKYDISCOVER_COEVOLVE_ADAEVOLVE_SIMPLIFY_AFTER_CHARS", 400
    )
    config.context_builder.suggest_simplification_after_chars = max(100, simplify_threshold)

    applied["adaevolve"] = dict(adaevolve_overrides)
    applied["context_builder"] = {
        "suggest_simplification_after_chars": (
            config.context_builder.suggest_simplification_after_chars
        )
    }
    return applied


def _float_score(metrics: Optional[Dict[str, Any]]) -> float:
    if not metrics:
        return 0.0
    try:
        return float(get_score(metrics))
    except Exception:
        return 0.0


@dataclass
class CoevolveSideSpec:
    name: str
    search: str
    role: str
    initial_program_path: str
    config_path: str
    output_dir: str
    checkpoint_path: Optional[str] = None
    model: Optional[str] = None
    api_base: Optional[str] = None


@contextlib.contextmanager
def adversary_context(opponent_program_path: str, role: str):
    prev_program = os.environ.get("SKYDISCOVER_ADVERSARY_PROGRAM")
    prev_role = os.environ.get("SKYDISCOVER_ADVERSARY_ROLE")
    os.environ["SKYDISCOVER_ADVERSARY_PROGRAM"] = os.path.abspath(opponent_program_path)
    os.environ["SKYDISCOVER_ADVERSARY_ROLE"] = role
    try:
        yield
    finally:
        if prev_program is None:
            os.environ.pop("SKYDISCOVER_ADVERSARY_PROGRAM", None)
        else:
            os.environ["SKYDISCOVER_ADVERSARY_PROGRAM"] = prev_program

        if prev_role is None:
            os.environ.pop("SKYDISCOVER_ADVERSARY_ROLE", None)
        else:
            os.environ["SKYDISCOVER_ADVERSARY_ROLE"] = prev_role


class CoevolveSideRuntime:
    """Mutable runtime for one side of an adversarial co-evolution run."""

    def __init__(self, spec: CoevolveSideSpec, evaluation_file: str):
        self.spec = spec
        self.evaluation_file = os.path.abspath(evaluation_file)
        self.search = normalize_search_name(spec.search)
        self.search_display = display_search_name(spec.search)

        self.runner: Optional[Runner] = None
        self.controller = None
        self.initial_score: float = 0.0
        self.next_iteration: int = 0
        self.runtime_overrides: Dict[str, Any] = {}

        self.state_dir = os.path.join(self.spec.output_dir, "coevolve_state")
        self.current_best_path = os.path.join(self.state_dir, "current_best_program.py")
        self.current_best_info_path = os.path.join(self.state_dir, "current_best_info.json")
        self.sampled_opponent_path = os.path.join(self.state_dir, "sampled_opponent_program.py")
        self.sampled_opponent_info_path = os.path.join(
            self.state_dir, "sampled_opponent_info.json"
        )
        self.summary_path = os.path.join(self.state_dir, "side_summary.json")
        self.last_opponent_selection: Dict[str, Any] = {}

        self._opponent_pool_enabled = _env_flag(
            "SKYDISCOVER_COEVOLVE_OPPONENT_POOL_ENABLED", True
        )
        self._opponent_best_weight = max(
            0, _env_int("SKYDISCOVER_COEVOLVE_OPPONENT_BEST_WEIGHT", 4)
        )
        self._opponent_recent_weight = max(
            0, _env_int("SKYDISCOVER_COEVOLVE_OPPONENT_RECENT_WEIGHT", 2)
        )
        self._opponent_hof_weight = max(
            0, _env_int("SKYDISCOVER_COEVOLVE_OPPONENT_HOF_WEIGHT", 2)
        )
        self._opponent_recent_k = max(
            0, _env_int("SKYDISCOVER_COEVOLVE_OPPONENT_RECENT_K", 4)
        )
        self._opponent_hof_k = max(1, _env_int("SKYDISCOVER_COEVOLVE_OPPONENT_HOF_K", 5))
        seed_base = _env_int("SKYDISCOVER_COEVOLVE_OPPONENT_POOL_SEED", 42)
        self._opponent_rng = random.Random(seed_base + sum(ord(ch) for ch in self.spec.name))

    async def initialize(self) -> None:
        os.makedirs(self.spec.output_dir, exist_ok=True)
        os.makedirs(self.state_dir, exist_ok=True)

        config = load_config(self.spec.config_path)
        apply_overrides(
            config,
            model=self.spec.model,
            api_base=self.spec.api_base,
            search=self.search,
        )
        self.runtime_overrides = _apply_coevolve_stability_overrides(
            config,
            side_name=self.spec.name,
            role=self.spec.role,
            search_name=self.search,
        )
        if self.runtime_overrides:
            logger.info(
                "Applied coevolve runtime overrides for %s: %s",
                self.spec.name,
                json.dumps(self.runtime_overrides, sort_keys=True),
            )

        self.runner = Runner(
            initial_program_path=self.spec.initial_program_path,
            evaluation_file=self.evaluation_file,
            config=config,
            output_dir=self.spec.output_dir,
        )

        if self.spec.checkpoint_path and os.path.exists(self.spec.checkpoint_path):
            self.runner._load_checkpoint(self.spec.checkpoint_path)

        controller_input = DiscoveryControllerInput(
            config=self.runner.config,
            evaluation_file=self.runner.evaluation_file,
            database=self.runner.database,
            file_suffix=self.runner.config.file_suffix,
            output_dir=self.runner.output_dir,
        )
        self.runner.discovery_controller = get_discovery_controller(controller_input)
        self.controller = self.runner.discovery_controller

        should_add_initial = (
            len(self.runner.database.programs) == 0 and self.runner.initial_program_solution is not None
        )
        if should_add_initial:
            await self.runner._add_initial_program(0)

        if isinstance(self.controller, AdaEvolveController):
            self.controller._setup_iteration_stats_logging(self.runner.output_dir)
            self.controller._ensure_all_islands_seeded()

        self.initial_score = self._infer_initial_score()
        self.next_iteration = int(self.runner.database.last_iteration) + 1
        self.sync_best_artifacts()
        self.write_summary()

    def _infer_initial_score(self) -> float:
        assert self.runner is not None
        if not self.runner.database.programs:
            return 0.0

        min_iteration = min(
            int(getattr(program, "iteration_found", 0))
            for program in self.runner.database.programs.values()
        )
        initial_programs = [
            program
            for program in self.runner.database.programs.values()
            if int(getattr(program, "iteration_found", 0)) == min_iteration
        ]
        if not initial_programs:
            return 0.0
        return max(_float_score(program.metrics) for program in initial_programs)

    def get_best_program(self):
        assert self.runner is not None
        return self.runner._get_best_program()

    def best_score(self) -> float:
        best = self.get_best_program()
        return _float_score(best.metrics if best else None)

    def improvement(self) -> float:
        return self.best_score() - self.initial_score

    def _opponent_pool_config(self) -> Dict[str, Any]:
        return {
            "enabled": self._opponent_pool_enabled,
            "best_weight": self._opponent_best_weight,
            "recent_weight": self._opponent_recent_weight,
            "hall_of_fame_weight": self._opponent_hof_weight,
            "recent_k": self._opponent_recent_k,
            "hall_of_fame_k": self._opponent_hof_k,
        }

    def snapshot(self) -> Dict[str, Any]:
        best = self.get_best_program()
        return {
            "name": self.spec.name,
            "search": self.search,
            "search_display": self.search_display,
            "role": self.spec.role,
            "initial_score": self.initial_score,
            "best_score": self.best_score(),
            "improvement": self.improvement(),
            "next_iteration": self.next_iteration,
            "best_program_id": best.id if best else None,
            "best_program_path": self.current_best_path,
            "output_dir": self.spec.output_dir,
            "runtime_overrides": self.runtime_overrides,
            "opponent_pool": self._opponent_pool_config(),
            "last_opponent_selection": self.last_opponent_selection,
        }

    def _sorted_programs_by_score(self) -> List[Any]:
        assert self.runner is not None
        programs = list(self.runner.database.programs.values())
        return sorted(
            programs,
            key=lambda program: (
                _float_score(getattr(program, "metrics", None)),
                int(getattr(program, "iteration_found", 0)),
            ),
            reverse=True,
        )

    def _sorted_programs_by_recency(self) -> List[Any]:
        assert self.runner is not None
        programs = list(self.runner.database.programs.values())
        return sorted(
            programs,
            key=lambda program: (
                int(getattr(program, "iteration_found", 0)),
                _float_score(getattr(program, "metrics", None)),
            ),
            reverse=True,
        )

    @staticmethod
    def _dedupe_programs(programs: List[Any]) -> List[Any]:
        deduped: Dict[str, Any] = {}
        for program in programs:
            program_id = getattr(program, "id", None)
            if not program_id or program_id in deduped:
                continue
            deduped[program_id] = program
        return list(deduped.values())

    def sample_opponent_program_path(self) -> str:
        best = self.get_best_program()
        if best is None:
            self.last_opponent_selection = {
                "bucket": "none",
                "program_id": None,
                "program_path": self.current_best_path,
                "pool_config": self._opponent_pool_config(),
            }
            return self.current_best_path

        if not self._opponent_pool_enabled:
            self.last_opponent_selection = {
                "bucket": "current_best_only",
                "program_id": best.id,
                "score": self.best_score(),
                "iteration_found": int(getattr(best, "iteration_found", 0)),
                "program_path": self.current_best_path,
                "pool_config": self._opponent_pool_config(),
            }
            return self.current_best_path

        hall_of_fame = self._dedupe_programs(self._sorted_programs_by_score()[: self._opponent_hof_k])
        recent = self._dedupe_programs(self._sorted_programs_by_recency()[: self._opponent_recent_k])

        best_bucket = [best] if self._opponent_best_weight > 0 else []
        hall_of_fame_bucket = [
            program for program in hall_of_fame if getattr(program, "id", None) != best.id
        ]
        recent_bucket = [
            program for program in recent if getattr(program, "id", None) != best.id
        ]

        buckets: List[Tuple[str, int, List[Any]]] = []
        if best_bucket:
            buckets.append(("current_best", self._opponent_best_weight, best_bucket))
        if hall_of_fame_bucket and self._opponent_hof_weight > 0:
            buckets.append(("hall_of_fame", self._opponent_hof_weight, hall_of_fame_bucket))
        if recent_bucket and self._opponent_recent_weight > 0:
            buckets.append(("recent", self._opponent_recent_weight, recent_bucket))

        if not buckets:
            self.last_opponent_selection = {
                "bucket": "fallback_best",
                "program_id": best.id,
                "score": self.best_score(),
                "iteration_found": int(getattr(best, "iteration_found", 0)),
                "program_path": self.current_best_path,
                "pool_config": self._opponent_pool_config(),
            }
            return self.current_best_path

        bucket_names = [bucket_name for bucket_name, _, _ in buckets]
        bucket_weights = [weight for _, weight, _ in buckets]
        selected_bucket_name = self._opponent_rng.choices(
            bucket_names, weights=bucket_weights, k=1
        )[0]
        selected_bucket_programs = next(
            programs for bucket_name, _, programs in buckets if bucket_name == selected_bucket_name
        )
        selected_program = self._opponent_rng.choice(selected_bucket_programs)

        with open(self.sampled_opponent_path, "w", encoding="utf-8") as handle:
            handle.write(selected_program.solution)

        selection_info = {
            "bucket": selected_bucket_name,
            "program_id": selected_program.id,
            "score": _float_score(getattr(selected_program, "metrics", None)),
            "iteration_found": int(getattr(selected_program, "iteration_found", 0)),
            "program_path": self.sampled_opponent_path,
            "side_name": self.spec.name,
            "search_display": self.search_display,
            "candidate_counts": {
                "current_best": len(best_bucket),
                "hall_of_fame": len(hall_of_fame_bucket),
                "recent": len(recent_bucket),
            },
            "pool_config": self._opponent_pool_config(),
        }
        self.last_opponent_selection = selection_info
        with open(self.sampled_opponent_info_path, "w", encoding="utf-8") as handle:
            json.dump(selection_info, handle, indent=2)
        return self.sampled_opponent_path

    def sync_best_artifacts(self) -> None:
        best = self.get_best_program()
        if best is None:
            return

        with open(self.current_best_path, "w", encoding="utf-8") as handle:
            handle.write(best.solution)

        info = {
            "program_id": best.id,
            "role": self.spec.role,
            "search": self.search,
            "search_display": self.search_display,
            "score": self.best_score(),
            "improvement": self.improvement(),
            "metrics": best.metrics,
            "iteration_found": best.iteration_found,
        }
        with open(self.current_best_info_path, "w", encoding="utf-8") as handle:
            json.dump(info, handle, indent=2)

    def write_summary(self) -> None:
        summary = self.snapshot()
        with open(self.summary_path, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)

    async def step(self, opponent_program_path: str) -> Dict[str, Any]:
        assert self.runner is not None
        assert self.controller is not None

        with adversary_context(opponent_program_path, self.spec.role):
            if isinstance(self.controller, AdaEvolveController):
                await self._step_adaevolve()
            else:
                await self._step_default()

        self.runner._sync_database()
        self.sync_best_artifacts()
        self.write_summary()
        self.next_iteration += 1
        return self.snapshot()

    async def _step_default(self) -> None:
        result = await self.controller._run_iteration(self.next_iteration, retry_times=3)
        if result.error:
            logger.warning(
                "Co-evolve step failed for %s at iteration %s: %s",
                self.spec.name,
                self.next_iteration,
                result.error,
            )
            return
        self.controller._process_iteration_result(
            result,
            self.next_iteration,
            checkpoint_callback=None,
            verbose=True,
        )

    async def _step_adaevolve(self) -> None:
        self.controller._ensure_all_islands_seeded()
        try:
            await self.controller._run_iteration(self.next_iteration, checkpoint_callback=None)
        finally:
            self.controller.database.end_iteration(self.next_iteration)

    def finalize(self) -> None:
        assert self.runner is not None
        self.runner._sync_database()
        completed_iteration = max(0, self.next_iteration - 1)
        if completed_iteration > 0:
            self.runner._save_checkpoint(completed_iteration)
        best = self.get_best_program()
        if best is not None:
            self.runner._save_best_program(best)
        self.sync_best_artifacts()
        self.write_summary()


class AdversarialCoevolutionRunner:
    """Alternate two existing search algorithms against each other."""

    def __init__(
        self,
        *,
        evaluation_file: str,
        side_a: CoevolveSideSpec,
        side_b: CoevolveSideSpec,
        rounds: int,
        output_dir: str,
    ):
        self.evaluation_file = os.path.abspath(evaluation_file)
        self.side_a = CoevolveSideRuntime(side_a, self.evaluation_file)
        self.side_b = CoevolveSideRuntime(side_b, self.evaluation_file)
        self.rounds = int(rounds)
        self.output_dir = os.path.abspath(output_dir)

        self.history_path = os.path.join(self.output_dir, "co_evolve_history.jsonl")
        self.manifest_path = os.path.join(self.output_dir, "co_evolve_manifest.json")
        self.summary_path = os.path.join(self.output_dir, "co_evolve_summary.json")
        self.history: list[dict[str, Any]] = []

    async def initialize(self) -> None:
        os.makedirs(self.output_dir, exist_ok=True)
        await self.side_a.initialize()
        await self.side_b.initialize()
        self._write_manifest(status="initialized")

    async def run(self) -> Dict[str, Any]:
        await self.initialize()

        for round_index in range(self.rounds):
            order = [self.side_a, self.side_b] if round_index % 2 == 0 else [self.side_b, self.side_a]
            order_names = [side.spec.name for side in order]
            round_record: Dict[str, Any] = {
                "round": round_index + 1,
                "step_order": order_names,
                "steps": [],
            }

            for active in order:
                opponent = self.side_b if active is self.side_a else self.side_a
                opponent_program_path = opponent.sample_opponent_program_path()
                step_snapshot = await active.step(opponent_program_path)
                round_record["steps"].append(
                    {
                        "side": active.spec.name,
                        "opponent_side": opponent.spec.name,
                        "opponent_selection": opponent.last_opponent_selection,
                        "snapshot": step_snapshot,
                    }
                )

            round_record["post_round"] = {
                self.side_a.spec.name: self.side_a.snapshot(),
                self.side_b.spec.name: self.side_b.snapshot(),
            }
            self.history.append(round_record)
            self._append_history(round_record)
            self._write_manifest(status="running")

        self.side_a.finalize()
        self.side_b.finalize()
        summary = self._build_summary(status="completed")
        with open(self.summary_path, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        self._write_manifest(status="completed")
        return summary

    def _append_history(self, record: Dict[str, Any]) -> None:
        with open(self.history_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")

    def _build_summary(self, status: str) -> Dict[str, Any]:
        side_a_snapshot = self.side_a.snapshot()
        side_b_snapshot = self.side_b.snapshot()

        return {
            "status": status,
            "evaluation_file": self.evaluation_file,
            "rounds": self.rounds,
            "matchup": f"{side_a_snapshot['search_display']} vs {side_b_snapshot['search_display']}",
            "sides": {
                self.side_a.spec.name: side_a_snapshot,
                self.side_b.spec.name: side_b_snapshot,
            },
            "history_length": len(self.history),
            "history_file": self.history_path,
        }

    def _write_manifest(self, status: str) -> None:
        manifest = {
            "status": status,
            "evaluation_file": self.evaluation_file,
            "rounds": self.rounds,
            "output_dir": self.output_dir,
            "side_specs": {
                self.side_a.spec.name: asdict(self.side_a.spec),
                self.side_b.spec.name: asdict(self.side_b.spec),
            },
            "current": self._build_summary(status=status),
        }
        with open(self.manifest_path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2)

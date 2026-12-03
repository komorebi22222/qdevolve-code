"""Native upstream orchestration; all search logic remains in the pinned vendor."""
import asyncio
from dataclasses import asdict
import os
from pathlib import Path
import random
import signal
import sys

from baselines import ROOT
from baselines.storage import atomic, read


def _vendor(name, package):
    from baselines.upstream import require_engine
    require_engine(package)


def openevolve(manifest_path, gateway, resume=False, stop_after=None):
    _vendor("openevolve", "openevolve")
    from openevolve import OpenEvolve
    from openevolve.config import Config

    class ObservedOpenEvolve(OpenEvolve):
        async def _run_evolution_with_checkpoints(self, *args, **kwargs):
            await super()._run_evolution_with_checkpoints(*args, **kwargs)
            self.interrupted = self.parallel_controller.shutdown_event.is_set()
    manifest = read(manifest_path)
    output = Path(manifest_path).parent
    llm = manifest["llm"]
    raw = dict(max_iterations=manifest["iterations"], checkpoint_interval=10,
               random_seed=manifest["seed"], language="python", max_code_length=60000,
               max_tasks_per_child=20, diff_based_evolution=True,
               llm=dict(api_base=gateway.base_url, api_key="local", models=[dict(name=llm["name"], weight=1.)],
                        max_tokens=llm["max_tokens"], temperature=.7, top_p=.95,
                        timeout=llm["timeout"] * 2 + 30, retries=0, retry_delay=0),
               prompt=dict(system_message=(output / "task_prompt.txt").read_text(),
                           num_top_programs=3, num_diverse_programs=2, include_artifacts=True),
               database=dict(population_size=40, archive_size=100, num_islands=3,
                             random_seed=manifest["seed"]),
               evaluator=dict(timeout=manifest["evaluation_timeout"] + 60,
                              max_retries=0, cascade_evaluation=False, parallel_evaluations=1),
               evolution_trace=dict(enabled=True, include_code=False, include_prompts=True,
                                    output_path=str(output / "openevolve_trace.jsonl")))
    atomic(output / "native_config.json", raw)
    os.environ["BASELINES_MANIFEST"] = str(Path(manifest_path).resolve())
    runner = ObservedOpenEvolve(initial_program_path=str(output / "initial.py"),
                        evaluation_file=str(ROOT / "baselines/native_evaluator.py"),
                        config=Config.from_dict(raw), output_dir=str(output / "native"))
    checkpoint, completed = None, 0
    if resume:
        checkpoints = list((output / "native/checkpoints").glob("checkpoint_*"))
        if checkpoints:
            checkpoint = max(checkpoints, key=lambda p: int(p.name.split("_")[-1]))
            completed = int(checkpoint.name.split("_")[-1])
    target = manifest["iterations"] if stop_after is None else min(stop_after, manifest["iterations"])
    remaining = max(0, target - completed)
    if remaining > 0:
        handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            asyncio.run(runner.run(iterations=remaining, checkpoint_path=str(checkpoint) if checkpoint else None))
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
        if getattr(runner, "interrupted", False):
            raise KeyboardInterrupt("OpenEvolve stopped before exhausting its budget")
        runner._save_checkpoint(target)
        completed = target
    return dict(slots_attempted=completed, complete=completed >= manifest["iterations"], initial_evaluations=1,
                native_checkpoint=str(output / "native/checkpoints" / f"checkpoint_{completed}"))


def shinkaevolve(manifest_path, gateway, resume=False, stop_after=None):
    # These environment knobs must be set before importing the upstream package.
    os.environ.update(SHINKA_PRICING_MODE="offline", SHINKA_LLM_TIMEOUT="3630",
                      SHINKA_LLM_MAX_RETRIES="1", SHINKA_OPENAI_MAX_RETRIES="0",
                      SHINKA_LLM_BACKOFF_MAX_TRIES="1")
    _vendor("ShinkaEvolve", "shinka")
    from shinka.core import EvolutionConfig, ShinkaEvolveRunner
    from shinka.database import DatabaseConfig
    from shinka.launch import LocalJobConfig
    import numpy as np
    manifest = read(manifest_path)
    output = Path(manifest_path).parent
    random.seed(manifest["seed"])
    np.random.seed(manifest["seed"])
    model = f"local/{manifest['llm']['name']}@{gateway.base_url}"
    target = manifest["iterations"] if stop_after is None else min(stop_after, manifest["iterations"])
    kwargs = dict(temperatures=[.7], max_tokens=manifest["llm"]["max_tokens"])
    evo = EvolutionConfig(task_sys_msg=(output / "task_prompt.txt").read_text(),
          num_generations=target + 1, init_program_path=str(output / "initial.py"),
          results_dir=str(output / "native"), llm_models=[model], llm_kwargs=kwargs,
          embedding_model=f"local/all-MiniLM-L6-v2@{gateway.base_url}",
          meta_llm_models=[model], meta_llm_kwargs=kwargs,
          novelty_llm_models=[model], novelty_llm_kwargs=kwargs, use_text_feedback=True)
    db = DatabaseConfig(num_islands=3, archive_size=100)
    job = LocalJobConfig(eval_program_path=str(ROOT / "baselines/evaluation.py"),
          extra_cmd_args={"manifest": str(Path(manifest_path).resolve())},
          python_executable=sys.executable, time="00:25:00", numeric_threads_per_job=1)
    atomic(output / "native_config.json", dict(evolution=asdict(evo), database=asdict(db), job=asdict(job),
          concurrency=dict(max_evaluation_jobs=1, max_proposal_jobs=1, max_db_workers=1)))
    runner = ShinkaEvolveRunner(evo_config=evo, job_config=job, db_config=db,
                               max_evaluation_jobs=1, max_proposal_jobs=1, max_db_workers=1,
                               verbose=True, debug=False)
    runner.run()
    if runner.next_generation_to_submit < target + 1 or runner.completed_generations < target + 1:
        raise RuntimeError("ShinkaEvolve stopped before assigning the full generation budget")
    failures = list((output / "native").glob("gen_*/failure.json"))
    return dict(slots_attempted=target, complete=target >= manifest["iterations"], initial_evaluations=1,
                persisted_generations=runner.completed_generations,
                pre_evaluation_failure_artifacts=len(failures))

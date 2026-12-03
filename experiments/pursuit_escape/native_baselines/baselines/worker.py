"""Isolated simulation worker using the parent project's sole vmas_suite."""
import argparse
from dataclasses import asdict
from pathlib import Path
import traceback

from baselines.storage import atomic, read
from baselines.tasks import definition, source_path


def task_settings(task):
    from vmas_suite.environment import Task
    import vmas_suite
    if Path(vmas_suite.__file__).resolve().parents[1] != source_path("adversarial"):
        raise RuntimeError("Imported another project's pursuit environment")
    if task != definition(task["id"], task["smoke"]):
        raise RuntimeError("Worker task differs from the unified protocol")
    return Task(**task["config"]["settings"])


def describe(task):
    from vmas_suite.configuration import prompt
    return prompt(task_settings(task), task["config"]["role"])


def evaluate(task, program_path, split):
    import numpy as np
    import torch
    from vmas_suite.policies import policy_spec, rule_specs
    from vmas_suite.rollout import aggregate, fixtures_for, play_batch
    if split not in {"train", "validation"}:
        raise ValueError("Final tests are reserved for common_panel")
    torch.set_num_threads(1)
    cfg = task_settings(task)
    role = task["config"]["role"]
    fixtures = fixtures_for(policy_spec(program_path, role),
                            rule_specs("pursuer" if role == "runner" else "runner"), task["panels"][split])
    episodes, costs = [], []
    for start in range(0, len(fixtures), 16):
        rows, cost = play_batch(cfg, fixtures[start:start + 16])
        episodes.extend(rows)
        costs.append(cost)
    metrics = aggregate(episodes, role, cfg.horizon)
    metrics["validity"] = 1
    for name in episodes[0]["roles"][role]["descriptors"]:
        values = [row["roles"][role]["descriptors"][name] for row in episodes]
        metrics[name], metrics[name + "_std"] = float(np.mean(values)), float(np.std(values))
    return dict(metrics=metrics, episodes=episodes, task=asdict(cfg),
                cost={key: sum(cost.get(key, 0) for cost in costs) for key in costs[0]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    request = read(args.request)
    try:
        result = ({"prompt": describe(request["task"])} if request["operation"] == "describe" else
                  evaluate(request["task"], request["program"], request["split"]))
    except Exception as exc:
        result = dict(metrics=dict(combined_score=-1e30, validity=0),
                      error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    atomic(args.output, result)


if __name__ == "__main__":
    main()

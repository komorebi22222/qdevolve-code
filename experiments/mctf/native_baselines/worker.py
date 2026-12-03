"""MCTF evaluator subprocess; uses the domain's unmodified simulation/scoring."""
import argparse
from copy import deepcopy
from pathlib import Path
import random
import time
import traceback

from native_baselines.storage import atomic, read


def describe(task):
    from controlled_coevo.protocol import reference
    text = reference("qwen")["prompt"]["system_message"]
    text = text.replace(
        "With num_eval_episodes=2 and sample_size=4, one candidate plays exactly\n  2 x 4 = 8 games: every baseline once at each of seeds 42 and 43.",
        "One candidate plays four training games: one against each official baseline.")
    return text + (
        "\nNative baseline search fitness is the original mean combined_score, "
        "not QD lexicographic ranking. Training controls blue against four fixed "
        "official opponents. Validation identifiers and held-out outcomes are unavailable.\n")


def evaluate(task, program_path, split):
    if split not in {"train", "validation"}:
        raise ValueError("Final testing is deliberately unavailable in the native adapter")
    import numpy as np
    from controlled_coevo.protocol import officials, reference
    from benchmarks.multi_agent.pyquaticus.ctf import evaluator as domain
    active = domain._merge_config(domain.DEFAULT_CONFIG, reference("qwen"))
    active["pyquaticus_config"]["max_time"] = task["config"]["max_time"]
    active["num_eval_episodes"] = 1
    started, rows = time.monotonic(), []
    for starts in task["config"][split + "_starts"]:
        for role in task["config"][split + "_roles"]:
            for spec in officials(active):
                for seed in task["panels"][split]:
                    one = deepcopy(active)
                    one["evaluated_role"] = role
                    one["pyquaticus_config"]["default_init"] = starts == "fixed"
                    random.seed(seed)
                    np.random.seed(seed)
                    policy = domain._PolicyAdapter(str(Path(program_path).resolve()), canonical_blue_frame=True)
                    kwargs = dict(blue_policy=policy if role == "blue" else None,
                                  red_policy=policy if role == "red" else None,
                                  config=one, seed=seed, evaluated_role=role)
                    kwargs["red_policy_spec" if role == "blue" else "blue_policy_spec"] = spec
                    row = domain._simulate(**kwargs)
                    row = domain._attach_opponent_metadata(row, spec,
                            role="red" if role == "blue" else "blue", index=len(rows))
                    row.update(candidate_role=role, initial_positions=starts)
                    rows.append(row)
    expected = 4 if split == "train" else 24
    if len(rows) != expected:
        raise RuntimeError(f"Incomplete {split} panel: {len(rows)} instead of {expected}")
    metrics = domain._aggregate_results(rows)["metrics"]
    margins = [float(r["competition_capture_margin"]) for r in rows]
    metrics.update(validity=1, games=len(rows),
                   capture_win_rate=float(np.mean([v > 0 for v in margins])),
                   capture_draw_rate=float(np.mean([v == 0 for v in margins])),
                   capture_score_rate=float(np.mean([1 if v > 0 else .5 if v == 0 else 0 for v in margins])))
    return dict(metrics=metrics, episodes=rows,
                cost=dict(seconds=time.monotonic() - started, games=len(rows),
                          team_env_steps=sum(r["steps_run"] for r in rows)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    request = read(args.request)
    try:
        if request["operation"] == "describe":
            result = {"prompt": describe(request["task"])}
        elif request["operation"] == "evaluate":
            result = evaluate(request["task"], request["program"], request["split"])
        else:
            raise ValueError("Unknown worker operation")
        atomic(args.output, result)
    except Exception as exc:
        atomic(args.output, dict(metrics=dict(combined_score=-1e30, validity=0),
                                 error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()))


if __name__ == "__main__":
    main()

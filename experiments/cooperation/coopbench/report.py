"""Compare held-out results; refuse mixed protocols and exclude smoke runs."""
import argparse
from copy import deepcopy
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np

from coopbench.spec import TASKS
from coopbench.storage import atomic, digest


def wilson(wins, n):
    p = wins / n
    z = 1.959963984540054
    center = (p + z*z / (2*n)) / (1 + z*z/n)
    half = z * math.sqrt(p*(1-p)/n + z*z/(4*n*n)) / (1 + z*z/n)
    return [max(0, center-half), min(1, center+half)]


def summarize(root, output):
    rows, signatures = [], set()
    common_protocols = {}
    for path in sorted(root.rglob("result.json")):
        result = json.loads(path.read_text())
        if result.get("smoke"):
            continue
        manifest = json.loads((path.parent / "manifest.json").read_text())
        signatures.add(manifest["source_hash"])
        cfg = manifest["config"]
        llm = deepcopy(cfg["llm"])
        llm.get("request_metrics", {}).pop("path", None)
        protocol = dict(llm=llm, prompt=cfg["prompt"], evaluator=cfg["evaluator"],
                        settings=cfg["coopbench"]["settings"], train_seeds=cfg["coopbench"]["train_seeds"],
                        total=manifest["total_proposal_slots"], initial_hash=manifest["initial_hash"],
                        splits=manifest["splits"], packages=manifest["packages"],
                        attempts=manifest["generation_attempts_per_slot"],
                        source_hash=manifest["source_hash"])
        group = (result["model"], result["task"])
        signature = digest(protocol)
        if group in common_protocols and common_protocols[group] != signature:
            raise ValueError(f"Unmatched budgets, observations, seeds, prompts or LLM settings for {group}")
        common_protocols[group] = signature
        test = json.loads((path.parent / "test.json").read_text())["result"]
        episodes = test["episodes"]
        if [e["seed"] for e in episodes] != manifest["splits"]["test"]:
            raise ValueError(f"Incomplete or reordered test panel in {path}")
        row = {k: result[k] for k in ("task", "algorithm", "model", "seed", "completed", "selected_iteration")}
        row.update(result["test"])
        row["success_ci95"] = wilson(sum(e["success"] for e in episodes), len(episodes))
        row["directory"] = str(path.parent)
        telemetry = path.parent / "llm_requests.jsonl"
        requests = [json.loads(line) for line in telemetry.read_text().splitlines()] if telemetry.exists() else []
        row["llm_requests"] = len(requests)
        row["prompt_tokens_known"] = sum(r.get("prompt_tokens") or 0 for r in requests)
        row["completion_tokens_known"] = sum(r.get("completion_tokens") or 0 for r in requests)
        row["requests_missing_usage"] = sum(r.get("completion_tokens") is None for r in requests)
        rows.append(row)
    if len(signatures) > 1:
        raise ValueError("Cannot rank runs from different source/protocol fingerprints")
    identities = [(r["model"], r["algorithm"], r["task"], r["seed"]) for r in rows]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate experiment identity; select one run per predeclared seed")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["algorithm"], row["task"])].append(row)
    task_rows = []
    for (model, algorithm, task), members in sorted(groups.items()):
        values = [r["success_rate"] for r in members]
        task_rows.append(dict(model=model, algorithm=algorithm, task=task,
                              seeds=sorted(r["seed"] for r in members),
                              success_mean=float(np.mean(values)),
                              success_std=float(np.std(values, ddof=1)) if len(values)>1 else None))
    panels = defaultdict(dict)
    for row in task_rows:
        panels[(row["model"], row["algorithm"])][row["task"]] = row
    macro = []
    complete = {key: panel for key, panel in panels.items() if set(panel) == set(TASKS)}
    for (model, algorithm), panel in sorted(complete.items()):
        seed_panels = {tuple(item["seeds"]) for item in panel.values()}
        if len(seed_panels) != 1:
            raise ValueError("Macro average requires the same evolution seeds for every task")
        macro.append(dict(model=model, algorithm=algorithm, tasks=10,
                          seeds=list(next(iter(seed_panels))),
                          success_macro=float(np.mean([item["success_mean"] for item in panel.values()]))))
    for model in {row["model"] for row in macro}:
        model_rows = [row for row in macro if row["model"] == model]
        if len({tuple(row["seeds"]) for row in model_rows}) > 1:
            raise ValueError("Compared methods need matching evolution seed panels")
    macro.sort(key=lambda r: (r["model"], -r["success_macro"], r["algorithm"]))
    atomic(output / "summary.json", dict(runs=rows, tasks=task_rows, macro=macro,
           note="All seeds retained; CI describes environment scenes, SD describes independent evolution seeds. Incomplete methods have no macro ranking."))
    output.mkdir(parents=True, exist_ok=True)
    fields = ["model", "algorithm", "task", "seed", "success_rate", "raw_success_rate", "mean_quality",
              "collision_rate", "selected_iteration", "llm_requests", "prompt_tokens_known", "completion_tokens_known", "requests_missing_usage"]
    with (output / "runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} runs and {len(macro)} complete ten-task summaries to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.root, args.output)

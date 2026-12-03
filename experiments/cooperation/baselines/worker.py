"""Isolated cooperative evaluation worker; no upstream search imports."""
import argparse
from pathlib import Path
import traceback

from baselines.storage import atomic, read


def describe(task):
    from coopbench.configuration import prompt
    from coopbench.spec import Settings
    return prompt(Settings(**task["config"])).replace(
        "Return a complete Python file defining", "The candidate must define")


def evaluate(task, program_path, split):
    import torch
    from coopbench.evaluator import evaluate_source
    from coopbench.spec import Settings
    if split not in task["panels"]:
        raise ValueError("Unknown evaluation split")
    torch.set_num_threads(1)
    return evaluate_source(Path(program_path).read_text(), Settings(**task["config"]), task["panels"][split])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    request = read(args.request)
    try:
        if request["operation"] == "describe":
            result = {"prompt": describe(request["task"])}
        else:
            result = evaluate(request["task"], request["program"], request["split"])
        atomic(args.output, result)
    except Exception as exc:
        atomic(args.output, dict(metrics=dict(combined_score=-1e30, validity=0),
                                 error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()))


if __name__ == "__main__":
    main()

"""OpenEvolve's evaluator entry point; workers inherit the immutable manifest path."""
import os

from baselines.evaluation import evaluate as common_evaluate


def evaluate(program_path):
    from openevolve.evaluation_result import EvaluationResult
    result = common_evaluate(os.environ["BASELINES_MANIFEST"], program_path)
    return EvaluationResult(metrics=result["metrics"], artifacts={"feedback": result["feedback"]})

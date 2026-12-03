"""OpenEvolve's evaluator entry point; workers inherit the immutable manifest path."""
import os

from native_baselines.evaluation import evaluate as common_evaluate


def evaluate(program_path):
    from openevolve.evaluation_result import EvaluationResult
    result = common_evaluate(os.environ["QDEVOLVE_MCTF_BASELINE_MANIFEST"], program_path)
    return EvaluationResult(metrics=result["metrics"], artifacts={"feedback": result["feedback"]})

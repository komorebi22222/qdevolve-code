"""Evidence required to quarantine a candidate during an archive refresh."""
from pathlib import Path

FAILURE_ARTIFACT = "controlled_policy_failure"
REFRESH_FAILURE_POLICY = "confirm_candidate_runtime_v1"
_POLICY_ERRORS = (TypeError, ValueError, KeyError, IndexError, AttributeError,
                  NameError, ZeroDivisionError, AssertionError, RuntimeError)


def policy_failure(exc, candidate_path, opponent_path, opponent_name, seed):
    """Attribute only errors with a frame in the actual submitted policy file."""
    paths = {str(Path(candidate_path).resolve()): "candidate"}
    if opponent_path:
        paths[str(Path(opponent_path).resolve())] = "opponent"
    frames = []
    tb = exc.__traceback__
    while tb:
        origin = paths.get(str(Path(tb.tb_frame.f_code.co_filename).resolve()))
        if origin:
            frames.append({"origin": origin, "line": tb.tb_lineno,
                           "function": tb.tb_frame.f_code.co_name})
        tb = tb.tb_next
    origin = frames[-1]["origin"] if frames else "unknown"
    # Host failures must never be converted into evidence of a bad strategy.
    eligible = (isinstance(exc, _POLICY_ERRORS)
                and not isinstance(exc, (MemoryError, RecursionError))
                and origin == "candidate" and opponent_name is not None)
    return {"origin": origin, "eligible": eligible,
            "exception_type": type(exc).__name__, "message": str(exc),
            "frames": frames, "opponent": opponent_name, "seed": seed, "role": "blue"}


def candidate_failure(result):
    evidence = result.artifacts.get(FAILURE_ARTIFACT, {})
    if evidence.get("origin") == "candidate" and evidence.get("eligible"):
        return evidence
    return None

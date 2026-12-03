"""Small append-only audit journals and immutable checkpoint seals."""
import json
import os
from pathlib import Path

from controlled_coevo.protocol import atomic_json, digest, file_hash, read_json


def append_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, allow_nan=False, ensure_ascii=True) + "\n").encode()
    fd = os.open(path, os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o644)
    try:
        # Writers in preset calibration workers share this journal.
        import fcntl
        fcntl.flock(fd, fcntl.LOCK_EX)
        offset = 0
        while offset < len(data):
            offset += os.write(fd, data[offset:])
    finally:
        os.close(fd)


def records(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def checkpoint_files(path):
    path = Path(path)
    return {str(p.relative_to(path)): file_hash(p) for p in sorted(path.rglob("*"))
            if p.is_file() and p.name != "suite_seal.json"}


def verify_checkpoint(path, manifest):
    if checkpoint_files(path) != read_json(Path(path) / "suite_seal.json"):
        raise ValueError("Checkpoint files changed or saving was interrupted")
    state = read_json(Path(path) / "suite_state.json")
    if state["manifest_hash"] != digest(manifest):
        raise ValueError("Checkpoint belongs to another experiment")
    return state


def cost_summary(output):
    output = Path(output)
    costs = {}
    for row in records(output / "evaluation_costs.jsonl"):
        bucket = costs.setdefault(row["purpose"], dict(evaluations=0, games_attempted=0,
                                                     games_completed=0, seconds=0, failures=0))
        bucket["evaluations"] += 1
        for key in ("games_attempted", "games_completed", "seconds"):
            bucket[key] += row[key]
        bucket["failures"] += bool(row["error"])
    calls = records(output / "llm_requests.jsonl")
    tokens = {key: sum(row[key] for row in calls if row.get(key) is not None)
              for key in ("prompt_tokens", "completion_tokens", "reasoning_tokens")}
    result = {"evaluations": costs, "llm": {
        "requests": len(calls), "reported_tokens": tokens,
        "missing_token_usage_requests": sum(row.get("completion_tokens") is None for row in calls),
        "missing_reasoning_usage_requests": sum(row.get("reasoning_tokens") is None for row in calls),
        "truncated": sum(row.get("truncated") is True for row in calls),
        "unknown_finish_requests": sum(row.get("finish_reason") is None for row in calls),
        "errors": sum(row.get("status") != "success" for row in calls),
        "seconds": sum(row.get("elapsed_seconds", 0) for row in calls),
        "note": "Reported usage is a lower bound when interrupted requests lack usage; reasoning is part of completion, not additive.",
    }}
    atomic_json(output / "cost_summary.json", result)
    return result

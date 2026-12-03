from dataclasses import dataclass, field
from typing import Any, Dict, Union


@dataclass
class EvaluationResult:
    """
    Result of program evaluation containing both metrics and optional artifacts
    """

    metrics: Dict[str, float]
    artifacts: Dict[str, Union[str, bytes]] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvaluationResult":
        if not isinstance(data, dict):
            return cls(metrics={"error": 0.0})

        artifacts = data.get("artifacts", {})
        if not isinstance(artifacts, dict):
            artifacts = {}

        if "metrics" in data and isinstance(data["metrics"], dict):
            metrics = dict(data["metrics"])
        else:
            metrics = {k: v for k, v in data.items() if k != "artifacts"}

        return cls(metrics=metrics, artifacts=artifacts)

    def to_dict(self) -> Dict[str, Any]:
        result = dict(self.metrics)
        if self.artifacts:
            result["artifacts"] = self.artifacts
        return result

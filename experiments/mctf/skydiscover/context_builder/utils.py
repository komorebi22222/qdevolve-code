"""Shared utilities for context builders."""

from pathlib import Path
from typing import Any, Optional


class TemplateManager:
    """Loads .txt templates from one or more directories.

    Directories are processed in order; later directories override
    templates with the same name from earlier ones.
    """

    def __init__(self, *directories: Optional[str]):
        """
        Initializes the TemplateManager with the given directories.
        If there are multiple directories, the templates from the later directories will override
        the templates from the earlier directories.
        """
        self.templates: dict[str, str] = {}
        for d in directories:
            if d:
                path = Path(d)
                if path.exists():
                    self._load_from_directory(path)

    def _load_from_directory(self, directory: Path) -> None:
        for txt_file in directory.glob("*.txt"):
            with open(txt_file, "r") as f:
                self.templates[txt_file.stem] = f.read()

    def get_template(self, name: str) -> str:
        if name not in self.templates:
            raise ValueError(f"Template '{name}' not found")
        return self.templates[name]


def prog_attr(program: Any, key: str, default: Any = "") -> Any:
    """Read an attribute from a Program object or a plain dict."""
    if hasattr(program, key):
        return getattr(program, key)
    if isinstance(program, dict):
        return program.get(key, default)
    return default


def _artifact_text(value: Any, max_len: int) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    if text.lower() in {"none", "null", "n/a", "na", "{}", "[]"}:
        return ""
    if len(text) > max_len:
        text = text[:max_len] + "\n... (truncated)"
    return text


def format_artifacts(program: Any, heading: str = "##", max_len: int = 2000) -> str:
    """Format evaluator artifacts (e.g. feedback) into markdown sections."""
    artifacts = prog_attr(program, "artifacts", None)
    if not artifacts:
        return ""
    sections = []
    for key, value in artifacts.items():
        text = _artifact_text(value, max_len)
        if not text:
            continue
        if key == "feedback":
            sections.append(f"{heading} Evaluator Feedback\n{text}")
        elif key == "process_feedback":
            sections.append(f"{heading} Process Feedback\n{text}")
        elif key == "next_actions":
            sections.append(f"{heading} Next Actions\n{text}")
        elif key == "root_cause":
            sections.append(f"{heading} Root Cause\n{text}")
        elif key == "risk_checks":
            sections.append(f"{heading} Risk Checks\n{text}")
        elif key == "evidence_based_findings":
            sections.append(f"{heading} Evidence Based Findings\n{text}")
        elif key == "unknowns":
            sections.append(f"{heading} Unknowns\n{text}")
        elif key == "task_feedback":
            sections.append(f"{heading} Task Feedback\n{text}")
        elif key == "scene_feedback":
            sections.append(f"{heading} Scene Feedback\n{text}")
        elif key == "agent_feedback" or key == "robot_feedback":
            sections.append(f"{heading} Agent Feedback\n{text}")
        elif key == "feedback_actions":
            sections.append(f"{heading} Feedback Actions\n{text}")
        elif key == "feedback_schema_version":
            sections.append(f"{heading} Feedback Schema Version\n{text}")
        elif key == "hypotheses":
            sections.append(f"{heading} Hypotheses\n{text}")
        elif key == "recommended_actions":
            sections.append(f"{heading} Recommended Actions\n{text}")
        elif key == "confidence_report":
            sections.append(f"{heading} Confidence Report\n{text}")
        elif key == "diagnosis":
            sections.append(f"{heading} Diagnosis\n{text}")
        elif key == "execution_feedback":
            sections.append(f"{heading} Execution Feedback\n{text}")
        elif key == "execution_feedback_struct":
            sections.append(f"{heading} Execution Feedback Struct\n{text}")
        else:
            sections.append(f"{heading} {key}\n{text}")
    if not sections:
        return ""
    return "\n" + "\n\n".join(sections) + "\n"

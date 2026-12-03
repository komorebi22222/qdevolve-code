"""LLM-based process feedback analyzer for iterative program improvement."""

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from skydiscover.context_builder.base import ContextBuilder
from skydiscover.evaluation.evaluation_result import EvaluationResult
from skydiscover.llm.llm_pool import LLMPool
from skydiscover.search.base_database import ProgramDatabase

logger = logging.getLogger(__name__)


class FeedbackStringList(list):
    """List with substring-friendly containment for backward-compatible tests."""

    def __contains__(self, item: object) -> bool:
        if super().__contains__(item):
            return True
        if isinstance(item, str):
            return any(isinstance(value, str) and item in value for value in self)
        return False


class ProcessFeedbackAnalyzer:
    """Generate structured textual process feedback using an LLM."""
    def __init__(
        self,
        llm_pool: LLMPool,
        context_builder: ContextBuilder,
        database: Optional[ProgramDatabase] = None,
    ):
        self.llm_pool = llm_pool
        self.context_builder = context_builder
        self.database = database

    @staticmethod
    def _safe_json_dumps(value: Any) -> str:
        try:
            return json.dumps(value, ensure_ascii=False, indent=2)
        except Exception:
            return str(value)

    def _feedback_output_enabled(self) -> bool:
        evaluator_cfg = getattr(getattr(self.context_builder, "config", None), "evaluator", None)
        return bool(getattr(evaluator_cfg, "process_feedback_output_enabled", False))

    def _resolve_task_requirements(self) -> str:
        cfg = getattr(self.context_builder, "config", None)
        context_cfg = getattr(cfg, "context_builder", None)
        raw = getattr(context_cfg, "system_message", "")
        if not raw:
            return ""

        tm = getattr(self.context_builder, "template_manager", None)
        templates = getattr(tm, "templates", {})
        if raw in templates:
            try:
                return tm.get_template(raw)
            except Exception:
                return str(raw)
        return str(raw)

    def _load_trajectory_prompt_text(self, artifacts: Dict[str, Any]) -> str:
        if not isinstance(artifacts, dict):
            return ""

        trajectory_path = self._clean_text(artifacts.get("trajectory_path", ""))
        if trajectory_path:
            try:
                return Path(trajectory_path).read_text(encoding="utf-8")
            except OSError:
                pass

        for key in ("current_trajectory", "trajectory", "trajectories", "trace"):
            if key not in artifacts:
                continue
            value = artifacts.get(key)
            if isinstance(value, str):
                text = self._clean_text(value)
                if text:
                    return text
            dumped = self._safe_json_dumps(value)
            if dumped:
                return dumped

        return self._safe_json_dumps(artifacts)

    def _format_template(self, template: str, values: Dict[str, Any]) -> str:
        class _SafeFormatDict(dict):
            def __missing__(self, key: str) -> str:
                return ""

        return template.format_map(_SafeFormatDict(values))

    @staticmethod
    def _is_plain_text_only_result(parsed: Dict[str, Any], raw_response: str) -> bool:
        if set(parsed.keys()) != {"process_feedback"}:
            return False
        stripped = raw_response.strip()
        if not stripped:
            return False
        return "{" not in stripped and "```json" not in stripped.lower()

    @staticmethod
    def _needs_retry_after_repair(meta: Dict[str, Any]) -> bool:
        return bool(meta.get("repair_applied")) or bool(meta.get("plain_text_fallback"))

    async def _retry_response_as_json(
        self,
        *,
        system_msg: str,
        user_msg: str,
        raw_response: str,
    ) -> Optional[str]:
        models = getattr(self.llm_pool, "models", [])
        if not models:
            return None

        retry_prompt = (
            f"{user_msg}\n\n"
            "Previous response was malformed or unstructured. "
            "Rewrite it as one strict JSON object that follows the requested schema exactly.\n\n"
            f"Previous response:\n{raw_response}"
        )
        retry_result = await models[0].generate(
            system_msg,
            [{"role": "user", "content": retry_prompt}],
        )
        return getattr(retry_result, "text", None)

    async def _parse_response_with_retry(
        self,
        *,
        response_text: str,
        system_msg: str,
        user_msg: str,
        program_id: str,
        response_index: int,
    ) -> Tuple[Dict[str, Any], str]:
        parsed, meta = self._parse_response_with_meta(
            response_text,
            program_id=program_id,
            response_index=response_index,
        )
        final_text = response_text
        if self._needs_retry_after_repair(meta):
            retried_text = await self._retry_response_as_json(
                system_msg=system_msg,
                user_msg=user_msg,
                raw_response=response_text,
            )
            if retried_text:
                reparsed, _retry_meta = self._parse_response_with_meta(
                    retried_text,
                    program_id=program_id,
                    response_index=response_index,
                )
                if reparsed:
                    parsed = reparsed
                    final_text = retried_text
        return parsed, final_text

    async def evaluate(
        self,
        program_solution: str,
        eval_result: EvaluationResult,
        program_id: str = "",
        include_execution_feedback_on_error: bool = False,
        skip_feedback_on_error: bool = True,
    ) -> Optional[EvaluationResult]:
        """Return process feedback artifacts; skip all feedback when runtime/error signals exist."""
        try:
            if self._should_skip_feedback(eval_result):
                logger.info("Skipping feedback because evaluation has error signals")
                return None

            tm = self.context_builder.template_manager
            eval_sys = self.context_builder.config.context_builder.evaluator_system_message
            system_msg = tm.get_template(eval_sys) if eval_sys in tm.templates else eval_sys

            metrics_json = self._safe_json_dumps(eval_result.metrics)
            artifacts = eval_result.artifacts or {}
            artifacts_json = self._safe_json_dumps(artifacts)

            template_key = "process_feedback_user_message"
            user_tmpl = tm.get_template(template_key)
            user_msg = self._format_template(
                user_tmpl,
                {
                    "task_requirements": self._resolve_task_requirements(),
                    "current_trajectory": self._load_trajectory_prompt_text(artifacts),
                    "current_program": program_solution,
                    "current_metrics": metrics_json,
                    "current_artifacts": artifacts_json,
                },
            )

            llm_responses = await self.llm_pool.generate_all(
                system_msg, [{"role": "user", "content": user_msg}]
            )
            response_texts = [r.text for r in llm_responses]

            merged_artifacts: Dict[str, Any] = {}
            final_response_texts: List[str] = []
            for response_index, response in enumerate(response_texts):
                parsed, final_text = await self._parse_response_with_retry(
                    response_text=response,
                    system_msg=system_msg,
                    user_msg=user_msg,
                    program_id=program_id,
                    response_index=response_index,
                )
                final_response_texts.append(final_text)
                for key, value in parsed.items():
                    merged_artifacts[key] = value

            if self.database and program_id:
                self.database.log_prompt(
                    program_id=program_id,
                    template_key=template_key,
                    prompt={"system": system_msg, "user": user_msg},
                    responses=final_response_texts,
                )

            if not merged_artifacts:
                return None
            return EvaluationResult(metrics={}, artifacts=merged_artifacts)
        except Exception as e:
            logger.warning(f"Process feedback analyzer failed: {e}")
            return None

    @staticmethod
    def _repair_unbalanced_closers(payload: str) -> Optional[str]:
        if not isinstance(payload, str) or not payload:
            return None

        out: List[str] = []
        stack: List[str] = []
        in_string = False
        escaped = False
        mutated = False

        for ch in payload:
            out.append(ch)
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue

            if ch == '"':
                in_string = True
            elif ch in "{[":
                stack.append(ch)
            elif ch == "}":
                while stack and stack[-1] == "[":
                    out.insert(len(out) - 1, "]")
                    stack.pop()
                    mutated = True
                if stack and stack[-1] == "{":
                    stack.pop()
            elif ch == "]":
                if stack and stack[-1] == "[":
                    stack.pop()

        closing = {"{": "}", "[": "]"}
        while stack:
            out.append(closing[stack.pop()])
            mutated = True

        repaired = "".join(out)
        if not mutated or repaired == payload:
            return None
        try:
            json.loads(repaired)
        except json.JSONDecodeError:
            return None
        return repaired

    def _parse_response_with_meta(
        self,
        response: str,
        *,
        program_id: str = "",
        response_index: int = 0,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Extract JSON object; fall back to wrapping plain text as process_feedback."""
        meta = {
            "plain_text_fallback": False,
            "repair_applied": False,
            "repair_kind": "",
        }

        def _parse_payload(payload: str) -> Optional[Dict[str, Any]]:
            try:
                return self._normalize_fields(json.loads(payload))
            except json.JSONDecodeError as e:
                repaired = self._repair_unbalanced_closers(payload)
                if repaired is not None:
                    logger.warning(
                        "Process feedback response for program=%s response=%s required "
                        "unbalanced_closers repair",
                        program_id or "<unknown>",
                        response_index,
                    )
                    meta["repair_applied"] = True
                    meta["repair_kind"] = "unbalanced_closers"
                    return self._normalize_fields(json.loads(repaired))

                repaired = self._repair_extra_data_single_brace(payload)
                if repaired is not None:
                    meta["repair_applied"] = True
                    meta["repair_kind"] = "extra_data_single_brace"
                    return self._normalize_fields(json.loads(repaired))

                logger.warning(f"Process feedback JSON parse failed: {e}")
                return None

        match = re.search(r"```json\n(.*?)\n```", response, re.DOTALL)
        if match:
            payload = match.group(1)
            parsed = _parse_payload(payload)
            if parsed is not None:
                return parsed, meta

        start, end = response.find("{"), response.rfind("}") + 1
        if start >= 0 and end > start:
            payload = response[start:end]
            parsed = _parse_payload(payload)
            if parsed is not None:
                return parsed, meta

        text = self._clean_text(response)
        if not text:
            return {}, meta

        meta["plain_text_fallback"] = True
        if self._feedback_output_enabled():
            logger.error(
                "Process feedback response for program=%s response=%s fell back to "
                "unstructured plain-text process feedback",
                program_id or "<unknown>",
                response_index,
            )
        return {"process_feedback": text}, meta

    def _parse_response(
        self,
        response: str,
        *,
        program_id: str = "",
        response_index: int = 0,
    ) -> dict:
        parsed, _meta = self._parse_response_with_meta(
            response,
            program_id=program_id,
            response_index=response_index,
        )
        return parsed

    @staticmethod
    def _repair_extra_data_single_brace(payload: str) -> Optional[str]:
        """Repair malformed JSON where root object is prematurely closed by one stray brace."""
        if not isinstance(payload, str):
            return None

        decoder = json.JSONDecoder()
        try:
            _, idx = decoder.raw_decode(payload)
        except json.JSONDecodeError:
            return None

        if idx <= 0 or idx > len(payload) or payload[idx - 1] != "}":
            return None

        tail = payload[idx:].lstrip()
        if not tail.startswith(","):
            return None

        repaired = payload[: idx - 1] + payload[idx:]
        try:
            json.loads(repaired)
        except json.JSONDecodeError:
            return None
        return repaired
    @staticmethod
    def _clean_text(value: Any) -> str:
        if value is None:
            return ""
        text = value.strip() if isinstance(value, str) else str(value).strip()
        if not text:
            return ""
        if text.lower() in {"none", "null", "n/a", "na", "{}", "[]"}:
            return ""
        return text

    
    
    @staticmethod
    def _is_truthy_flag(value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "y"}
        return False

    
    
    @staticmethod
    @staticmethod
    def _artifact_has_runtime_error(artifacts: Dict[str, Any]) -> bool:
        if not isinstance(artifacts, dict):
            return False

        direct_error_keys = {
            "traceback",
            "exception",
            "error",
            "error_message",
            "runtime_error",
            "compile_error",
            "stderr",
            "stdout_error",
        }
        for k, v in artifacts.items():
            key = str(k).strip().lower()
            if key in direct_error_keys and ProcessFeedbackAnalyzer._clean_text(v):
                return True

        error_markers = (
            "traceback",
            "exception",
            "runtimeerror",
            "valueerror",
            "typeerror",
            "indexerror",
            "keyerror",
            "broadcast error",
            "operands could not be broadcast",
            "shape mismatch",
            "size mismatch",
            "crashed",
            "failed with error",
            "no true values",
            "mask has no true",
        )

        def _iter_texts(value: Any) -> List[str]:
            texts: List[str] = []
            if isinstance(value, str):
                text = ProcessFeedbackAnalyzer._clean_text(value)
                if text:
                    texts.append(text)
                return texts
            if isinstance(value, dict):
                for vv in value.values():
                    texts.extend(_iter_texts(vv))
                return texts
            if isinstance(value, list):
                for vv in value:
                    texts.extend(_iter_texts(vv))
                return texts
            return texts

        for raw in artifacts.values():
            for text in _iter_texts(raw):
                lower = text.lower()
                if any(marker in lower for marker in error_markers):
                    return True

        return False

    
    
    @staticmethod
    def _is_failure_metric_shape(metrics: Dict[str, Any]) -> bool:
        if not isinstance(metrics, dict) or not metrics:
            return False
        keys = {str(k).strip().lower() for k in metrics.keys()}
        if keys == {"error"}:
            value = metrics.get("error")
            if isinstance(value, (int, float)) and float(value) == 0.0:
                return True
        return False
    def _should_skip_feedback(self, eval_result: EvaluationResult) -> bool:
        metrics = eval_result.metrics if isinstance(eval_result.metrics, dict) else {}
        artifacts = eval_result.artifacts if isinstance(eval_result.artifacts, dict) else {}

        if self._is_truthy_flag(metrics.get("timeout")):
            return True
        if self._is_truthy_flag(metrics.get("disk_space_error")):
            return True
        if self._is_truthy_flag(metrics.get("evaluation_failed")):
            return True
        if self._clean_text(metrics.get("error")):
            return True
        if self._artifact_has_runtime_error(artifacts):
            return True
        if self._is_failure_metric_shape(metrics):
            return True

        return False

    @staticmethod
    def _infer_error_stage(metrics: Dict[str, Any], artifacts: Dict[str, Any]) -> str:
        if ProcessFeedbackAnalyzer._is_truthy_flag(metrics.get("timeout")):
            return "rollout_execution"
        trace = ProcessFeedbackAnalyzer._clean_text(artifacts.get("traceback", ""))
        if "shape mismatch" in trace.lower() or "size mismatch" in trace.lower():
            return "rollout_initialization"
        if trace:
            return "rollout_execution"
        return "evaluation"

    @staticmethod
    def _infer_error_type(metrics: Dict[str, Any], artifacts: Dict[str, Any]) -> str:
        if ProcessFeedbackAnalyzer._is_truthy_flag(metrics.get("timeout")):
            return "timeout"
        if ProcessFeedbackAnalyzer._is_truthy_flag(metrics.get("disk_space_error")):
            return "system_error"
        if ProcessFeedbackAnalyzer._artifact_has_runtime_error(artifacts):
            return "runtime_error"
        return "evaluation_error"

    @staticmethod
    def _collect_direct_evidence(artifacts: Dict[str, Any]) -> List[str]:
        evidence: List[str] = []
        for key in (
            "traceback",
            "exception",
            "error_message",
            "error",
            "runtime_error",
            "compile_error",
        ):
            text = ProcessFeedbackAnalyzer._clean_text(artifacts.get(key, ""))
            if text:
                evidence.append(f"{key}: {text}")
        return evidence

    @staticmethod
    def _likely_causes_from_evidence(evidence: List[str]) -> List[str]:
        joined = " ".join(evidence).lower()
        causes: List[str] = []
        if "shape mismatch" in joined or "size mismatch" in joined:
            causes.append("state dimension inconsistent with controller input expectation")
        if "nan" in joined:
            causes.append("numerical instability introduced invalid values")
        if not causes:
            causes.append("runtime contract between evaluator and candidate program was violated")
        return causes

    def _build_execution_feedback_payload(self, eval_result: EvaluationResult) -> Dict[str, Any]:
        metrics = eval_result.metrics if isinstance(eval_result.metrics, dict) else {}
        artifacts = eval_result.artifacts if isinstance(eval_result.artifacts, dict) else {}
        evidence = self._collect_direct_evidence(artifacts)

        payload: Dict[str, Any] = {
            "error_stage": self._infer_error_stage(metrics, artifacts),
            "error_type": self._infer_error_type(metrics, artifacts),
            "symptom": ["program terminated before completing episode"],
            "direct_evidence": evidence or ["no structured traceback captured"],
            "likely_causes": self._likely_causes_from_evidence(evidence),
            "repair_actions": {
                "primary_change": {
                    "type": "code_fix",
                    "target": "candidate_program",
                    "action": "fix runtime error before parameter tuning",
                },
                "secondary_change": {
                    "type": "logging_request",
                    "target": "input_output_shapes",
                    "action": "log critical tensor shapes before policy forward",
                },
            },
            "blocked_process_feedback": [
                "task-level diagnosis is invalid for this iteration",
                "parameter tuning should be deferred until rollout succeeds",
            ],
            "rerun_requirements": [
                "successful completion of at least one full episode",
                "core traces generated without NaN",
            ],
        }

        if self._is_truthy_flag(metrics.get("timeout")):
            payload["symptom"] = ["program timed out before completing rollout"]
            payload["rerun_requirements"].insert(
                0, "rollout finishes within configured timeout"
            )

        return payload

    @staticmethod
    def _render_execution_feedback(payload: Dict[str, Any]) -> str:
        lines: List[str] = []
        lines.append("execution_feedback:")
        lines.append(f"  error_stage: {payload.get('error_stage', 'evaluation')}")
        lines.append(f"  error_type: {payload.get('error_type', 'runtime_error')}")

        for key in (
            "symptom",
            "direct_evidence",
            "likely_causes",
            "blocked_process_feedback",
            "rerun_requirements",
        ):
            values = payload.get(key, [])
            lines.append(f"  {key}:")
            if values:
                for item in values:
                    lines.append(f"    - {item}")
            else:
                lines.append("    []")

        actions = payload.get("repair_actions", {})
        lines.append("  repair_actions:")
        for action_key in ("primary_change", "secondary_change"):
            action = actions.get(action_key, {})
            lines.append(f"    {action_key}:")
            if action:
                for field in ("type", "target", "action"):
                    if field in action:
                        lines.append(f"      {field}: {action[field]}")
            else:
                lines.append("      []")

        return "\n".join(lines).strip()
    def _normalize_artifact_value(self, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            text = self._clean_text(value)
            return text if text else None
        if isinstance(value, list):
            items = self._as_list_of_strings(value)
            return items if items else None
        if isinstance(value, dict):
            return value if value else None

        text = self._clean_text(value)
        return text if text else None

    @staticmethod
    def _normalize_signal(value: Any) -> Optional[float]:
        """Normalize scalar signal to [0, 1] when possible."""
        if value is None:
            return None
        if isinstance(value, bool):
            return 1.0 if value else 0.0
        if isinstance(value, (int, float)):
            x = float(value)
        elif isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            try:
                x = float(text)
            except ValueError:
                return None
        else:
            return None

        if x < 0.0:
            x = 0.0
        if x > 1.0:
            x = 1.0
        return round(x, 6)

    @staticmethod
    def _as_list_of_strings(value: Any) -> List[str]:
        if value is None:
            return []
        if isinstance(value, list):
            out: List[str] = []
            for item in value:
                if isinstance(item, str):
                    text = ProcessFeedbackAnalyzer._clean_text(item)
                    if text:
                        out.append(text)
                elif isinstance(item, dict):
                    for key in (
                        "text",
                        "statement",
                        "cause",
                        "finding",
                        "summary",
                        "hypothesis",
                        "test",
                        "evidence",
                    ):
                        candidate = item.get(key)
                        if isinstance(candidate, str):
                            text = ProcessFeedbackAnalyzer._clean_text(candidate)
                            if text:
                                out.append(text)
                                break
            return out
        if isinstance(value, str):
            text = ProcessFeedbackAnalyzer._clean_text(value)
            return [text] if text else []
        return []

    @staticmethod
    def _normalize_confidence(value: Any) -> Dict[str, str]:
        if not isinstance(value, dict):
            return {}
        out: Dict[str, str] = {}
        for k, v in value.items():
            if not isinstance(k, str):
                continue
            key = ProcessFeedbackAnalyzer._clean_text(k)
            if not key:
                continue
            level = str(v).strip().lower()
            if level not in {"low", "medium", "high"}:
                level = "medium"
            out[key] = level
        return out

    @staticmethod
    def _normalize_parameter_adjustments(value: Any) -> List[Dict[str, str]]:
        out: List[Dict[str, str]] = []
        if not isinstance(value, list):
            return out

        for item in value:
            if isinstance(item, dict):
                parameter = str(item.get("parameter", "")).strip()
                change = str(item.get("change", "")).strip()
                if parameter and change:
                    out.append({"parameter": parameter, "change": change})
            elif isinstance(item, str):
                text = item.strip()
                if ":" in text:
                    p, c = text.split(":", 1)
                    parameter = p.strip()
                    change = c.strip()
                    if parameter and change:
                        out.append({"parameter": parameter, "change": change})
        return out

    @staticmethod
    def _normalize_possible_causes(
        value: Any, confidence_map: Dict[str, str]
    ) -> List[Dict[str, str]]:
        out: List[Dict[str, str]] = []
        if not isinstance(value, list):
            return out

        for idx, item in enumerate(value, start=1):
            if isinstance(item, dict):
                cause = ProcessFeedbackAnalyzer._clean_text(item.get("cause", ""))
                confidence = ProcessFeedbackAnalyzer._clean_text(
                    item.get("confidence", "")
                ).lower()
                if confidence not in {"low", "medium", "high"}:
                    confidence = confidence_map.get(f"cause{idx}", "medium")
                if cause:
                    out.append({"cause": cause, "confidence": confidence})
                continue

            cause = ProcessFeedbackAnalyzer._clean_text(item)
            if not cause:
                continue
            confidence = confidence_map.get(f"cause{idx}", "medium")
            out.append({"cause": cause, "confidence": confidence})

        return out

    @staticmethod
    def _normalize_support_level(value: Any) -> str:
        text = str(value).strip().lower()
        if text in {"strong", "medium", "weak"}:
            return text
        if text in {"high", "medium", "low"}:
            return {"high": "strong", "medium": "medium", "low": "weak"}[text]
        return "weak"
    @staticmethod
    def _looks_like_action_proposal(text: str) -> bool:
        lower = text.strip().lower()
        action_prefixes = (
            "increase ",
            "decrease ",
            "set ",
            "tune ",
            "adjust ",
            "raise ",
            "lower ",
            "change ",
            "modify ",
            "use ",
            "add ",
            "remove ",
            "try ",
            "update ",
            "fix ",
            "enable ",
            "disable ",
        )
        if lower.startswith(action_prefixes):
            return True
        if "->" in lower or "=>" in lower:
            return True
        return False

    @staticmethod
    def _extract_named_scalars_from_evidence(evidence: List[str]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for item in evidence:
            text = str(item)
            for match in re.finditer(r"([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([-+]?\d*\.?\d+)", text):
                name = match.group(1).strip().lower()
                value_raw = match.group(2)
                try:
                    out[name] = float(value_raw)
                except ValueError:
                    continue
        return out

    @staticmethod
    def _downgrade_support_level(level: str) -> str:
        if level == "strong":
            return "medium"
        if level == "medium":
            return "weak"
        return "weak"

    def _apply_hypothesis_consistency_guard(
        self,
        hypothesis: str,
        support_level: str,
        evidence: List[str],
        implication: str,
    ) -> Tuple[str, str, str]:
        lower = hypothesis.strip().lower()
        values = self._extract_named_scalars_from_evidence(evidence)

        has_relative_low_claim = (
            "too low relative to" in lower
            or ("insufficient" in lower and "relative to" in lower)
        )
        references_sep_coh = (
            ("separation" in lower or "sep" in lower)
            and ("cohesion" in lower or "coh" in lower)
        )
        has_dominance_claim = (
            references_sep_coh
            and ("dominates over" in lower or "dominates" in lower)
        )

        if has_dominance_claim:
            hypothesis = (
                "Current separation response may be insufficient to prevent early "
                "robot-robot collisions under the present aggregation dynamics"
            )
            support_level = self._downgrade_support_level(support_level)
            extra = (
                "Needs additional evidence: separation_cohesion_balance_trace, "
                "control_term_magnitude_trace"
            )
            implication = f"{implication} {extra}".strip() if implication else extra

        sep_gain = values.get("sep_gain")
        coh_gain = values.get("coh_gain")
        if has_relative_low_claim and references_sep_coh and sep_gain is not None and coh_gain is not None:
            if sep_gain >= coh_gain:
                hypothesis = (
                    "Current separation response may still be insufficient under "
                    "the present density/speed dynamics, despite sep_gain not being lower than coh_gain"
                )
                support_level = self._downgrade_support_level(support_level)
                extra = (
                    "Needs additional evidence: min_pairwise_distance_trace, "
                    "control_term_magnitude_trace, local_neighbor_count_trace, "
                    "velocity_clip_ratio_trace"
                )
                implication = f"{implication} {extra}".strip() if implication else extra

        return hypothesis, support_level, implication

    def _normalize_hypotheses(self, value: Any) -> List[Dict[str, Any]]:
        """Normalize hypotheses into mechanism + implication + search-next-step structure."""
        out: List[Dict[str, Any]] = []
        if not isinstance(value, list):
            return out

        for item in value:
            if isinstance(item, dict):
                hypothesis = self._clean_text(item.get("hypothesis", ""))
                if not hypothesis:
                    hypothesis = self._clean_text(item.get("cause", ""))

                # Guardrail: hypothesis should describe mechanisms, not actions.
                if self._looks_like_action_proposal(hypothesis):
                    continue

                support_level = self._normalize_support_level(
                    item.get("support_level") or item.get("confidence")
                )
                evidence = self._as_list_of_strings(item.get("evidence"))
                if not evidence:
                    evidence = self._as_list_of_strings(item.get("evidence_keys"))

                implication = self._clean_text(item.get("implication", ""))
                next_step = self._as_list_of_strings(item.get("next_step"))
                if not next_step:
                    legacy_test = self._clean_text(item.get("test", ""))
                    if legacy_test:
                        next_step = [legacy_test]

                hypothesis, support_level, implication = self._apply_hypothesis_consistency_guard(
                    hypothesis,
                    support_level,
                    evidence,
                    implication,
                )

                # Require at least one executable search-oriented next step.
                if hypothesis and next_step:
                    out.append(
                        {
                            "hypothesis": hypothesis,
                            "support_level": support_level,
                            "evidence": evidence,
                            "implication": implication,
                            "next_step": next_step,
                        }
                    )
                continue

            hypothesis = self._clean_text(item)
            if hypothesis and not self._looks_like_action_proposal(hypothesis):
                out.append(
                    {
                        "hypothesis": hypothesis,
                        "support_level": "weak",
                        "evidence": [],
                        "implication": "",
                        "next_step": [],
                    }
                )

        return [h for h in out if h.get("next_step")]

    @staticmethod
    def _experiment_tokens(next_step: List[str]) -> set[str]:
        text = " ".join(str(x) for x in next_step).lower()
        tokens = set(re.findall(r"[a-z_]{3,}", text))
        stop = {
            "same",
            "seed",
            "baseline",
            "compare",
            "comparison",
            "candidate",
            "round",
            "with",
            "and",
            "for",
            "the",
            "that",
            "this",
            "from",
            "into",
            "over",
            "under",
            "using",
            "use",
        }
        return {t for t in tokens if t not in stop}

    def _is_distinguishable_experiment(
        self,
        first_next_step: List[str],
        second_next_step: List[str],
    ) -> bool:
        first_text = " ".join(first_next_step).strip().lower()
        second_text = " ".join(second_next_step).strip().lower()
        if not first_text or not second_text:
            return False
        if first_text == second_text:
            return False

        a = self._experiment_tokens(first_next_step)
        b = self._experiment_tokens(second_next_step)
        if not a or not b:
            return first_text != second_text

        inter = len(a & b)
        union = len(a | b)
        if union == 0:
            return False
        jaccard = inter / union
        return jaccard <= 0.65

    def _apply_hypothesis_budget_rule(
        self,
        hypotheses: List[Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], List[str]]:
        if not hypotheses:
            return [], []

        kept: List[Dict[str, Any]] = [hypotheses[0]]
        deferred_notes: List[str] = []
        second_selected = False

        for item in hypotheses[1:]:
            title = self._clean_text(item.get("hypothesis", ""))
            note_name = title or "unnamed_hypothesis"
            if not second_selected:
                if self._is_distinguishable_experiment(
                    kept[0].get("next_step", []),
                    item.get("next_step", []),
                ):
                    kept.append(item)
                    second_selected = True
                else:
                    deferred_notes.append(
                        f"Deferred hypothesis due to overlapping experiment with primary: {note_name}"
                    )
            else:
                deferred_notes.append(
                    f"Deferred hypothesis due to budget limit (>2): {note_name}"
                )

        return kept, deferred_notes

    def _normalize_diagnosis(self, value: Any) -> Dict[str, Any]:
        if not isinstance(value, dict):
            return {}

        out: Dict[str, Any] = {}
        phase = self._clean_text(value.get("phase"))
        if phase in {
            "early_transient",
            "mid_phase",
            "late_phase",
            "early_transient_dominant",
            "multi_stage",
        }:
            out["phase"] = phase

        supported = self._as_list_of_strings(value.get("supported_diagnosis"))
        if supported:
            out["supported_diagnosis"] = supported

        not_supported = self._as_list_of_strings(value.get("not_supported_yet"))
        if not_supported:
            out["not_supported_yet"] = not_supported

        stage_summary_raw = value.get("episode_stage_summary")
        stage_summary: List[Dict[str, Any]] = []
        if isinstance(stage_summary_raw, list):
            for item in stage_summary_raw:
                if not isinstance(item, dict):
                    continue
                stage = self._clean_text(item.get("stage"))
                findings = self._as_list_of_strings(item.get("findings"))
                severity = self._clean_text(item.get("severity")).lower()
                if severity not in {"low", "medium", "high"}:
                    severity = ""
                if stage and findings:
                    entry: Dict[str, Any] = {"stage": stage, "findings": findings}
                    if severity:
                        entry["severity"] = severity
                    stage_summary.append(entry)
        if stage_summary:
            out["episode_stage_summary"] = stage_summary

        return out

    def _normalize_task_feedback(self, value: Any) -> Dict[str, Any]:
        # v3 task feedback: status + dominant failure modes only.
        if isinstance(value, str):
            text = self._clean_text(value)
            if not text:
                return {}
            parts = [p.strip() for p in text.split(",", 1)]
            status = parts[0].capitalize() if parts else "Failure"
            if status not in {"Failure", "Partial", "Success"}:
                status = "Failure"
            out = {"status": status}
            if len(parts) > 1 and parts[1]:
                out["dominant_failure_modes"] = [parts[1]]
            return out

        if not isinstance(value, dict):
            return {}

        status = self._clean_text(
            value.get("status") or value.get("outcome") or value.get("result")
        ).capitalize()
        if status not in {"Failure", "Partial", "Success"}:
            # Backward compatibility: infer status from legacy numeric signals.
            legacy_signal = None
            for key in ("goal_progress_signal", "progress", "distance_to_goal", "reward_signal", "reward"):
                if key in value:
                    legacy_signal = self._normalize_signal(value.get(key))
                    if legacy_signal is not None:
                        break
            if legacy_signal is None:
                status = "Failure"
            elif legacy_signal >= 0.8:
                status = "Success"
            elif legacy_signal >= 0.4:
                status = "Partial"
            else:
                status = "Failure"

        out: Dict[str, Any] = {"status": status}

        dominant_failure_modes = self._as_list_of_strings(
            value.get("dominant_failure_modes") or value.get("failure_modes")
        )
        if not dominant_failure_modes:
            primary_reason = self._clean_text(
                value.get("primary_reason")
                or value.get("reason")
                or value.get("main_cause")
            )
            if primary_reason:
                dominant_failure_modes = [primary_reason]
        if dominant_failure_modes:
            out["dominant_failure_modes"] = dominant_failure_modes

        return out
    @staticmethod
    def _canonical_failure_mode(value: str) -> str:
        text = value.strip().lower().replace(" ", "_").replace("-", "_")
        mapping = {
            "robot_robot_collision": "robot_robot_collision",
            "inter_agent_collision": "robot_robot_collision",
            "agent_collision": "robot_robot_collision",
            "obstacle_collision": "obstacle_collision",
            "angular_nonuniformity": "angular_nonuniformity",
            "poor_separation": "angular_nonuniformity",
            "radial_nonconvergence": "radial_nonconvergence",
            "weak_radial_cohesion": "radial_nonconvergence",
        }
        return mapping.get(text, text)

    def _infer_failure_modes_from_context(
        self,
        observations: List[str],
        hypotheses: List[Dict[str, Any]],
        possible_causes: List[Dict[str, Any]],
    ) -> List[str]:
        text_parts: List[str] = []
        text_parts.extend(observations)
        for item in hypotheses:
            text_parts.append(str(item.get("hypothesis", "")))
        for item in possible_causes:
            if isinstance(item, dict):
                text_parts.append(str(item.get("cause", "")))
        joined = " ".join(text_parts).lower()

        inferred: List[str] = []
        if "robot-robot" in joined or "inter-agent" in joined or "swarm collision" in joined:
            inferred.append("robot_robot_collision")
        elif "collision" in joined and "obstacle" not in joined:
            inferred.append("robot_robot_collision")
        if "obstacle" in joined and "collision" in joined:
            inferred.append("obstacle_collision")
        if any(k in joined for k in ("angular", "gap", "uniformity", "separation")):
            inferred.append("angular_nonuniformity")
        if any(k in joined for k in ("radial_rmse", "radial", "nonconvergence", "cohesion weak")):
            inferred.append("radial_nonconvergence")

        deduped: List[str] = []
        for mode in inferred:
            if mode not in deduped:
                deduped.append(mode)
        return deduped

    def _align_task_feedback_with_evidence(
        self,
        task_feedback: Dict[str, Any],
        observations: List[str],
        hypotheses: List[Dict[str, Any]],
        possible_causes: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not task_feedback:
            return task_feedback

        provided = [
            self._canonical_failure_mode(x)
            for x in self._as_list_of_strings(task_feedback.get("dominant_failure_modes"))
        ]
        inferred = self._infer_failure_modes_from_context(observations, hypotheses, possible_causes)

        if inferred:
            merged = provided[:]
            for mode in inferred:
                if mode not in merged:
                    merged.append(mode)
            context_text = " ".join(observations).lower()
            if "obstacle" not in context_text and "robot_robot_collision" in merged and "obstacle_collision" in merged:
                merged = [m for m in merged if m != "obstacle_collision"]
            task_feedback["dominant_failure_modes"] = merged[:3]
        elif provided:
            task_feedback["dominant_failure_modes"] = provided[:3]

        return task_feedback

    @staticmethod
    def _collect_used_evidence_keys(hypotheses: List[Dict[str, Any]]) -> List[str]:
        out: List[str] = []
        for item in hypotheses:
            for key in item.get("evidence", []):
                key_text = str(key).strip()
                if key_text and key_text not in out:
                    out.append(key_text)
        return out

    def _drop_redundant_logging_request_secondary(
        self,
        recommended_actions: Dict[str, Any],
        used_evidence_keys: List[str],
    ) -> Dict[str, Any]:
        if not recommended_actions:
            return recommended_actions

        secondary = recommended_actions.get("secondary_change")
        if not isinstance(secondary, dict) or secondary.get("type") != "logging_request":
            return recommended_actions

        used = {k.lower() for k in used_evidence_keys}
        metrics = self._as_list_of_strings(secondary.get("metrics"))
        filtered = [m for m in metrics if m.lower() not in used]
        if not filtered:
            recommended_actions.pop("secondary_change", None)
            return recommended_actions

        secondary["metrics"] = filtered
        recommended_actions["secondary_change"] = secondary
        return recommended_actions

    def _normalize_scene_feedback(self, value: Any) -> Dict[str, Any]:
        if not isinstance(value, dict):
            return {}

        out: Dict[str, Any] = {}
        distribution_shift = self._as_list_of_strings(
            value.get("distribution_shift")
            or value.get("new_objects")
            or value.get("scene_shift")
        )
        if distribution_shift:
            out["distribution_shift"] = distribution_shift

        failure_contexts = self._as_list_of_strings(
            value.get("failure_contexts")
            or value.get("failure_context")
            or value.get("lighting_issues")
            or value.get("occlusion_issues")
        )
        if failure_contexts:
            out["failure_contexts"] = failure_contexts

        map_sensor_quality_issues = self._as_list_of_strings(
            value.get("map_sensor_quality_issues")
            or value.get("map_error")
            or value.get("reconstruction_error")
            or value.get("perception_issue")
        )
        if map_sensor_quality_issues:
            out["map_sensor_quality_issues"] = map_sensor_quality_issues

        return out
    def _normalize_agent_feedback(self, value: Any) -> Dict[str, Any]:
        if not isinstance(value, dict):
            return {}

        out: Dict[str, Any] = {}
        constraint_violations = self._as_list_of_strings(
            value.get("constraint_violations")
            or value.get("constraint_violation")
            or value.get("safety_violations")
        )
        if constraint_violations:
            out["constraint_violations"] = constraint_violations

        efficiency_issues = self._as_list_of_strings(
            value.get("efficiency_issues")
            or value.get("efficiency")
            or value.get("energy")
        )
        if efficiency_issues:
            out["efficiency_issues"] = efficiency_issues

        stability_issues = self._as_list_of_strings(
            value.get("stability_issues")
            or value.get("stability")
            or value.get("control_error")
        )
        if stability_issues:
            out["stability_issues"] = stability_issues

        return out
    def _normalize_feedback_actions(self, value: Any) -> Dict[str, List[str]]:
        if not isinstance(value, dict):
            return {}

        out: Dict[str, List[str]] = {}
        policy_updates = self._as_list_of_strings(
            value.get("policy_updates") or value.get("update_policy")
        )
        if policy_updates:
            out["policy_updates"] = policy_updates

        simulation_updates = self._as_list_of_strings(
            value.get("simulation_updates") or value.get("update_simulation")
        )
        if simulation_updates:
            out["simulation_updates"] = simulation_updates

        constraint_updates = self._as_list_of_strings(
            value.get("constraint_updates") or value.get("update_constraints")
        )
        if constraint_updates:
            out["constraint_updates"] = constraint_updates

        return out
    def _normalize_action_item(self, value: Any) -> Optional[Dict[str, Any]]:
        if not isinstance(value, dict):
            return None

        action_type = self._clean_text(value.get("type", "")).lower()
        if action_type not in {"parameter_direction", "logging_request"}:
            return None

        out: Dict[str, Any] = {"type": action_type}

        if action_type == "parameter_direction":
            target = self._clean_text(
                value.get("target_parameter")
                or value.get("parameter")
                or value.get("name")
            )
            direction = self._clean_text(value.get("direction", "")).lower()
            magnitude = self._clean_text(value.get("magnitude", "")).lower()
            if direction not in {"increase", "decrease", "hold"}:
                return None
            if magnitude not in {"small", "medium"}:
                return None
            if not target:
                return None
            out["target_parameter"] = target
            out["direction"] = direction
            out["magnitude"] = magnitude
        else:
            metrics = self._as_list_of_strings(
                value.get("metrics") or value.get("required_metrics")
            )
            if not metrics:
                return None
            out["metrics"] = metrics

        validation_metrics = self._as_list_of_strings(value.get("validation_metrics"))
        if validation_metrics:
            out["validation_metrics"] = validation_metrics

        return out
    def _normalize_recommended_actions(self, value: Any) -> Dict[str, Any]:
        if not isinstance(value, dict):
            return {}

        primary = self._normalize_action_item(value.get("primary_change"))
        secondary = self._normalize_action_item(value.get("secondary_change"))
        defer = self._as_list_of_strings(value.get("defer"))

        if secondary and secondary.get("type") == "parameter_direction":
            if not primary or primary.get("type") == "logging_request":
                # Evidence-first: allow logging request to displace extra parameter moves.
                secondary = None

        out: Dict[str, Any] = {}
        if primary:
            out["primary_change"] = primary
        if secondary:
            out["secondary_change"] = secondary
        if defer:
            out["defer"] = defer
        return out
    @staticmethod
    def _hypothesis_tests_for_alignment(hypotheses: List[Dict[str, Any]]) -> List[str]:
        tests: List[str] = []
        for item in hypotheses:
            if not isinstance(item, dict):
                continue
            for step in ProcessFeedbackAnalyzer._as_list_of_strings(item.get("next_step")):
                tests.append(step.lower())
            test_text = ProcessFeedbackAnalyzer._clean_text(item.get("test", ""))
            if test_text:
                tests.append(test_text.lower())
        return tests

    @staticmethod
    def _required_evidence_from_hypotheses(hypotheses: List[Dict[str, Any]]) -> List[str]:
        out: List[str] = []
        for item in hypotheses:
            if not isinstance(item, dict):
                continue
            for key in item.get("required_evidence", []):
                text = str(key).strip()
                if text and text not in out:
                    out.append(text)
        return out

    def _is_primary_change_supported_by_hypothesis_test(
        self,
        primary_change: Dict[str, Any],
        hypotheses: List[Dict[str, Any]],
    ) -> bool:
        action_type = str(primary_change.get("type", "")).strip().lower()
        if action_type not in {"parameter_direction"}:
            return True

        tests = self._hypothesis_tests_for_alignment(hypotheses)
        if not tests:
            return False

        if action_type == "parameter_direction":
            target = self._clean_text(primary_change.get("target_parameter", "")).lower()
            if not target:
                return False
            return any(target in test for test in tests)

        component = self._clean_text(primary_change.get("component", "")).lower()
        if not component:
            return False
        return any(component in test for test in tests)

    def _enforce_primary_action_alignment(
        self,
        recommended_actions: Dict[str, Any],
        hypotheses: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        if not recommended_actions:
            return recommended_actions

        primary = recommended_actions.get("primary_change")
        if not isinstance(primary, dict):
            return recommended_actions
        if primary.get("type") == "logging_request":
            return recommended_actions

        if self._is_primary_change_supported_by_hypothesis_test(primary, hypotheses):
            return recommended_actions

        recommended_actions.pop("primary_change", None)
        defer = self._as_list_of_strings(recommended_actions.get("defer"))
        reason = "primary_change deferred because no hypothesis.test directly supports it"
        if reason not in defer:
            defer.append(reason)
        if defer:
            recommended_actions["defer"] = defer

        secondary = recommended_actions.get("secondary_change")
        if not isinstance(secondary, dict):
            needed = self._required_evidence_from_hypotheses(hypotheses)
            if needed:
                recommended_actions["secondary_change"] = {
                    "type": "logging_request",
                    "metrics": needed[:3],
                }

        return recommended_actions

    @staticmethod
    def _normalize_confidence_meta(value: Any) -> Dict[str, Any]:
        """Normalize evidence metadata for system-side confidence calibration."""
        out: Dict[str, Any] = {
            "evidence_count": 0,
            "cross_metric_consistency": "low",
            "has_counterexample": True,
            "has_missing_key_signal": True,
        }
        if not isinstance(value, dict):
            return out

        count_raw = value.get("evidence_count", 0)
        try:
            out["evidence_count"] = max(0, int(count_raw))
        except (TypeError, ValueError):
            out["evidence_count"] = 0

        consistency = str(value.get("cross_metric_consistency", "low")).strip().lower()
        if consistency not in {"low", "medium", "high"}:
            consistency = "low"
        out["cross_metric_consistency"] = consistency

        out["has_counterexample"] = bool(value.get("has_counterexample", True))
        out["has_missing_key_signal"] = bool(value.get("has_missing_key_signal", True))
        return out

    @staticmethod
    def _calibrate_confidence_level(meta: Dict[str, Any]) -> str:
        count = int(meta.get("evidence_count", 0))
        consistency = str(meta.get("cross_metric_consistency", "low"))
        has_counterexample = bool(meta.get("has_counterexample", True))
        has_missing_key_signal = bool(meta.get("has_missing_key_signal", True))

        if (
            count >= 2
            and consistency in {"medium", "high"}
            and not has_counterexample
            and not has_missing_key_signal
        ):
            return "medium"

        if count >= 1 and consistency in {"medium", "high"} and not has_counterexample:
            return "medium"

        return "low"
    def _normalize_confidence_report(self, value: Any) -> Dict[str, Any]:
        if value is None or value == {}:
            return {}
        if not isinstance(value, dict):
            return {}

        source = value
        if isinstance(value.get("model_evidence_meta"), dict):
            source = value.get("model_evidence_meta")

        meta = self._normalize_confidence_meta(source)
        level = self._calibrate_confidence_level(meta)
        return {"model_evidence_meta": meta, "calibrated_level": level}
    def _render_structured_feedback(self, data: Dict[str, Any]) -> str:
        diagnosis = data.get("diagnosis", {})
        observations = data.get("observations", [])
        hypotheses = data.get("hypotheses", [])
        unknowns = data.get("unknowns", [])
        task_feedback = data.get("task_feedback", {})

        lines: List[str] = []

        lines.append("observations:")
        if observations:
            for item in observations:
                lines.append(f"  - {item}")
        else:
            lines.append("  []")

        if diagnosis:
            lines.append("")
            lines.append("diagnosis:")
            if diagnosis.get("phase"):
                lines.append(f"  phase: {diagnosis['phase']}")
            supported = diagnosis.get("supported_diagnosis", [])
            if supported:
                lines.append("  supported_diagnosis:")
                for item in supported:
                    lines.append(f"    - {item}")
            not_supported = diagnosis.get("not_supported_yet", [])
            if not_supported:
                lines.append("  not_supported_yet:")
                for item in not_supported:
                    lines.append(f"    - {item}")
            stage_summary = diagnosis.get("episode_stage_summary", [])
            if stage_summary:
                lines.append("  episode_stage_summary:")
                for entry in stage_summary:
                    if not isinstance(entry, dict):
                        continue
                    stage = str(entry.get("stage", "")).strip()
                    severity = str(entry.get("severity", "")).strip()
                    findings = entry.get("findings", [])
                    if stage:
                        lines.append(f"    - stage: {stage}")
                    if severity:
                        lines.append(f"      severity: {severity}")
                    if findings:
                        lines.append("      findings:")
                        for item in findings:
                            lines.append(f"        - {item}")

        if hypotheses:
            lines.append("")
            lines.append("hypotheses:")
            for item in hypotheses:
                lines.append(f"  - hypothesis: {item['hypothesis']}")
                lines.append(f"    support_level: {item['support_level']}")
                ev = item.get("evidence", [])
                if ev:
                    lines.append("    evidence:")
                    for one in ev:
                        lines.append(f"      - {one}")
                else:
                    lines.append("    evidence: []")
                implication = self._clean_text(item.get("implication", ""))
                if implication:
                    lines.append(f"    implication: {implication}")
                else:
                    lines.append("    implication:")
                next_step = self._as_list_of_strings(item.get("next_step"))
                if next_step:
                    lines.append("    next_step:")
                    for one in next_step:
                        lines.append(f"      - {one}")
                else:
                    lines.append("    next_step: []")

        if unknowns:
            lines.append("")
            lines.append("unknowns:")
            for item in unknowns:
                lines.append(f"  - {item}")

        if task_feedback:
            lines.append("")
            lines.append("task_feedback:")
            lines.append(f"  status: {task_feedback.get('status', 'Failure')}")
            failure_modes = task_feedback.get("dominant_failure_modes", [])
            if failure_modes:
                lines.append("  dominant_failure_modes:")
                for item in failure_modes:
                    lines.append(f"    - {item}")


        return "\n".join(lines).strip()

    @staticmethod
    def _legacy_hypotheses_from_possible_causes(
        possible_causes: List[Dict[str, str]],
    ) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        mapping = {"high": "strong", "medium": "medium", "low": "weak"}
        for item in possible_causes:
            cause = str(item.get("cause", "")).strip()
            if not cause:
                continue
            support = mapping.get(str(item.get("confidence", "medium")).lower(), "weak")
            out.append(
                {
                    "hypothesis": cause,
                    "support_level": support,
                    "evidence": [],
                    "implication": "Legacy possible cause converted to hypothesis; requires validation before search biasing.",
                    "next_step": [
                        "Run same-seed baseline vs candidate comparison and prefer lower collision counts with non-zero separation response."
                    ],
                }
            )
        return out
    def _normalize_fields(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Normalize expected keys and render stable text feedback."""
        out: Dict[str, Any] = {}

        # Backward-compatible fields.
        if "process_feedback" in payload:
            value = self._normalize_artifact_value(payload["process_feedback"])
            if value is not None:
                out["process_feedback"] = value
        elif "analysis" in payload:
            value = self._normalize_artifact_value(payload["analysis"])
            if value is not None:
                out["process_feedback"] = value

        if "evidence_based_findings" in payload:
            value = self._normalize_artifact_value(payload["evidence_based_findings"])
            if value is not None:
                out["evidence_based_findings"] = value
        if "root_cause" in payload:
            value = self._normalize_artifact_value(payload["root_cause"])
            if value is not None:
                out["root_cause"] = value
        if "next_actions" in payload:
            value = self._normalize_artifact_value(payload["next_actions"])
            if value is not None:
                out["next_actions"] = value
        if "risk_checks" in payload:
            value = self._normalize_artifact_value(payload["risk_checks"])
            if value is not None:
                out["risk_checks"] = value

        program_summary = self._clean_text(payload.get("program_summary"))
        if program_summary:
            out["program_summary"] = program_summary

        successful_seeds = payload.get("successful_seeds")
        if isinstance(successful_seeds, list):
            normalized_seeds: List[int] = []
            for item in successful_seeds:
                try:
                    normalized_seeds.append(int(item))
                except (TypeError, ValueError):
                    continue
            if successful_seeds == [] or normalized_seeds:
                out["successful_seeds"] = normalized_seeds

        valid_statuses = {"unmet", "likely_unmet", "not_identifiable_from_trace"}
        normalized_failure_groups: List[Dict[str, Any]] = []
        raw_failure_groups = payload.get("trajectory_failure_analysis")
        if isinstance(raw_failure_groups, list):
            for group in raw_failure_groups:
                if not isinstance(group, dict):
                    continue
                failure_observations = self._as_list_of_strings(group.get("failure_observations"))
                assessments: List[Dict[str, str]] = []
                raw_assessments = group.get("success_condition_assessment")
                if isinstance(raw_assessments, list):
                    for item in raw_assessments:
                        if not isinstance(item, dict):
                            continue
                        success_condition = self._clean_text(item.get("success_condition"))
                        status = self._clean_text(item.get("status")).lower()
                        evidence = self._clean_text(item.get("evidence"))
                        if (
                            success_condition
                            and evidence
                            and status in valid_statuses
                        ):
                            assessments.append(
                                {
                                    "success_condition": success_condition,
                                    "status": status,
                                    "evidence": evidence,
                                }
                            )
                if failure_observations and assessments:
                    normalized_failure_groups.append(
                        {
                            "failure_observations": failure_observations,
                            "success_condition_assessment": assessments,
                        }
                    )
        if normalized_failure_groups:
            out["trajectory_failure_analysis"] = normalized_failure_groups

        legacy_observations = self._as_list_of_strings(payload.get("trajectory_observations"))
        if legacy_observations and not normalized_failure_groups:
            out["trajectory_observations"] = "\n".join(f"- {item}" for item in legacy_observations)

        improvement_directions = self._as_list_of_strings(payload.get("improvement_directions"))
        if improvement_directions:
            out["improvement_directions"] = FeedbackStringList(improvement_directions)

        diagnosis = self._normalize_diagnosis(payload.get("diagnosis"))
        observations = self._as_list_of_strings(payload.get("observations"))
        confidence = self._normalize_confidence(payload.get("confidence"))
        possible_causes = self._normalize_possible_causes(
            payload.get("possible_causes"), confidence
        )
        hypotheses = self._normalize_hypotheses(payload.get("hypotheses"))
        if not hypotheses and possible_causes:
            hypotheses = self._legacy_hypotheses_from_possible_causes(possible_causes)

        hypotheses, deferred_hypothesis_notes = self._apply_hypothesis_budget_rule(hypotheses)
        if deferred_hypothesis_notes:
            existing_not_supported = self._as_list_of_strings(
                diagnosis.get("not_supported_yet")
            )
            for note in deferred_hypothesis_notes:
                if note not in existing_not_supported:
                    existing_not_supported.append(note)
            diagnosis["not_supported_yet"] = existing_not_supported

        unknowns = self._as_list_of_strings(payload.get("unknowns"))
        task_feedback = self._normalize_task_feedback(payload.get("task_feedback"))
        task_feedback = self._align_task_feedback_with_evidence(
            task_feedback,
            observations,
            hypotheses,
            possible_causes,
        )
        recommended_actions = self._normalize_recommended_actions(
            payload.get("recommended_actions")
        )
        used_evidence_keys = self._collect_used_evidence_keys(hypotheses)
        recommended_actions = self._drop_redundant_logging_request_secondary(
            recommended_actions,
            used_evidence_keys,
        )
        recommended_actions = self._enforce_primary_action_alignment(
            recommended_actions,
            hypotheses,
        )
        has_structured = any(
            [
                diagnosis,
                observations,
                possible_causes,
                hypotheses,
                unknowns,
                confidence,
                task_feedback,
                recommended_actions,
            ]
        )

        if has_structured:
            structured_payload = {
                "diagnosis": diagnosis,
                "observations": observations,
                "possible_causes": possible_causes,
                "hypotheses": hypotheses,
                "confidence": confidence,
                "unknowns": unknowns,
                "task_feedback": task_feedback,
                "recommended_actions": recommended_actions,
            }
            out.update(
                {
                    "observations": observations,
                    "diagnosis": diagnosis,
                    "hypotheses": hypotheses,
                    "unknowns": unknowns,
                    "task_feedback": task_feedback,
                }
            )
            out["process_feedback"] = self._render_structured_feedback(structured_payload)

        return out

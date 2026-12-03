"""Per-attempt streaming telemetry without retaining prompts or reasoning text."""

import asyncio
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
import time

import httpx
import openai

logger = logging.getLogger("skydiscover.llm")


class RequestAttempt:
    def __init__(self, params, settings, generation_id, attempt, max_attempts, timeout):
        self.settings = settings or {}
        self.started = time.perf_counter()
        extra = params.get("extra_body", {})
        self.in_reasoning = extra.get("chat_template_kwargs", {}).get("enable_thinking")
        self.start_id = self.settings.get("reasoning_start_token_id")
        self.end_id = self.settings.get("reasoning_end_token_id")
        self.can_count_reasoning = (
            isinstance(self.in_reasoning, bool)
            and self.start_id is not None and self.end_id is not None
        )
        self.saw_token_ids = False
        self.observed_tokens = 0
        self.observed_reasoning = 0
        self.observed_delimiters = 0
        self.usage = None
        self.record = {
            "schema_version": 1,
            "started_at": datetime.now(timezone.utc).isoformat(),
            "generation_id": generation_id,
            "attempt": attempt,
            "max_attempts": max_attempts,
            "model": params["model"],
            "max_tokens": params.get("max_tokens", params.get("max_completion_tokens")),
            "temperature": params.get("temperature"),
            "top_p": params.get("top_p"),
            "timeout_seconds": timeout,
            "thinking_enabled": self.in_reasoning,
            "reasoning_start_token_id": self.start_id,
            "reasoning_end_token_id": self.end_id,
            "finish_reason": None,
            "first_token_seconds": None,
            "first_content_seconds": None,
        }

    def __enter__(self):
        return self

    def observe(self, chunk):
        self.record["server_request_id"] = chunk.id
        if chunk.usage:
            self.usage = chunk.usage.model_dump()
        if not chunk.choices:
            return
        choice = chunk.choices[0]
        delta = choice.delta
        token_ids = getattr(choice, "token_ids", None)
        reasoning = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None)
        elapsed = time.perf_counter() - self.started
        if (token_ids or reasoning or delta.content) and self.record["first_token_seconds"] is None:
            self.record["first_token_seconds"] = elapsed
        if delta.content and self.record["first_content_seconds"] is None:
            self.record["first_content_seconds"] = elapsed
        if token_ids is not None:
            self.saw_token_ids = True
            self.observed_tokens += len(token_ids)
            if self.can_count_reasoning:
                # Qwen3.6's prompt already ends in <think>; count generated IDs
                # before </think>, excluding the two delimiter tokens themselves.
                for token in token_ids:
                    if token == self.start_id:
                        self.in_reasoning = True
                        self.observed_delimiters += 1
                    elif token == self.end_id:
                        self.in_reasoning = False
                        self.observed_delimiters += 1
                    elif self.in_reasoning:
                        self.observed_reasoning += 1
        if choice.finish_reason:
            self.record["finish_reason"] = choice.finish_reason

    def __exit__(self, exc_type, exc, traceback):
        record = self.record
        record["elapsed_seconds"] = time.perf_counter() - self.started
        if isinstance(exc, (TimeoutError, asyncio.TimeoutError, openai.APITimeoutError, httpx.TimeoutException)):
            status = "timeout"
        elif isinstance(exc, asyncio.CancelledError):
            status = "cancelled"
        else:
            status = "error" if exc is not None else "success"
        record["status"] = status
        record["error_type"] = exc_type.__name__ if exc_type else None
        finish = record["finish_reason"]
        record["truncated"] = None if finish is None else finish == "length"
        usage = self.usage or {}
        record["usage"] = self.usage
        record["prompt_tokens"] = usage.get("prompt_tokens")
        record["completion_tokens"] = usage.get("completion_tokens")
        record["completion_tokens_observed"] = self.observed_tokens if self.saw_token_ids else None
        record["token_ids_complete"] = bool(
            self.saw_token_ids and finish is not None
            and record["completion_tokens"] == self.observed_tokens
        )
        observed = self.saw_token_ids and self.can_count_reasoning
        record["reasoning_tokens_observed"] = self.observed_reasoning if observed else None
        record["reasoning_delimiter_tokens_observed"] = self.observed_delimiters if observed else None
        provider_reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
        if provider_reasoning is not None:
            record["reasoning_tokens"] = provider_reasoning
            record["reasoning_tokens_source"] = "provider_usage"
        elif observed and record["token_ids_complete"]:
            record["reasoning_tokens"] = self.observed_reasoning
            record["reasoning_tokens_source"] = "stream_token_ids"
        else:
            record["reasoning_tokens"] = None
            record["reasoning_tokens_source"] = "unavailable"

        if self.settings:
            line = json.dumps(record, ensure_ascii=True)
            logger.info("LLM request metrics: %s", line)
            path = self.settings.get("path")
            if path:
                try:
                    target = Path(path)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("a", encoding="utf-8") as handle:
                        handle.write(line + "\n")
                except OSError:
                    # A telemetry failure must not retry an otherwise valid generation.
                    logger.exception("Could not append LLM request metrics to %s", path)
        return False

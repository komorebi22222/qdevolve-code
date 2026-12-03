"""OpenAI-compatible local gateway: common settings, streamed I/O and accounting.

This changes transport only, not either upstream engine's search decisions.
"""
import asyncio
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import threading
import time
import uuid

from baselines.storage import append, atomic, digest, lock, now, read


class LocalEmbedding:
    def __init__(self, path):
        from sentence_transformers import SentenceTransformer
        import torch
        torch.set_num_threads(1)
        self.model = SentenceTransformer(str(path), device="cpu", local_files_only=True)
        self.lock = threading.Lock()

    def encode(self, texts):
        import numpy as np
        vectors = []
        # Pool every chunk of long programs instead of silently keeping the prefix.
        with self.lock:
            tokenizer = self.model.tokenizer
            width = self.model.max_seq_length - 2
            for text in texts:
                ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
                chunks = [tokenizer.decode(ids[i:i + width]) for i in range(0, len(ids), width)] or [""]
                encoded = self.model.encode(chunks, normalize_embeddings=True, show_progress_bar=False)
                vector = np.mean(encoded, axis=0)
                vector /= max(float(np.linalg.norm(vector)), 1e-12)
                vectors.append(vector.tolist())
        return vectors


class Gateway:
    def __init__(self, manifest_path, embedding=False, mock=False):
        self.path = Path(manifest_path)
        self.output = self.path.parent
        self.manifest = read(self.path)
        self.mock = mock
        self.embedding = None
        if embedding and not mock:
            self.embedding = LocalEmbedding(self.manifest["embedding_path"])
        self.server = None
        self.thread = None

    def next_id(self):
        with lock(self.output / "gateway-counter.lock"):
            path = self.output / "gateway-counter.json"
            value = read(path)["next"] if path.exists() else 1
            atomic(path, {"next": value + 1})
        return value

    async def complete(self, incoming):
        import openai
        ordinal = self.next_id()
        common = self.manifest["llm"]
        params = dict(model=common["name"], messages=incoming["messages"],
                      max_tokens=common["max_tokens"], temperature=common["temperature"],
                      top_p=common["top_p"], seed=common["seed"] + ordinal,
                      stream=True, stream_options={"include_usage": True})
        if common["enable_thinking"]:
            params["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True}, "return_token_ids": True}
        else:
            params["reasoning_effort"] = common["reasoning_effort"]
        atomic(self.output / "requests" / f"{ordinal:06d}.json", dict(
            at=now(), request=ordinal, parameters=params, native_parameters=incoming,
            prompt_sha256=digest(incoming["messages"]), mock=self.mock))
        if self.mock:
            from baselines.testing import mock_completion
            response = mock_completion(self.path, incoming, ordinal)
            append(self.output / "llm_requests.jsonl", dict(request=ordinal, attempt=1,
                   status="mock", elapsed_seconds=0, finish_reason="stop", truncated=False,
                   prompt_tokens=0, completion_tokens=0, reasoning_tokens=0, mock=True))
            return response
        transient = (openai.APIConnectionError, openai.APITimeoutError, asyncio.TimeoutError)
        for attempt in range(1, common["max_transport_attempts"] + 1):
            started = time.monotonic()
            record = dict(at=now(), request=ordinal, attempt=attempt, mock=False,
                          model=common["name"], status="error", finish_reason=None,
                          prompt_tokens=None, completion_tokens=None, reasoning_tokens=None,
                          reasoning_tokens_source="unavailable", first_token_seconds=None)
            content, thought, usage = [], [], {}
            counted_tokens = counted_reasoning = 0
            in_reasoning = common["enable_thinking"]
            saw_ids = False
            retry = False
            try:
                async with openai.AsyncOpenAI(api_key=os.environ.get("QDEVOLVE_API_KEY", os.environ.get("BASELINES_API_KEY", "local-vllm")),
                        base_url=common["api_base"], timeout=common["timeout"], max_retries=0) as client:
                    async def consume():
                        nonlocal usage, counted_tokens, counted_reasoning, in_reasoning, saw_ids
                        stream = await client.chat.completions.create(**params)
                        async with stream:
                            async for chunk in stream:
                                if chunk.usage:
                                    usage = chunk.usage.model_dump()
                                if not chunk.choices:
                                    continue
                                choice = chunk.choices[0]
                                delta = choice.delta
                                tokens = getattr(choice, "token_ids", None)
                                reasoning = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
                                if record["first_token_seconds"] is None and (tokens or reasoning or delta.content):
                                    record["first_token_seconds"] = time.monotonic() - started
                                if tokens is not None:
                                    saw_ids = True
                                    counted_tokens += len(tokens)
                                    for token in tokens:
                                        if token == 248068:
                                            in_reasoning = True
                                        elif token == 248069:
                                            in_reasoning = False
                                        elif in_reasoning:
                                            counted_reasoning += 1
                                if delta.content:
                                    content.append(delta.content)
                                if reasoning:
                                    thought.append(reasoning)
                                if choice.finish_reason:
                                    record["finish_reason"] = choice.finish_reason
                    await asyncio.wait_for(consume(), timeout=common["timeout"])
                if record["finish_reason"] == "length":
                    raise ValueError("LLM output hit the generation limit; truncated program rejected")
                if record["finish_reason"] is None or not "".join(content).strip():
                    raise ValueError("LLM stream ended without a complete nonempty answer")
                record["status"] = "success"
                answer = dict(id=f"baseline-{ordinal}", object="chat.completion", created=int(time.time()),
                              model=common["name"], choices=[dict(index=0, finish_reason=record["finish_reason"],
                              message=dict(role="assistant", content="".join(content), reasoning_content="".join(thought)))],
                              usage=usage)
                atomic(self.output / "requests" / f"{ordinal:06d}.answer.json", dict(
                       content="".join(content), finish_reason=record["finish_reason"], usage=usage))
                return answer
            except Exception as exc:
                retry = isinstance(exc, transient) or (isinstance(exc, openai.APIStatusError) and
                                                       (exc.status_code == 429 or exc.status_code >= 500))
                record["error"] = f"{type(exc).__name__}: {str(exc)[:2000]}"
                if not retry or attempt == common["max_transport_attempts"]:
                    raise
            finally:
                record.update(elapsed_seconds=time.monotonic() - started,
                              truncated=record["finish_reason"] == "length",
                              usage=usage, prompt_tokens=usage.get("prompt_tokens"),
                              completion_tokens=usage.get("completion_tokens"))
                reported = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")
                if reported is not None:
                    record.update(reasoning_tokens=reported, reasoning_tokens_source="provider_usage")
                elif common["enable_thinking"] and saw_ids and counted_tokens == usage.get("completion_tokens"):
                    record.update(reasoning_tokens=counted_reasoning, reasoning_tokens_source="stream_token_ids")
                append(self.output / "llm_requests.jsonl", record)
            if retry:
                await asyncio.sleep(min(2 * attempt, 5))
        raise RuntimeError("Request retry budget exhausted")

    def embeddings(self, body):
        texts = body["input"]
        if isinstance(texts, str):
            texts = [texts]
        if self.mock:
            from baselines.testing import mock_embeddings
            vectors = mock_embeddings(texts)
        elif self.embedding:
            vectors = self.embedding.encode(texts)
        else:
            raise ValueError("Embedding backend is not enabled")
        if body.get("encoding_format") == "base64":
            import numpy as np
            vectors = [base64.b64encode(np.asarray(v, dtype="<f4").tobytes()).decode() for v in vectors]
        append(self.output / "embedding_requests.jsonl", dict(at=now(), inputs=len(texts),
               characters=sum(len(t) for t in texts), mock=self.mock))
        return dict(object="list", model="all-MiniLM-L6-v2", data=[dict(index=i, object="embedding", embedding=v)
                    for i, v in enumerate(vectors)], usage=dict(prompt_tokens=0, total_tokens=0))

    def __enter__(self):
        gateway = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def respond(self, value, status=200):
                payload = json.dumps(value).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                self.respond(dict(object="list", data=[dict(id=gateway.manifest["llm"]["name"], object="model")]))

            def do_POST(self):
                try:
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    if self.path.endswith("/embeddings"):
                        response = gateway.embeddings(body)
                    elif self.path.endswith("/chat/completions"):
                        response = asyncio.run(gateway.complete(body))
                    else:
                        raise ValueError("Unsupported endpoint")
                    self.respond(response)
                except Exception as exc:
                    # Retry policy belongs here. A final 400 prevents nested SDK retries.
                    self.respond(dict(error=dict(message=str(exc), type="baseline_gateway_error")), 400)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base_url = f"http://127.0.0.1:{self.server.server_port}/v1"
        return self

    def __exit__(self, *args):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(5)

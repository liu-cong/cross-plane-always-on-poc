#!/usr/bin/env python3
"""Lightweight single-actor harness for the local Cross-Plane Always-On Agent demo.

Implements the Agent Substrate interactive actor HTTP contract:
  - API port (`API_SERVER_PORT`, default `80` in container or `8087` locally):
      - `POST /v1/chat/completions` (streaming SSE + non-streaming JSON)
      - `GET /healthz`
  - Readiness port (`READY_PORT`, default `8081` in container or `8088` locally):
      - `GET /ready`

For each incoming turn:
  1. Extracts `X-Session-Id` (or `X-Hermes-Session-Id`) and `actor_name` (from
     `ate-target-actor` or `X-Actor-Name` or `ACTOR_NAME`).
  2. Enters a `CallIdSequence.turn_context(...)` so every outbound LLM call to
     `CPO_URL/v1/chat/completions` carries deterministic
     `X-Agent-Call-Id: <session_id>:<turn_seq>:<call_seq>`.
  3. Sends the LLM call via `cpo_retry_hook.aiohttp_post_with_cpo_retry()`,
     automatically surviving mid-LLM `SuspendActor` TCP drops and
     `503 X-CPO-Suspended: true` responses via idempotent replay-retry.
  4. When the LLM returns `tool_calls`, executes simulated TraceLab tool
     latencies (emitting `event: agent.tool.progress` frames on SSE), then
     issues the follow-up LLM call to CPO to synthesize the final answer.
  5. Attaches `X-Agent-Turn-Trace` (JSON header or `event: agent.turn.trace`
     SSE frame) matching `session-router/server.py`.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import logging
import math
import os
import re
import signal
import sys
import time
from typing import Any
import urllib.parse

import aiohttp
from aiohttp import web

try:
    from actor_shim.cpo_retry_hook import (  # type: ignore[import-not-found]
        CPORetryConfig,
        CallIdSequence,
        aiohttp_post_with_cpo_retry,
    )
except ImportError:
    _THIS_DIR = os.path.dirname(os.path.abspath(__file__))
    if _THIS_DIR not in sys.path:
        sys.path.insert(0, _THIS_DIR)
    from cpo_retry_hook import (
        CPORetryConfig,
        CallIdSequence,
        aiohttp_post_with_cpo_retry,
    )

LOGGER = logging.getLogger("mock-actor")

_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_MAX_TOOL_ROUNDS = 4

# Calibrated interactive demo latencies (seconds) derived from TraceLab tool families.
_DEMO_TOOL_LATENCY_S: dict[str, float] = {
    "Bash": 1.8,
    "exec_command": 1.6,
    "shell_command": 1.5,
    "Read": 0.15,
    "Edit": 0.25,
    "apply_patch": 0.35,
    "write_stdin": 0.6,
}

_DEMO_TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "Bash",
            "description": "Execute a shell command inside the sandboxed actor workspace.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "Read",
            "description": "Read a file inside /workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
]


class MockActorConfigError(ValueError):
    """Raised when mock actor configuration fails boundary validation."""


@dataclass(frozen=True)
class MockActorConfig:
    cpo_url: str = "http://127.0.0.1:8085"
    model_name: str = "Qwen/Qwen3-32B"
    api_host: str = "0.0.0.0"
    api_port: int = 8087
    ready_host: str = "0.0.0.0"
    ready_port: int = 8088
    default_actor_name: str = "agent-localdemo"
    tool_latency_scale: float = 1.0
    upstream_timeout_seconds: float = 120.0

    def __post_init__(self) -> None:
        parsed = urllib.parse.urlsplit(self.cpo_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise MockActorConfigError(f"Invalid CPO_URL: {self.cpo_url!r}")
        if not (1 <= self.api_port <= 65535):
            raise MockActorConfigError(f"API_SERVER_PORT out of range: {self.api_port}")
        if not (1 <= self.ready_port <= 65535):
            raise MockActorConfigError(f"READY_PORT out of range: {self.ready_port}")
        if not math.isfinite(self.tool_latency_scale) or self.tool_latency_scale < 0:
            raise MockActorConfigError(
                f"MOCK_TOOL_LATENCY_SCALE must be >= 0, got {self.tool_latency_scale!r}"
            )
        if not math.isfinite(self.upstream_timeout_seconds) or self.upstream_timeout_seconds <= 0:
            raise MockActorConfigError(
                f"UPSTREAM_TIMEOUT_SECONDS must be > 0, got {self.upstream_timeout_seconds!r}"
            )

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> "MockActorConfig":
        src = os.environ if env is None else env

        def _int(key: str, default: int) -> int:
            raw = (src.get(key) or "").strip()
            if not raw:
                return default
            try:
                return int(raw)
            except ValueError as exc:
                raise MockActorConfigError(f"{key} must be int, got {raw!r}") from exc

        def _float(key: str, default: float) -> float:
            raw = (src.get(key) or "").strip()
            if not raw:
                return default
            try:
                return float(raw)
            except ValueError as exc:
                raise MockActorConfigError(f"{key} must be float, got {raw!r}") from exc

        cpo_url = (
            src.get("CPO_URL") or src.get("MODEL_BASE_URL") or "http://127.0.0.1:8085"
        ).strip().rstrip("/")
        return cls(
            cpo_url=cpo_url,
            model_name=(src.get("MODEL_NAME") or "Qwen/Qwen3-32B").strip(),
            api_host=(src.get("API_SERVER_HOST") or "0.0.0.0").strip(),
            api_port=_int("API_SERVER_PORT", 8087),
            ready_host=(src.get("READY_HOST") or "0.0.0.0").strip(),
            ready_port=_int("READY_PORT", 8088),
            default_actor_name=(src.get("ACTOR_NAME") or "agent-localdemo").strip(),
            tool_latency_scale=_float("MOCK_TOOL_LATENCY_SCALE", 1.0),
            upstream_timeout_seconds=_float("UPSTREAM_TIMEOUT_SECONDS", 120.0),
        )


def _extract_actor_name(headers: Any, default_name: str) -> str:
    explicit = (headers.get("X-Actor-Name") or "").strip()
    if explicit and _SAFE_TOKEN_RE.fullmatch(explicit):
        return explicit
    target = (headers.get("ate-target-actor") or "").strip()
    if target:
        candidate = target.rsplit("/", 1)[-1].strip()
        if candidate and _SAFE_TOKEN_RE.fullmatch(candidate):
            return candidate
    return default_name


def _extract_session_id(headers: Any) -> str:
    for name in ("X-Session-Id", "X-Hermes-Session-Id"):
        val = (headers.get(name) or "").strip()
        if val and _SAFE_TOKEN_RE.fullmatch(val):
            return val
    return "sess-local001"


def _format_sse_event(event: str | None, data: Any) -> bytes:
    if isinstance(data, str):
        body = data
    else:
        body = json.dumps(data, separators=(",", ":"))
    if event:
        return f"event: {event}\ndata: {body}\n\n".encode("utf-8")
    return f"data: {body}\n\n".encode("utf-8")


def _simulate_tool_output(tool_name: str, arguments: Any) -> tuple[str, str]:
    """Return `(tool_label, simulated_output)` for a tool call."""
    label = ""
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except ValueError:
            parsed = {}
    elif isinstance(arguments, dict):
        parsed = arguments
    else:
        parsed = {}

    if isinstance(parsed, dict):
        label = str(
            parsed.get("command")
            or parsed.get("path")
            or parsed.get("filePath")
            or parsed.get("description")
            or ""
        ).strip()[:120]

    if tool_name in ("Bash", "exec_command", "shell_command"):
        output = (
            f"$ {label or 'go test -bench=. ./pkg/epp/datalayer'}\n"
            "BenchmarkScope-8   245120   4821 ns/op   1024 B/op   12 allocs/op\n"
            "PASS (exit 0)"
        )
    elif tool_name == "Read":
        output = f"Read {label or '/workspace/main.go'}: 84 lines loaded."
    else:
        output = f"Executed {tool_name} ({label or 'default'}) successfully."
    return label, output


class MockActorService:
    """Runnable single-actor service speaking CPO retry-hook protocol."""

    def __init__(
        self,
        config: MockActorConfig,
        *,
        retry_config: CPORetryConfig | None = None,
    ) -> None:
        self.config = config
        self.retry_config = (
            retry_config if retry_config is not None else CPORetryConfig.from_env()
        )
        self.sequence = CallIdSequence(default_actor_name=config.default_actor_name)
        self._http_client: aiohttp.ClientSession | None = None
        self._actor_states: dict[str, str] = {}
        self.suspend_calls: int = 0
        self.resume_calls: int = 0

    @property
    def http_client(self) -> aiohttp.ClientSession:
        if self._http_client is None or self._http_client.closed:
            self._http_client = aiohttp.ClientSession()
        return self._http_client

    async def on_startup(self, _app: web.Application) -> None:
        self._http_client = aiohttp.ClientSession()

    async def on_cleanup(self, _app: web.Application) -> None:
        if self._http_client is not None and not self._http_client.closed:
            await self._http_client.close()

    async def handle_healthz(self, _request: web.Request) -> web.Response:
        return web.json_response(
            {
                "status": "ok",
                "cpo_url": self.config.cpo_url,
                "suspend_calls": self.suspend_calls,
                "resume_calls": self.resume_calls,
            }
        )

    async def handle_ready(self, _request: web.Request) -> web.Response:
        return web.json_response({"status": "ready"})

    async def handle_ate_suspend(self, request: web.Request) -> web.Response:
        atespace = (request.match_info.get("atespace") or "default").strip()
        actor = (request.match_info.get("actor") or "").strip()
        if not actor:
            return web.json_response({"error": "actor name is required"}, status=400)
        self._actor_states[f"{atespace}/{actor}"] = "SUSPENDED"
        self.suspend_calls += 1
        return web.json_response(
            {"status": "suspended", "atespace": atespace, "actor": actor}
        )

    async def handle_ate_resume(self, request: web.Request) -> web.Response:
        atespace = (request.match_info.get("atespace") or "default").strip()
        actor = (request.match_info.get("actor") or "").strip()
        if not actor:
            return web.json_response({"error": "actor name is required"}, status=400)
        self._actor_states[f"{atespace}/{actor}"] = "RUNNING"
        self.resume_calls += 1
        return web.json_response(
            {"status": "resumed", "atespace": atespace, "actor": actor}
        )

    async def handle_ate_list(self, request: web.Request) -> web.Response:
        atespace = (request.match_info.get("atespace") or "default").strip()
        prefix = f"{atespace}/"
        actors = [
            {"name": key[len(prefix):], "state": st}
            for key, st in self._actor_states.items()
            if key.startswith(prefix)
        ]
        return web.json_response(
            {
                "atespace": atespace,
                "actors": actors,
                "suspend_calls": self.suspend_calls,
                "resume_calls": self.resume_calls,
            }
        )

    async def _call_cpo(
        self,
        *,
        messages: list[dict[str, Any]],
        model: str,
        session_id: str,
        actor_name: str,
        objective: str,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        cpo_endpoint = f"{self.config.cpo_url}/v1/chat/completions"
        req_payload = {
            "model": model,
            "messages": messages,
            "tools": _DEMO_TOOLS_SCHEMA,
            "stream": False,
        }
        headers = {
            "Content-Type": "application/json",
            "X-Agent-Session-Id": session_id,
            "X-Session-Id": session_id,
            "X-Actor-Name": actor_name,
            "X-Actor-Role": "in-actor-agent",
        }
        if objective:
            headers["x-llm-d-inference-objective"] = objective

        started_at = time.time()
        t0 = time.monotonic()
        timeout = aiohttp.ClientTimeout(total=self.config.upstream_timeout_seconds)
        status, resp_headers, resp_bytes, retry_meta = await aiohttp_post_with_cpo_retry(
            self.http_client,
            cpo_endpoint,
            json_body=req_payload,
            headers=headers,
            session_id=session_id,
            actor_name=actor_name,
            config=self.retry_config,
            sequence=self.sequence,
            timeout=timeout,
        )
        duration_ms = round((time.monotonic() - t0) * 1000.0, 2)

        if status != 200:
            err_preview = resp_bytes.decode("utf-8", errors="replace")[:500]
            raise web.HTTPBadGateway(
                text=json.dumps(
                    {
                        "error": f"CPO returned HTTP {status}",
                        "detail": err_preview,
                        "agent_call_id": retry_meta["agent_call_id"],
                    }
                ),
                content_type="application/json",
            )

        try:
            parsed = json.loads(resp_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise web.HTTPBadGateway(
                text=json.dumps({"error": f"CPO returned invalid JSON: {exc}"}),
                content_type="application/json",
            ) from exc

        choices = parsed.get("choices") if isinstance(parsed, dict) else None
        finish_reason = None
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            finish_reason = choices[0].get("finish_reason")
        usage = parsed.get("usage") if isinstance(parsed, dict) else None

        trace_entry = {
            "started_at": round(started_at, 3),
            "duration_ms": duration_ms,
            "status_code": status,
            "target_host": urllib.parse.urlsplit(cpo_endpoint).netloc,
            "path": "/v1/chat/completions",
            "model": str(parsed.get("model") or model) if isinstance(parsed, dict) else model,
            "request_id": (
                resp_headers.get("X-Agent-Call-Id")
                or retry_meta["agent_call_id"]
                or (parsed.get("id") if isinstance(parsed, dict) else None)
            ),
            "routed_endpoint": (
                "cpo-replay-cache"
                if retry_meta["replay_hit"]
                else resp_headers.get("X-Routed-Endpoint") or "cpo"
            ),
            "finish_reason": finish_reason,
            "usage": usage if isinstance(usage, dict) else None,
            "cpo_replay_hit": retry_meta["replay_hit"],
            "cpo_attempts": retry_meta["attempts"],
        }
        return parsed, trace_entry

    async def handle_chat_completions(self, request: web.Request) -> web.StreamResponse:
        try:
            payload = await request.json()
        except Exception:
            return web.json_response({"error": "Invalid JSON body"}, status=400)
        if not isinstance(payload, dict):
            return web.json_response({"error": "Request body must be a JSON object"}, status=400)

        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            return web.json_response({"error": "messages must be a non-empty list"}, status=400)

        model = str(payload.get("model") or self.config.model_name).strip() or self.config.model_name
        wants_stream = bool(payload.get("stream"))
        session_id = _extract_session_id(request.headers)
        actor_name = _extract_actor_name(request.headers, self.config.default_actor_name)
        objective = (request.headers.get("x-llm-d-inference-objective") or "").strip()

        turn_start = time.monotonic()
        conversation = list(messages)
        trace_calls: list[dict[str, Any]] = []

        if wants_stream:
            stream_resp = web.StreamResponse(
                status=200,
                headers={
                    "Content-Type": "text/event-stream; charset=utf-8",
                    "Cache-Control": "no-store",
                },
            )
            await stream_resp.prepare(request)
        else:
            stream_resp = None

        final_content = ""
        completion_id = f"chatcmpl-mock-{int(time.time() * 1000)}"
        created = int(time.time())

        try:
            with self.sequence.turn_context(session_id, actor_name=actor_name):
                for _round in range(_MAX_TOOL_ROUNDS):
                    parsed, trace_entry = await self._call_cpo(
                        messages=conversation,
                        model=model,
                        session_id=session_id,
                        actor_name=actor_name,
                        objective=objective,
                    )
                    trace_calls.append(trace_entry)
                    completion_id = str(parsed.get("id") or completion_id)

                    choices = parsed.get("choices") or []
                    first = choices[0] if choices and isinstance(choices[0], dict) else {}
                    msg = first.get("message") if isinstance(first.get("message"), dict) else {}
                    tool_calls = msg.get("tool_calls")

                    if isinstance(tool_calls, list) and tool_calls:
                        conversation.append(msg)
                        for idx, tc in enumerate(tool_calls):
                            if not isinstance(tc, dict):
                                continue
                            call_id = str(tc.get("id") or f"call-{idx + 1}")
                            fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                            tool_name = str(fn.get("name") or "Bash")
                            label, tool_output = _simulate_tool_output(
                                tool_name, fn.get("arguments")
                            )
                            tool_t0 = time.monotonic()
                            if stream_resp is not None:
                                await stream_resp.write(
                                    _format_sse_event(
                                        "agent.tool.progress",
                                        {
                                            "tool": tool_name,
                                            "label": label,
                                            "toolCallId": call_id,
                                            "status": "running",
                                        },
                                    )
                                )
                            sleep_s = (
                                _DEMO_TOOL_LATENCY_S.get(tool_name, 0.5)
                                * self.config.tool_latency_scale
                            )
                            if sleep_s > 0:
                                await asyncio.sleep(sleep_s)
                            tool_dur_ms = round((time.monotonic() - tool_t0) * 1000.0, 1)
                            if stream_resp is not None:
                                await stream_resp.write(
                                    _format_sse_event(
                                        "agent.tool.progress",
                                        {
                                            "tool": tool_name,
                                            "label": label,
                                            "toolCallId": call_id,
                                            "status": "completed",
                                            "duration_ms": tool_dur_ms,
                                            "is_error": False,
                                        },
                                    )
                                )
                            conversation.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": call_id,
                                    "name": tool_name,
                                    "content": tool_output,
                                }
                            )
                        continue

                    final_content = str(msg.get("content") or "")
                    break
        except web.HTTPException as exc:
            if stream_resp is not None:
                await stream_resp.write(
                    _format_sse_event("error", {"error": exc.text or str(exc)})
                )
                await stream_resp.write_eof()
                return stream_resp
            raise

        turn_server_ms = round((time.monotonic() - turn_start) * 1000.0, 2)
        inference_ms = round(sum(float(c.get("duration_ms") or 0.0) for c in trace_calls), 2)
        actor_exec_ms = round(max(0.0, turn_server_ms - inference_ms), 2)
        trace_payload = {
            "turn_server_ms": turn_server_ms,
            "inference_ms": inference_ms,
            "actor_exec_ms": actor_exec_ms,
            "llm_call_count": len(trace_calls),
            "calls": trace_calls,
        }

        if stream_resp is not None:
            chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": final_content},
                        "finish_reason": None,
                    }
                ],
            }
            done_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            await stream_resp.write(_format_sse_event(None, chunk))
            await stream_resp.write(_format_sse_event(None, done_chunk))
            await stream_resp.write(_format_sse_event("agent.turn.trace", trace_payload))
            await stream_resp.write(b"data: [DONE]\n\n")
            await stream_resp.write_eof()
            return stream_resp

        resp = web.json_response(
            {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": final_content},
                    }
                ],
                "usage": (
                    trace_calls[-1].get("usage")
                    if trace_calls and isinstance(trace_calls[-1].get("usage"), dict)
                    else {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
                ),
            }
        )
        resp.headers["X-Agent-Turn-Trace"] = json.dumps(trace_payload, separators=(",", ":"))
        return resp


def create_apps(
    config: MockActorConfig | None = None,
    *,
    retry_config: CPORetryConfig | None = None,
) -> tuple[web.Application, web.Application, MockActorService]:
    cfg = config if config is not None else MockActorConfig.from_env()
    svc = MockActorService(cfg, retry_config=retry_config)

    api_app = web.Application()
    api_app.router.add_post("/v1/chat/completions", svc.handle_chat_completions)
    api_app.router.add_get("/healthz", svc.handle_healthz)
    api_app.router.add_post("/v1/atespaces/{atespace}/actors/{actor}/suspend", svc.handle_ate_suspend)
    api_app.router.add_post("/v1/atespaces/{atespace}/actors/{actor}/resume", svc.handle_ate_resume)
    api_app.router.add_get("/v1/atespaces/{atespace}/actors", svc.handle_ate_list)
    api_app.on_startup.append(svc.on_startup)
    api_app.on_cleanup.append(svc.on_cleanup)

    ready_app = web.Application()
    ready_app.router.add_get("/ready", svc.handle_ready)
    return api_app, ready_app, svc


async def _serve_forever(config: MockActorConfig) -> None:
    api_app, ready_app, _svc = create_apps(config)
    api_runner = web.AppRunner(api_app, access_log=None)
    ready_runner = web.AppRunner(ready_app, access_log=None)
    await api_runner.setup()
    await ready_runner.setup()

    api_site = web.TCPSite(api_runner, config.api_host, config.api_port)
    ready_site = web.TCPSite(ready_runner, config.ready_host, config.ready_port)
    await api_site.start()
    await ready_site.start()
    LOGGER.info(
        "mock-actor listening on api=%s:%d ready=%s:%d (cpo=%s)",
        config.api_host,
        config.api_port,
        config.ready_host,
        config.ready_port,
        config.cpo_url,
    )

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except NotImplementedError:
            pass
    try:
        await stop_event.wait()
    finally:
        await api_runner.cleanup()
        await ready_runner.cleanup()


def main() -> None:
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = MockActorConfig.from_env()
    asyncio.run(_serve_forever(config))


if __name__ == "__main__":
    main()

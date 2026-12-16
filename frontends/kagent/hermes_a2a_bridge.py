#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Thin A2A v0.3 JSON-RPC bridge fronting session-router for kagent (BYO Agent)."""

from __future__ import annotations

import asyncio
import datetime
import json
import logging
import os
import time
import uuid
from typing import Any

import aiohttp
from aiohttp import web

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s always-on-a2a-bridge: %(message)s",
)
LOG = logging.getLogger("always-on-a2a-bridge")

PORT = int(os.environ.get("PORT", "8080"))
SESSION_ROUTER_URL = os.environ.get(
    "SESSION_ROUTER_URL",
    "http://session-router:8090/v1",
).rstrip("/")
KAGENT_API_URL = os.environ.get(
    "KAGENT_API_URL",
    "http://kagent-controller:8083",
).rstrip("/")
AGENT_NAME = os.environ.get("AGENT_NAME", "always-on-agent")
AGENT_URL = os.environ.get(
    "AGENT_URL",
    f"http://{AGENT_NAME}:{PORT}",
)
MODEL_NAME = os.environ.get("MODEL_NAME", "hermes-interactive")
UPSTREAM_TIMEOUT_SEC = float(os.environ.get("UPSTREAM_TIMEOUT_SEC", "180"))

CONTEXT_HISTORY: dict[str, list[dict[str, str]]] = {}
CONTEXT_LOCKS: dict[str, asyncio.Lock] = {}


def _now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_text(message: dict[str, Any]) -> str:
    parts = message.get("parts") or []
    chunks: list[str] = []
    for part in parts:
        if isinstance(part, dict) and part.get("kind", part.get("type")) == "text":
            text = part.get("text")
            if isinstance(text, str):
                chunks.append(text)
    return "\n".join(chunks).strip()


def _build_agent_card() -> dict[str, Any]:
    return {
        "name": AGENT_NAME,
        "description": "Always-On coding agent running in persistent gVisor sandboxes via session-router and llm-d.",
        "url": AGENT_URL,
        "version": "0.1.0",
        "protocolVersion": "0.3.0",
        "capabilities": {
            "streaming": True,
            "pushNotifications": False,
            "stateTransitionHistory": True,
        },
        "defaultInputModes": ["text"],
        "defaultOutputModes": ["text"],
        "skills": [
            {
                "id": "always-on-workspace",
                "name": "Always-On gVisor Workspace",
                "description": "Executes coding tasks inside a persistent per-session Agent Substrate gVisor actor.",
                "tags": ["agent-substrate", "gvisor", "sandbox", "coding"],
            }
        ],
    }


def _make_agent_message(text: str, context_id: str, task_id: str) -> dict[str, Any]:
    return {
        "kind": "message",
        "messageId": str(uuid.uuid4()),
        "role": "agent",
        "taskId": task_id,
        "contextId": context_id,
        "parts": [{"kind": "text", "text": text}],
    }


def _make_task(
    task_id: str,
    context_id: str,
    user_msg: dict[str, Any],
    agent_msg: dict[str, Any],
    state: str = "completed",
) -> dict[str, Any]:
    ts = _now_iso()
    norm_user = {
        "kind": "message",
        "messageId": user_msg.get("messageId") or str(uuid.uuid4()),
        "role": "user",
        "taskId": task_id,
        "contextId": context_id,
        "parts": user_msg.get("parts") or [],
    }
    return {
        "kind": "task",
        "id": task_id,
        "contextId": context_id,
        "status": {
            "state": state,
            "message": agent_msg,
            "timestamp": ts,
        },
        "history": [norm_user, agent_msg],
        "artifacts": [
            {
                "artifactId": f"art-{task_id}",
                "parts": agent_msg["parts"],
            }
        ],
    }


async def _call_session_router(
    http: aiohttp.ClientSession, context_id: str, user_text: str
) -> str:
    lock = CONTEXT_LOCKS.setdefault(context_id, asyncio.Lock())
    async with lock:
        history = list(CONTEXT_HISTORY.get(context_id, []))
        history.append({"role": "user", "content": user_text})
        url = f"{SESSION_ROUTER_URL}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "X-Session-Id": context_id,
        }
        body = {
            "model": MODEL_NAME,
            "messages": history,
            "stream": False,
        }
        t0 = time.monotonic()
        timeout = aiohttp.ClientTimeout(total=UPSTREAM_TIMEOUT_SEC)
        async with http.post(url, headers=headers, json=body, timeout=timeout) as resp:
            raw = await resp.text()
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            if resp.status != 200:
                raise RuntimeError(f"session-router returned HTTP {resp.status}: {raw[:300]}")
            data = json.loads(raw)
        choices = data.get("choices") or []
        if not choices or not isinstance(choices[0], dict):
            raise RuntimeError(f"session-router returned empty choices: {raw[:300]}")
        content = (choices[0].get("message") or {}).get("content")
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError(f"session-router returned empty message content: {raw[:300]}")
        history.append({"role": "assistant", "content": content})
        CONTEXT_HISTORY[context_id] = history
        LOG.info("session-router OK contextId=%s elapsed_ms=%.1f", context_id, elapsed_ms)
        return content


async def _persist_task(
    http: aiohttp.ClientSession, task: dict[str, Any], user_id: str
) -> None:
    if not KAGENT_API_URL:
        return
    try:
        timeout = aiohttp.ClientTimeout(total=10)
        async with http.post(
            f"{KAGENT_API_URL}/api/tasks",
            headers={"Content-Type": "application/json", "X-User-Id": user_id},
            json=task,
            timeout=timeout,
        ) as resp:
            if resp.status not in (200, 201):
                body = await resp.text()
                LOG.warning("POST /api/tasks status=%d body=%s", resp.status, body[:300])
    except Exception as exc:
        LOG.warning("Failed to persist task %s to kagent API: %s", task.get("id"), exc)


async def _sse_write(resp: web.StreamResponse, payload: dict[str, Any]) -> None:
    await resp.write(f"data: {json.dumps(payload, separators=(',', ':'))}\n\n".encode("utf-8"))


async def handle_health(_request: web.Request) -> web.Response:
    return web.json_response({"status": "ok"})


async def handle_agent_card(_request: web.Request) -> web.Response:
    return web.json_response(_build_agent_card())


async def handle_jsonrpc(request: web.Request) -> web.StreamResponse:
    try:
        rpc = await request.json()
    except Exception as exc:
        return web.json_response(
            {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Invalid JSON: {exc}"}},
            status=400,
        )

    rpc_id = rpc.get("id")
    method = rpc.get("method")
    params = rpc.get("params") or {}
    user_id = request.headers.get("X-User-Id") or "admin@kagent.dev"
    http: aiohttp.ClientSession = request.app["http"]

    if method not in ("message/send", "message/stream"):
        return web.json_response(
            {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32601, "message": f"Unsupported method: {method}"}},
            status=400,
        )

    user_msg = params.get("message") or {}
    user_text = _extract_text(user_msg)
    if not user_text:
        return web.json_response(
            {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32602, "message": "Empty text in message.parts"}},
            status=400,
        )

    context_id = user_msg.get("contextId") or params.get("contextId") or str(uuid.uuid4())
    task_id = user_msg.get("taskId") or str(uuid.uuid4())

    if method == "message/send":
        try:
            reply_text = await _call_session_router(http, context_id, user_text)
        except Exception as exc:
            return web.json_response(
                {"jsonrpc": "2.0", "id": rpc_id, "error": {"code": -32000, "message": str(exc)}},
                status=502,
            )
        agent_msg = _make_agent_message(reply_text, context_id, task_id)
        task = _make_task(task_id, context_id, user_msg, agent_msg, state="completed")
        await _persist_task(http, task, user_id)
        return web.json_response({"jsonrpc": "2.0", "id": rpc_id, "result": task})

    resp = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
    await resp.prepare(request)
    await _sse_write(
        resp,
        {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": {
                "kind": "status-update",
                "taskId": task_id,
                "contextId": context_id,
                "status": {"state": "working", "timestamp": _now_iso()},
                "final": False,
            },
        },
    )
    try:
        reply_text = await _call_session_router(http, context_id, user_text)
    except Exception as exc:
        err_msg = _make_agent_message(f"Error calling session-router: {exc}", context_id, task_id)
        await _sse_write(
            resp,
            {
                "jsonrpc": "2.0",
                "id": rpc_id,
                "result": {
                    "kind": "status-update",
                    "taskId": task_id,
                    "contextId": context_id,
                    "status": {"state": "failed", "message": err_msg, "timestamp": _now_iso()},
                    "final": True,
                },
            },
        )
        await resp.write_eof()
        return resp

    agent_msg = _make_agent_message(reply_text, context_id, task_id)
    task = _make_task(task_id, context_id, user_msg, agent_msg, state="completed")
    await _persist_task(http, task, user_id)
    await _sse_write(
        resp,
        {
            "jsonrpc": "2.0",
            "id": rpc_id,
            "result": {
                "kind": "status-update",
                "taskId": task_id,
                "contextId": context_id,
                "status": {"state": "completed", "message": agent_msg, "timestamp": _now_iso()},
                "final": True,
            },
        },
    )
    await resp.write_eof()
    return resp


async def on_startup(app: web.Application) -> None:
    app["http"] = aiohttp.ClientSession()


async def on_cleanup(app: web.Application) -> None:
    await app["http"].close()


def create_app() -> web.Application:
    app = web.Application()
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.add_routes(
        [
            web.get("/health", handle_health),
            web.get("/healthz", handle_health),
            web.get("/readyz", handle_health),
            web.get("/.well-known/agent.json", handle_agent_card),
            web.get("/.well-known/agent-card.json", handle_agent_card),
            web.post("/", handle_jsonrpc),
        ]
    )
    return app


if __name__ == "__main__":
    LOG.info("Starting always-on A2A bridge on 0.0.0.0:%d -> %s", PORT, SESSION_ROUTER_URL)
    web.run_app(create_app(), host="0.0.0.0", port=PORT)

# SPDX-License-Identifier: Apache-2.0
"""Always-On Hermes agent adapter for Google ADK Web (Apache-2.0).

Forwards user turns to session-router with X-Session-Id bound to ctx.session.id
so every turn in an ADK session routes to the same persistent gVisor actor.
"""

from __future__ import annotations

import json
import os
from typing import Any, AsyncGenerator

import httpx
from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event
from google.genai import types

DEFAULT_ROUTER_URL = "http://session-router:8090/v1/chat/completions"


def _extract_text(content: types.Content | None) -> str:
    if content is None or not content.parts:
        return ""
    return "\n".join(part.text for part in content.parts if part.text).strip()


def _build_messages(ctx: InvocationContext) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for ev in ctx.session.events:
        text = _extract_text(ev.content)
        if not text:
            continue
        role = "user" if ev.author == "user" else "assistant"
        messages.append({"role": role, "content": text})

    latest_user = _extract_text(ctx.user_content)
    if not latest_user:
        raise ValueError("User message content is empty")
    if not messages or messages[-1] != {"role": "user", "content": latest_user}:
        messages.append({"role": "user", "content": latest_user})
    return messages


class AlwaysOnAgent(BaseAgent):
    """Minimal ADK BaseAgent forwarding sessions to session-router."""

    router_url: str = os.environ.get("SESSION_ROUTER_URL", DEFAULT_ROUTER_URL)
    actor_model: str = os.environ.get("ACTOR_MODEL", "hermes-interactive")
    timeout_seconds: float = float(os.environ.get("ROUTER_TIMEOUT_SECONDS", "300"))

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        session_id = (ctx.session.id or "").strip()
        if not session_id:
            raise ValueError("ADK session id is required for session-router routing")

        payload = {
            "model": self.actor_model,
            "messages": _build_messages(ctx),
            "stream": False,
        }
        headers = {
            "Content-Type": "application/json",
            "X-Session-Id": session_id,
        }

        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(self.router_url, json=payload, headers=headers)
            if resp.status_code != 200:
                raise RuntimeError(
                    f"session-router returned HTTP {resp.status_code}: {resp.text[:500]}"
                )
            data: dict[str, Any] = resp.json()

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError(f"session-router response missing choices: {data!r}")
        reply_text = str(choices[0].get("message", {}).get("content") or "").strip()
        if not reply_text:
            raise RuntimeError(f"session-router returned empty reply: {data!r}")

        metadata: dict[str, Any] = {
            "session_id": session_id,
            "actor_model": self.actor_model,
            "router_url": self.router_url,
        }
        if trace_hdr := resp.headers.get("X-Agent-Turn-Trace"):
            try:
                metadata["turn_trace"] = json.loads(trace_hdr)
            except json.JSONDecodeError:
                metadata["turn_trace_raw"] = trace_hdr[:500]

        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            content=types.Content(
                role="model",
                parts=[types.Part(text=reply_text)],
            ),
            turn_complete=True,
            custom_metadata=metadata,
        )


root_agent = AlwaysOnAgent(
    name="always_on_agent",
    description=(
        "Always-On Sandbox agent backed by persistent gVisor actors and "
        "open-weight models via session-router and llm-d."
    ),
)

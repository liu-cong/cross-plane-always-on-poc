"""Tests for `cpo_retry_hook.py`.

Covers:
  1. Deterministic `X-Agent-Call-Id: <session_id>:<turn_seq>:<call_seq>` generation
     across turns, multi-call rounds, and boundary validation.
  2. Transparent mid-LLM suspend recovery on TCP disconnect (`RemoteProtocolError`,
     `ReadError`, `ConnectError`, `ConnectionResetError`) and HTTP `503` with
     `X-CPO-Suspended: true`, retrying with identical `X-Agent-Call-Id` and exact
     body bytes to receive CPO's `200 OK` (`X-CPO-Replay-Hit: true`).
  3. Live loopback socket drop + `503 X-CPO-Suspended: true` test with
     `aiohttp_post_with_cpo_retry`.
  4. Non-suspend `4xx`, `500`, and plain `503` (without `X-CPO-Suspended: true`)
     fail hard immediately with zero retries.
  5. Multi-call turn with `CallIdSequence` + `aiohttp_post_with_cpo_retry`
     recovering from socket drop and `503 X-CPO-Suspended: true` replay.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from typing import Any

import aiohttp
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import httpx
import pytest

_ACTOR_SHIM_DIR = os.path.dirname(os.path.abspath(__file__))
if _ACTOR_SHIM_DIR not in sys.path:
    sys.path.insert(0, _ACTOR_SHIM_DIR)

from cpo_retry_hook import (  # noqa: E402
    AsyncCPORetryTransport,
    CPORetryConfig,
    CPORetryTransport,
    CPORetryValidationError,
    CallIdSequence,
    HEADER_AGENT_CALL_ID,
    HEADER_ACTOR_NAME,
    HEADER_CPO_REPLAY_HIT,
    HEADER_CPO_SUSPENDED,
    HEADER_SESSION_ID,
    aiohttp_post_with_cpo_retry,
    compute_backoff_seconds,
    format_agent_call_id,
    install_httpx_cpo_hook,
    is_cpo_suspended_response,
    is_suspend_disconnect_error,
)


# ---------------------------------------------------------------------------
# 1. Deterministic X-Agent-Call-Id & boundary validation
# ---------------------------------------------------------------------------


def test_deterministic_call_id_generation_across_turns_and_calls() -> None:
    seq = CallIdSequence(default_actor_name="agent-1234abcd")

    with seq.turn_context("sess-aaaa1111"):
        c1, s1, a1 = seq.next_call_metadata()
        c2, s2, a2 = seq.next_call_metadata()

    assert (c1, s1, a1) == ("sess-aaaa1111:1:1", "sess-aaaa1111", "agent-1234abcd")
    assert (c2, s2, a2) == ("sess-aaaa1111:1:2", "sess-aaaa1111", "agent-1234abcd")

    with seq.turn_context("sess-aaaa1111", actor_name="agent-override01"):
        c3, s3, a3 = seq.next_call_metadata()
    assert (c3, s3, a3) == ("sess-aaaa1111:2:1", "sess-aaaa1111", "agent-override01")

    # Separate session maintains its own turn counter starting at 1.
    with seq.turn_context("sess-bbbb2222"):
        c4, s4, _ = seq.next_call_metadata()
    assert (c4, s4) == ("sess-bbbb2222:1:1", "sess-bbbb2222")

    # Explicit turn_seq override produces exact deterministic ID.
    with seq.turn_context("sess-bbbb2222", turn_seq=7):
        c5, _, _ = seq.next_call_metadata()
        c6, _, _ = seq.next_call_metadata()
    assert c5 == "sess-bbbb2222:7:1"
    assert c6 == "sess-bbbb2222:7:2"


def test_boundary_validation_rejects_bad_inputs() -> None:
    with pytest.raises(CPORetryValidationError):
        format_agent_call_id("bad session id!", 1, 1)
    with pytest.raises(CPORetryValidationError):
        format_agent_call_id("sess-1", 0, 1)
    with pytest.raises(CPORetryValidationError):
        format_agent_call_id("sess-1", 1, -3)
    with pytest.raises(CPORetryValidationError):
        CPORetryConfig(max_retries=-1)
    with pytest.raises(CPORetryValidationError):
        CPORetryConfig(initial_backoff_seconds=1.0, max_backoff_seconds=0.5)
    with pytest.raises(CPORetryValidationError):
        CPORetryConfig(model_base_url="ftp://invalid-scheme")
    with pytest.raises(CPORetryValidationError):
        CPORetryConfig(actor_name="bad\r\nheader")


def test_backoff_and_classifiers() -> None:
    cfg = CPORetryConfig(
        initial_backoff_seconds=0.1,
        max_backoff_seconds=0.5,
        backoff_multiplier=2.0,
    )
    assert compute_backoff_seconds(1, cfg) == pytest.approx(0.1)
    assert compute_backoff_seconds(2, cfg) == pytest.approx(0.2)
    assert compute_backoff_seconds(3, cfg) == pytest.approx(0.4)
    assert compute_backoff_seconds(4, cfg) == pytest.approx(0.5)

    assert is_cpo_suspended_response(503, {"X-CPO-Suspended": "true"}) is True
    assert is_cpo_suspended_response(503, {"x-cpo-suspended": "1"}) is True
    assert is_cpo_suspended_response(503, {}) is False
    assert is_cpo_suspended_response(500, {"X-CPO-Suspended": "true"}) is False
    assert is_cpo_suspended_response(400, {"X-CPO-Suspended": "true"}) is False

    assert is_suspend_disconnect_error(httpx.RemoteProtocolError("tunnel severed")) is True
    assert is_suspend_disconnect_error(httpx.ReadError("eof")) is True
    assert is_suspend_disconnect_error(httpx.ConnectError("reset")) is True
    assert is_suspend_disconnect_error(ConnectionResetError("ECONNRESET")) is True
    assert is_suspend_disconnect_error(ValueError("bad json")) is False


# ---------------------------------------------------------------------------
# 2. Sync CPORetryTransport: TCP drop + 503 X-CPO-Suspended -> Replay 200 OK
# ---------------------------------------------------------------------------


def test_sync_transport_retries_tcp_drop_and_503_suspended_with_identical_call_id() -> None:
    seen_call_ids: list[str] = []
    seen_session_ids: list[str] = []
    seen_actor_names: list[str] = []
    seen_bodies: list[bytes] = []
    attempt_num = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempt_num
        attempt_num += 1
        seen_call_ids.append(request.headers.get(HEADER_AGENT_CALL_ID, ""))
        seen_session_ids.append(request.headers.get(HEADER_SESSION_ID, ""))
        seen_actor_names.append(request.headers.get(HEADER_ACTOR_NAME, ""))
        seen_bodies.append(request.content)

        if attempt_num == 1:
            # Simulates `SuspendActor` severing `atunnel` mid-LLM call.
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        if attempt_num == 2:
            # Simulates CPO returning 503 X-CPO-Suspended while waking/pending.
            return httpx.Response(
                503,
                headers={HEADER_CPO_SUSPENDED: "true"},
                json={"status": "suspended"},
            )
        if attempt_num == 3:
            raise ConnectionResetError("Connection reset by peer")

        return httpx.Response(
            200,
            headers={
                HEADER_CPO_REPLAY_HIT: "true",
                HEADER_AGENT_CALL_ID: request.headers[HEADER_AGENT_CALL_ID],
            },
            json={
                "id": "chatcmpl-replayed-1",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Replayed OK"},
                    }
                ],
            },
        )

    seq = CallIdSequence(default_actor_name="agent-sync0001")
    cfg = CPORetryConfig(
        actor_name="agent-sync0001",
        max_retries=5,
        initial_backoff_seconds=0.0,
        max_backoff_seconds=0.0,
    )
    sleeps: list[float] = []
    transport = CPORetryTransport(
        httpx.MockTransport(handler),
        config=cfg,
        sequence=seq,
        sleep_fn=sleeps.append,
    )

    payload = {
        "model": "Qwen/Qwen3-32B",
        "messages": [{"role": "user", "content": "Run benchmark"}],
    }
    with httpx.Client(transport=transport) as client:
        with seq.turn_context("sess-sync0001"):
            resp = client.post("http://cpo.local:8085/v1/chat/completions", json=payload)

    assert resp.status_code == 200
    assert resp.headers.get(HEADER_CPO_REPLAY_HIT) == "true"
    assert resp.json()["choices"][0]["message"]["content"] == "Replayed OK"
    assert attempt_num == 4
    assert len(sleeps) == 3
    # Every retry MUST send the exact same X-Agent-Call-Id and exact same payload bytes.
    assert seen_call_ids == ["sess-sync0001:1:1"] * 4
    assert seen_session_ids == ["sess-sync0001"] * 4
    assert seen_actor_names == ["agent-sync0001"] * 4
    assert len(set(seen_bodies)) == 1
    assert json.loads(seen_bodies[0]) == payload


# ---------------------------------------------------------------------------
# 3. Async AsyncCPORetryTransport: 503 suspended + disconnect -> Replay 200 OK
# ---------------------------------------------------------------------------


def test_async_transport_retries_suspend_and_replays_cleanly() -> None:
    async def _run() -> None:
        seen_call_ids: list[str] = []
        calls = 0

        async def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            seen_call_ids.append(request.headers.get(HEADER_AGENT_CALL_ID, ""))
            if calls == 1:
                return httpx.Response(
                    503,
                    headers={HEADER_CPO_SUSPENDED: "true"},
                    json={"error": "actor suspended mid-llm"},
                )
            if calls == 2:
                raise httpx.ReadError("tunnel closed during restore")
            return httpx.Response(
                200,
                headers={HEADER_CPO_REPLAY_HIT: "true"},
                json={"id": "chatcmpl-async-replay", "choices": []},
            )

        seq = CallIdSequence(default_actor_name="agent-async01")
        cfg = CPORetryConfig(
            actor_name="agent-async01",
            max_retries=4,
            initial_backoff_seconds=0.0,
            max_backoff_seconds=0.0,
        )

        async def _no_sleep(_sec: float) -> None:
            return None

        transport = AsyncCPORetryTransport(
            httpx.MockTransport(handler),
            config=cfg,
            sequence=seq,
            sleep_fn=_no_sleep,
        )
        async with httpx.AsyncClient(transport=transport) as client:
            with seq.turn_context("sess-async01"):
                resp = await client.post(
                    "http://cpo.local:8085/v1/chat/completions",
                    json={"model": "Qwen/Qwen3-32B", "messages": [{"role": "user", "content": "hi"}]},
                )

        assert resp.status_code == 200
        assert resp.headers.get(HEADER_CPO_REPLAY_HIT) == "true"
        assert calls == 3
        assert seen_call_ids == ["sess-async01:1:1"] * 3

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 4. Non-suspend 4xx / 500 / plain 503 fail hard without retry
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "status_code,headers",
    [
        (400, {}),
        (401, {}),
        (403, {}),
        (404, {}),
        (422, {}),
        (429, {}),
        (500, {}),
        (502, {}),
        (503, {}),  # Plain 503 WITHOUT X-CPO-Suspended: true must NOT retry!
        (503, {HEADER_CPO_SUSPENDED: "false"}),
    ],
)
def test_non_suspend_errors_fail_hard_without_retry(
    status_code: int, headers: dict[str, str]
) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status_code, headers=headers, json={"error": f"http {status_code}"})

    seq = CallIdSequence(default_actor_name="agent-failhard")
    cfg = CPORetryConfig(
        max_retries=5,
        initial_backoff_seconds=0.0,
        max_backoff_seconds=0.0,
    )
    transport = CPORetryTransport(
        httpx.MockTransport(handler),
        config=cfg,
        sequence=seq,
        sleep_fn=lambda _s: None,
    )
    with httpx.Client(transport=transport) as client:
        with seq.turn_context("sess-fail01"):
            resp = client.post(
                "http://cpo.local:8085/v1/chat/completions",
                json={"model": "Qwen/Qwen3-32B", "messages": [{"role": "user", "content": "fail"}]},
            )

    assert resp.status_code == status_code
    assert calls == 1


def test_retry_budget_exhaustion_fails_hard() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.RemoteProtocolError("persistent tunnel failure")

    seq = CallIdSequence(default_actor_name="agent-exhaust")
    cfg = CPORetryConfig(
        max_retries=2,
        initial_backoff_seconds=0.0,
        max_backoff_seconds=0.0,
    )
    transport = CPORetryTransport(
        httpx.MockTransport(handler),
        config=cfg,
        sequence=seq,
        sleep_fn=lambda _s: None,
    )
    with httpx.Client(transport=transport) as client:
        with seq.turn_context("sess-exhaust"):
            with pytest.raises(httpx.RemoteProtocolError):
                client.post(
                    "http://cpo.local:8085/v1/chat/completions",
                    json={"model": "Qwen/Qwen3-32B", "messages": [{"role": "user", "content": "x"}]},
                )

    assert calls == 3  # 1 initial + 2 retries


# ---------------------------------------------------------------------------
# 5. Live TCP server + aiohttp_post_with_cpo_retry multi-call turn end-to-end
# ---------------------------------------------------------------------------


def test_aiohttp_live_socket_drop_and_multi_call_turn_e2e() -> None:
    async def _run() -> None:
        observed_calls: list[dict[str, Any]] = []
        call_counts_by_id: dict[str, int] = {}

        async def mock_cpo_chat(request: web.Request) -> web.Response:
            call_id = request.headers.get(HEADER_AGENT_CALL_ID, "")
            sid = request.headers.get(HEADER_SESSION_ID, "")
            actor = request.headers.get(HEADER_ACTOR_NAME, "")
            body = await request.json()
            count = call_counts_by_id.get(call_id, 0) + 1
            call_counts_by_id[call_id] = count
            observed_calls.append(
                {
                    "call_id": call_id,
                    "session_id": sid,
                    "actor_name": actor,
                    "attempt": count,
                    "msg_count": len(body.get("messages", [])),
                }
            )

            # First LLM call in turn: attempt 1 severs TCP socket, attempt 2 returns
            # 503 X-CPO-Suspended: true, attempt 3 replays a tool_calls completion!
            if call_id.endswith(":1"):
                if count == 1:
                    if request.transport is not None:
                        request.transport.close()
                    raise asyncio.CancelledError()
                if count == 2:
                    return web.json_response(
                        {"status": "suspended"},
                        status=503,
                        headers={
                            HEADER_CPO_SUSPENDED: "true",
                            HEADER_AGENT_CALL_ID: call_id,
                        },
                    )
                return web.json_response(
                    {
                        "id": "chatcmpl-tool-1",
                        "object": "chat.completion",
                        "model": "Qwen/Qwen3-32B",
                        "choices": [
                            {
                                "index": 0,
                                "finish_reason": "tool_calls",
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {
                                            "id": "tc-1",
                                            "type": "function",
                                            "function": {
                                                "name": "Bash",
                                                "arguments": json.dumps({"command": "go test ./..."}),
                                            },
                                        }
                                    ],
                                },
                            }
                        ],
                        "usage": {"prompt_tokens": 120, "completion_tokens": 24, "total_tokens": 144},
                    },
                    headers={
                        HEADER_CPO_REPLAY_HIT: "true",
                        HEADER_AGENT_CALL_ID: call_id,
                    },
                )

            # Second LLM call in turn (after tool execution): returns final answer.
            return web.json_response(
                {
                    "id": "chatcmpl-final-2",
                    "object": "chat.completion",
                    "model": "Qwen/Qwen3-32B",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "Benchmark completed after mid-LLM suspend replay.",
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 12, "total_tokens": 212},
                },
                headers={HEADER_AGENT_CALL_ID: call_id},
            )

        cpo_app = web.Application()
        cpo_app.router.add_post("/v1/chat/completions", mock_cpo_chat)

        async with TestServer(cpo_app) as cpo_server:
            cpo_url = str(cpo_server.make_url("")).rstrip("/")
            retry_cfg = CPORetryConfig(
                actor_name="agent-e2e0001",
                max_retries=5,
                initial_backoff_seconds=0.01,
                max_backoff_seconds=0.02,
            )

            # Direct aiohttp helper check against live server with non-suspend 500 check.
            async with aiohttp.ClientSession() as direct_sess:
                seq = CallIdSequence(default_actor_name="agent-direct1")
                with seq.turn_context("sess-live001"):
                    st, rh, rb, meta = await aiohttp_post_with_cpo_retry(
                        direct_sess,
                        f"{cpo_url}/v1/chat/completions",
                        json_body={"model": "Qwen/Qwen3-32B", "messages": [{"role": "user", "content": "hi"}]},
                        config=retry_cfg,
                        sequence=seq,
                    )
                assert st == 200
                assert meta["agent_call_id"] == "sess-live001:1:1"
                assert meta["attempts"] == 3
                assert meta["replay_hit"] is True
                assert rh.get(HEADER_CPO_REPLAY_HIT) == "true"
                assert json.loads(rb)["id"] == "chatcmpl-tool-1"

            # Full multi-call turn via aiohttp_post_with_cpo_retry (call :1 tool_calls + call :2 final).
            turn_retry_cfg = CPORetryConfig(
                max_retries=5,
                initial_backoff_seconds=0.01,
                max_backoff_seconds=0.02,
            )
            async with aiohttp.ClientSession() as turn_sess:
                turn_seq = CallIdSequence(default_actor_name="agent-e2e0002")
                with turn_seq.turn_context("sess-e2e0002", actor_name="agent-e2e0002"):
                    st1, rh1, rb1, meta1 = await aiohttp_post_with_cpo_retry(
                        turn_sess,
                        f"{cpo_url}/v1/chat/completions",
                        json_body={
                            "model": "Qwen/Qwen3-32B",
                            "messages": [{"role": "user", "content": "Run benchmark"}],
                        },
                        config=turn_retry_cfg,
                        sequence=turn_seq,
                    )
                    assert st1 == 200
                    assert meta1["agent_call_id"] == "sess-e2e0002:1:1"
                    assert meta1["attempts"] == 3
                    assert meta1["replay_hit"] is True
                    assert rh1.get(HEADER_CPO_REPLAY_HIT) == "true"
                    first_payload = json.loads(rb1)
                    assert first_payload["choices"][0]["finish_reason"] == "tool_calls"

                    st2, _, rb2, meta2 = await aiohttp_post_with_cpo_retry(
                        turn_sess,
                        f"{cpo_url}/v1/chat/completions",
                        json_body={
                            "model": "Qwen/Qwen3-32B",
                            "messages": [
                                {"role": "user", "content": "Run benchmark"},
                                first_payload["choices"][0]["message"],
                                {"role": "tool", "tool_call_id": "tc-1", "content": "ok"},
                            ],
                        },
                        config=turn_retry_cfg,
                        sequence=turn_seq,
                    )
                    assert st2 == 200
                    assert meta2["agent_call_id"] == "sess-e2e0002:1:2"
                    assert meta2["attempts"] == 1
                    final_payload = json.loads(rb2)
                    assert (
                        final_payload["choices"][0]["message"]["content"]
                        == "Benchmark completed after mid-LLM suspend replay."
                    )

        e2e_calls = [c for c in observed_calls if c["session_id"] == "sess-e2e0002"]
        assert [c["call_id"] for c in e2e_calls] == [
            "sess-e2e0002:1:1",
            "sess-e2e0002:1:1",
            "sess-e2e0002:1:1",
            "sess-e2e0002:1:2",
        ]
        assert all(c["actor_name"] == "agent-e2e0002" for c in e2e_calls)

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 6. Regression tests: deadline expiry unclosed 503 + ServerTimeoutError fail-hard
# ---------------------------------------------------------------------------


class _ClosableSyncStream(httpx.SyncByteStream):
    """Streaming body that raises httpx.StreamClosed if closed before reading."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self.closed = False

    def __iter__(self):
        if self.closed:
            raise httpx.StreamClosed()
        yield self._payload

    def close(self) -> None:
        self.closed = True


class _ClosableAsyncStream(httpx.AsyncByteStream):
    """Async streaming body that raises httpx.StreamClosed if closed before reading."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self.closed = False

    async def __aiter__(self):
        if self.closed:
            raise httpx.StreamClosed()
        yield self._payload

    async def aclose(self) -> None:
        self.closed = True


def test_deadline_expiry_returns_readable_unclosed_503_response() -> None:
    payload = b'{"status":"suspended","reason":"deadline"}'

    # 1. Sync CPORetryTransport: deadline expires after attempt 1 -> unclosed readable 503.
    sync_calls = 0
    sync_clock = iter([100.0, 105.0])  # deadline=101.0, check=105.0 -> remaining <= 0

    def sync_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal sync_calls
        sync_calls += 1
        return httpx.Response(
            503,
            headers={HEADER_CPO_SUSPENDED: "true"},
            stream=_ClosableSyncStream(payload),
        )

    cfg = CPORetryConfig(
        max_retries=5,
        initial_backoff_seconds=0.01,
        max_backoff_seconds=0.05,
        max_total_wait_seconds=1.0,
    )
    transport = CPORetryTransport(
        httpx.MockTransport(sync_handler),
        config=cfg,
        sequence=CallIdSequence(default_actor_name="agent-dl-sync"),
        sleep_fn=lambda _s: None,
        monotonic_fn=lambda: next(sync_clock),
    )
    req = httpx.Request(
        "POST",
        "http://cpo.local:8085/v1/chat/completions",
        json={"model": "Qwen/Qwen3-32B", "messages": [{"role": "user", "content": "hi"}]},
    )
    resp = transport.handle_request(req)
    assert resp.status_code == 503
    assert resp.is_closed is False
    assert resp.read() == payload
    assert sync_calls == 1

    # 2. Async AsyncCPORetryTransport: deadline expires after attempt 1 -> unclosed readable 503.
    async def _run_async_transport() -> None:
        async_calls = 0
        async_clock = iter([200.0, 205.0])

        async def async_handler(_request: httpx.Request) -> httpx.Response:
            nonlocal async_calls
            async_calls += 1
            return httpx.Response(
                503,
                headers={HEADER_CPO_SUSPENDED: "true"},
                stream=_ClosableAsyncStream(payload),
            )

        async def _no_sleep(_sec: float) -> None:
            return None

        atransport = AsyncCPORetryTransport(
            httpx.MockTransport(async_handler),
            config=cfg,
            sequence=CallIdSequence(default_actor_name="agent-dl-async"),
            sleep_fn=_no_sleep,
            monotonic_fn=lambda: next(async_clock),
        )
        areq = httpx.Request(
            "POST",
            "http://cpo.local:8085/v1/chat/completions",
            json={"model": "Qwen/Qwen3-32B", "messages": [{"role": "user", "content": "hi"}]},
        )
        aresp = await atransport.handle_async_request(areq)
        assert aresp.status_code == 503
        assert aresp.is_closed is False
        assert await aresp.aread() == payload
        assert async_calls == 1

    asyncio.run(_run_async_transport())

    # 3. install_httpx_cpo_hook (both sync and async Client.send wrappers).
    orig_send = httpx.Client.send
    orig_async_send = httpx.AsyncClient.send
    try:
        hook_clock = iter([300.0, 305.0, 400.0, 405.0])
        hook_cfg = CPORetryConfig(
            actor_name="agent-dl-hook",
            model_base_url="http://cpo.local:8085",
            max_retries=5,
            initial_backoff_seconds=0.01,
            max_backoff_seconds=0.05,
            max_total_wait_seconds=1.0,
        )
        assert install_httpx_cpo_hook(
            hook_cfg,
            sequence=CallIdSequence(default_actor_name="agent-dl-hook"),
            monotonic_fn=lambda: next(hook_clock),
        ) is True

        with httpx.Client(
            transport=httpx.MockTransport(
                lambda _r: httpx.Response(
                    503,
                    headers={HEADER_CPO_SUSPENDED: "true"},
                    stream=_ClosableSyncStream(payload),
                )
            )
        ) as client:
            hresp = client.send(
                client.build_request(
                    "POST",
                    "http://cpo.local:8085/v1/chat/completions",
                    json={"model": "qwen", "messages": []},
                ),
                stream=True,
            )
            assert hresp.status_code == 503
            assert hresp.is_closed is False
            assert hresp.read() == payload

        async def _run_hook_async() -> None:
            async def _async_mock(_r: httpx.Request) -> httpx.Response:
                return httpx.Response(
                    503,
                    headers={HEADER_CPO_SUSPENDED: "true"},
                    stream=_ClosableAsyncStream(payload),
                )

            async with httpx.AsyncClient(
                transport=httpx.MockTransport(_async_mock)
            ) as aclient:
                ahresp = await aclient.send(
                    aclient.build_request(
                        "POST",
                        "http://cpo.local:8085/v1/chat/completions",
                        json={"model": "qwen", "messages": []},
                    ),
                    stream=True,
                )
                assert ahresp.status_code == 503
                assert ahresp.is_closed is False
                assert await ahresp.aread() == payload

        asyncio.run(_run_hook_async())
    finally:
        httpx.Client.send = orig_send  # type: ignore[assignment]
        httpx.AsyncClient.send = orig_async_send  # type: ignore[assignment]


def test_aiohttp_server_timeout_error_fails_hard() -> None:
    assert is_suspend_disconnect_error(aiohttp.ServerTimeoutError("read timeout")) is False
    assert is_suspend_disconnect_error(aiohttp.ServerDisconnectedError("eof")) is True

    calls = 0

    class _TimeoutSession:
        def post(self, *_args, **_kwargs):
            nonlocal calls
            calls += 1
            raise aiohttp.ServerTimeoutError("upstream timed out")

    async def _run() -> None:
        cfg = CPORetryConfig(
            actor_name="agent-timeout",
            max_retries=5,
            initial_backoff_seconds=0.0,
            max_backoff_seconds=0.0,
        )
        with pytest.raises(aiohttp.ServerTimeoutError):
            await aiohttp_post_with_cpo_retry(
                _TimeoutSession(),
                "http://cpo.local:8085/v1/chat/completions",
                json_body={"model": "Qwen/Qwen3-32B", "messages": []},
                config=cfg,
                sequence=CallIdSequence(default_actor_name="agent-timeout"),
            )

    asyncio.run(_run())
    assert calls == 1

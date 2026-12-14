"""Tests for headless OpenAI-compatible session-router."""

from __future__ import annotations

import asyncio
import json
import pathlib
import socket
import sys
from typing import Any

from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
import pytest

_ROUTER_DIR = pathlib.Path(__file__).resolve().parent
if str(_ROUTER_DIR) not in sys.path:
    sys.path.insert(0, str(_ROUTER_DIR))

import server as sr  # noqa: E402


class FakeSubstrateController(sr.SubstrateController):
    """In-memory controller recording lifecycle calls for deterministic tests."""

    def __init__(self, config: sr.RouterConfig, templates: list[str] | None = None) -> None:
        super().__init__(config)
        self.templates = list(templates if templates is not None else ["hermes-interactive", "opencode-interactive"])
        self.list_calls = 0
        self.created: list[tuple[str, str]] = []
        self.egress_applied: list[tuple[str, str]] = []
        self.suspended: list[str] = []

    async def list_actor_templates(self) -> list[str]:
        self.list_calls += 1
        return list(self.templates)

    async def create_actor(self, actor_name: str, *, actor_template: str) -> None:
        self.created.append((actor_name, actor_template))

    async def apply_egress_policy(self, actor_name: str, policy_path: str) -> None:
        if policy_path:
            self.egress_applied.append((actor_name, policy_path))

    async def suspend_actor(self, actor_name: str) -> None:
        self.suspended.append(actor_name)


def _make_mock_xplane_admin_app() -> tuple[web.Application, dict[str, Any]]:
    state: dict[str, Any] = {
        "config": {
            "actor_suspend_on_llm_wait": True,
            "kv_offload_on_tool_wait": True,
            "in_actor_replay": True,
            "prewarm_lead_ms": 400.0,
            "suspend_threshold_ms": 1000.0,
            "kv_offload_threshold_ms": 1500.0,
        },
        "metrics": {
            "direct_sync_requests": 10,
            "infer_requests_proxied": 0,
            "sync_requests_bridged": 0,
            "replay_hits": 4,
            "actor_suspends_triggered": 4,
            "actor_prewarms_triggered": 4,
            "kv_offloads_triggered": 3,
            "kv_prefetches_triggered": 3,
        },
    }

    async def handle_get_config(_req: web.Request) -> web.Response:
        return web.json_response(state["config"])

    async def handle_post_config(req: web.Request) -> web.Response:
        body = await req.json()
        if "plane_a_enabled" in body:
            state["config"]["actor_suspend_on_llm_wait"] = bool(body["plane_a_enabled"])
            state["config"]["plane_a_enabled"] = bool(body["plane_a_enabled"])
        if "plane_b_enabled" in body:
            state["config"]["kv_offload_on_tool_wait"] = bool(body["plane_b_enabled"])
            state["config"]["plane_b_enabled"] = bool(body["plane_b_enabled"])
        return web.json_response(state["config"])

    async def handle_metrics(_req: web.Request) -> web.Response:
        return web.json_response(state["metrics"])

    async def handle_events(req: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream; charset=utf-8"})
        await resp.prepare(req)
        await resp.write(b'id: 1\nevent: suspend\ndata: {"type":"suspend","plane":"plane_a"}\n\n')
        await resp.write_eof()
        return resp

    app = web.Application()
    app.router.add_get("/v1alpha/config", handle_get_config)
    app.router.add_post("/v1alpha/config", handle_post_config)
    app.router.add_get("/v1alpha/metrics", handle_metrics)
    app.router.add_get("/v1alpha/events", handle_events)
    return app, state


def test_models_endpoint_discovery_cache_allowlist_and_no_secret_leak() -> None:
    raw_kubectl = json.dumps(
        {
            "items": [
                {
                    "metadata": {"name": "hermes-interactive"},
                    "spec": {"containers": [{"env": [{"name": "API_KEY", "value": "SUPER-SECRET-TOKEN"}]}]},
                },
                {"metadata": {"name": "opencode-interactive"}},
                {"metadata": {"name": "INVALID_UPPER"}},
            ]
        }
    )
    parsed = sr.parse_actor_template_names(raw_kubectl)
    assert parsed == ["hermes-interactive", "opencode-interactive"]

    async def _run() -> None:
        now = [1000.0]
        cfg = sr.RouterConfig(
            atenet_addr="http://127.0.0.1:8087",
            actor_template="hermes-interactive",
            actor_templates=("hermes-interactive", "opencode-interactive"),
            hermes_api_key="test-key",
            cpo_admin_url="",
            template_cache_ttl_seconds=15.0,
        )
        ctrl = FakeSubstrateController(cfg, templates=["opencode-interactive", "hermes-interactive", "unlisted"])
        app = sr.create_app(cfg, controller=ctrl, clock=lambda: now[0], start_background_tasks=False)
        async with TestClient(TestServer(app)) as client:
            r1 = await client.get("/v1/models")
            assert r1.status == 200
            body1 = await r1.text()
            assert "SUPER-SECRET-TOKEN" not in body1
            data1 = json.loads(body1)
            assert data1["object"] == "list"
            assert [m["id"] for m in data1["data"]] == ["hermes-interactive", "opencode-interactive"]
            assert all(m["owned_by"] == "agent-substrate" for m in data1["data"])
            assert ctrl.list_calls == 1

            # Cached within 15s TTL
            now[0] += 10.0
            r2 = await client.get("/v1/models")
            assert r2.status == 200
            assert ctrl.list_calls == 1

            # Re-discovers after TTL expires
            now[0] += 10.0
            r3 = await client.get("/v1/models")
            assert r3.status == 200
            assert ctrl.list_calls == 2

    asyncio.run(_run())


def test_streaming_chat_completions_tool_progress_translation_and_actor_mapping() -> None:
    captured: list[dict[str, Any]] = []

    async def mock_actor_chat(req: web.Request) -> web.StreamResponse:
        body = await req.json()
        captured.append({"headers": dict(req.headers), "body": body})
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream; charset=utf-8"})
        await resp.prepare(req)
        frames = [
            'event: agent.tool.progress\ndata: {"tool":"terminal","label":"uname -a","status":"running"}\n\n',
            'event: agent.tool.progress\ndata: {"tool":"terminal","status":"completed","duration_ms":114.2}\n\n',
            'event: hermes.tool.progress\ndata: {"tool":"Read","label":"/workspace/main.go","status":"running"}\n\n',
            'event: hermes.tool.progress\ndata: {"tool":"Read","status":"error","duration_ms":22}\n\n',
            'data: {"id":"cmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"Qwen/Qwen3-32B","choices":[{"index":0,"delta":{"role":"assistant","content":"Linux 6.6"},"finish_reason":null}]}\n\n',
            'data: {"id":"cmpl-1","object":"chat.completion.chunk","created":1700000000,"model":"Qwen/Qwen3-32B","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n',
            'event: agent.turn.trace\ndata: {"turn_server_ms":210.5,"llm_call_count":2}\n\n',
            "data: [DONE]\n\n",
        ]
        for frame in frames:
            await resp.write(frame.encode("utf-8"))
        await resp.write_eof()
        return resp

    async def _run() -> None:
        actor_app = web.Application()
        actor_app.router.add_post("/v1/chat/completions", mock_actor_chat)
        async with TestServer(actor_app) as actor_srv:
            cfg = sr.RouterConfig(
                atenet_addr=str(actor_srv.make_url("")).rstrip("/"),
                atespace="agent-hermes-interactive",
                actor_template="hermes-interactive",
                egress_policy_path="/etc/session-router/egress-policy.yaml",
                hermes_api_key="secret-hermes-key",
                cpo_admin_url="",
            )
            ctrl = FakeSubstrateController(cfg, templates=["hermes-interactive"])
            app = sr.create_app(cfg, controller=ctrl, start_background_tasks=False)
            chat_id = "owui-chat-550e8400-e29b-41d4-a716-446655440000"
            expected_actor = sr.derive_actor_name(chat_id, "hermes-interactive")

            async with TestClient(TestServer(app)) as client:
                r = await client.post(
                    "/v1/chat/completions",
                    headers={"X-OpenWebUI-Chat-Id": chat_id},
                    json={
                        "model": "hermes-interactive",
                        "messages": [{"role": "user", "content": "Run uname -a"}],
                        "stream": True,
                    },
                )
                assert r.status == 200
                assert "text/event-stream" in r.headers.get("Content-Type", "")
                text = await r.text()

                # Internal trace dropped cleanly; [DONE] forwarded
                assert "agent.turn.trace" not in text
                assert "turn_server_ms" not in text
                assert text.strip().endswith("data: [DONE]")

                # Parse emitted chunks and verify Markdown tool progress + assistant reply
                chunks = [
                    json.loads(line[6:])
                    for line in text.splitlines()
                    if line.startswith("data: ") and line != "data: [DONE]"
                ]
                combined = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
                assert "> *Running tool `terminal`: `uname -a`...*" in combined
                assert "> *Tool `terminal` completed (114 ms)*" in combined
                assert "> *Running tool `Read`: `/workspace/main.go`...*" in combined
                assert "> *Tool `Read` failed (22 ms)*" in combined
                assert "Linux 6.6" in combined

                # Verify actor creation, egress policy, and mTLS routing headers
                assert ctrl.created == [(expected_actor, "hermes-interactive")]
                assert ctrl.egress_applied == [(expected_actor, "/etc/session-router/egress-policy.yaml")]
                assert len(captured) == 1
                hdrs = captured[0]["headers"]
                assert hdrs["ate-target-actor"] == f"agent-hermes-interactive/{expected_actor}"
                assert hdrs["X-Session-Id"] == chat_id
                assert hdrs["x-llm-d-inference-objective"] == "premium-traffic"
                assert hdrs["Authorization"] == "Bearer secret-hermes-key"
                assert captured[0]["body"]["model"] == "Qwen/Qwen3-32B"

                # Second turn for same chat_id reuses existing actor without recreating
                r2 = await client.post(
                    "/v1/chat/completions",
                    headers={"X-OpenWebUI-Chat-Id": chat_id},
                    json={
                        "model": "hermes-interactive",
                        "messages": [{"role": "user", "content": "Follow up"}],
                        "stream": True,
                    },
                )
                assert r2.status == 200
                await r2.text()
                assert len(ctrl.created) == 1

    asyncio.run(_run())


def test_non_streaming_chat_and_504_503_wake_retries() -> None:
    attempts = [0]

    async def flaky_actor(req: web.Request) -> web.Response:
        attempts[0] += 1
        if attempts[0] == 1:
            return web.Response(status=504, text="")
        if attempts[0] == 2:
            return web.Response(status=503, text="waking")
        return web.json_response(
            {
                "id": "chatcmpl-ok",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "Qwen/Qwen3-32B",
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "awake!"}}],
            }
        )

    async def _run() -> None:
        actor_app = web.Application()
        actor_app.router.add_post("/v1/chat/completions", flaky_actor)
        async with TestServer(actor_app) as actor_srv:
            cfg = sr.RouterConfig(
                atenet_addr=str(actor_srv.make_url("")).rstrip("/"),
                actor_template="mock-actor-cpo",
                local_demo_mode=True,
                wake_retry_attempts=3,
                wake_retry_delay_seconds=0.0,
                cpo_admin_url="",
            )
            app = sr.create_app(cfg, start_background_tasks=False)
            async with TestClient(TestServer(app)) as client:
                r = await client.post(
                    "/v1/chat/completions",
                    headers={"X-Session-Id": "sess-wake01"},
                    json={"model": "mock-actor-cpo", "messages": [{"role": "user", "content": "hi"}], "stream": False},
                )
                assert r.status == 200
                data = await r.json()
                assert data["choices"][0]["message"]["content"] == "awake!"
                assert attempts[0] == 3

                # Reject invalid session header strictly at boundary
                bad = await client.post(
                    "/v1/chat/completions",
                    headers={"X-OpenWebUI-Chat-Id": "bad id with spaces;rm -rf"},
                    json={"model": "mock-actor-cpo", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert bad.status == 400

                # Reject unknown ActorTemplate
                bad_tpl = await client.post(
                    "/v1/chat/completions",
                    json={"model": "nonexistent-template", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert bad_tpl.status == 400

    asyncio.run(_run())


def test_idle_suspender_suspends_idle_running_actors_only() -> None:
    async def ok_actor(_req: web.Request) -> web.Response:
        return web.json_response(
            {"id": "c1", "object": "chat.completion", "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}]}
        )

    async def _run() -> None:
        now = [1000.0]
        actor_app = web.Application()
        actor_app.router.add_post("/v1/chat/completions", ok_actor)
        async with TestServer(actor_app) as actor_srv:
            cfg = sr.RouterConfig(
                atenet_addr=str(actor_srv.make_url("")).rstrip("/"),
                actor_template="hermes-interactive",
                hermes_api_key="k",
                egress_policy_path="",
                idle_timeout_seconds=60.0,
                cpo_admin_url="",
            )
            ctrl = FakeSubstrateController(cfg, templates=["hermes-interactive"])
            app = sr.create_app(cfg, controller=ctrl, clock=lambda: now[0], start_background_tasks=False)
            router = app[sr.ROUTER_KEY]
            async with TestClient(TestServer(app)) as client:
                r = await client.post(
                    "/v1/chat/completions",
                    headers={"X-OpenWebUI-Chat-Id": "chat-idle-test"},
                    json={"model": "hermes-interactive", "messages": [{"role": "user", "content": "ping"}]},
                )
                assert r.status == 200
                actor_name = sr.derive_actor_name("chat-idle-test", "hermes-interactive")
                assert router.actors[actor_name].state == "RUNNING"

                # Not idle yet at +30s
                now[0] += 30.0
                assert await router.idle_suspender.run_once() == []
                assert ctrl.suspended == []

                # Simulate inflight request at +70s -> must NOT suspend
                router.actors[actor_name].inflight = 1
                now[0] += 40.0
                assert await router.idle_suspender.run_once() == []

                # Once inflight returns to 0 -> suspends cleanly
                router.actors[actor_name].inflight = 0
                assert await router.idle_suspender.run_once() == [actor_name]
                assert ctrl.suspended == [actor_name]
                assert router.actors[actor_name].state == "SUSPENDED"

                # Already suspended -> no duplicate suspend call
                assert await router.idle_suspender.run_once() == []
                assert len(ctrl.suspended) == 1

    asyncio.run(_run())


def test_cpo_proxy_validation_and_sse_drop_safety() -> None:
    for bad_url in ("ftp://127.0.0.1:9090", "http://", "not-a-url", "javascript:alert(1)"):
        with pytest.raises(sr.RouterValidationError):
            sr.RouterConfig(cpo_admin_url=bad_url)

    async def _run() -> None:
        # 1. Happy path config/metrics/events
        cpo_app, _ = _make_mock_xplane_admin_app()
        async with TestServer(cpo_app) as cpo_srv:
            cfg = sr.RouterConfig(
                atenet_addr="http://127.0.0.1:8087",
                cpo_admin_url=str(cpo_srv.make_url("")).rstrip("/"),
                local_demo_mode=True,
            )
            app = sr.create_app(cfg, start_background_tasks=False)
            async with TestClient(TestServer(app)) as client:
                assert (await client.get("/healthz")).status == 200
                assert (await client.get("/readyz")).status == 200

                rc = await client.get("/api/cpo/config")
                assert rc.status == 200
                assert (await rc.json())["plane_a_enabled"] is True

                rp = await client.post("/api/cpo/config", json={"plane_a_enabled": False})
                assert rp.status == 200
                assert (await rp.json())["plane_a_enabled"] is False

                assert (await client.post("/api/cpo/config", json=["bad"])).status == 400

                rm = await client.get("/api/cpo/metrics")
                assert rm.status == 200
                m = await rm.json()
                assert m["total_llm_calls"] == 14
                assert m["actor_suspends"] == 4
                assert m["kv_offloads"] == 3
                assert m["kv_prewarms"] == 3

                re_sse = await client.get("/api/cpo/events")
                assert re_sse.status == 200
                assert "event: suspend" in await re_sse.text()

        # 2. Unconfigured CPO_ADMIN_URL -> 503
        cfg_empty = sr.RouterConfig(atenet_addr="http://127.0.0.1:8087", cpo_admin_url="", local_demo_mode=True)
        async with TestClient(TestServer(sr.create_app(cfg_empty, start_background_tasks=False))) as client:
            for p in ("/api/cpo/config", "/api/cpo/metrics", "/api/cpo/events"):
                assert (await client.get(p)).status == 503

        # 3. Upstream non-200 & mid-stream drop safety
        async def handle_500(_req: web.Request) -> web.Response:
            return web.Response(status=500, text="boom")

        async def handle_drop(req: web.Request) -> web.StreamResponse:
            resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream"})
            await resp.prepare(req)
            await resp.write(b'event: suspend\ndata: {"id":1}\n\n')
            if req.transport is not None:
                req.transport.close()
            return resp

        bad_app = web.Application()
        bad_app.router.add_get("/v1alpha/events", handle_500)
        async with TestServer(bad_app) as bad_srv:
            cfg_500 = sr.RouterConfig(
                atenet_addr="http://127.0.0.1:8087",
                cpo_admin_url=str(bad_srv.make_url("")).rstrip("/"),
                local_demo_mode=True,
            )
            async with TestClient(TestServer(sr.create_app(cfg_500, start_background_tasks=False))) as client:
                r = await client.get("/api/cpo/events")
                assert r.status == 502

        drop_app = web.Application()
        drop_app.router.add_get("/v1alpha/events", handle_drop)
        async with TestServer(drop_app) as drop_srv:
            cfg_drop = sr.RouterConfig(
                atenet_addr="http://127.0.0.1:8087",
                cpo_admin_url=str(drop_srv.make_url("")).rstrip("/"),
                local_demo_mode=True,
            )
            async with TestClient(TestServer(sr.create_app(cfg_drop, start_background_tasks=False))) as client:
                r = await client.get("/api/cpo/events")
                assert r.status == 200
                assert "event: suspend" in await r.text()

    asyncio.run(_run())


def test_unreachable_upstream_returns_502_and_releases_inflight() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        dead_port = sock.getsockname()[1]

    async def _run() -> None:
        cfg = sr.RouterConfig(
            atenet_addr=f"http://127.0.0.1:{dead_port}",
            actor_template="hermes-interactive",
            hermes_api_key="k",
            egress_policy_path="",
            wake_retry_attempts=1,
            cpo_admin_url="",
        )
        ctrl = FakeSubstrateController(cfg, templates=["hermes-interactive"])
        app = sr.create_app(cfg, controller=ctrl, start_background_tasks=False)
        router = app[sr.ROUTER_KEY]
        chat_id = "chat-unreachable-upstream"
        actor_name = sr.derive_actor_name(chat_id, "hermes-interactive")

        async with TestClient(TestServer(app)) as client:
            for wants_stream in (False, True):
                r = await client.post(
                    "/v1/chat/completions",
                    headers={"X-OpenWebUI-Chat-Id": chat_id},
                    json={
                        "model": "hermes-interactive",
                        "messages": [{"role": "user", "content": "ping"}],
                        "stream": wants_stream,
                    },
                )
                assert r.status == 502
                body = await r.json()
                assert "error" in body
                assert router.actors[actor_name].inflight == 0
                assert router.actors[actor_name].state == "SUSPENDED"

    asyncio.run(_run())


def test_mid_stream_upstream_drop_and_multiline_sse_data() -> None:
    async def dropping_sse_actor(req: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(status=200, headers={"Content-Type": "text/event-stream; charset=utf-8"})
        await resp.prepare(req)
        await resp.write(
            b"data: line-one\ndata: line-two\n\n"
            b'data: {"id":"cmpl-drop","object":"chat.completion.chunk","created":1700000000,'
            b'"model":"Qwen/Qwen3-32B","choices":[{"index":0,"delta":{"content":"partial"},"finish_reason":null}]}\n\n'
        )
        if req.transport is not None:
            req.transport.close()
        return resp

    async def dropping_json_actor(req: web.Request) -> web.StreamResponse:
        resp = web.StreamResponse(status=200, headers={"Content-Type": "application/json"})
        await resp.prepare(req)
        await resp.write(b'{"choices":[{"message":{"content":"half')
        if req.transport is not None:
            req.transport.close()
        return resp

    async def _run() -> None:
        # 1. Upstream SSE drop mid-stream + multi-line SSE data framing
        sse_app = web.Application()
        sse_app.router.add_post("/v1/chat/completions", dropping_sse_actor)
        async with TestServer(sse_app) as actor_srv:
            cfg = sr.RouterConfig(
                atenet_addr=str(actor_srv.make_url("")).rstrip("/"),
                actor_template="hermes-interactive",
                hermes_api_key="k",
                egress_policy_path="",
                cpo_admin_url="",
            )
            ctrl = FakeSubstrateController(cfg, templates=["hermes-interactive"])
            app = sr.create_app(cfg, controller=ctrl, start_background_tasks=False)
            router = app[sr.ROUTER_KEY]
            chat_id = "chat-midstream-drop"
            actor_name = sr.derive_actor_name(chat_id, "hermes-interactive")

            async with TestClient(TestServer(app)) as client:
                r = await asyncio.wait_for(
                    client.post(
                        "/v1/chat/completions",
                        headers={"X-OpenWebUI-Chat-Id": chat_id},
                        json={
                            "model": "hermes-interactive",
                            "messages": [{"role": "user", "content": "stream please"}],
                            "stream": True,
                        },
                    ),
                    timeout=5.0,
                )
                assert r.status == 200
                text = await asyncio.wait_for(r.text(), timeout=5.0)
                assert "data: line-one\ndata: line-two\n\n" in text
                assert "partial" in text
                assert router.actors[actor_name].inflight == 0
                assert router.actors[actor_name].state == "RUNNING"

        # 2. Upstream non-SSE JSON fallback drop mid-body when client wants stream=True
        json_app = web.Application()
        json_app.router.add_post("/v1/chat/completions", dropping_json_actor)
        async with TestServer(json_app) as actor_srv:
            cfg = sr.RouterConfig(
                atenet_addr=str(actor_srv.make_url("")).rstrip("/"),
                actor_template="hermes-interactive",
                hermes_api_key="k",
                egress_policy_path="",
                cpo_admin_url="",
            )
            ctrl = FakeSubstrateController(cfg, templates=["hermes-interactive"])
            app = sr.create_app(cfg, controller=ctrl, start_background_tasks=False)
            router = app[sr.ROUTER_KEY]
            chat_id = "chat-midstream-json-drop"
            actor_name = sr.derive_actor_name(chat_id, "hermes-interactive")

            async with TestClient(TestServer(app)) as client:
                r = await asyncio.wait_for(
                    client.post(
                        "/v1/chat/completions",
                        headers={"X-OpenWebUI-Chat-Id": chat_id},
                        json={
                            "model": "hermes-interactive",
                            "messages": [{"role": "user", "content": "stream fallback"}],
                            "stream": True,
                        },
                    ),
                    timeout=5.0,
                )
                assert r.status == 200
                await asyncio.wait_for(r.text(), timeout=5.0)
                assert router.actors[actor_name].inflight == 0

    asyncio.run(_run())


def test_substrate_controller_uses_token_file_and_validates_args(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token_file = tmp_path / "ate-token"
    token_secret = "super-secret-sa-jwt-do-not-pass-on-cmdline"
    token_file.write_text(token_secret + "\n", encoding="utf-8")

    policy_file = tmp_path / "egress-policy.yaml"
    policy_file.write_text("rules: []\n", encoding="utf-8")

    captured_argvs: list[tuple[str, ...]] = []

    class _FakeProc:
        returncode = 0

        async def communicate(self) -> tuple[bytes, bytes]:
            return (b"ok\n", b"")

        def kill(self) -> None:
            pass

        async def wait(self) -> int:
            return 0

    async def fake_exec(*args: str, **_kwargs: Any) -> _FakeProc:
        captured_argvs.append(args)
        return _FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    cfg = sr.RouterConfig(
        atenet_addr="http://127.0.0.1:8087",
        atespace="agent-hermes-interactive",
        actor_template="hermes-interactive",
        ate_api_endpoint="https://api.ate-system.svc:443",
        ate_token_file=str(token_file),
        cpo_admin_url="",
    )
    ctrl = sr.SubstrateController(cfg)

    async def _run() -> None:
        await ctrl.create_actor("agent-01234567", actor_template="hermes-interactive")
        await ctrl.apply_egress_policy("agent-01234567", str(policy_file))

        assert len(captured_argvs) == 2
        for argv in captured_argvs:
            assert "--token" not in argv
            assert token_secret not in argv
            idx = argv.index("--token-file")
            assert argv[idx + 1] == str(token_file)
            ep_idx = argv.index("--endpoint")
            assert argv[ep_idx + 1] == "https://api.ate-system.svc:443"

        with pytest.raises(sr.RouterValidationError):
            await ctrl.create_actor("agent-01234567", actor_template="--bad-template")
        with pytest.raises(sr.RouterValidationError):
            await ctrl.apply_egress_policy("../escape", str(policy_file))

    asyncio.run(_run())

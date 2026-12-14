#!/usr/bin/env python3
"""100% Real, Zero-Mock Live GKE Fixed-Capacity Concurrent-Session Benchmark.

Runs inside `bench-driver` in namespace/atespace `xplane-bench` on GKE
(e.g., `gke_<your-gcp-project>_europe-west4-a_llmd-substrate-poc`). Every single turn
exercises the live production data and control planes:

  bench-driver -> atenet-router (SPIFFE mTLS)
               -> real ateworker-gvisor actor on fixed 4-slot xplane-bench-pool
               -> real xplane (:8085 data / :9090 admin, direct-sync + replay)
               -> real router-predictor-proxy (:8086, TraceLab predictor + KV gating/prewarm)
               -> real agent-substrate-epp
               -> real 2x gpu-vllm-decode (8x A100, Qwen/Qwen3-32B, vLLM v0.31.0 OffloadingConnector)

Sweeps concurrency N in {4, 8, 12} across 4 live-toggled arms:
  1. baseline             (plane_a=false, plane_b=false)
  2. plane_a_actor_only   (plane_a=true,  plane_b=false)
  3. plane_b_kv_only      (plane_a=false, plane_b=true)
  4. combined_cross_plane (plane_a=true,  plane_b=true)
"""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import math
import os
import random
import re
import ssl
import statistics
import sys
import time
from typing import Any
import uuid

import aiohttp


ATESPACE = os.environ.get("ATESPACE", "xplane-bench")
ACTOR_TEMPLATE = os.environ.get("ACTOR_TEMPLATE", "xplane-bench-actor")
ATENET_URL = os.environ.get("ATENET_URL", "https://atenet-router.ate-system.svc:443")
XPLANE_ADMIN_URL = os.environ.get(
    "XPLANE_ADMIN_URL", "http://xplane.xplane-bench.svc.cluster.local:9090"
)
PROXY_URL = os.environ.get(
    "ROUTER_PROXY_URL",
    "http://router-predictor-proxy.xplane-bench.svc.cluster.local:8086",
)
ATE_API_ENDPOINT = os.environ.get("ATE_API_ENDPOINT", "api.ate-system.svc:443")
ATE_TOKEN_FILE = os.environ.get("ATE_TOKEN_FILE", "/var/run/ate/token")
KUBECTL_ATE_BIN = os.environ.get("KUBECTL_ATE_BIN", "/tmp/kubectl-ate")
EGRESS_POLICY_PATH = os.environ.get("EGRESS_POLICY_PATH", "/etc/egress/egress-policy.yaml")
ROUTER_CERT_DIR = os.environ.get("ROUTER_CERT_DIR", "/run/router-client")
MODEL_NAME = os.environ.get("MODEL_NAME", "Qwen/Qwen3-32B")

DEFAULT_VLLM_IPS = [
    ip.strip()
    for ip in os.environ.get("VLLM_POD_IPS", "10.76.0.6,10.76.3.6").split(",")
    if ip.strip()
]

ARMS: dict[str, dict[str, Any]] = {
    "baseline": {
        "short": "base",
        "label": "Baseline (No Plane A / No Plane B)",
        "plane_a": False,
        "plane_b": False,
        "xplane_config": {
            "plane_a_enabled": False,
            "actor_suspend_on_llm_wait": False,
            "frame1_tool_prewarm": False,
            "in_actor_replay": False,
            "session_idle_sleep": False,
            "plane_b_enabled": False,
            "kv_offload_on_tool_wait": False,
            "session_invoke_kv_prewarm": False,
        },
        "proxy_config": {"kv_offload_enabled": False},
    },
    "plane_a_actor_only": {
        "short": "pa",
        "label": "Plane A Only (Mid-LLM Actor Suspend)",
        "plane_a": True,
        "plane_b": False,
        "xplane_config": {
            "plane_a_enabled": True,
            "actor_suspend_on_llm_wait": True,
            "frame1_tool_prewarm": True,
            "in_actor_replay": True,
            "session_idle_sleep": True,
            "plane_b_enabled": False,
            "kv_offload_on_tool_wait": False,
            "session_invoke_kv_prewarm": False,
            "suspend_threshold_ms": 500,
            "prewarm_lead_ms": 400,
        },
        "proxy_config": {"kv_offload_enabled": False},
    },
    "plane_b_kv_only": {
        "short": "pb",
        "label": "Plane B Only (Proactive KV Offload/Prewarm)",
        "plane_a": False,
        "plane_b": True,
        "xplane_config": {
            "plane_a_enabled": False,
            "actor_suspend_on_llm_wait": False,
            "frame1_tool_prewarm": False,
            "in_actor_replay": False,
            "session_idle_sleep": False,
            "plane_b_enabled": True,
            "kv_offload_on_tool_wait": True,
            "session_invoke_kv_prewarm": True,
            "kv_offload_threshold_ms": 1500,
            "kv_prefetch_watchdog_wait_ms": 4000,
        },
        "proxy_config": {"kv_offload_enabled": True},
    },
    "combined_cross_plane": {
        "short": "comb",
        "label": "Combined Cross-Plane (Plane A + Plane B)",
        "plane_a": True,
        "plane_b": True,
        "xplane_config": {
            "plane_a_enabled": True,
            "actor_suspend_on_llm_wait": True,
            "frame1_tool_prewarm": True,
            "in_actor_replay": True,
            "session_idle_sleep": True,
            "plane_b_enabled": True,
            "kv_offload_on_tool_wait": True,
            "session_invoke_kv_prewarm": True,
            "suspend_threshold_ms": 500,
            "prewarm_lead_ms": 400,
            "kv_offload_threshold_ms": 1500,
            "kv_prefetch_watchdog_wait_ms": 4000,
        },
        "proxy_config": {"kv_offload_enabled": True},
    },
}


def make_ssl_context() -> ssl.SSLContext:
    ca_path = os.path.join(ROUTER_CERT_DIR, "router-ca.pem")
    bundle_path = os.path.join(ROUTER_CERT_DIR, "credential-bundle.pem")
    if not os.path.isfile(ca_path) or not os.path.isfile(bundle_path):
        raise FileNotFoundError(
            f"Missing SPIFFE mTLS cert bundle in {ROUTER_CERT_DIR}: {ca_path}, {bundle_path}"
        )
    ctx = ssl.create_default_context(cafile=ca_path)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(certfile=bundle_path)
    return ctx


async def run_kate(*args: str, timeout_s: float = 30.0) -> tuple[int, str, str]:
    proc = await asyncio.create_subprocess_exec(
        KUBECTL_ATE_BIN,
        "--endpoint",
        ATE_API_ENDPOINT,
        "--token-file",
        ATE_TOKEN_FILE,
        *args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout_s)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        return 124, "", f"kubectl-ate timed out after {timeout_s}s: {args}"
    return proc.returncode, out.decode("utf-8", errors="replace"), err.decode("utf-8", errors="replace")


async def list_actor_states(prefix: str | None = None) -> dict[str, int]:
    rc, out, _ = await run_kate("get", "actors", "-a", ATESPACE, "-o", "json", timeout_s=15.0)
    if rc != 0 or not out.strip():
        return {}
    try:
        data = json.loads(out)
    except ValueError:
        return {}
    counts: Counter[str] = Counter()
    for actor in data.get("actors") or []:
        name = (actor.get("metadata") or {}).get("name") or actor.get("name") or ""
        if prefix and not name.startswith(prefix):
            continue
        state = (actor.get("status") or {}).get("state") or actor.get("state") or "UNKNOWN"
        counts[state] += 1
    return dict(counts)


async def list_all_actor_names() -> list[str]:
    rc, out, _ = await run_kate("get", "actors", "-a", ATESPACE, "-o", "json", timeout_s=15.0)
    if rc != 0 or not out.strip():
        return []
    try:
        data = json.loads(out)
    except ValueError:
        return []
    names = []
    for actor in data.get("actors") or []:
        name = (actor.get("metadata") or {}).get("name") or actor.get("name") or ""
        if name:
            names.append(name)
    return names


async def create_actors_parallel(actors: list[str]) -> None:
    sem = asyncio.Semaphore(8)

    async def _setup_one(name: str) -> None:
        async with sem:
            rc, out, err = await run_kate(
                "create", "actor", "-a", ATESPACE, "--template", ACTOR_TEMPLATE, name,
                timeout_s=30.0,
            )
            if rc != 0 and "already exists" not in (out + err).lower():
                raise RuntimeError(f"create actor {name} failed (rc={rc}): {err or out}")
            rc2, out2, err2 = await run_kate(
                "create", "egress-policy", name, "-a", ATESPACE, "-f", EGRESS_POLICY_PATH,
                timeout_s=30.0,
            )
            if rc2 != 0 and "already exists" not in (out2 + err2).lower():
                raise RuntimeError(f"create egress-policy {name} failed (rc={rc2}): {err2 or out2}")

    await asyncio.gather(*(_setup_one(a) for a in actors))


async def delete_actors_parallel(actors: list[str]) -> list[str]:
    sem = asyncio.Semaphore(8)
    errors: list[str] = []

    async def _del_one(name: str) -> None:
        async with sem:
            rc, out, err = await run_kate("delete", "actor", "-a", ATESPACE, name, timeout_s=30.0)
            if rc != 0 and "not found" not in (out + err).lower():
                errors.append(f"{name}: rc={rc} {err.strip() or out.strip()}")

    await asyncio.gather(*(_del_one(a) for a in actors))
    return errors


async def suspend_actor_best_effort(name: str) -> None:
    await run_kate("suspend", "actor", "-a", ATESPACE, name, timeout_s=15.0)


_BUCKET_LE_RE = re.compile(r'le="([^"]+)"')


@dataclass
class VLLMSnapshot:
    prompt_tokens: float = 0.0
    generation_tokens: float = 0.0
    prefix_queries: float = 0.0
    prefix_hits: float = 0.0
    kv_cache_usage_max: float = 0.0
    kv_offload_g2c_bytes: float = 0.0
    kv_offload_c2g_bytes: float = 0.0
    ttft_sum: float = 0.0
    ttft_count: float = 0.0
    ttft_buckets: dict[str, float] = field(default_factory=dict)


async def scrape_vllm(sess: aiohttp.ClientSession, vllm_ips: list[str]) -> VLLMSnapshot:
    snap = VLLMSnapshot()
    for ip in vllm_ips:
        async with sess.get(
            f"http://{ip}:8000/metrics", timeout=aiohttp.ClientTimeout(total=10)
        ) as resp:
            if resp.status != 200:
                raise RuntimeError(f"vLLM scrape {ip}:8000/metrics returned HTTP {resp.status}")
            text = await resp.text()
        for line in text.splitlines():
            if not line or line.startswith("#"):
                continue
            try:
                metric_part, val_str = line.rsplit(" ", 1)
                val = float(val_str)
            except ValueError:
                continue
            if metric_part.startswith("vllm:prompt_tokens_total"):
                snap.prompt_tokens += val
            elif metric_part.startswith("vllm:generation_tokens_total"):
                snap.generation_tokens += val
            elif metric_part.startswith("vllm:prefix_cache_queries_total"):
                snap.prefix_queries += val
            elif metric_part.startswith("vllm:prefix_cache_hits_total"):
                snap.prefix_hits += val
            elif metric_part.startswith("vllm:kv_cache_usage_perc"):
                if val > snap.kv_cache_usage_max:
                    snap.kv_cache_usage_max = val
            elif metric_part.startswith("vllm:kv_offload_total_bytes_total"):
                if 'transfer_type="GPU_to_CPU"' in metric_part:
                    snap.kv_offload_g2c_bytes += val
                elif 'transfer_type="CPU_to_GPU"' in metric_part:
                    snap.kv_offload_c2g_bytes += val
            elif metric_part.startswith("vllm:time_to_first_token_seconds_sum"):
                snap.ttft_sum += val
            elif metric_part.startswith("vllm:time_to_first_token_seconds_count"):
                snap.ttft_count += val
            elif metric_part.startswith("vllm:time_to_first_token_seconds_bucket"):
                m = _BUCKET_LE_RE.search(metric_part)
                if m:
                    le = m.group(1)
                    snap.ttft_buckets[le] = snap.ttft_buckets.get(le, 0.0) + val
    return snap


def histogram_quantile_ms(
    buckets_before: dict[str, float], buckets_after: dict[str, float], q: float
) -> float | None:
    deltas: list[tuple[float, float]] = []
    total = 0.0
    for le_str, after_v in buckets_after.items():
        diff = max(0.0, after_v - buckets_before.get(le_str, 0.0))
        if le_str == "+Inf":
            total = diff
        else:
            deltas.append((float(le_str), diff))
    if total <= 0.0 or not deltas:
        return None
    deltas.sort(key=lambda x: x[0])
    target = q * total
    prev_bound = 0.0
    prev_count = 0.0
    for bound, cum_count in deltas:
        if cum_count >= target:
            bucket_span = cum_count - prev_count
            if bucket_span <= 0:
                return round(bound * 1000.0, 2)
            frac = (target - prev_count) / bucket_span
            est_sec = prev_bound + frac * (bound - prev_bound)
            return round(est_sec * 1000.0, 2)
        prev_bound = bound
        prev_count = cum_count
    return round(deltas[-1][0] * 1000.0, 2)


def percentile_ms(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * (pct / 100.0)
    lo = math.floor(k)
    hi = math.ceil(k)
    if lo == hi:
        return round(s[int(k)], 2)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 2)


def build_session_context(session_seed: str, num_modules: int = 135) -> str:
    """Build a unique ~10k-token repository context per session so sessions
    never accidentally share prefix cache with each other, while turns 1..3 of
    the SAME session cleanly reuse and grow that session's KV prefix."""
    lines = [
        f"# Service Repository Snapshot for session {session_seed}",
        f"# Region: europe-west4-a | Build: {session_seed}-rel",
        "",
    ]
    for i in range(num_modules):
        lines.append(
            f"class PipelineStage_{session_seed}_{i:03d}:\n"
            f"    STAGE_ID = '{session_seed}-stage-{i:03d}'\n"
            f"    WEIGHTS = ({(i * 17 + 3) % 97}, {(i * 31 + 7) % 89}, {(i * 43 + 11) % 83})\n"
            f"    def evaluate(self, payload: dict, shard: int) -> int:\n"
            f"        acc = (shard * {i + 11} + len(payload)) % 1000033\n"
            f"        return (acc ^ {(i * 2654435761) & 0xFFFF}) + self.WEIGHTS[0]\n"
        )
    return "\n".join(lines)


class XPlaneEventBroker:
    """Single shared SSE listener on xplane /v1alpha/events routing wakeup
    signals (prewarm, prewarm_error, replay_hit) to waiting session coroutines."""

    def __init__(self, sess: aiohttp.ClientSession, admin_url: str) -> None:
        self._sess = sess
        self._url = f"{admin_url}/v1alpha/events"
        self._queues: dict[str, asyncio.Queue[dict[str, Any]]] = {}
        self._task: asyncio.Task[None] | None = None

    def register(self, session_id: str) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._queues[session_id] = q
        return q

    def unregister(self, session_id: str) -> None:
        self._queues.pop(session_id, None)

    def start(self) -> None:
        self._task = asyncio.create_task(self._run(), name="xplane-sse-broker")

    async def stop(self) -> None:
        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass

    async def _run(self) -> None:
        while True:
            try:
                async with self._sess.get(
                    self._url, timeout=aiohttp.ClientTimeout(total=None, sock_read=120)
                ) as resp:
                    async for raw in resp.content:
                        line = raw.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data: "):
                            continue
                        try:
                            ev = json.loads(line[6:])
                        except ValueError:
                            continue
                        sid = ev.get("session_id")
                        if sid and sid in self._queues:
                            self._queues[sid].put_nowait(ev)
            except asyncio.CancelledError:
                raise
            except Exception:
                await asyncio.sleep(0.5)


async def execute_turn(
    *,
    sess: aiohttp.ClientSession,
    ssl_ctx: ssl.SSLContext,
    actor_name: str,
    session_id: str,
    turn_idx: int,
    messages: list[dict[str, Any]],
    plane_a_enabled: bool,
    event_q: asyncio.Queue[dict[str, Any]],
    admission_timeout_s: float,
    turn_timeout_s: float,
) -> tuple[bool, dict[str, Any] | None, float, str]:
    """Run one complete real multi-step coding/tool-use turn on an actor."""
    turn_id = f"{session_id}-t{turn_idx}-{uuid.uuid4().hex[:6]}"
    body = {
        "model": MODEL_NAME,
        "max_tokens": 512,
        "stream": False,
        "messages": messages,
    }
    headers = {
        "Content-Type": "application/json",
        "ate-target-actor": f"{ATESPACE}/{actor_name}",
        "X-Session-Id": session_id,
        "X-Actor-Name": actor_name,
        "X-Turn-Id": turn_id,
        "x-llm-d-inference-objective": "premium-traffic",
    }

    # Drain any stale SSE events from prior turns
    while not event_q.empty():
        try:
            event_q.get_nowait()
        except asyncio.QueueEmpty:
            break

    t0 = time.monotonic()
    admit_deadline = t0 + admission_timeout_s
    turn_deadline = t0 + turn_timeout_s
    turn_started = False

    async def wait_for_resume_signal(max_wait_s: float = 14.0) -> str:
        """Wait for xplane to emit prewarm/replay_hit or prewarm_error so we
        never prematurely wake an actor that xplane suspended mid-LLM call."""
        end = min(time.monotonic() + max_wait_s, turn_deadline)
        while True:
            rem = end - time.monotonic()
            if rem <= 0:
                return "timeout"
            try:
                ev = await asyncio.wait_for(event_q.get(), timeout=rem)
            except asyncio.TimeoutError:
                return "timeout"
            et = str(ev.get("type") or "")
            if et in ("prewarm", "replay_hit"):
                await asyncio.sleep(0.25)
                return et
            if et == "prewarm_error":
                # All 4 pool slots were busy when LLM completed; backoff briefly
                # and let atenet-router schedule us onto the next freed slot.
                await asyncio.sleep(random.uniform(1.0, 2.0))
                return et

    while time.monotonic() < turn_deadline:
        rem = turn_deadline - time.monotonic()
        req_timeout = aiohttp.ClientTimeout(total=min(90.0, max(5.0, rem)))
        try:
            if not turn_started:
                cm = sess.post(
                    f"{ATENET_URL}/v1/chat/completions",
                    json=body,
                    headers=headers,
                    ssl=ssl_ctx,
                    timeout=req_timeout,
                )
            else:
                cm = sess.get(
                    f"{ATENET_URL}/v1/turns/{turn_id}?wait=true",
                    headers=headers,
                    ssl=ssl_ctx,
                    timeout=req_timeout,
                )
            async with cm as resp:
                txt = await resp.text()
                if resp.status == 200:
                    elapsed_ms = round((time.monotonic() - t0) * 1000.0, 2)
                    return True, json.loads(txt), elapsed_ms, "ok"

                low = txt.lower()
                if resp.status == 503 and "no worker has room" in low:
                    if not turn_started and time.monotonic() >= admit_deadline:
                        return (
                            False,
                            None,
                            round((time.monotonic() - t0) * 1000.0, 2),
                            "no_worker_room_503",
                        )
                    await asyncio.sleep(random.uniform(0.6, 1.4))
                    continue

                if resp.status in (502, 503, 504):
                    # In Plane A, SuspendActor disconnects the inbound socket and
                    # Envoy emits HTTP 503 connection termination!
                    if plane_a_enabled and (
                        "connection termination" in low
                        or "reset before headers" in low
                        or "disconnect" in low
                        or resp.status in (502, 503, 504)
                    ):
                        turn_started = True
                        await wait_for_resume_signal(15.0)
                        continue
                    if not turn_started and time.monotonic() >= admit_deadline:
                        return (
                            False,
                            None,
                            round((time.monotonic() - t0) * 1000.0, 2),
                            f"http_{resp.status}",
                        )
                    await asyncio.sleep(random.uniform(0.8, 1.5))
                    continue

                if resp.status == 404 and turn_started:
                    # Initial POST disconnected before actor registered turn_id
                    turn_started = False
                    await asyncio.sleep(0.3)
                    continue

                return (
                    False,
                    None,
                    round((time.monotonic() - t0) * 1000.0, 2),
                    f"http_{resp.status}:{txt[:120]}",
                )
        except (aiohttp.ClientError, asyncio.TimeoutError, ConnectionError) as exc:
            if plane_a_enabled:
                turn_started = True
                await wait_for_resume_signal(15.0)
                continue
            if not turn_started and time.monotonic() >= admit_deadline:
                return (
                    False,
                    None,
                    round((time.monotonic() - t0) * 1000.0, 2),
                    f"client_err:{type(exc).__name__}",
                )
            await asyncio.sleep(random.uniform(0.8, 1.5))

    return (
        False,
        None,
        round((time.monotonic() - t0) * 1000.0, 2),
        "turn_timeout" if turn_started else "admission_timeout",
    )


async def run_session(
    *,
    sess: aiohttp.ClientSession,
    ssl_ctx: ssl.SSLContext,
    broker: XPlaneEventBroker,
    arm_key: str,
    concurrency: int,
    idx: int,
    actor_name: str,
    num_turns: int,
    tool_sleep_s: float,
    launch_stagger_s: float,
    admission_timeout_s: float,
    turn_timeout_s: float,
    plane_a_enabled: bool,
) -> dict[str, Any]:
    uid = f"{ARMS[arm_key]['short']}{concurrency}s{idx}_{uuid.uuid4().hex[:6]}"
    session_id = f"sess-{uid}"
    event_q = broker.register(session_id)
    context_doc = build_session_context(uid, num_modules=135)

    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "/no_think\n"
                "You are an automated systems engineer working in /workspace. "
                "When asked to run a Bash command, call the Bash tool immediately with the exact command. "
                "After receiving the tool output, write a concise 3-sentence technical verification summary "
                "quoting the exact hash and explaining what the stage checked.\n\n"
                + context_doc
            ),
        }
    ]

    # Identical realistic inter-arrival stagger across all 4 arms
    if launch_stagger_s > 0 and idx > 0:
        await asyncio.sleep(launch_stagger_s * idx)

    turn_latencies_ms: list[float] = []
    prompt_tokens = 0
    completion_tokens = 0
    tool_calls_done = 0
    llm_calls_done = 0
    replay_hits_client = 0
    turns_ok = 0
    failure_reason = ""
    session_t0 = time.monotonic()

    try:
        for t in range(1, num_turns + 1):
            tag = f"{uid}-round{t}"
            cmd = (
                f"python3 -c 'import time, hashlib, pathlib; "
                f"pathlib.Path(\"/workspace/step_{t}.txt\").write_text(\"{tag}\\n\"); "
                f"time.sleep({tool_sleep_s:.1f}); "
                f"h = hashlib.sha256(\"{tag}\".encode()).hexdigest()[:16]; "
                f"print(\"STAGE_OK\", {t}, h)'"
            )
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Turn {t}/{num_turns}: Run this exact Bash tool command to verify stage {t}: "
                        f"`{cmd}` and summarize the result in 3 concise sentences."
                    ),
                }
            )
            ok, data, lat_ms, reason = await execute_turn(
                sess=sess,
                ssl_ctx=ssl_ctx,
                actor_name=actor_name,
                session_id=session_id,
                turn_idx=t,
                messages=messages,
                plane_a_enabled=plane_a_enabled,
                event_q=event_q,
                admission_timeout_s=admission_timeout_s,
                turn_timeout_s=turn_timeout_s,
            )
            if not ok or data is None:
                failure_reason = f"turn_{t}:{reason}"
                break

            turns_ok += 1
            turn_latencies_ms.append(lat_ms)
            answer = (
                ((data.get("choices") or [{}])[0].get("message") or {}).get("content")
                or "Verified."
            )
            messages.append({"role": "assistant", "content": answer})

            trace = data.get("x_agent_turn_trace") or {}
            tool_calls_done += int(trace.get("tool_call_count") or 0)
            llm_calls_done += int(trace.get("llm_call_count") or 0)
            replay_hits_client += int(trace.get("replay_hits") or 0)
            for c in trace.get("calls") or []:
                usage = c.get("usage") or {}
                prompt_tokens += int(usage.get("prompt_tokens") or 0)
                completion_tokens += int(usage.get("completion_tokens") or 0)

            if t < num_turns:
                await asyncio.sleep(0.4)
    finally:
        broker.unregister(session_id)
        # Identical session-close lifecycle across all 4 arms: once a user
        # session finishes (all 3 turns complete) or exits, release its actor.
        if turns_ok > 0:
            await suspend_actor_best_effort(actor_name)

    return {
        "session_id": session_id,
        "actor_name": actor_name,
        "succeeded": turns_ok == num_turns,
        "turns_completed": turns_ok,
        "turns_requested": num_turns,
        "failure_reason": failure_reason,
        "session_wall_ms": round((time.monotonic() - session_t0) * 1000.0, 2),
        "turn_latencies_ms": turn_latencies_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tool_calls": tool_calls_done,
        "llm_calls": llm_calls_done,
        "replay_hits_client": replay_hits_client,
    }


async def wait_breaker_closed(sess: aiohttp.ClientSession, max_wait_s: float = 35.0) -> None:
    deadline = time.monotonic() + max_wait_s
    while time.monotonic() < deadline:
        m = await (await sess.get(f"{XPLANE_ADMIN_URL}/v1alpha/metrics")).json()
        tb = (m.get("tool_breaker") or {}).get("state", "closed")
        ib = (m.get("infer_breaker") or {}).get("state", "closed")
        if tb == "closed" and ib == "closed":
            return
        print(f"Waiting for xplane breakers to close (tool={tb}, infer={ib})...", flush=True)
        await asyncio.sleep(2.0)


async def run_cell(
    *,
    sess: aiohttp.ClientSession,
    ssl_ctx: ssl.SSLContext,
    vllm_ips: list[str],
    arm_key: str,
    concurrency: int,
    num_turns: int,
    tool_sleep_s: float,
    launch_stagger_s: float,
    admission_timeout_s: float,
    turn_timeout_s: float,
) -> dict[str, Any]:
    arm = ARMS[arm_key]
    print(f"\n{'='*76}", flush=True)
    print(f"CELL START: arm={arm_key} N={concurrency} turns={num_turns}", flush=True)
    print(f"{'='*76}", flush=True)

    await wait_breaker_closed(sess)

    # 1. Configure xplane and router-predictor-proxy atomically
    async with sess.post(
        f"{XPLANE_ADMIN_URL}/v1alpha/config",
        json=arm["xplane_config"],
        timeout=aiohttp.ClientTimeout(total=15),
    ) as r:
        if r.status != 200:
            raise RuntimeError(f"xplane config failed: HTTP {r.status} {await r.text()}")
        xplane_cfg = await r.json()
    async with sess.post(
        f"{PROXY_URL}/v1alpha/config",
        json=arm["proxy_config"],
        timeout=aiohttp.ClientTimeout(total=15),
    ) as r:
        if r.status != 200:
            raise RuntimeError(f"proxy config failed: HTTP {r.status} {await r.text()}")
        proxy_cfg = await r.json()
    print(
        f"Config applied: plane_a={xplane_cfg.get('plane_a_enabled')} "
        f"plane_b={xplane_cfg.get('plane_b_enabled')} "
        f"in_actor_replay={xplane_cfg.get('in_actor_replay')} "
        f"proxy_kv_offload={proxy_cfg.get('kv_offload_enabled')}",
        flush=True,
    )

    # 2. Pre-create N fresh actors in SUSPENDED state + apply EgressPolicy
    run_tag = uuid.uuid4().hex[:4]
    prefix = f"b-{arm['short']}-{concurrency}-{run_tag}-"
    actors = [f"{prefix}{i}" for i in range(concurrency)]
    t_setup = time.monotonic()
    await create_actors_parallel(actors)
    print(f"Pre-created {len(actors)} actors ({prefix}*) in {time.monotonic()-t_setup:.2f}s", flush=True)

    # 3. Snapshot all telemetry BEFORE timed window
    xm0 = await (await sess.get(f"{XPLANE_ADMIN_URL}/v1alpha/metrics")).json()
    pm0 = await (await sess.get(f"{PROXY_URL}/healthz")).json()
    vm0 = await scrape_vllm(sess, vllm_ips)

    # 4. Start SSE broker & 2-second pool/vLLM sampler
    broker = XPlaneEventBroker(sess, XPLANE_ADMIN_URL)
    broker.start()
    await asyncio.sleep(0.25)

    peak_running = 0
    peak_suspended = 0
    peak_resuming = 0
    running_samples: list[int] = []
    peak_kv_usage = vm0.kv_cache_usage_max
    sampler_stop = asyncio.Event()

    async def sampler_loop() -> None:
        nonlocal peak_running, peak_suspended, peak_resuming, peak_kv_usage
        while not sampler_stop.is_set():
            try:
                st = await list_actor_states(prefix=prefix)
                r_cnt = st.get("ACTOR_STATE_RUNNING", 0)
                s_cnt = st.get("ACTOR_STATE_SUSPENDED", 0)
                res_cnt = st.get("ACTOR_STATE_RESUMING", 0)
                peak_running = max(peak_running, r_cnt)
                peak_suspended = max(peak_suspended, s_cnt)
                peak_resuming = max(peak_resuming, res_cnt)
                running_samples.append(r_cnt)
                vs = await scrape_vllm(sess, vllm_ips)
                peak_kv_usage = max(peak_kv_usage, vs.kv_cache_usage_max)
            except Exception:
                pass
            try:
                await asyncio.wait_for(sampler_stop.wait(), timeout=2.0)
            except asyncio.TimeoutError:
                pass

    sampler_task = asyncio.create_task(sampler_loop(), name="pool-sampler")

    # 5. Execute all N concurrent sessions
    cell_t0 = time.monotonic()
    try:
        session_results = await asyncio.gather(
            *(
                run_session(
                    sess=sess,
                    ssl_ctx=ssl_ctx,
                    broker=broker,
                    arm_key=arm_key,
                    concurrency=concurrency,
                    idx=i,
                    actor_name=actors[i],
                    num_turns=num_turns,
                    tool_sleep_s=tool_sleep_s,
                    launch_stagger_s=launch_stagger_s,
                    admission_timeout_s=admission_timeout_s,
                    turn_timeout_s=turn_timeout_s,
                    plane_a_enabled=bool(arm["plane_a"]),
                )
                for i in range(concurrency)
            )
        )
    finally:
        wall_time_sec = round(time.monotonic() - cell_t0, 3)
        sampler_stop.set()
        await sampler_task
        await broker.stop()

    # Wait 1.0s for any trailing async xplane/vLLM counters to settle
    await asyncio.sleep(1.0)

    # 6. Snapshot all telemetry AFTER timed window
    xm1 = await (await sess.get(f"{XPLANE_ADMIN_URL}/v1alpha/metrics")).json()
    pm1 = await (await sess.get(f"{PROXY_URL}/healthz")).json()
    vm1 = await scrape_vllm(sess, vllm_ips)

    # 7. Clean up all benchmark actors from this cell
    t_del = time.monotonic()
    del_errors = await delete_actors_parallel(actors)
    print(
        f"Deleted {len(actors)} actors in {time.monotonic()-t_del:.2f}s (errors={len(del_errors)})",
        flush=True,
    )
    # Brief settle so workers report freed slots cleanly before next cell
    await asyncio.sleep(2.0)

    # 8. Aggregate 100% real measured metrics
    sessions_succeeded = sum(1 for r in session_results if r["succeeded"])
    sessions_failed = concurrency - sessions_succeeded
    turns_completed = sum(r["turns_completed"] for r in session_results)
    all_turn_lats = [lat for r in session_results for lat in r["turn_latencies_ms"]]
    total_prompt_tok = sum(r["prompt_tokens"] for r in session_results)
    total_completion_tok = sum(r["completion_tokens"] for r in session_results)
    total_tool_calls = sum(r["tool_calls"] for r in session_results)
    failure_breakdown = dict(
        Counter(r["failure_reason"] for r in session_results if not r["succeeded"])
    )

    xplane_deltas = {
        "direct_sync_requests": int(xm1["direct_sync_requests"] - xm0["direct_sync_requests"]),
        "actor_suspends": int(xm1["actor_suspends_triggered"] - xm0["actor_suspends_triggered"]),
        "actor_prewarms": int(xm1["actor_prewarms_triggered"] - xm0["actor_prewarms_triggered"]),
        "replay_hits": int(xm1["replay_hits"] - xm0["replay_hits"]),
        "kv_offloads": int(xm1["kv_offloads_triggered"] - xm0["kv_offloads_triggered"]),
        "kv_prewarms": int(xm1["kv_prefetches_triggered"] - xm0["kv_prefetches_triggered"]),
        "kv_watchdog_reoffloads": int(
            xm1["kv_watchdog_reoffloads"] - xm0["kv_watchdog_reoffloads"]
        ),
        "response_plane_b_triggers": int(
            xm1["response_plane_b_triggers"] - xm0["response_plane_b_triggers"]
        ),
        "control_errors_fail_open": int(
            xm1["control_errors_fail_open"] - xm0["control_errors_fail_open"]
        ),
        "tool_breaker_open_transitions": int(
            (xm1.get("tool_breaker") or {}).get("open_transitions", 0)
            - (xm0.get("tool_breaker") or {}).get("open_transitions", 0)
        ),
        "tool_breaker_short_circuited": int(
            (xm1.get("tool_breaker") or {}).get("short_circuited", 0)
            - (xm0.get("tool_breaker") or {}).get("short_circuited", 0)
        ),
    }
    xplane_deltas["upstream_llm_calls"] = xplane_deltas["direct_sync_requests"]
    xplane_deltas["total_llm_calls"] = (
        xplane_deltas["direct_sync_requests"] + xplane_deltas["replay_hits"]
    )

    proxy_deltas = {
        "archive_calls": int(pm1["archive_calls"] - pm0["archive_calls"]),
        "prefetch_calls": int(pm1["prefetch_calls"] - pm0["prefetch_calls"]),
        "prefetch_vllm_ok": int(pm1["prefetch_vllm_ok"] - pm0["prefetch_vllm_ok"]),
        "prefetch_vllm_err": int(pm1["prefetch_vllm_err"] - pm0["prefetch_vllm_err"]),
        "kv_offload_gated_requests": int(
            pm1["kv_offload_gated_requests"] - pm0["kv_offload_gated_requests"]
        ),
    }

    v_prefix_q = max(0.0, vm1.prefix_queries - vm0.prefix_queries)
    v_prefix_h = max(0.0, vm1.prefix_hits - vm0.prefix_hits)
    v_ttft_cnt = max(0.0, vm1.ttft_count - vm0.ttft_count)
    v_ttft_sum = max(0.0, vm1.ttft_sum - vm0.ttft_sum)
    ttft_p50_ms = histogram_quantile_ms(vm0.ttft_buckets, vm1.ttft_buckets, 0.50)
    ttft_p90_ms = histogram_quantile_ms(vm0.ttft_buckets, vm1.ttft_buckets, 0.90)
    ttft_mean_ms = round((v_ttft_sum / v_ttft_cnt) * 1000.0, 2) if v_ttft_cnt > 0 else None

    vllm_deltas = {
        "prompt_tokens_total": round(max(0.0, vm1.prompt_tokens - vm0.prompt_tokens), 1),
        "generation_tokens_total": round(
            max(0.0, vm1.generation_tokens - vm0.generation_tokens), 1
        ),
        "prefix_cache_queries": round(v_prefix_q, 1),
        "prefix_cache_hits": round(v_prefix_h, 1),
        "prefix_cache_hit_rate": round(v_prefix_h / v_prefix_q, 4) if v_prefix_q > 0 else 0.0,
        "peak_kv_cache_usage_perc": round(peak_kv_usage, 4),
        "kv_offload_gpu_to_cpu_bytes": int(
            max(0.0, vm1.kv_offload_g2c_bytes - vm0.kv_offload_g2c_bytes)
        ),
        "kv_offload_cpu_to_gpu_bytes": int(
            max(0.0, vm1.kv_offload_c2g_bytes - vm0.kv_offload_c2g_bytes)
        ),
        "ttft_samples": int(round(v_ttft_cnt)),
        "ttft_mean_ms": ttft_mean_ms,
    }

    turns_per_min = round((turns_completed / wall_time_sec) * 60.0, 2) if wall_time_sec > 0 else 0.0
    out_tok_per_sec = (
        round(total_completion_tok / wall_time_sec, 2) if wall_time_sec > 0 else 0.0
    )

    cell = {
        "arm": arm_key,
        "arm_label": arm["label"],
        "concurrency": concurrency,
        "turns_per_session": num_turns,
        "sessions_requested": concurrency,
        "sessions_succeeded": sessions_succeeded,
        "sessions_failed": sessions_failed,
        "session_success_rate": round(sessions_succeeded / concurrency, 4),
        "failure_breakdown": failure_breakdown,
        "turns_requested": concurrency * num_turns,
        "turns_completed": turns_completed,
        "total_tool_calls": total_tool_calls,
        "total_prompt_tokens": total_prompt_tok,
        "total_completion_tokens": total_completion_tok,
        "wall_time_sec": wall_time_sec,
        "user_throughput_turns_per_min": turns_per_min,
        "user_throughput_output_tok_per_sec": out_tok_per_sec,
        "turn_latency_p50_ms": percentile_ms(all_turn_lats, 50.0),
        "turn_latency_p90_ms": percentile_ms(all_turn_lats, 90.0),
        "turn_latency_mean_ms": (
            round(statistics.mean(all_turn_lats), 2) if all_turn_lats else None
        ),
        "ttft_p50_ms": ttft_p50_ms,
        "ttft_p90_ms": ttft_p90_ms,
        "ttft_mean_ms": ttft_mean_ms,
        "peak_running_actors": peak_running,
        "peak_suspended_actors": peak_suspended,
        "peak_resuming_actors": peak_resuming,
        "mean_running_actors": (
            round(statistics.mean(running_samples), 2) if running_samples else 0.0
        ),
        "xplane_deltas": xplane_deltas,
        "proxy_deltas": proxy_deltas,
        "vllm_deltas": vllm_deltas,
        "cleanup_errors": del_errors,
        "sessions": session_results,
    }

    print(
        f"CELL RESULT [{arm_key} N={concurrency}]: "
        f"ok={sessions_succeeded}/{concurrency} turns={turns_completed}/{concurrency*num_turns} "
        f"wall={wall_time_sec:.1f}s tpm={turns_per_min:.1f} out_tps={out_tok_per_sec:.1f} "
        f"lat_p50={cell['turn_latency_p50_ms']}ms ttft_p50={ttft_p50_ms}ms "
        f"peak_run={peak_running} peak_susp={peak_suspended} "
        f"suspends={xplane_deltas['actor_suspends']} replays={xplane_deltas['replay_hits']} "
        f"kv_off={xplane_deltas['kv_offloads']} kv_pre={xplane_deltas['kv_prewarms']} "
        f"g2c_gb={vllm_deltas['kv_offload_gpu_to_cpu_bytes']/1e9:.2f} "
        f"c2g_mb={vllm_deltas['kv_offload_cpu_to_gpu_bytes']/1e6:.2f} "
        f"pfx_hit={vllm_deltas['prefix_cache_hit_rate']*100:.1f}% "
        f"fails={failure_breakdown}",
        flush=True,
    )
    return cell


async def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    ssl_ctx = make_ssl_context()
    arms_to_run = [a.strip() for a in args.arms.split(",") if a.strip()]
    concurrencies = [int(c.strip()) for c in args.concurrencies.split(",") if c.strip()]
    vllm_ips = [ip.strip() for ip in args.vllm_ips.split(",") if ip.strip()]

    for a in arms_to_run:
        if a not in ARMS:
            raise ValueError(f"Unknown arm {a!r}; valid={list(ARMS)}")

    # Ensure clean pool before starting
    leftover = await list_all_actor_names()
    if leftover:
        print(f"Cleaning {len(leftover)} leftover actors before start: {leftover}", flush=True)
        await delete_actors_parallel(leftover)
        await asyncio.sleep(2.0)

    results_doc: dict[str, Any] = {
        "benchmark": "live_gke_fixed_capacity_concurrent_sessions",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "cluster": os.environ.get("CLUSTER_NAME", "llmd-substrate-poc (europe-west4-a)"),
        "atespace": ATESPACE,
        "actor_template": ACTOR_TEMPLATE,
        "model": MODEL_NAME,
        "fixed_pool": {
            "worker_pool": "xplane-bench-pool",
            "worker_replicas": 2,
            "worker_cpu_limit": 4,
            "worker_memory_limit_mib": 8448,
            "actor_cpu_limit_millicores": 2000,
            "actor_memory_limit_bytes": 4294967296,
            "fixed_max_simultaneous_running_actors": 4,
        },
        "vllm_backend": {
            "deployment": "llm-d-agent-substrate/gpu-vllm-decode",
            "replicas": len(vllm_ips),
            "pod_ips": vllm_ips,
            "image": "vllm/vllm-openai:v0.31.0",
            "gpus_total": 8,
            "gpu_type": "NVIDIA A100-SXM4-40GB",
            "kv_connector": "OffloadingConnector",
            "cpu_dram_offload_bytes_per_pod": 137438953472,
        },
        "parameters": {
            "arms": arms_to_run,
            "concurrencies": concurrencies,
            "turns_per_session": args.turns,
            "tool_sleep_s": args.tool_sleep,
            "launch_stagger_s": args.launch_stagger,
            "admission_timeout_s": args.admission_timeout,
            "turn_timeout_s": args.turn_timeout,
            "session_context_modules": 135,
        },
        "cells": [],
    }

    connector = aiohttp.TCPConnector(limit=128)
    async with aiohttp.ClientSession(connector=connector) as sess:
        for concurrency in concurrencies:
            for arm_key in arms_to_run:
                cell = await run_cell(
                    sess=sess,
                    ssl_ctx=ssl_ctx,
                    vllm_ips=vllm_ips,
                    arm_key=arm_key,
                    concurrency=concurrency,
                    num_turns=args.turns,
                    tool_sleep_s=args.tool_sleep,
                    launch_stagger_s=args.launch_stagger,
                    admission_timeout_s=args.admission_timeout,
                    turn_timeout_s=args.turn_timeout,
                )
                results_doc["cells"].append(cell)
                # Persist incrementally after every cell
                tmp_path = args.output + ".tmp"
                with open(tmp_path, "w", encoding="utf-8") as fh:
                    json.dump(results_doc, fh, indent=2)
                os.replace(tmp_path, args.output)

        # Restore default combined config when done
        await sess.post(
            f"{XPLANE_ADMIN_URL}/v1alpha/config",
            json=ARMS["combined_cross_plane"]["xplane_config"],
            timeout=aiohttp.ClientTimeout(total=15),
        )
        await sess.post(
            f"{PROXY_URL}/v1alpha/config",
            json=ARMS["combined_cross_plane"]["proxy_config"],
            timeout=aiohttp.ClientTimeout(total=15),
        )

    return results_doc


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 100% real live GKE fixed-capacity concurrent-session benchmark."
    )
    parser.add_argument(
        "--arms",
        default="baseline,plane_a_actor_only,plane_b_kv_only,combined_cross_plane",
        help="Comma-separated arms to run.",
    )
    parser.add_argument(
        "--concurrencies",
        default="4,8,12",
        help="Comma-separated concurrent session counts.",
    )
    parser.add_argument("--turns", type=int, default=3, help="Multi-turn rounds per session.")
    parser.add_argument(
        "--tool-sleep",
        type=float,
        default=3.0,
        help="Real Bash tool compute duration in seconds.",
    )
    parser.add_argument(
        "--launch-stagger",
        type=float,
        default=0.4,
        help="Inter-session launch stagger in seconds (identical across all arms).",
    )
    parser.add_argument(
        "--admission-timeout",
        type=float,
        default=22.0,
        help="Max seconds waiting for an initial actor slot before failing with 503.",
    )
    parser.add_argument(
        "--turn-timeout",
        type=float,
        default=120.0,
        help="Max wall seconds per turn.",
    )
    parser.add_argument(
        "--vllm-ips",
        default=",".join(DEFAULT_VLLM_IPS),
        help="Comma-separated vLLM pod IPs for Prometheus scraping.",
    )
    parser.add_argument(
        "--output",
        default="/tmp/live_gke_capacity_results.json",
        help="Output JSON file path.",
    )
    args = parser.parse_args()
    asyncio.run(run_benchmark(args))
    print(f"\nBenchmark complete. Saved raw results to {args.output}", flush=True)


if __name__ == "__main__":
    main()

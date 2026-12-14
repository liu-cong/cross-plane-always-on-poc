#!/usr/bin/env python3
"""Live `xplane` CPO (Topology 1) HTTP End-to-End Microbenchmark.

Spawns (or connects to) the real compiled `xplane` binary in Topology 1 mode
(`--infer-mode=direct-sync --in-actor-replay=true --actor-backend=ateapi-http
--kv-backend=session-control`) paired with `router-predictor-proxy`, and drives
4 interleaved live arms (`baseline`, `plane_a_actor_only`, `plane_b_kv_only`,
`combined_cross_plane`) with deterministic `X-Agent-Call-Id` retry handling:
  - Direct proxy latency (p50, p90, mean, range)
  - Mid-LLM suspend -> replay-cache hit latency (`X-CPO-Replay-Hit: true`)
  - Server-side counter deltas via `GET /v1alpha/metrics`
  - Strict error counts (fails hard if `xplane` is unreachable; zero fake fallbacks)
"""

from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Iterator
import urllib.error
import urllib.request

from run_tracelab_ablation import percentile, round2, round4

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_XPLANE_DIR = Path(os.environ.get("XPLANE_DIR", str(Path.home() / "projects/xplane")))
DEFAULT_DATASET_PATH = Path(
    os.environ.get(
        "DATASET_PATH",
        str(Path.home() / "projects/benchmarks/run-20261208-kv-demotion-poc/data/replay_sessions.jsonl"),
    )
)
DEFAULT_CPO_ADMIN_URL = "http://127.0.0.1:9090"
DEFAULT_OUTPUT_PATH = Path(__file__).resolve().parent / "results" / "cpo_e2e_results.json"

PATCHABLE_CONFIG_KEYS = frozenset(
    {
        "actor_suspend_on_llm_wait",
        "frame1_tool_prewarm",
        "stateless_tool_routing",
        "kv_offload_on_tool_wait",
        "session_idle_sleep",
        "session_invoke_kv_prewarm",
        "in_actor_replay",
        "prewarm_mode",
        "prewarm_lead_ms",
        "suspend_threshold_ms",
        "kv_offload_threshold_ms",
        "kv_g3_tool_threshold_ms",
        "kv_prefetch_max_est_ms",
        "kv_prefetch_lead_fraction",
        "kv_prefetch_watchdog_wait_ms",
        "plane_a_enabled",
        "plane_b_enabled",
        "actor_prewarm_lead_ms",
    }
)

BENCH_MODES: dict[str, dict[str, Any]] = {
    "baseline": {
        "plane_a_enabled": False,
        "plane_b_enabled": False,
        "in_actor_replay": True,
        "prewarm_mode": "demand-wake",
        "suspend_threshold_ms": 500.0,
        "kv_offload_threshold_ms": 1500.0,
    },
    "plane_a_actor_only": {
        "plane_a_enabled": True,
        "plane_b_enabled": False,
        "in_actor_replay": True,
        "prewarm_mode": "demand-wake",
        "suspend_threshold_ms": 500.0,
        "kv_offload_threshold_ms": 1500.0,
    },
    "plane_b_kv_only": {
        "plane_a_enabled": False,
        "plane_b_enabled": True,
        "in_actor_replay": True,
        "prewarm_mode": "demand-wake",
        "suspend_threshold_ms": 500.0,
        "kv_offload_threshold_ms": 1500.0,
    },
    "combined_cross_plane": {
        "plane_a_enabled": True,
        "plane_b_enabled": True,
        "in_actor_replay": True,
        "prewarm_mode": "demand-wake",
        "suspend_threshold_ms": 500.0,
        "kv_offload_threshold_ms": 1500.0,
    },
}


def _http_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout_s: float = 30.0,
) -> tuple[int, dict[str, str], dict[str, Any]]:
    body = json.dumps(payload).encode("utf-8") if payload is not None else None
    req_headers = {"Accept": "application/json"}
    if body is not None:
        req_headers["Content-Type"] = "application/json"
    if headers:
        req_headers.update(headers)

    req = urllib.request.Request(url=url, data=body, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8")
            hdrs = {k.lower(): v for k, v in resp.headers.items()}
            data = json.loads(raw) if raw.strip() else {}
            return resp.status, hdrs, data
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        hdrs = {k.lower(): v for k, v in err.headers.items()}
        try:
            data = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError:
            data = {"raw_error": raw}
        return err.code, hdrs, data


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_http_ok(url: str, name: str, proc: subprocess.Popen[Any] | None = None, timeout_s: float = 20.0) -> None:
    deadline = time.monotonic() + timeout_s
    last_err: str = "no response"
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{name} exited prematurely with code {proc.returncode}")
        try:
            status, _, _ = _http_json("GET", url, timeout_s=1.0)
            if status == 200:
                return
            last_err = f"HTTP {status}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(0.1)
    raise RuntimeError(f"Timed out waiting for {name} at {url}: {last_err}")


def resolve_xplane_binary(xplane_bin: Path | None, xplane_dir: Path) -> Path:
    """Locate or compile the shared `xplane` binary; fail hard if unavailable."""
    candidates: list[Path] = []
    if xplane_bin is not None:
        candidates.append(xplane_bin)
    env_bin = os.environ.get("XPLANE_BIN", "").strip()
    if env_bin:
        candidates.append(Path(env_bin))
    candidates.extend([xplane_dir / "bin" / "xplane", REPO_ROOT / "bin" / "xplane"])
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return cand

    if not xplane_dir.is_dir():
        raise FileNotFoundError(
            f"xplane binary not found and xplane repo missing at {xplane_dir}"
        )
    target = REPO_ROOT / "bin" / "xplane"
    target.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["go", "build", "-o", str(target), "./cmd/xplane"],
        cwd=str(xplane_dir),
        check=True,
    )
    return target


def extract_go_vcs_metadata(binary_path: Path) -> dict[str, Any]:
    """Extract vcs.revision and vcs.modified from `go version -m <binary>`."""
    if not binary_path.is_file():
        raise FileNotFoundError(f"Go binary not found: {binary_path}")
    proc = subprocess.run(
        ["go", "version", "-m", str(binary_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    revision: str | None = None
    modified: bool | None = None
    for line in proc.stdout.splitlines():
        parts = line.strip().split("\t")
        if len(parts) >= 2 and parts[0] == "build":
            kv = parts[1]
            if kv.startswith("vcs.revision="):
                revision = kv.split("=", 1)[1].strip()
            elif kv.startswith("vcs.modified="):
                raw_mod = kv.split("=", 1)[1].strip().lower()
                if raw_mod == "true":
                    modified = True
                elif raw_mod == "false":
                    modified = False
    return {
        "vcs_revision": revision,
        "vcs_modified": modified,
    }


def _router_proxy_needs_rebuild(binary_path: Path, repo_root: Path = REPO_ROOT) -> bool:
    """Return True if binary_path is missing or older than any router-plugin Go source."""
    if not binary_path.is_file() or not os.access(binary_path, os.X_OK):
        return True
    bin_mtime = binary_path.stat().st_mtime_ns
    source_dir = repo_root / "router-plugin"
    go_mod = repo_root / "go.mod"
    if go_mod.is_file() and go_mod.stat().st_mtime_ns > bin_mtime:
        return True
    for src in source_dir.rglob("*.go"):
        if src.stat().st_mtime_ns > bin_mtime:
            return True
    return False


def resolve_router_proxy_binary(tmp_dir: Path) -> Path:
    """Locate or rebuild `router-predictor-proxy`; never reuse a stale binary."""
    prebuilt = REPO_ROOT / "router-plugin" / "router-predictor-proxy"
    if not _router_proxy_needs_rebuild(prebuilt):
        return prebuilt
    subprocess.run(
        ["go", "build", "-o", str(prebuilt), "./router-plugin/cmd/router-predictor-proxy"],
        cwd=str(REPO_ROOT),
        check=True,
    )
    return prebuilt


@contextlib.contextmanager
def spawn_local_xplane_stack(
    *,
    xplane_bin: Path | None = None,
    xplane_dir: Path = DEFAULT_XPLANE_DIR,
    dataset_path: Path = DEFAULT_DATASET_PATH,
) -> Iterator[tuple[str, str, dict[str, Any]]]:
    """Spawn router-predictor-proxy + loopback ateapi-http + real `xplane` Topology 1."""
    if not dataset_path.is_file():
        raise FileNotFoundError(f"TraceLab dataset not found at {dataset_path}")

    ate_counts = {"suspend": 0, "resume": 0}
    ate_lock = threading.Lock()

    class _MockATEAPIHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 0:
                self.rfile.read(length)
            if self.path.endswith("/suspend"):
                with ate_lock:
                    ate_counts["suspend"] += 1
                payload = json.dumps({"status": "suspended"}).encode("utf-8")
            elif self.path.endswith("/resume"):
                with ate_lock:
                    ate_counts["resume"] += 1
                payload = json.dumps({"status": "resumed"}).encode("utf-8")
            else:
                payload = json.dumps({"error": "not found"}).encode("utf-8")
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    ate_server = ThreadingHTTPServer(("127.0.0.1", 0), _MockATEAPIHandler)
    ate_port = int(ate_server.server_address[1])
    ate_thread = threading.Thread(target=ate_server.serve_forever, daemon=True)
    ate_thread.start()

    procs: list[subprocess.Popen[Any]] = []
    with tempfile.TemporaryDirectory(prefix="xplane-e2e-bench-") as tmp_str:
        tmp_dir = Path(tmp_str)
        router_log = (tmp_dir / "router.log").open("w", encoding="utf-8")
        xplane_log = (tmp_dir / "xplane.log").open("w", encoding="utf-8")
        try:
            router_bin = resolve_router_proxy_binary(tmp_dir)
            resolved_xplane_bin = resolve_xplane_binary(xplane_bin, xplane_dir)
            xplane_vcs = extract_go_vcs_metadata(resolved_xplane_bin)

            router_port = _pick_free_port()
            xplane_data_port = _pick_free_port()
            xplane_admin_port = _pick_free_port()

            router_env = os.environ.copy()
            router_env.update(
                {
                    "PORT": str(router_port),
                    "DATASET_PATH": str(dataset_path),
                    "MOCK_BACKEND": "true",
                    "SUSPEND_THRESHOLD_MS": "500",
                    "KV_OFFLOAD_THRESHOLD_MS": "1500",
                }
            )
            router_proc = subprocess.Popen(
                [str(router_bin)],
                env=router_env,
                stdout=router_log,
                stderr=subprocess.STDOUT,
            )
            procs.append(router_proc)
            _wait_http_ok(
                f"http://127.0.0.1:{router_port}/healthz",
                "router-predictor-proxy",
                proc=router_proc,
            )

            xplane_cmd = [
                str(resolved_xplane_bin),
                f"--addr=127.0.0.1:{xplane_data_port}",
                f"--admin-addr=127.0.0.1:{xplane_admin_port}",
                "--infer-mode=direct-sync",
                f"--infer-url=http://127.0.0.1:{router_port}",
                f"--router-plugin-url=http://127.0.0.1:{router_port}",
                "--actor-backend=ateapi-http",
                f"--ate-endpoint=http://127.0.0.1:{ate_port}",
                "--kv-backend=session-control",
                f"--session-control-url=http://127.0.0.1:{router_port}",
                "--atespace=bench-topo1",
                "--in-actor-replay=true",
                "--prewarm-mode=demand-wake",
                "--suspend-threshold-ms=500",
                "--kv-offload-threshold-ms=1500",
                "--replay-max-entries=4096",
                "--replay-ttl=10m",
                "--shutdown-grace=3s",
            ]
            xplane_proc = subprocess.Popen(
                xplane_cmd,
                stdout=xplane_log,
                stderr=subprocess.STDOUT,
            )
            procs.append(xplane_proc)
            _wait_http_ok(
                f"http://127.0.0.1:{xplane_admin_port}/readyz",
                "xplane",
                proc=xplane_proc,
            )

            meta = {
                "xplane_binary": str(resolved_xplane_bin),
                "xplane_vcs_revision": xplane_vcs["vcs_revision"],
                "xplane_vcs_modified": xplane_vcs["vcs_modified"],
                "router_proxy_binary": str(router_bin),
                "mock_backend": True,
                "mock_ateapi": True,
                "ateapi_counts": ate_counts,
            }
            yield (
                f"http://127.0.0.1:{xplane_data_port}",
                f"http://127.0.0.1:{xplane_admin_port}",
                meta,
            )
        finally:
            for proc in reversed(procs):
                if proc.poll() is None:
                    proc.terminate()
            for proc in reversed(procs):
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2)
            router_log.close()
            xplane_log.close()
            ate_server.shutdown()
            ate_server.server_close()


def check_cpo_health(cpo_admin_url: str, timeout_s: float = 5.0) -> dict[str, Any]:
    """Verify `xplane` admin `/healthz` responds 200 OK; fail hard otherwise."""
    url = f"{cpo_admin_url.rstrip('/')}/healthz"
    try:
        status, _, data = _http_json("GET", url, timeout_s=timeout_s)
    except Exception as exc:
        raise ConnectionError(f"xplane health check failed at {url}: {exc}") from exc
    if status != 200:
        raise ConnectionError(f"xplane health check returned HTTP {status} at {url}: {data}")
    return data


def _counter_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, float]:
    # Map xplane native metrics keys to canonical summary fields.
    key_map = {
        "direct_sync_requests": ("direct_sync_requests", "total_llm_calls"),
        "actor_suspends": ("actor_suspends_triggered", "actor_suspends"),
        "actor_prewarms": ("actor_prewarms_triggered", "actor_prewarms"),
        "replay_hits": ("replay_hits",),
        "kv_offloads": ("kv_offloads_triggered", "kv_offloads"),
        "kv_prewarms": ("kv_prefetches_triggered", "kv_prewarms"),
        "response_plane_b_triggers": ("response_plane_b_triggers",),
    }
    out: dict[str, float] = {}
    for canonical, candidates in key_map.items():
        for src in candidates:
            if src in after and isinstance(after[src], (int, float)):
                prev = float(before.get(src, 0.0)) if isinstance(before.get(src), (int, float)) else 0.0
                out[canonical] = round4(float(after[src]) - prev)
                break
    return out


def run_single_turn(
    cpo_url: str,
    session_id: str,
    actor_name: str,
    call_id: str,
    prompt_text: str,
    wake_retry_delay_ms: float = 30.0,
    demo_delay_ms: int = 25,
    max_retries: int = 8,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Execute one chat completion turn against `xplane` with deterministic `X-Agent-Call-Id` retry."""
    url = f"{cpo_url.rstrip('/')}/v1/chat/completions"
    payload = {
        "model": "qwen3-32b",
        "messages": [{"role": "user", "content": prompt_text}],
        "max_tokens": 256,
        "demo_delay_ms": demo_delay_ms,
    }
    headers = {
        "X-Agent-Session-Id": session_id,
        "X-Session-Id": session_id,
        "X-Actor-Name": actor_name,
        "X-Actor-Role": "in-actor-agent",
        "X-Agent-Call-Id": call_id,
    }

    t_turn_start = time.perf_counter()
    suspended = False
    replay_hit = False
    replay_latency_ms: float | None = None
    attempts = 0

    for attempt in range(max_retries + 1):
        attempts += 1
        t_req = time.perf_counter()
        status, resp_hdrs, resp_body = _http_json(
            "POST", url, payload=payload, headers=headers, timeout_s=timeout_s
        )
        req_ms = (time.perf_counter() - t_req) * 1000.0

        if status == 200:
            if resp_hdrs.get("x-cpo-replay-hit", "").lower() == "true":
                replay_hit = True
                replay_latency_ms = req_ms
            total_ms = (time.perf_counter() - t_turn_start) * 1000.0
            return {
                "ok": True,
                "status": status,
                "attempts": attempts,
                "suspended": suspended,
                "replay_hit": replay_hit,
                "replay_latency_ms": round4(replay_latency_ms) if replay_latency_ms is not None else None,
                "total_ms": round4(total_ms),
                "has_choices": bool(resp_body.get("choices")),
            }

        if status == 503 and resp_hdrs.get("x-cpo-suspended", "").lower() == "true":
            suspended = True
            if attempt < max_retries:
                time.sleep(wake_retry_delay_ms / 1000.0)
                continue

        total_ms = (time.perf_counter() - t_turn_start) * 1000.0
        return {
            "ok": False,
            "status": status,
            "attempts": attempts,
            "suspended": suspended,
            "replay_hit": replay_hit,
            "replay_latency_ms": None,
            "total_ms": round4(total_ms),
            "error": str(resp_body)[:200],
        }

    total_ms = (time.perf_counter() - t_turn_start) * 1000.0
    return {
        "ok": False,
        "status": 503,
        "attempts": attempts,
        "suspended": suspended,
        "replay_hit": False,
        "replay_latency_ms": None,
        "total_ms": round4(total_ms),
        "error": "max_retries exceeded waiting for xplane replay response",
    }


def run_live_cpo_benchmark(
    cpo_url: str,
    rounds_per_run: int = 10,
    repeats: int = 5,
    wake_retry_delay_ms: float = 30.0,
    cpo_admin_url: str | None = None,
    demo_delay_ms: int = 25,
    stack_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Interleaved multi-run live HTTP benchmark against `xplane` Topology 1."""
    if rounds_per_run <= 0:
        raise ValueError("rounds_per_run must be > 0")
    if repeats <= 0:
        raise ValueError("repeats must be > 0")

    base = cpo_url.rstrip("/")
    admin_base = (cpo_admin_url or cpo_url).rstrip("/")
    health = check_cpo_health(admin_base)

    # Save initial patchable config fields so we restore them cleanly on exit.
    st_cfg, _, orig_cfg = _http_json("GET", f"{admin_base}/v1alpha/config")
    if st_cfg != 200:
        raise RuntimeError(f"Failed to read initial xplane config (HTTP {st_cfg}): {orig_cfg}")
    restore_patch = {k: v for k, v in orig_cfg.items() if k in PATCHABLE_CONFIG_KEYS}

    per_mode_runs: dict[str, list[dict[str, Any]]] = {m: [] for m in BENCH_MODES}
    mode_order = list(BENCH_MODES.keys())

    try:
        for rep in range(repeats):
            for mode_name in mode_order:
                cfg = BENCH_MODES[mode_name]
                st_set, _, set_resp = _http_json("POST", f"{admin_base}/v1alpha/config", payload=cfg)
                if st_set != 200:
                    raise RuntimeError(
                        f"Failed to set xplane config for {mode_name} (HTTP {st_set}): {set_resp}"
                    )

                st_m0, _, metrics_before = _http_json("GET", f"{admin_base}/v1alpha/metrics")
                if st_m0 != 200:
                    raise RuntimeError(f"Failed to read xplane metrics before run: HTTP {st_m0}")

                turn_totals: list[float] = []
                replay_latencies: list[float] = []
                errors = 0
                suspend_events = 0
                replay_hits = 0

                for r_idx in range(rounds_per_run):
                    sess_id = f"bench-{mode_name}-r{rep}"
                    call_id = f"{sess_id}:turn-{r_idx}:call-0"
                    res = run_single_turn(
                        cpo_url=base,
                        session_id=sess_id,
                        actor_name=f"actor-{sess_id}",
                        call_id=call_id,
                        prompt_text=f"Run bash test suite iteration {r_idx} for {mode_name}.",
                        wake_retry_delay_ms=wake_retry_delay_ms,
                        demo_delay_ms=demo_delay_ms,
                    )
                    if not res["ok"]:
                        errors += 1
                    else:
                        turn_totals.append(res["total_ms"])
                    if res["suspended"]:
                        suspend_events += 1
                    if res["replay_hit"]:
                        replay_hits += 1
                        if res["replay_latency_ms"] is not None:
                            replay_latencies.append(res["replay_latency_ms"])

                # Allow in-flight async Plane B offload/prefetch goroutines to settle.
                if cfg.get("plane_b_enabled") or cfg.get("plane_a_enabled"):
                    time.sleep(0.05)

                st_m1, _, metrics_after = _http_json("GET", f"{admin_base}/v1alpha/metrics")
                if st_m1 != 200:
                    raise RuntimeError(f"Failed to read xplane metrics after run: HTTP {st_m1}")

                per_mode_runs[mode_name].append(
                    {
                        "repeat_index": rep,
                        "rounds_requested": rounds_per_run,
                        "ok_rounds": len(turn_totals),
                        "error_count": errors,
                        "suspend_events": suspend_events,
                        "replay_hits": replay_hits,
                        "turn_p50_ms": round2(percentile(turn_totals, 0.50)),
                        "turn_p90_ms": round2(percentile(turn_totals, 0.90)),
                        "turn_mean_ms": round2(statistics.mean(turn_totals)) if turn_totals else 0.0,
                        "replay_hit_p50_ms": round2(percentile(replay_latencies, 0.50))
                        if replay_latencies
                        else None,
                        "replay_hit_mean_ms": round2(statistics.mean(replay_latencies))
                        if replay_latencies
                        else None,
                        "cpo_metrics_delta": _counter_delta(metrics_before, metrics_after),
                    }
                )
    finally:
        if restore_patch:
            try:
                _http_json("POST", f"{admin_base}/v1alpha/config", payload=restore_patch)
            except Exception:
                pass

    summary: dict[str, Any] = {}
    for mode_name, runs in per_mode_runs.items():
        p50s = [r["turn_p50_ms"] for r in runs]
        replays = [r["replay_hit_p50_ms"] for r in runs if r["replay_hit_p50_ms"] is not None]
        summary[mode_name] = {
            "runs": len(runs),
            "total_rounds": sum(r["rounds_requested"] for r in runs),
            "total_errors": sum(r["error_count"] for r in runs),
            "total_suspend_events": sum(r["suspend_events"] for r in runs),
            "total_replay_hits": sum(r["replay_hits"] for r in runs),
            "turn_p50_median_ms": round2(percentile(p50s, 0.50)),
            "turn_p50_min_ms": round2(min(p50s)) if p50s else 0.0,
            "turn_p50_max_ms": round2(max(p50s)) if p50s else 0.0,
            "replay_hit_p50_median_ms": round2(percentile(replays, 0.50)) if replays else None,
            "per_run": runs,
        }

    load_avg = list(os.getloadavg()) if hasattr(os, "getloadavg") else []
    out: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "orchestrator": "xplane-topology-1",
        "cpo_url": base,
        "cpo_admin_url": admin_base,
        "cpo_health": health,
        "host_env": {
            "cpu_count": os.cpu_count(),
            "load_avg_1m_5m_15m": [round2(x) for x in load_avg],
        },
        "config": {
            "rounds_per_run": rounds_per_run,
            "repeats": repeats,
            "interleaved": True,
            "wake_retry_delay_ms": wake_retry_delay_ms,
            "demo_delay_ms": demo_delay_ms,
        },
        "modes": summary,
    }
    if stack_meta is not None:
        out["managed_stack"] = {
            "xplane_binary": stack_meta["xplane_binary"],
            "vcs.revision": stack_meta.get("xplane_vcs_revision"),
            "vcs.modified": stack_meta.get("xplane_vcs_modified"),
            "router_proxy_binary": stack_meta["router_proxy_binary"],
            "mock_backend": bool(stack_meta.get("mock_backend", True)),
            "mock_ateapi": bool(stack_meta.get("mock_ateapi", True)),
            "ateapi_suspend_calls": stack_meta["ateapi_counts"]["suspend"],
            "ateapi_resume_calls": stack_meta["ateapi_counts"]["resume"],
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Live xplane (Topology 1) HTTP E2E Microbenchmark."
    )
    parser.add_argument(
        "--cpo-url",
        default="",
        help="Running xplane data-plane URL (omit to spawn real compiled xplane locally)",
    )
    parser.add_argument(
        "--cpo-admin-url",
        default="",
        help=f"Running xplane admin-plane URL (default when --cpo-url is set: {DEFAULT_CPO_ADMIN_URL})",
    )
    parser.add_argument(
        "--xplane-bin",
        type=Path,
        default=None,
        help="Path to compiled xplane binary (used when spawning locally)",
    )
    parser.add_argument(
        "--xplane-dir",
        type=Path,
        default=DEFAULT_XPLANE_DIR,
        help="Path to xplane git checkout (used if binary must be built)",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="TraceLab replay_sessions.jsonl path for router-predictor-proxy",
    )
    parser.add_argument("--rounds", type=int, default=10, help="Turns per mode per repeat")
    parser.add_argument("--repeats", type=int, default=5, help="Interleaved repeats across all modes")
    parser.add_argument(
        "--wake-retry-delay-ms",
        type=float,
        default=30.0,
        help="Delay before retrying X-Agent-Call-Id after 503 X-CPO-Suspended",
    )
    parser.add_argument(
        "--demo-delay-ms",
        type=int,
        default=25,
        help="Upstream mock LLM inference delay in ms",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output JSON path")
    args = parser.parse_args()

    if args.cpo_url.strip():
        admin_url = args.cpo_admin_url.strip() or DEFAULT_CPO_ADMIN_URL
        result = run_live_cpo_benchmark(
            cpo_url=args.cpo_url.strip(),
            cpo_admin_url=admin_url,
            rounds_per_run=args.rounds,
            repeats=args.repeats,
            wake_retry_delay_ms=args.wake_retry_delay_ms,
            demo_delay_ms=args.demo_delay_ms,
        )
    else:
        with spawn_local_xplane_stack(
            xplane_bin=args.xplane_bin,
            xplane_dir=args.xplane_dir,
            dataset_path=args.dataset,
        ) as (data_url, admin_url, stack_meta):
            result = run_live_cpo_benchmark(
                cpo_url=data_url,
                cpo_admin_url=admin_url,
                rounds_per_run=args.rounds,
                repeats=args.repeats,
                wake_retry_delay_ms=args.wake_retry_delay_ms,
                demo_delay_ms=args.demo_delay_ms,
                stack_meta=stack_meta,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    for mode_name, m in result["modes"].items():
        print(
            f"  {mode_name:22s} | median p50={m['turn_p50_median_ms']:6.2f} ms "
            f"[{m['turn_p50_min_ms']:.2f}..{m['turn_p50_max_ms']:.2f}] "
            f"| suspends={m['total_suspend_events']} | replay_hits={m['total_replay_hits']} "
            f"| replay_p50={m['replay_hit_p50_median_ms']} ms | errors={m['total_errors']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

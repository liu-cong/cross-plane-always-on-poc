# Cross-Plane Always-On Agents POC

A standalone proof-of-concept implementing the **co-located (Topology 1)** realization of the [Cross-Plane Always-On Agent Co-Design Doc](https://docs.google.com/document/d/1LoRJpnDmBof1hgrDYo0T_aYr9jYO7ubMhiL1Ybmd2Mg/edit?usp=drivesdk&resourcekey=0-As34s4cNFZxGDH7UjYQAPg). It coordinates **Plane A (Agent Substrate actor suspend and prewarm during LLM waits)** with **Plane B (`llm-d-router` and vLLM KV cache offload and prewarm during tool waits)** for unmodified off-the-shelf agent harnesses (Hermes Agent, OpenCode).

## Why This Exists

Long-horizon coding agents alternate between multi-second LLM calls (modeled p50 `6.32 s`, p90 `29.14 s` on the 200-session UW-SyFI TraceLab `v0.0.2` replay corpus) and multi-second tool runs (`Bash`, `exec_command`, `write_stdin`). Without cross-plane coordination, a `2 vCPU / 4 GiB` sandbox sits idle during every LLM call (blocking fixed-pool worker slots), and a median `58,615`-token KV cache (`14.3 GiB` on Qwen3-32B BF16) sits pinned in GPU HBM during every tool run. Sources: [`bench/results/ablation_results.json`](bench/results/ablation_results.json) (`physics_constants`) and `tracelab_profile.json` (`replay_subset`); see [Sources and References](#sources-and-references).

This repository solves single-actor suspension in a co-located topology without forking agent harnesses such as Hermes Agent or OpenCode:

- **POC-only TraceLab latency predictor ([`router-plugin/`](router-plugin/))** emits `X-LLM-Wait-Estimate-Ms` at `PreRequest` and `X-Tool-Wait-Estimate-Ms` at `ResponseComplete`. The hooks follow `llm-d-router` EPP callback semantics and ship here as the standalone `router-predictor-proxy`. This TraceLab lookup predictor is **for this POC experiment only**; a production-grade online/ML predictor is follow-up work.
- **Shared `xplane` orchestrator (`https://github.com/liu-cong/xplane`, commit `5be62400`, Topology 1 mode)** buffers upstream LLM responses in its thread-safe replay store (`pkg/replay/store.go`) keyed by deterministic `X-Agent-Call-Id`, suspends and prewarms actors on Plane A, and offloads/prewarms KV cache on Plane B (`--infer-mode=direct-sync --in-actor-replay=true --actor-backend=ateapi-http --kv-backend=session-control --admin-addr=:9090`).
- **Transparent in-actor retry hook ([`actor-shim/cpo_retry_hook.py`](actor-shim/cpo_retry_hook.py))** stamps `X-Agent-Call-Id` and recovers from mid-LLM `SuspendActor` TCP drops (`tunnel.Deactivate()`) or `503 X-CPO-Suspended: true` responses via `xplane`'s in-memory replay store with zero duplicate upstream LLM calls (verified live on GKE across all 6 Plane A/Combined cells: `replay_hits == actor_suspends`).
- **LibreChat (MIT) + Headless Session Router ([`session-router/`](session-router/)) + Grafana ([`deploy/observability/grafana-cross-plane-dashboard.json`](deploy/observability/grafana-cross-plane-dashboard.json))** replaces custom chat UI and dashboard code completely: LibreChat (MIT-licensed, official Helm chart, OIDC/SSO) owns zero-wake MongoDB chat history and uses `GET /v1/models` as the Harness Runtime picker (`librechat.yaml` `endpoints.custom` forwarding `X-Session-Id: {{LIBRECHAT_BODY_CONVERSATIONID}}`), `session-router/server.py` maps `X-Session-Id` to deterministic Agent Substrate actors with SPIFFE mTLS, SSE tool-progress Markdown deltas, `IdleSuspender`, and `/api/cpo/*` passthrough, and Prometheus/Grafana visualizes live vLLM, `llm-d` EPP, Substrate, and `xplane` telemetry.

![Cross-Plane Always-On Agent Architecture](docs/images/architecture_overview.png)

### Reusable Stack vs. New Components

Replacing our earlier custom UI/gateway with LibreChat (MIT) + Prometheus/Grafana cut UI and session-routing glue by **91.7%** (`8,304 -> 691` LoC in `session-router/server.py`, `~700` LoC). The stack combines existing off-the-shelf building blocks with one new reusable orchestrator (`xplane`) and two thin co-located topology adapters/shims (`session-router/` and `actor-shim/cpo_retry_hook.py`), folding the POC-only TraceLab latency predictor into `llm-d-router`'s hook model:

| Component | Status | Role | Why Built or Reused |
| :--- | :--- | :--- | :--- |
| **LibreChat (MIT)** | Existing (Off-the-Shelf) | Zero-wake chat UI, MongoDB conversation DB, official Helm chart, OIDC/SSO, and `GET /v1/models` Harness Runtime picker (`librechat.yaml` `endpoints.custom` forwarding `X-Session-Id: {{LIBRECHAT_BODY_CONVERSATIONID}}`). | Eliminates custom HTML/JS/CSS frontend and transcript DB under a permissive MIT license; cuts UI/gateway glue by `91.7%` (`8,304 -> 691` LoC). |
| **Agent Substrate** | Existing (Off-the-Shelf) | `ate-api-server`, `atenet-router`, `atenet-egress`, and gVisor `SNAPSHOT_FIDELITY_MEMORY` `SuspendActor` / `ResumeActor` (`0 vCPU / 0 GiB`). | Upstream sandbox lifecycle and SPIFFE mTLS networking plane. |
| **Agent Harness (Hermes Agent / OpenCode)** | Existing (Off-the-Shelf) | Runs unmodified Hermes Agent and OpenCode inside each `2 vCPU / 4 GiB` gVisor sandbox in the co-located Topology 1 architecture. | Zero harness fork required; standard OpenAI chat clients work unchanged. |
| **`llm-d-router` + `vLLM`** (with POC-only TraceLab predictor plugin in [`router-plugin/`](router-plugin/)) | Existing (Off-the-Shelf) + POC Predictor | EPP `SessionControlAPI` (`/v1alpha/sessions/{id}/{archive,prefetch}`), `vLLM` `OffloadingConnector` for GPU HBM <-> Host-DRAM KV tiering, and the **POC-experiment-only** TraceLab predictor (`router-plugin/`, run standalone as `router-predictor-proxy`) emitting `PreRequest` (`E[T_llm]`) and `ResponseComplete` (`E[T_tool]`) latency hints. | Upstream inference serving and tiered KV offload/prefetch. The TraceLab predictor is strictly for this POC experiment; a production-grade online/ML predictor is follow-up work. |
| **Prometheus & Grafana** | Existing (Off-the-Shelf) | Scrapes `/metrics` from `vLLM`, `llm-d` EPP, Agent Substrate, and `xplane` into [`deploy/observability/grafana-cross-plane-dashboard.json`](deploy/observability/grafana-cross-plane-dashboard.json). | Replaces bespoke JavaScript dashboard charts with standard observability. |
| **`xplane` (Topology 1)** (`github.com/liu-cong/xplane`) | **New (Reusable)** | Thread-safe `X-Agent-Call-Id` replay store (zero duplicate upstream LLM dispatch), detached upstream LLM calls, Plane A `AteAPI` suspend/prewarm, and Plane B `SessionControlAPI` KV offload/prefetch. | Core reusable cross-plane orchestrator coordinating both idle windows without duplicate upstream inference. |
| **Session Router** ([`session-router/`](session-router/)) | **New (Topology Adapter / Shim)** | `691` LoC (`~700` LoC) OpenAI-compatible router: `/v1/models`, `X-Session-Id` -> actor mapping, SPIFFE mTLS, SSE tool-progress Markdown deltas, `IdleSuspender`, `/api/cpo/*` passthrough. | Thin headless adapter bridging LibreChat to Agent Substrate actors without owning a UI or chat DB. |
| **Retry Hook** ([`actor-shim/cpo_retry_hook.py`](actor-shim/cpo_retry_hook.py)) | **New (Topology Adapter / Shim)** | In-actor `httpx`/`aiohttp` shim stamping deterministic `X-Agent-Call-Id` and retrying mid-LLM `tunnel.Deactivate()` TCP drops or `503 X-CPO-Suspended: true`. | Prevents unmodified synchronous harnesses from crashing or duplicating LLM calls across mid-LLM `SuspendActor`. |

> **Scope note:** This POC implements the co-located Topology 1 variant of the [Cross-Plane Always-On Agent Co-Design Doc](https://docs.google.com/document/d/1LoRJpnDmBof1hgrDYo0T_aYr9jYO7ubMhiL1Ybmd2Mg/edit?usp=drivesdk&resourcekey=0-As34s4cNFZxGDH7UjYQAPg), reusing shared `xplane` (`https://github.com/liu-cong/xplane`, commit `5be62400`) in Topology 1 mode (`--infer-mode=direct-sync --in-actor-replay=true --actor-backend=ateapi-http --kv-backend=session-control --admin-addr=:9090`) and preserving the advisory header (`X-LLM-Wait-Estimate-Ms`, `X-Tool-Wait-Estimate-Ms`) and session-state (`POST /v1/sessions/{id}/state`) contracts.

## Measured Results Summary

### 1. Live GKE Fixed-Capacity Concurrent-Session Benchmark (100% Real, Zero Mocks)

Run live on GKE cluster `llmd-substrate-poc` (`europe-west4-a`, atespace `xplane-bench`): real `atenet-router` (SPIFFE mTLS) -> real `ateworker-gvisor` actors on fixed 4-slot `xplane-bench-pool` (`2` replicas x `4 vCPU / 8,448 MiB`, `2,000 mCPU / 4 GiB` per actor) -> real `xplane` -> real `router-predictor-proxy` -> real `agent-substrate-epp` -> real `2x gpu-vllm-decode` (`8x NVIDIA A100-SXM4-40GB`, `Qwen/Qwen3-32B`, `vllm/vllm-openai:v0.31.0`, `OffloadingConnector` with `128 GiB` Host-DRAM per pod). Source: [`bench/results/live_gke_capacity_results.json`](bench/results/live_gke_capacity_results.json).

| N | Arm | Sessions | Turns | Wall (s) | Turns/min | Out tok/s | Turn p50 / p90 (ms) | vLLM TTFT p50 / p90 (ms) | Peak Run / Susp | Actor Susp / Replay | KV Off / Prewarm | vLLM Prefix Hit | GPU->CPU (GB) | Breaker Open / Skip |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | `baseline` | 4/4 | 12/12 | 32.26 | 22.32 | 68.29 | 7798.3 / 15415.3 | 192.65 / 4750.0 | 4 / 3 | 0 / 0 | 0 / 0 | 80.51% | 18.16 | 0 / 0 |
| 4 | `plane_a_actor_only` | 4/4 | 12/12 | 34.20 | 21.05 | 75.42 | 8539.4 / 15553.1 | 190.00 / 4000.0 | 4 / 4 | 24 / 24 | 1 / 0 | 82.88% | 18.58 | 0 / 0 |
| 4 | `plane_b_kv_only` | 4/4 | 12/12 | 32.61 | 22.08 | 65.59 | 7802.8 / 15318.7 | 175.00 / 3000.0 | 4 / 3 | 0 / 0 | 8 / 8 | 85.38% | 18.04 | 0 / 0 |
| 4 | `combined_cross_plane` | 4/4 | 12/12 | 33.26 | 21.65 | 60.61 | 8064.2 / 15489.8 | 182.50 / 3500.0 | 4 / 4 | 19 / 19 | 12 / 7 | 84.27% | 18.04 | 0 / 0 |
| 8 | `baseline` | 4/8 | 12/24 | 32.62 | 22.07 | 71.15 | 7735.8 / 15351.8 | 191.67 / 4500.0 | 4 / 7 | 0 / 0 | 0 / 0 | 81.37% | 18.13 | 0 / 0 |
| 8 | `plane_a_actor_only` | **8/8** | **24/24** | 48.24 | 29.85 | 88.41 | 7694.0 / 27149.0 | 193.18 / 6125.0 | 4 / 8 | 11 / 11 | 0 / 0 | 80.06% | 35.89 | 2 / 36 |
| 8 | `plane_b_kv_only` | 6/8 | 18/24 | 35.14 | 30.73 | 85.31 | 7618.2 / 16121.3 | 183.33 / 1900.0 | 4 / 8 | 0 / 0 | 11 / 11 | 84.66% | 27.12 | 0 / 0 |
| 8 | `combined_cross_plane` | **8/8** | **24/24** | 43.19 | 33.34 | 84.10 | 4755.1 / 22525.0 | 172.86 / 2400.0 | 4 / 8 | 9 / 9 | 12 / 16 | 84.30% | 35.71 | 1 / 34 |
| 12 | `baseline` | 7/12 | 21/36 | 45.06 | 27.96 | 80.15 | 7671.8 / 26510.8 | 196.00 / 2380.0 | 4 / 11 | 0 / 0 | 0 / 0 | 78.95% | 32.15 | 0 / 0 |
| 12 | `plane_a_actor_only` | **12/12** | **36/36** | 70.52 | 30.63 | 98.04 | 7873.1 / 39662.2 | 190.00 / 5375.0 | 4 / 12 | 15 / 15 | 12 / 0 | 80.82% | 54.87 | 2 / 51 |
| 12 | `plane_b_kv_only` | 6/12 | 18/36 | 40.42 | 26.72 | 78.11 | 7540.9 / 16096.5 | 175.00 / 1840.0 | 4 / 11 | 0 / 0 | 12 / 12 | 85.35% | 27.72 | 0 / 0 |
| 12 | `combined_cross_plane` | **12/12** | **36/36** | 72.41 | 29.83 | 88.69 | 7777.1 / 41352.1 | 173.77 / 4800.0 | 4 / 11 | 14 / 14 | 37 / 33 | 87.04% | 55.49 | 2 / 67 |

![Live GKE Fixed-Capacity Benchmark: Concurrent Sessions Served and Sustained User Throughput](bench/results/live_gke_capacity_sweep.png)

![Live GKE Latency, vLLM TTFT, and Cross-Plane Control Telemetry](bench/results/live_gke_latency_and_resources.png)

- **Plane A breaks the 4-slot hard cap**: Without Plane A, `baseline` and `plane_b_kv_only` hit Agent Substrate `HTTP 503` (`turn_1:no_worker_room_503`), completing `4/8` and `6/8` at `N=8` and `7/12` and `6/12` at `N=12`. With Plane A (`plane_a_actor_only` and `combined_cross_plane`), **100% of sessions (`4/4`, `8/8`, `12/12`) complete** with `peak_running_actors <= 4`, **zero duplicate upstream LLM calls** (`replay_hits == actor_suspends` in all 6 Plane A/Combined cells), up to **`+51.1%` turns/min** at `N=8` (`33.34` vs. `22.07`), **`+22.3%` output tok/s** at `N=12` (`98.04` vs. `80.15`), and only `+3.1%` wall time at `N=4` (`33.26 s` vs. `32.26 s`).
- **Plane B lifts live `vLLM` prefix-cache hit rate and lowers TTFT**: Proactive prewarms (`7-33` live `prefetch_vllm_ok`; `1/34` error at `N=12` Combined, `0` errors elsewhere) raise prefix-cache hit rate by **`+2.9 to +8.1 pp`** (`+3.8 pp` at `N=4` and `+8.1 pp` at `N=12` in Combined: `84.27%-87.04%` vs. `78.95%-81.37%` baseline) and cut `vLLM` TTFT p50 by **`-5.3% to -11.3%`** in Combined (`172.86-182.50 ms` vs. `191.67-196.00 ms` baseline).
- **Live production discoveries**:
  - At `N=8` and `N=12`, transient `ResourceExhausted` responses on `ResumeActor` trip `xplane`'s shared `tool_breaker` (`1-2` opens, `34-67` short-circuited `SuspendActor` calls), capping oversubscribed throughput below its ceiling. Exempting `ResourceExhausted` on `ResumeActor` from tripping `SuspendActor`'s breaker (or splitting breakers) is a concrete next-step fix.
  - `vLLM v0.31.0` `OffloadingConnector` mirrored `18.04-55.49 GB` `GPU->CPU` across all arms (ignoring per-request `max_offload_tokens=0`), and `peak_kv_cache_usage_perc` stayed at `15.56%-36.20%` of the `8x A100` HBM pool (`0 MB` `CPU->GPU` reloads).

### 2. Complementary Offline Oracle-Ceiling & Sensitivity Analysis (TraceLab `v0.0.2` Replay)

To evaluate HBM-constrained (`80 GiB/replica`) concurrency ceilings, prewarm strategies, and threshold sweeps beyond the under-saturated `8x A100` HBM regime, we run a deterministic offline replay over 100 held-out TraceLab `v0.0.2` sessions (`2,330` rounds, GKE gRPC `64 ms` suspend / `293 ms` wake, Qwen3-32B `256 KiB/tok` / `24 GB/s` PCIe Gen5 physics). Source: [`bench/results/ablation_results.json`](bench/results/ablation_results.json).

| Arm | Actor vCPU-s Saved | Total HBM Saved | Tool-Idle HBM Freed | Sessions / 80 GiB HBM | Net Turn Overhead |
| --- | ---: | ---: | ---: | ---: | ---: |
| `baseline` | 0.00% | 0.00% | 0.00% | 3.96 (`1.000x`) | +0.000% |
| `plane_a_actor_only` | 38.80% | 0.00% | 0.00% | 3.96 (`1.000x`) | +1.180% |
| `plane_b_kv_only` (`1,500 ms` / `500 ms`) | 0.00% | 14.71% / **19.32%** | 59.95% / **78.77%** | 4.64 / **4.91** | +0.516% / +0.794% |
| `combined_cross_plane` (`predictor_mean`) | 38.80% | 14.71% | 59.95% | 4.64 (`1.172x`) | +1.696% |
| `combined_cross_plane` (`sse_frame1_streaming`) | **40.33%** | 14.71% | 59.95% | 4.64 (`1.172x`) | **+0.761%** |
| `combined_cross_plane` (`demand_wake_on_complete`) | **67.84%** | 14.71% | 59.95% | 4.64 (`1.172x`) | +2.116% |
| `oracle_upper_bound` | 67.85% | 21.39% | 87.18% | 5.04 (`1.272x`) | +0.000% |

The `sse_frame1_streaming` row is simulation-only. Topology 1 `xplane` at `5be62400` ships the `open-loop-timer` and `demand-wake` prewarm modes.

## Repository Layout

```text
cross-plane-always-on-poc/
|-- go.mod                          # Standalone Go module (router-plugin)
|-- router-plugin/                  # POC-only TraceLab LLM & Tool latency predictor + llm-d-router hooks
|   |-- tracelab.go                 # TraceLab JSONL loader and timing model
|   |-- predictor.go                # Empirical 3D LLM + per-tool latency predictors
|   |-- epp_plugin.go               # PreRequest and ResponseComplete advisory header hooks
|   |-- predictor_test.go           # Unit and holdout verification tests
|   |-- Dockerfile                  # Multi-stage distroless image for GKE deployment
|   `-- cmd/router-predictor-proxy/ # Standalone HTTP proxy (:8086)
|-- actor-shim/                     # In-actor transparent retry hook and local mock actor
|   |-- cpo_retry_hook.py           # httpx / aiohttp X-Agent-Call-Id transport and suspend retry
|   |-- mock_actor.py               # Local single-actor harness (:8087 API, :8088 ready)
|   `-- test_cpo_retry_hook.py      # Pytest suite for retry, validation, and replay behavior
|-- session-router/                 # Headless OpenAI-compatible Session Router (for LibreChat)
|   |-- server.py                   # GET /v1/models, POST /v1/chat/completions, IdleSuspender, /api/cpo/* (:8090)
|   |-- test_session_router.py      # Pytest suite for OpenAI endpoints, tool progress, IdleSuspender, xplane proxy
|   |-- Dockerfile                  # Container image for GKE deployment
|   `-- requirements.txt            # Python runtime dependencies
|-- bench/                          # Live GKE bench, offline ablation, and chart generators
|   |-- run_live_gke_capacity_bench.py # Live GKE 12-cell fixed-capacity concurrent-session benchmark
|   |-- generate_live_gke_charts.py # Generates live GKE PNG charts strictly from live_gke_capacity_results.json
|   |-- run_tracelab_ablation.py    # Deterministic 5-arm TraceLab v0.0.2 offline ablation
|   |-- generate_charts.py          # Generates offline PNG charts strictly from ablation_results.json
|   |-- test_ablation.py            # Pytest verification of split, causality, and invariants
|   `-- results/                    # Raw JSON results and rendered PNG charts
|-- deploy/
|   |-- gke/                        # Parameterized Kubernetes manifests + idempotent deploy script
|   |   |-- 01-router-predictor.yaml
|   |   |-- 02-cpo.yaml
|   |   |-- 03-librechat-and-session-router.yaml
|   |   `-- deploy.sh
|   `-- observability/
|       `-- grafana-cross-plane-dashboard.json  # Prometheus + Grafana dashboard for vLLM, EPP, Substrate, xplane
|-- scripts/
|   `-- run_local_demo.sh           # One-command local 4-service stack (+ optional --with-librechat)
`-- docs/
    |-- images/                     # Publication-grade architecture and sequence PNG diagrams
    |-- user_guide.md               # Detailed operational walkthrough, API ref, and troubleshooting
    |-- tech_report.md              # Full technical report with live GKE benchmark and offline sensitivity sweeps
    |-- blog_post_1_always_on_agent.md # Part 1 blog post: cloud-hosted always-on sandboxed agent & idle suspend
    `-- blog_post_2_cross_plane.md  # Part 2 blog post: cross-plane optimization & live GKE capacity results
```

## Prerequisites

- **Go 1.24+** (`go` in `PATH`). The shared `xplane` module declares `go 1.24`, and this repository's [`go.mod`](go.mod) declares `go 1.23`.
- **Shared `xplane`** (`https://github.com/liu-cong/xplane`, commit `5be62400`; default checkout path `$HOME/projects/xplane`, override with `XPLANE_DIR` or `XPLANE_BIN`)
- **Python 3.11+** and **`uv`** (`~/.local/bin/uv` or in `PATH`)
- **TraceLab `v0.0.2` replay dataset** (`replay_sessions.jsonl`; set `DATASET_PATH=/path/to/replay_sessions.jsonl`, defaults to `$HOME/projects/benchmarks/run-20261208-kv-demotion-poc/data/replay_sessions.jsonl`)
- **For GKE deployment and live benchmark only:** `kubectl`, `kubectl-ate`, `envsubst`, container images pushed to your registry, and valid `gcloud auth login` credentials

## Quickstart: One-Command Local Demo

Start all four services (`router-predictor-proxy`, shared `xplane` in Topology 1 mode, `mock_actor.py`, and headless `session-router`) with automatic cleanup on `Ctrl+C`:

```bash
./scripts/run_local_demo.sh
```

Once the readiness banner prints:

1. **Connect LibreChat (MIT, optional):** Pass `--with-librechat` (or `START_LIBRECHAT=1`) if Docker is available to launch MongoDB + LibreChat on **`http://localhost:3080`** configured via `librechat.yaml` (`endpoints.custom` pointed at `http://127.0.0.1:8090/v1` with `X-Session-Id: {{LIBRECHAT_BODY_CONVERSATIONID}}`).
2. **Or call the OpenAI API directly:** Query `GET http://127.0.0.1:8090/v1/models` and send streaming `POST http://127.0.0.1:8090/v1/chat/completions` turns with `X-Session-Id: demo-session-1`.
3. **Inspect live cross-plane telemetry:** Toggle Plane A/B live via `POST http://127.0.0.1:9090/v1alpha/config` (or `/api/cpo/config`), read counters from `/v1alpha/metrics`, stream SSE decisions from `/v1alpha/events`, and import [`deploy/observability/grafana-cross-plane-dashboard.json`](deploy/observability/grafana-cross-plane-dashboard.json) into Grafana.

## Running Tests and Benchmarks

```bash
# 1. Go unit and race tests (router-plugin)
go test -race ./router-plugin/...

# 2. Python unit tests (actor-shim, session-router, bench)
uv run --with pytest --with aiohttp --with httpx pytest \
  actor-shim/test_cpo_retry_hook.py \
  session-router/test_session_router.py \
  bench/test_ablation.py

# 3. Regenerate live GKE benchmark charts from committed raw JSON
uv run --with matplotlib --with numpy python3 bench/generate_live_gke_charts.py

# 4. Reproduce the complementary offline 5-arm TraceLab v0.0.2 ablation and charts
python3 bench/run_tracelab_ablation.py
uv run --with matplotlib --with numpy python3 bench/generate_charts.py
```

Steps 3 and 4 overwrite the committed PNG/JSON files in [`bench/results/`](bench/results/). Pass `--output-dir` to write elsewhere. To re-run the live 12-cell GKE benchmark inside `bench-driver` in atespace `xplane-bench`, execute [`bench/run_live_gke_capacity_bench.py`](bench/run_live_gke_capacity_bench.py).

## Deploying to GKE

Validate rendered manifests before touching any cluster:

```bash
./deploy/gke/deploy.sh --dry-run
```

Deploy to a cluster with Agent Substrate and `llm-d` installed (`01-router-predictor.yaml`, `02-cpo.yaml`, and `03-librechat-and-session-router.yaml`):

```bash
./deploy/gke/deploy.sh
kubectl -n llm-d-agent-substrate port-forward svc/librechat 3080:3080
```

> **Status:** The live cross-plane stack (`xplane`, `router-predictor-proxy`, `xplane-bench-pool`, `agent-substrate-epp`, and `2x gpu-vllm-decode`) has been deployed and validated end-to-end on GKE (`llmd-substrate-poc`, `europe-west4-a`, atespace `xplane-bench`), producing the 12-cell capacity sweep in [`bench/results/live_gke_capacity_results.json`](bench/results/live_gke_capacity_results.json). See [User Guide section 7](docs/user_guide.md#7-deploying-to-gke) for cluster prerequisites and rollout flags.

## Documentation

- [Blog Post 1: Cloud-Hosted Always-On Coding Agent](docs/blog_post_1_always_on_agent.md): end-to-end architecture with LibreChat (MIT), headless `session-router`, Agent Substrate, `llm-d`, automatic `IdleSuspender`, and a live E2E multi-turn screenshot.
- [Blog Post 2: Cross-Plane Optimization on Fixed Hardware](docs/blog_post_2_cross_plane.md): `xplane` dual-plane coordination, live GKE 12-cell capacity benchmark results, complementary offline HBM sweeps, and single-actor mid-LLM suspension appendix.
- [User Guide](docs/user_guide.md): step-by-step UI walkthrough, API and header reference, benchmark reproduction, harness integration, GKE deployment, and troubleshooting.
- [Technical Report](docs/tech_report.md): live GKE fixed-capacity benchmark, production discoveries, architecture, complementary offline TraceLab sensitivity sweeps, and follow-ups.

## Sources and References

Each metric and contract claim above maps to a primary source.

| Claim | Primary source |
| --- | --- |
| Public co-design doc and dual-plane contracts | [Cross-Plane Always-On Agent Co-Design Doc](https://docs.google.com/document/d/1LoRJpnDmBof1hgrDYo0T_aYr9jYO7ubMhiL1Ybmd2Mg/edit?usp=drivesdk&resourcekey=0-As34s4cNFZxGDH7UjYQAPg) |
| Live GKE 12-cell capacity sweep, TTFT, prefix hit rate, and `tool_breaker` telemetry | [`bench/results/live_gke_capacity_results.json`](bench/results/live_gke_capacity_results.json), written by [`bench/run_live_gke_capacity_bench.py`](bench/run_live_gke_capacity_bench.py) |
| Live GKE charts | [`bench/generate_live_gke_charts.py`](bench/generate_live_gke_charts.py) -> [`live_gke_capacity_sweep.png`](bench/results/live_gke_capacity_sweep.png), [`live_gke_latency_and_resources.png`](bench/results/live_gke_latency_and_resources.png) |
| Complementary offline 5-arm table, threshold sweep, wake strategies | [`bench/results/ablation_results.json`](bench/results/ablation_results.json), written by [`bench/run_tracelab_ablation.py`](bench/run_tracelab_ablation.py) |
| Split sizes (`100` test sessions, `2,330` rounds) and predictor accuracy | [`bench/results/predictor_accuracy.json`](bench/results/predictor_accuracy.json) (`provenance`, `holdout_evaluation`) |
| LLM timing model (`120 ms` TTFT, `12,000 tok/s` prefill, `50 tok/s` decode), `256 KiB/tok`, `24 GB/s`, `64 ms` / `293 ms` | `physics_constants` in [`bench/results/ablation_results.json`](bench/results/ablation_results.json) |
| Median context `58,615` tokens (p90 `134,439.7`) | `replay_subset.input_tokens_total` in `tracelab_profile.json` (TraceLab `v0.0.2` replay corpus profile) |
| TraceLab `v0.0.2` dataset | <https://github.com/uw-syfi/TraceLab/releases/tag/v0.0.2>; replay corpus `replay_sessions.jsonl` (SHA-256 `47c35596add1b26f1b0fc500f77ac0ee4857e9382d9c7e91130f56d9d7432564`) |
| Shared `xplane` commit `5be62400` | <https://github.com/liu-cong/xplane/commit/5be6240099fd589b35eebc094f8f25cb49ec4879> |
| Topology 1 flags, replay flow, prewarm modes | [`examples/in-actor-replay/README.md`](https://github.com/liu-cong/xplane/blob/5be6240099fd589b35eebc094f8f25cb49ec4879/examples/in-actor-replay/README.md), [`docs/architecture.md`](https://github.com/liu-cong/xplane/blob/5be6240099fd589b35eebc094f8f25cb49ec4879/docs/architecture.md) section 1.5, and manifest [`xplane-topo1.yaml`](https://github.com/liu-cong/xplane/blob/5be6240099fd589b35eebc094f8f25cb49ec4879/examples/in-actor-replay/xplane-topo1.yaml) |
| Exact `xplane` flags used here | [`scripts/run_local_demo.sh`](scripts/run_local_demo.sh) and [`deploy/gke/02-cpo.yaml`](deploy/gke/02-cpo.yaml) |
| POC-only advisory headers and predictor endpoints | [`router-plugin/epp_plugin.go`](router-plugin/epp_plugin.go) |
| `X-Agent-Call-Id` stamping and suspend retry | [`actor-shim/cpo_retry_hook.py`](actor-shim/cpo_retry_hook.py) |
| `tunnel.Deactivate()` before checkpoint | [`cmd/ateworker-gvisor/main.go` line 850](https://github.com/agent-substrate/substrate/blob/v1.0.0/cmd/ateworker-gvisor/main.go#L850) in Agent Substrate `v1.0.0` |
| Headless Session Router OpenAI & `/api/cpo/*` routes | [`session-router/server.py`](session-router/server.py) |
| Grafana cross-plane dashboard | [`deploy/observability/grafana-cross-plane-dashboard.json`](deploy/observability/grafana-cross-plane-dashboard.json) |
| LibreChat (MIT) + MongoDB + Session Router GKE manifest | [`deploy/gke/03-librechat-and-session-router.yaml`](deploy/gke/03-librechat-and-session-router.yaml) |

Calibration note: the `64 ms` / `293 ms` offline lifecycle timings come from earlier POC runs and have no raw log in this repository. Both [`router-plugin/tracelab.go`](router-plugin/tracelab.go) and [`bench/run_tracelab_ablation.py`](bench/run_tracelab_ablation.py) align on the same modeled prefill rate (`12,000 tok/s`).

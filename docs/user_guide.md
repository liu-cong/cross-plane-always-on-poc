# Cross-Plane Always-On Agents User Guide

This guide covers running the local four-service demo with **LibreChat (MIT)** and the Headless Session Router, monitoring live cross-plane telemetry in Grafana and via `xplane`'s admin API, reproducing all benchmarks and tests, integrating the retry hook into an agent harness, deploying to GKE, and diagnosing common issues. Section 9 lists the source file behind every command, endpoint, and number.

---

## 1. Prerequisites

Verify your local toolchain before running scripts:

```bash
go version
uv --version
ls -lh "${DATASET_PATH:-$HOME/projects/benchmarks/run-20261208-kv-demotion-poc/data/replay_sessions.jsonl}"
```

Requirements:

- **Go 1.24+** in `PATH` (used to build `./router-plugin/cmd/router-predictor-proxy` and the shared `xplane` binary if not prebuilt). The `xplane` module declares `go 1.24`, and this repository's [`go.mod`](../go.mod) declares `go 1.23`.
- **Shared `xplane`** (`https://github.com/liu-cong/xplane`, commit `5be62400`, replacing our retired duplicate `cpo/` package). Defaults to `$HOME/projects/xplane` (`XPLANE_DIR` / `XPLANE_BIN`).
- **`uv`** installed at `~/.local/bin/uv` or in `PATH` (automatically provisions isolated Python `aiohttp`, `httpx`, `pytest`, `matplotlib`, and `numpy` environments without mutating system Python).
- **TraceLab `v0.0.2` dataset** (`replay_sessions.jsonl`, 200 stratified sessions). If the file lives at a different path, export `DATASET_PATH=/path/to/replay_sessions.jsonl`.

---

## 2. Running the One-Command Local Demo

Run the local launcher ([`scripts/run_local_demo.sh`](../scripts/run_local_demo.sh)) from the repository root:

```bash
./scripts/run_local_demo.sh
```

The script compiles `router-predictor-proxy` into a temporary directory (and builds shared `xplane` if not prebuilt), starts all four services, waits for every health endpoint, and shuts down all child processes cleanly on `Ctrl+C`. With a prebuilt `xplane` binary and a warm `uv` cache, the readiness banner prints in about 15 to 17 seconds.

| Service | Default Port | Readiness URL | Role |
| --- | --- | --- | --- |
| `router-predictor-proxy` | `8086` | `http://127.0.0.1:8086/healthz` | Fits TraceLab LLM/tool predictors and runs mock LLM & SessionControl backend |
| `xplane` (Topology 1) | `8085` data / `9090` admin | `http://127.0.0.1:9090/readyz` | Shared `xplane` orchestrator (`--infer-mode=direct-sync --in-actor-replay=true --actor-backend=ateapi-http --kv-backend=session-control --admin-addr=:9090`) |
| `mock_actor.py` | `8087` (`8088` ready) | `http://127.0.0.1:8088/ready` | Single-actor sandbox harness wrapped with `cpo_retry_hook.py` + `ateapi-http` |
| `session-router/server.py` | `8090` | `http://127.0.0.1:8090/healthz` | Headless OpenAI-compatible Session Router (`GET /v1/models`, `POST /v1/chat/completions`, `IdleSuspender`, `/api/cpo/*` passthrough) |
| LibreChat (MIT, optional `--with-librechat` / `START_LIBRECHAT=1`) | `3080` (`27017` MongoDB) | `http://127.0.0.1:3080/health` | Upstream `ghcr.io/danny-avila/librechat:latest` + `mongo:7` chat UI (zero-wake MongoDB history + model dropdown = Harness Runtime picker via `librechat.yaml`) |

The local demo is fully mocked below `xplane`. The LLM, the SessionControl KV API, and the `ateapi-http` suspend and resume endpoints are local stand-ins, so no GPU, vLLM, or gVisor sandbox is involved.

### Useful Environment Overrides

Override ports, thresholds, LibreChat auto-launch, or tool simulation speed inline when launching the demo:

```bash
SUSPEND_THRESHOLD_MS=500 \
KV_OFFLOAD_THRESHOLD_MS=500 \
MOCK_TOOL_LATENCY_SCALE=0.5 \
SESSION_ROUTER_PORT=8091 \
START_LIBRECHAT=1 \
  ./scripts/run_local_demo.sh
```

Note that `scripts/run_local_demo.sh` defaults `SUSPEND_THRESHOLD_MS` to `1000` ms and `KV_OFFLOAD_THRESHOLD_MS` to `1500` ms for readable interactive demos, while `router-predictor-proxy`, `bench/run_tracelab_ablation.py`, the `xplane` flag defaults, and the GKE manifests ([`deploy/gke/01-router-predictor.yaml`](../deploy/gke/01-router-predictor.yaml) and [`deploy/gke/02-cpo.yaml`](../deploy/gke/02-cpo.yaml)) all set `500` ms and `1500` ms. The demo also defaults `PREWARM_MODE=open-loop-timer`, `PREWARM_LEAD_MS=400`, and `MOCK_TOOL_LATENCY_SCALE=0.4`.

---

## 3. Walkthrough: LibreChat (MIT), Headless Session Router, and Grafana

Instead of maintaining a custom frontend or chat-transcript database, the POC pairs **LibreChat (MIT)** (`ghcr.io/danny-avila/librechat:latest`, with MongoDB for persistent transcripts, an official Helm chart, and OIDC/SSO support) with the lean **Headless Session Router** ([`session-router/server.py`](../session-router/server.py)) and **Prometheus + Grafana** ([`deploy/observability/grafana-cross-plane-dashboard.json`](../deploy/observability/grafana-cross-plane-dashboard.json)).

### Step 1: Connect LibreChat (or Any OpenAI Client)

Launch with `--with-librechat` (or `START_LIBRECHAT=1`) if Docker is available, or configure an existing LibreChat instance via `librechat.yaml` `endpoints.custom` pointed at `session-router`:

```yaml
version: 1.2.1
cache: true
endpoints:
  custom:
    - name: "Always-On Agent"
      apiKey: "local-demo-key"
      baseURL: "http://127.0.0.1:8090/v1"
      models:
        default: ["mock-actor-cpo"]
        fetch: true
      titleConvo: false
      summarize: false
      headers:
        X-Session-Id: "{{LIBRECHAT_BODY_CONVERSATIONID}}"
      modelDisplayLabel: "Always-On Agent"
```

Open **`http://localhost:3080`** in your browser:

- **Zero-wake chat history:** LibreChat stores conversation transcripts in MongoDB, so browsing past sessions never wakes suspended Agent Substrate actors.
- **Harness Runtime picker (`GET /v1/models`):** With `fetch: true`, LibreChat's model dropdown queries `GET /v1/models` on `session-router`, which lists `mock-actor-cpo` locally or discovered Agent Substrate `ActorTemplate` names on GKE (`kubectl ate get actor-templates`).
- **Session-to-actor mapping (`X-Session-Id`):** `librechat.yaml` forwards `X-Session-Id: {{LIBRECHAT_BODY_CONVERSATIONID}}` on every turn, and `session-router` maps `(session_id, model)` to a deterministic Kubernetes-safe actor name (`agent-<sha256[:8]>`).

### Step 2: Trigger a Full Cross-Plane Turn

Send a prompt in LibreChat (or directly via `curl` against `http://127.0.0.1:8090/v1/chat/completions`) that triggers a shell tool call (for example: `Run bash tests on the repository and summarize the output`):

```bash
curl -N -X POST http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H 'X-Session-Id: demo-session-1' \
  -d '{
    "model": "mock-actor-cpo",
    "stream": true,
    "messages": [{"role": "user", "content": "Run bash tests on the repository and summarize the output"}]
  }'
```

During the turn:

- **Live tool progress in Markdown:** `session-router` translates `event: agent.tool.progress` and `event: hermes.tool.progress` SSE events into readable Markdown status lines inside OpenAI `delta.content` chunks so LibreChat renders tool execution natively without custom frontend code.
- **Plane A (mid-LLM suspend & `< 2 ms` replay):** `xplane` predicts `E[T_llm] >= suspend_threshold_ms`, detaches the upstream LLM call, calls `SuspendActor`, and answers `503 X-CPO-Suspended: true`. `mock_actor.py` retries the same `X-Agent-Call-Id` through `cpo_retry_hook.py` and receives the cached `200 OK` (`X-CPO-Replay-Hit: true`) in `< 2 ms`.
- **Plane B (mid-tool KV offload & prewarm):** `router-predictor-proxy` inspects `tool_calls` (`Bash`), predicts `E[T_tool] > kv_offload_threshold_ms`, and `xplane` triggers KV offload to Host-DRAM followed by a scheduled HBM prefetch before the tool finishes.

### Step 3: Live Control, Telemetry, and Grafana Dashboard

Inspect or mutate `xplane` live via `curl` (either directly on `:9090` or through `session-router`'s `/api/cpo/*` passthrough on `:8090`):

```bash
# Read current runtime config from xplane admin plane
curl -s http://127.0.0.1:9090/v1alpha/config | python3 -m json.tool

# Disable Plane A live without restarting services
curl -s -X POST http://127.0.0.1:9090/v1alpha/config \
  -H 'Content-Type: application/json' \
  -d '{"plane_a_enabled": false}' | python3 -m json.tool

# Lower KV offload threshold to 500 ms live (captures Codex exec_command)
curl -s -X POST http://127.0.0.1:9090/v1alpha/config \
  -H 'Content-Type: application/json' \
  -d '{"kv_offload_threshold_ms": 500}' | python3 -m json.tool

# Read live counters
curl -s http://127.0.0.1:9090/v1alpha/metrics | python3 -m json.tool

# Stream live SSE decision events
curl -N http://127.0.0.1:9090/v1alpha/events
```

For cluster-wide observability, import [`deploy/observability/grafana-cross-plane-dashboard.json`](../deploy/observability/grafana-cross-plane-dashboard.json) into Grafana (pointing Prometheus at `vLLM`, `llm-d` EPP, Agent Substrate, and `xplane` `/metrics`). The dashboard tracks **vLLM HBM Prefix Cache Hit Rate**, **Host-DRAM KV Offload (`CPU_to_GPU` / `GPU_to_CPU`)**, **`llm-d` EPP Queue & TTFT**, and **`xplane` Counters (`actor_suspends`, `replay_hits`, `kv_offloads`, `kv_prewarms`)**.

---

## 4. Reproducing Benchmarks and Tests

### Unit and Concurrency Test Suite

Run all Go race-detector tests and Python pytest suites from the repository root:

```bash
go test -race ./router-plugin/...

uv run --with pytest --with aiohttp --with httpx pytest \
  actor-shim/test_cpo_retry_hook.py \
  session-router/test_session_router.py \
  bench/test_ablation.py
```

All Go race-detector tests (`8` tests in `router-plugin/`) and Python pytest suites (`19` in `actor-shim/`, `12` in `bench/`, plus `session-router/test_session_router.py`) should pass with zero errors.

### 5-Arm TraceLab `v0.0.2` Ablation and Charts

Recompute `bench/results/ablation_results.json` and `bench/results/predictor_accuracy.json` on the 50/50 stratified TraceLab split (100 train sessions / 100 held-out test sessions, 2,330 test rounds) with [`bench/run_tracelab_ablation.py`](../bench/run_tracelab_ablation.py):

```bash
python3 bench/run_tracelab_ablation.py \
  --dataset "${DATASET_PATH:-/path/to/replay_sessions.jsonl}" \
  --output-dir bench/results
```

The ablation is deterministic. A rerun reproduces both committed JSON files exactly, apart from the `generated_at_utc` timestamp.

Regenerate both publication charts strictly from `bench/results/ablation_results.json` with [`bench/generate_charts.py`](../bench/generate_charts.py):

```bash
uv run --with matplotlib --with numpy python3 bench/generate_charts.py \
  --input bench/results/ablation_results.json \
  --output-dir bench/results
```

Outputs:

- [`bench/results/ablation_results.json`](../bench/results/ablation_results.json)
- [`bench/results/predictor_accuracy.json`](../bench/results/predictor_accuracy.json)
- [`bench/results/ablation_savings.png`](../bench/results/ablation_savings.png)
- [`bench/results/latency_overhead_and_sensitivity.png`](../bench/results/latency_overhead_and_sensitivity.png)

### Live Shared `xplane` (Topology 1) HTTP Microbenchmark

Measure real HTTP proxy latency and `< 2 ms` replay-cache hit latency across all four live modes (`baseline`, `plane_a_actor_only`, `plane_b_kv_only`, `combined_cross_plane`) against the compiled shared `xplane` binary (`github.com/liu-cong/xplane`, commit `5be62400`, Topology 1 mode) paired with `router-predictor-proxy`:

By default, [`bench/cpo_e2e_bench.py`](../bench/cpo_e2e_bench.py) spawns real compiled `xplane`, `router-predictor-proxy`, and an in-process `ateapi-http` server automatically on ephemeral ports (pass `--cpo-url http://127.0.0.1:8085 --cpo-admin-url http://127.0.0.1:9090` to target an already-running stack instead). The `ateapi-http` server is a stub that only counts suspend and resume calls, and the LLM is the proxy's mock backend (`25 ms`). The benchmark therefore measures the `xplane` control path, not real checkpoint or inference time.

```bash
python3 bench/cpo_e2e_bench.py \
  --rounds 10 \
  --repeats 5 \
  --wake-retry-delay-ms 30 \
  --output bench/results/cpo_e2e_results.json
```

Verified reference numbers ([`bench/results/cpo_e2e_results.json`](../bench/results/cpo_e2e_results.json), clean `xplane` `vcs.revision=5be62400`, `vcs.modified=false`): `0` errors across `200` turns, `100` stub `ateapi` suspends and `100` resumes, `baseline` `28.40 ms` median turn p50 (`[28.32..28.68] ms`), `plane_a_actor_only` `34.56 ms` turn p50 (`[34.42..34.93] ms`) / `1.41 ms` replay-hit p50 (`[1.29..1.57] ms`, `50/50` hits), `plane_b_kv_only` `28.52 ms` turn p50 (`[28.42..28.82] ms`, `50` KV offloads / `45` prewarms), and `combined_cross_plane` `34.62 ms` turn p50 (`[34.30..34.86] ms`) / `1.40 ms` replay-hit p50 (`[1.27..1.43] ms`, `50/50` hits, `50` KV offloads / `49` prewarms). Plane A turn times include the fixed `30 ms` client retry delay. Expect minor run-to-run host scheduling variance in replay-hit p50 and KV prewarm timing.

---

## 5. Integrating `cpo_retry_hook.py` Into an Agent Harness

To enable mid-LLM actor suspension for Hermes or OpenCode without modifying core agent loops, route outbound `/v1/chat/completions` and `/v1/responses` calls through [`actor-shim/cpo_retry_hook.py`](../actor-shim/cpo_retry_hook.py):

- **Hermes (`httpx`):** Call `install_httpx_cpo_hook()` from `sitecustomize.py`, or mount `CPORetryTransport` / `AsyncCPORetryTransport` on the `httpx` client.
- **OpenCode / custom async services (`aiohttp`):** Use `aiohttp_post_with_cpo_retry()` inside a `CallIdSequence.turn_context(session_id, actor_name=...)` block.

Key environment variables recognized by `CPORetryConfig.from_env()`:

| Variable | Default | Purpose |
| --- | --- | --- |
| `CPO_RETRY_ENABLED` | `true` | Enable or bypass mid-LLM suspend retries |
| `MODEL_BASE_URL` / `CPO_URL` | `""` | `xplane` base URL receiving completion requests |
| `ACTOR_NAME` / `HOSTNAME` | `""` | Actor identifier sent in `X-Actor-Name` |
| `CPO_RETRY_MAX_ATTEMPTS` | `8` | Maximum retry attempts after suspend disconnect or `503 X-CPO-Suspended` |
| `CPO_RETRY_INITIAL_BACKOFF_S` | `0.05` | Initial exponential backoff delay in seconds |
| `CPO_RETRY_BACKOFF_MULTIPLIER` | `1.6` | Growth factor applied to the backoff delay on each retry |
| `CPO_RETRY_MAX_BACKOFF_S` | `2.0` | Maximum per-attempt backoff cap in seconds |
| `CPO_RETRY_MAX_WAIT_S` | `120.0` | Total retry deadline across all attempts |

Non-suspend errors (`4xx`, `500`, or plain `503` without `X-CPO-Suspended: true`) never retry and fail immediately. `install_httpx_cpo_hook()` does nothing when `MODEL_BASE_URL` and `CPO_URL` are both unset.

In this repository the hook runs under `pytest` and inside `mock_actor.py`. It has not yet been exercised inside a real Hermes or OpenCode sandbox.

---

## 6. HTTP API and Header Reference

### `xplane` Endpoints (`:8085` data / `:9090` admin)

Sources: `pkg/cpo/orchestrator.go` (`serveData`, `serveAdmin`) and [`docs/architecture.md`](https://github.com/liu-cong/xplane/blob/5be6240099fd589b35eebc094f8f25cb49ec4879/docs/architecture.md) in `xplane` at `5be62400`.

| Method & Path | Purpose |
| --- | --- |
| `POST :8085/v1/chat/completions`, `POST :8085/v1/responses` | Proxies inference with Plane A suspend/replay and Plane B KV offload/prewarm |
| `POST :8085/v1/sessions/{id}/state` | Updates explicit lifecycle state (`open`, `idle`, `archive`). The terminal `delete` state returns `403` on the data plane |
| `DELETE :9090/v1alpha/sessions/{id}` | Deletes a session (admin plane only) |
| `GET :9090/v1alpha/config`, `POST :9090/v1alpha/config` | Reads or patches live `RuntimeConfig` (Plane A/B toggles, thresholds, prewarm mode) |
| `GET :9090/v1alpha/metrics` | Returns live JSON counters (`actor_suspends_triggered`, `replay_hits`, `kv_offloads_triggered`, `kv_prefetches_triggered`) |
| `GET :9090/v1alpha/events` | Streams real-time SSE cross-plane decision events |
| `GET :9090/healthz`, `GET :9090/readyz` | Returns service health and readiness status |

The data port (`:8085`) does not serve `/healthz`, `/readyz`, or any `/v1alpha/*` route.

### Router Predictor Proxy Endpoints (`:8086`)

Source: `NewProxyHandler` in [`router-plugin/epp_plugin.go`](../router-plugin/epp_plugin.go).

| Method & Path | Purpose |
| --- | --- |
| `POST /v1/predict/llm` | Runs `PreRequest` LLM wait prediction |
| `POST /v1/predict/tool` | Runs `ResponseComplete` tool-wait and KV offload prediction |
| `GET /v1/predictor/stats` | Returns fitted session, round, bucket, and tool-table statistics |
| `GET /healthz` | Service readiness check |
| `POST /v1/chat/completions`, `POST /v1/responses` | Proxies inference to `UPSTREAM_URL`, or to the mock LLM backend when `MOCK_BACKEND=true` |
| `POST /v1alpha/sessions/{id}/archive`, `POST /v1alpha/sessions/{id}/prefetch`, `GET /v1alpha/sessions` | Mock SessionControl KV backend used by the local demo and the microbenchmark |

### Headless Session Router Endpoints (`:8090`)

Source: [`session-router/server.py`](../session-router/server.py).

| Method & Path | Purpose |
| --- | --- |
| `GET /v1/models` | Returns OpenAI-compatible model list (`mock-actor-cpo` in local demo mode or discovered Agent Substrate `ActorTemplate` names on GKE) powering LibreChat's Harness Runtime picker |
| `POST /v1/chat/completions` | Routes OpenAI streaming and non-streaming turns to the deterministic actor for `(X-Session-Id, model)` via SPIFFE mTLS `atenet-router` (or `LOCAL_ACTOR_URL`), translating `agent.tool.progress` / `hermes.tool.progress` SSE events into Markdown `delta.content` chunks |
| `GET /api/cpo/config`, `POST /api/cpo/config` | Proxies `xplane` `GET` and `POST /v1alpha/config` |
| `GET /api/cpo/metrics` | Proxies `xplane` `GET /v1alpha/metrics` |
| `GET /api/cpo/events` | Proxies the `xplane` SSE stream `GET /v1alpha/events` |
| `GET /healthz`, `GET /readyz` | Session Router health and readiness |

### Cross-Plane HTTP Headers

Sources: [`router-plugin/epp_plugin.go`](../router-plugin/epp_plugin.go), [`actor-shim/cpo_retry_hook.py`](../actor-shim/cpo_retry_hook.py), [`session-router/server.py`](../session-router/server.py), and `pkg/protocol/types.go` in `xplane`.

- **Session routing (LibreChat to Session Router):** `X-Session-Id` (forwarded by `librechat.yaml` via `{{LIBRECHAT_BODY_CONVERSATIONID}}`), `ate-target-actor` (`<atespace>/<actor_name>` on `atenet-router`).
- **Request identity (actor to `xplane`):** `X-Agent-Call-Id` (`<session_id>:<turn_seq>:<call_seq>`), `X-Session-Id` (or `X-Agent-Session-Id`), `X-Actor-Name`.
- **Plane A advisory & replay:** `X-LLM-Wait-Estimate-Ms`, `X-LLM-Queue-Depth`, `X-CPO-Suspend-Recommended`, `X-CPO-Suspended` (sent with `Retry-After` on the `503`), `X-CPO-Replay-Hit`.
- **Plane B advisory:** `X-Tool-Wait-Estimate-Ms`, `X-Tool-Predicted-Name`, `X-KV-Offload-Recommended`, `X-KV-Prewarm-Delay-Ms`.

---

## 7. Deploying to GKE

The `deploy/gke/` directory deploys `router-predictor-proxy` ([`01-router-predictor.yaml`](../deploy/gke/01-router-predictor.yaml)), the shared `xplane` orchestrator ([`02-cpo.yaml`](../deploy/gke/02-cpo.yaml), Topology 1 mode), and **LibreChat (MIT) + MongoDB + Headless Session Router** ([`03-librechat-and-session-router.yaml`](../deploy/gke/03-librechat-and-session-router.yaml)) into a GKE cluster running Agent Substrate and `llm-d`. The `xplane` manifest follows the upstream Topology 1 example [`examples/in-actor-replay/xplane-topo1.yaml`](https://github.com/liu-cong/xplane/blob/5be6240099fd589b35eebc094f8f25cb49ec4879/examples/in-actor-replay/xplane-topo1.yaml). Import [`deploy/observability/grafana-cross-plane-dashboard.json`](../deploy/observability/grafana-cross-plane-dashboard.json) into your cluster's Grafana instance for unified telemetry.

> **Status:** `--dry-run` passes with zero unresolved template variables; `deploy.sh` gzips `replay_sessions.jsonl` into `replay_sessions.jsonl.gz` (< 700 KB), [`router-plugin/Dockerfile`](../router-plugin/Dockerfile) builds the distroless proxy image, and the LibreChat + `session-router` + `hermes` gVisor + `llm-d` (`Qwen/Qwen3-32B`) path has been validated live end-to-end on GKE. Ensure prerequisites 1 to 7 below are in place before deploying.

### Cluster Prerequisites

In the target namespace (`llm-d-agent-substrate` by default):

1. Namespace label `ate.dev/api-access=true`.
2. Secret `hermes-api-key` containing key `HERMES_API_KEY`, and Secret `librechat-secrets` containing keys `CREDS_KEY` (32-byte hex), `CREDS_IV` (16-byte hex), `JWT_SECRET` (32-byte hex), and `JWT_REFRESH_SECRET` (32-byte hex).
3. ConfigMap `interactive-egress-policy` containing `egress-policy.yaml`.
4. Agent Substrate access policy granting `editor` on `${INTERACTIVE_ATESPACE}` (`agent-hermes-interactive`) to ServiceAccounts `cpo` and `session-router`.
5. `atenet-router` `--ingress-allowed-spiffe-ids` allowlist including `spiffe://cluster.local/ns/<namespace>/sa/session-router`.
6. Container images built and pushed to `${IMAGE_REPO}` (defaults to `europe-west4-docker.pkg.dev/${PROJECT_ID:-your-gcp-project}/llmd-poc`, tag `${IMAGE_TAG}` = `latest`):
   - `router-predictor-proxy` built from [`router-plugin/Dockerfile`](../router-plugin/Dockerfile) (multi-stage Go distroless, UID 10001, `DATASET_PATH=/etc/tracelab/replay_sessions.jsonl.gz`).
   - `session-router` built from [`session-router/Dockerfile`](../session-router/Dockerfile).
   - `xplane` at `${XPLANE_IMAGE}` (defaults to `${IMAGE_REPO}/xplane:v0.1.0`; override with `XPLANE_IMAGE` or `CPO_IMAGE` after building from `xplane` commit `5be62400`).
   - LibreChat pulls upstream `ghcr.io/danny-avila/librechat:latest` directly alongside `mongo:7` (configured via the `librechat-config` ConfigMap with `baseURL: http://session-router:8090/v1`, `fetch: true`, and `X-Session-Id: {{LIBRECHAT_BODY_CONVERSATIONID}}`). For production OIDC/SSO and HA, deploy via LibreChat's official Helm chart.
7. ConfigMap `tracelab-replay-dataset` holding `replay_sessions.jsonl.gz`. `deploy.sh` automatically compresses `${TRACELAB_DATASET_FILE}` with `gzip -c -9` (~156 KiB, enforced `< 700,000` bytes so base64-encoded ConfigMap data stays well under the Kubernetes 1 MiB etcd limit) and `router-plugin/tracelab.go` loads `.jsonl.gz` transparently.

### Endpoint Defaults

[`deploy/gke/deploy.sh`](../deploy/gke/deploy.sh) substitutes these variables into the manifests and fails hard during `--dry-run` if any `${VAR}` remains unresolved. Override any variable inline.

| Variable | Default | Notes (`llmd-substrate-poc`, 2026-12-14) |
| --- | --- | --- |
| `NAMESPACE` | `llm-d-agent-substrate` | Namespace exists |
| `IMAGE_REPO` | `europe-west4-docker.pkg.dev/${PROJECT_ID:-your-gcp-project}/llmd-poc` | Also accepts `IMAGE_REGISTRY` fallback |
| `XPLANE_IMAGE` | `${IMAGE_REPO}/xplane:v0.1.0` | Also accepts `CPO_IMAGE` fallback |
| `UPSTREAM_LLMD_URL` | `http://agent-substrate-epp.${NAMESPACE}.svc:80` | Matches `agent-substrate-epp` service (`:80`) |
| `SESSION_CONTROL_URL` | `http://agent-substrate-epp.${NAMESPACE}.svc:9002` | Matches `agent-substrate-epp` SessionControl port (`:9002`) |
| `ATE_API_ENDPOINT` | `https://api.ate-system.svc:443` | Matches `api` service in `ate-system` (`:443`) |
| `GATEWAY_ATE_API_ENDPOINT` | `api.ate-system.svc:443` | Passed to `session-router` |
| `ATENET_ADDR` | `atenet-router.ate-system.svc:443` | Matches `atenet-router` (`:443`) |
| `WAKE_URL_TEMPLATE` | `https://${ATENET_ADDR}/actors/%s/ready` | Uses HTTPS on `atenet-router` `:443` |
| `CPO_ACTOR_BACKEND` | `ateapi-http` | Not yet validated against a live cluster API |
| `INTERACTIVE_ATESPACE` | `agent-hermes-interactive` | Target Agent Substrate atespace |
| `ACTOR_TEMPLATE` | `hermes-interactive` | Target actor template |
| `MODEL_NAME` | `Qwen/Qwen3-32B` | Target served model |
| `GUIDE_NAME` | `agent-substrate` | Target `llm-d` guide label |

### Dry-Run Validation

Render and inspect all substituted manifests without mutating the cluster:

```bash
./deploy/gke/deploy.sh --dry-run
```

### Live Cluster Deployment

Authenticate with GCP, select the target cluster context, apply manifests, and wait for rollouts:

```bash
gcloud auth login
kubectl config use-context "gke_<your-gcp-project>_europe-west4-a_llmd-substrate-poc"
./deploy/gke/deploy.sh
```

`deploy.sh` applies to whichever context `kubectl config current-context` reports, so set the context first.

Port-forward LibreChat to your workstation:

```bash
kubectl -n llm-d-agent-substrate port-forward svc/librechat 3080:3080
```

Open `http://localhost:3080`.

---

## 8. Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| `ERROR: uv not found` in `run_local_demo.sh` | `uv` is not in `~/.local/bin/uv` or `PATH` | Install `uv` or set `UV_BIN=/path/to/uv ./scripts/run_local_demo.sh` |
| `ERROR: TraceLab dataset not found` | `replay_sessions.jsonl` is at a non-default path | Pass `DATASET_PATH=/path/to/replay_sessions.jsonl ./scripts/run_local_demo.sh` |
| Service fails readiness check on startup | Port conflict on `8085`, `8086`, `8087`, `8088`, `8090`, or `9090` | Override `CPO_PORT`, `CPO_ADMIN_PORT`, `ROUTER_PORT`, `ACTOR_PORT`, `ACTOR_READY_PORT`, or `SESSION_ROUTER_PORT`. The script prints the failing service's log to stderr before it exits |
| LibreChat shows empty model dropdown | `session-router` is unreachable or `baseURL` in `librechat.yaml` is missing `/v1` or `fetch: true` | Verify `curl http://127.0.0.1:8090/v1/models` returns `mock-actor-cpo` (or cluster `ActorTemplate`s) and confirm `librechat.yaml` sets `baseURL` ending in `/v1` and `models.fetch: true` |
| Every LibreChat turn creates a fresh actor | `X-Session-Id` header mapping is missing in `librechat.yaml` | Add `headers: { X-Session-Id: "{{LIBRECHAT_BODY_CONVERSATIONID}}" }` under `endpoints.custom` in `librechat.yaml` |
| `/api/cpo/*` returns `502` | `session-router` cannot reach `CPO_ADMIN_URL` | Check `curl http://127.0.0.1:9090/readyz` and verify `CPO_ADMIN_URL` matches `xplane`'s `--admin-addr` port |
| `POST /v1/sessions/{id}/state` with `delete` returns `403` | Session deletion is restricted to the admin plane | Call `DELETE http://127.0.0.1:9090/v1alpha/sessions/{id}` |
| `generate_charts.py: error: unrecognized arguments` | The input flag is `--input`, not `--results` | Pass `--input bench/results/ablation_results.json` |
| `deploy.sh` fails with expired GCP auth or `cannot access namespace` | Expired `gke-gcloud-auth-plugin` session or wrong kubeconfig context | Run `gcloud auth login`, verify `kubectl config current-context`, and re-run `./deploy/gke/deploy.sh` |
| `cpo_e2e_bench.py` fails immediately with `ConnectionError` | Explicit `--cpo-url` points to an unreachable server | Start `./scripts/run_local_demo.sh` first, or omit `--cpo-url` so the script spawns `xplane` + `router-predictor-proxy` automatically. It fails hard instead of substituting fake results |

---

## 9. Sources and References

| Topic | Primary source |
| --- | --- |
| Demo ports, flags, and default thresholds | [`scripts/run_local_demo.sh`](../scripts/run_local_demo.sh) |
| `xplane` commit `5be62400` | <https://github.com/liu-cong/xplane/commit/5be6240099fd589b35eebc094f8f25cb49ec4879> |
| Topology 1 mode, replay flow, prewarm modes | [`examples/in-actor-replay/README.md`](https://github.com/liu-cong/xplane/blob/5be6240099fd589b35eebc094f8f25cb49ec4879/examples/in-actor-replay/README.md), [`docs/architecture.md`](https://github.com/liu-cong/xplane/blob/5be6240099fd589b35eebc094f8f25cb49ec4879/docs/architecture.md) section 1.5 |
| `xplane` flag reference and admin API | [`docs/user-guide.md`](https://github.com/liu-cong/xplane/blob/5be6240099fd589b35eebc094f8f25cb49ec4879/docs/user-guide.md) sections 2 and 3 |
| Topology 1 Kubernetes manifest | [`examples/in-actor-replay/xplane-topo1.yaml`](https://github.com/liu-cong/xplane/blob/5be6240099fd589b35eebc094f8f25cb49ec4879/examples/in-actor-replay/xplane-topo1.yaml) |
| Predictor endpoints, advisory headers, predictor defaults | [`router-plugin/epp_plugin.go`](../router-plugin/epp_plugin.go), [`router-plugin/cmd/router-predictor-proxy/main.go`](../router-plugin/cmd/router-predictor-proxy/main.go) |
| Retry hook API and environment variables | [`actor-shim/cpo_retry_hook.py`](../actor-shim/cpo_retry_hook.py) |
| Mock actor ports and `ateapi-http` stand-in routes | [`actor-shim/mock_actor.py`](../actor-shim/mock_actor.py) |
| Headless Session Router OpenAI endpoints, SSE tool translation, and `IdleSuspender` | [`session-router/server.py`](../session-router/server.py) |
| Grafana cross-plane dashboard (vLLM, EPP, Substrate, `xplane`) | [`deploy/observability/grafana-cross-plane-dashboard.json`](../deploy/observability/grafana-cross-plane-dashboard.json) |
| Ablation and predictor numbers | [`bench/results/ablation_results.json`](../bench/results/ablation_results.json), [`bench/results/predictor_accuracy.json`](../bench/results/predictor_accuracy.json) |
| Microbenchmark reference numbers | [`bench/results/cpo_e2e_results.json`](../bench/results/cpo_e2e_results.json) |
| GKE manifests (`01-router-predictor.yaml`, `02-cpo.yaml`, `03-librechat-and-session-router.yaml`), prerequisites, and defaults | [`deploy/gke/`](../deploy/gke/) |
| TraceLab `v0.0.2` dataset | <https://github.com/uw-syfi/TraceLab/releases/tag/v0.0.2>; replay corpus SHA-256 `47c35596add1b26f1b0fc500f77ac0ee4857e9382d9c7e91130f56d9d7432564` |
| Methodology and limitations | [`docs/tech_report.md`](tech_report.md) |

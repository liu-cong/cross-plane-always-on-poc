#!/usr/bin/env bash
# One-command local demo for Cross-Plane Always-On Agents (Plane A + Plane B)
# powered by the shared `xplane` CPO in Topology 1 mode + headless `session-router`
# for LibreChat (MIT).
#
# Starts all 4 core components locally with clean trap cleanup:
#   1. router-predictor-proxy (:8086) - TraceLab LLM & Tool latency predictor + demo LLM & SessionControl backend
#   2. mock_actor.py          (:8087 / :8088 ready) - Single-actor harness with cpo_retry_hook.py + ateapi-http
#   3. xplane                 (:8085 data / :9090 admin) - Shared Cross-Plane Orchestrator (Topology 1)
#   4. session-router/server.py (:8090) - Headless OpenAI-compatible router for LibreChat + CPO Admin proxy
#
# Pass `--with-librechat` (or `START_LIBRECHAT=1`) to also launch MongoDB + LibreChat on :3080 via Docker.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

ROUTER_PORT="${ROUTER_PORT:-8086}"
CPO_PORT="${CPO_PORT:-8085}"
CPO_ADMIN_PORT="${CPO_ADMIN_PORT:-9090}"
ACTOR_PORT="${ACTOR_PORT:-8087}"
ACTOR_READY_PORT="${ACTOR_READY_PORT:-8088}"
SESSION_ROUTER_PORT="${SESSION_ROUTER_PORT:-${GATEWAY_PORT:-8090}}"
LIBRECHAT_PORT="${LIBRECHAT_PORT:-3080}"
LIBRECHAT_IMAGE="${LIBRECHAT_IMAGE:-ghcr.io/danny-avila/librechat:latest}"
MONGODB_IMAGE="${MONGODB_IMAGE:-mongo:7}"
MONGODB_PORT="${MONGODB_PORT:-27017}"
START_LIBRECHAT="${START_LIBRECHAT:-0}"
ATESPACE="${ATESPACE:-local-demo}"
ACTOR_TEMPLATE="${ACTOR_TEMPLATE:-mock-actor-cpo}"
PREWARM_MODE="${PREWARM_MODE:-open-loop-timer}"
PREWARM_LEAD_MS="${PREWARM_LEAD_MS:-400}"
SUSPEND_THRESHOLD_MS="${SUSPEND_THRESHOLD_MS:-1000}"
KV_OFFLOAD_THRESHOLD_MS="${KV_OFFLOAD_THRESHOLD_MS:-1500}"
XPLANE_DIR="${XPLANE_DIR:-$HOME/projects/xplane}"
DATASET_PATH="${DATASET_PATH:-$HOME/projects/benchmarks/run-20261208-kv-demotion-poc/data/replay_sessions.jsonl}"
UV_BIN="${UV_BIN:-$HOME/.local/bin/uv}"

for arg in "$@"; do
  case "${arg}" in
    --with-librechat)
      START_LIBRECHAT="1"
      ;;
    *)
      echo "ERROR: unknown argument '${arg}' (supported: --with-librechat)" >&2
      exit 1
      ;;
  esac
done

if [[ ! -x "${UV_BIN}" ]]; then
  if command -v uv >/dev/null 2>&1; then
    UV_BIN="$(command -v uv)"
  else
    echo "ERROR: uv not found at ${UV_BIN} or in PATH" >&2
    exit 1
  fi
fi

if ! command -v go >/dev/null 2>&1; then
  echo "ERROR: go toolchain not found in PATH" >&2
  exit 1
fi

if [[ ! -f "${DATASET_PATH}" ]]; then
  echo "ERROR: TraceLab dataset not found at ${DATASET_PATH}" >&2
  exit 1
fi

if [[ "${START_LIBRECHAT}" == "1" ]] && ! command -v docker >/dev/null 2>&1; then
  echo "ERROR: --with-librechat / START_LIBRECHAT=1 requires docker in PATH" >&2
  exit 1
fi

XPLANE_BIN="${XPLANE_BIN:-${XPLANE_DIR}/bin/xplane}"
if [[ ! -x "${XPLANE_BIN}" ]]; then
  if [[ -x "${REPO_ROOT}/bin/xplane" ]]; then
    XPLANE_BIN="${REPO_ROOT}/bin/xplane"
  else
    if [[ ! -d "${XPLANE_DIR}" ]]; then
      echo "ERROR: xplane repo not found at ${XPLANE_DIR} (set XPLANE_DIR or XPLANE_BIN)" >&2
      exit 1
    fi
    mkdir -p "${REPO_ROOT}/bin"
    XPLANE_BIN="${REPO_ROOT}/bin/xplane"
    echo "==> Building shared xplane binary from ${XPLANE_DIR} into ${XPLANE_BIN}..."
    (cd "${XPLANE_DIR}" && go build -o "${XPLANE_BIN}" ./cmd/xplane)
  fi
fi

DEMO_TMP_DIR="$(mktemp -d -t cross-plane-demo-XXXXXX)"
PIDS=()
MONGO_CONTAINER=""
LIBRECHAT_CONTAINER=""

cleanup() {
  local exit_code=$?
  trap - EXIT INT TERM
  echo ""
  echo "==> Shutting down local Cross-Plane demo..."
  if [[ -n "${LIBRECHAT_CONTAINER}" ]]; then
    docker rm -f "${LIBRECHAT_CONTAINER}" >/dev/null 2>&1 || true
  fi
  if [[ -n "${MONGO_CONTAINER}" ]]; then
    docker rm -f "${MONGO_CONTAINER}" >/dev/null 2>&1 || true
  fi
  for pid in "${PIDS[@]:-}"; do
    if [[ -n "${pid}" ]]; then
      pkill -TERM -P "${pid}" 2>/dev/null || true
      kill -TERM "${pid}" 2>/dev/null || true
    fi
  done
  wait 2>/dev/null || true
  rm -rf "${DEMO_TMP_DIR}"
  exit "${exit_code}"
}
trap cleanup EXIT INT TERM

wait_for_http() {
  local name="$1"
  local url="$2"
  local log_file="$3"
  local tries="${4:-80}"
  local i
  for ((i = 1; i <= tries; i++)); do
    if curl -fsS -m 1 "${url}" >/dev/null 2>&1; then
      echo "    [ready] ${name} (${url})"
      return 0
    fi
    sleep 0.25
  done
  echo "ERROR: ${name} failed to become ready at ${url}" >&2
  if [[ -f "${log_file}" ]]; then
    echo "--- ${name} log ---" >&2
    cat "${log_file}" >&2
  fi
  return 1
}

echo "==> Building router-predictor-proxy..."
(
  cd "${REPO_ROOT}"
  go build -o "${DEMO_TMP_DIR}/router-predictor-proxy" ./router-plugin/cmd/router-predictor-proxy
)

echo "==> Starting router-predictor-proxy on :${ROUTER_PORT}..."
PORT="${ROUTER_PORT}" \
DATASET_PATH="${DATASET_PATH}" \
MOCK_BACKEND="true" \
SUSPEND_THRESHOLD_MS="${SUSPEND_THRESHOLD_MS}" \
KV_OFFLOAD_THRESHOLD_MS="${KV_OFFLOAD_THRESHOLD_MS}" \
  "${DEMO_TMP_DIR}/router-predictor-proxy" >"${DEMO_TMP_DIR}/router.log" 2>&1 &
PIDS+=("$!")
wait_for_http "router-predictor-proxy" "http://127.0.0.1:${ROUTER_PORT}/healthz" "${DEMO_TMP_DIR}/router.log"

echo "==> Starting mock_actor.py on :${ACTOR_PORT} (ready :${ACTOR_READY_PORT})..."
CPO_URL="http://127.0.0.1:${CPO_PORT}" \
API_SERVER_PORT="${ACTOR_PORT}" \
READY_PORT="${ACTOR_READY_PORT}" \
MOCK_TOOL_LATENCY_SCALE="${MOCK_TOOL_LATENCY_SCALE:-0.4}" \
  "${UV_BIN}" run --with aiohttp --with httpx \
  python3 "${REPO_ROOT}/actor-shim/mock_actor.py" >"${DEMO_TMP_DIR}/mock_actor.log" 2>&1 &
PIDS+=("$!")
wait_for_http "mock-actor" "http://127.0.0.1:${ACTOR_READY_PORT}/ready" "${DEMO_TMP_DIR}/mock_actor.log"

echo "==> Starting xplane (Topology 1) on data :${CPO_PORT}, admin :${CPO_ADMIN_PORT}..."
"${XPLANE_BIN}" \
  --addr="127.0.0.1:${CPO_PORT}" \
  --admin-addr="127.0.0.1:${CPO_ADMIN_PORT}" \
  --infer-mode=direct-sync \
  --infer-url="http://127.0.0.1:${ROUTER_PORT}" \
  --router-plugin-url="http://127.0.0.1:${ROUTER_PORT}" \
  --actor-backend=ateapi-http \
  --ate-endpoint="http://127.0.0.1:${ACTOR_PORT}" \
  --kv-backend=session-control \
  --session-control-url="http://127.0.0.1:${ROUTER_PORT}" \
  --atespace="${ATESPACE}" \
  --in-actor-replay=true \
  --prewarm-mode="${PREWARM_MODE}" \
  --prewarm-lead-ms="${PREWARM_LEAD_MS}" \
  --suspend-threshold-ms="${SUSPEND_THRESHOLD_MS}" \
  --kv-offload-threshold-ms="${KV_OFFLOAD_THRESHOLD_MS}" \
  --replay-max-entries=4096 \
  --replay-ttl=10m \
  --shutdown-grace=5s >"${DEMO_TMP_DIR}/xplane.log" 2>&1 &
PIDS+=("$!")
wait_for_http "xplane" "http://127.0.0.1:${CPO_ADMIN_PORT}/readyz" "${DEMO_TMP_DIR}/xplane.log"

echo "==> Starting session-router on :${SESSION_ROUTER_PORT}..."
LOCAL_DEMO_MODE="1" \
PORT="${SESSION_ROUTER_PORT}" \
ATESPACE="${ATESPACE}" \
ACTOR_TEMPLATE="${ACTOR_TEMPLATE}" \
LOCAL_ACTOR_URL="http://127.0.0.1:${ACTOR_PORT}" \
CPO_ADMIN_URL="http://127.0.0.1:${CPO_ADMIN_PORT}" \
  "${UV_BIN}" run --with aiohttp \
  python3 "${REPO_ROOT}/session-router/server.py" >"${DEMO_TMP_DIR}/session_router.log" 2>&1 &
PIDS+=("$!")
wait_for_http "session-router" "http://127.0.0.1:${SESSION_ROUTER_PORT}/healthz" "${DEMO_TMP_DIR}/session_router.log"

LIBRECHAT_CONFIG_PATH="${DEMO_TMP_DIR}/librechat.yaml"
cat > "${LIBRECHAT_CONFIG_PATH}" <<EOF
version: 1.2.1
cache: true
endpoints:
  custom:
    - name: "Always-On Agent"
      apiKey: "local-demo-key"
      baseURL: "http://127.0.0.1:${SESSION_ROUTER_PORT}/v1"
      models:
        default: ["${ACTOR_TEMPLATE}"]
        fetch: true
      titleConvo: false
      summarize: false
      headers:
        X-Session-Id: "{{LIBRECHAT_BODY_CONVERSATIONID}}"
      modelDisplayLabel: "Always-On Agent"
EOF

if [[ "${START_LIBRECHAT}" == "1" ]]; then
  MONGO_CONTAINER="cross-plane-mongo-$$"
  LIBRECHAT_CONTAINER="cross-plane-librechat-$$"
  echo "==> Starting MongoDB on :${MONGODB_PORT} (container=${MONGO_CONTAINER})..."
  docker run -d --name "${MONGO_CONTAINER}" --network=host \
    "${MONGODB_IMAGE}" mongod --port "${MONGODB_PORT}" >"${DEMO_TMP_DIR}/mongodb.log" 2>&1
  echo "==> Starting LibreChat on :${LIBRECHAT_PORT} (container=${LIBRECHAT_CONTAINER})..."
  docker run -d --name "${LIBRECHAT_CONTAINER}" --network=host \
    -v "${LIBRECHAT_CONFIG_PATH}:/app/librechat.yaml:ro" \
    -e HOST="0.0.0.0" \
    -e PORT="${LIBRECHAT_PORT}" \
    -e MONGO_URI="mongodb://127.0.0.1:${MONGODB_PORT}/LibreChat" \
    -e DOMAIN_CLIENT="http://localhost:${LIBRECHAT_PORT}" \
    -e DOMAIN_SERVER="http://localhost:${LIBRECHAT_PORT}" \
    -e CONFIG_PATH="/app/librechat.yaml" \
    -e ALLOW_EMAIL_LOGIN="true" \
    -e ALLOW_REGISTRATION="true" \
    -e ALLOW_UNVERIFIED_EMAIL_LOGIN="true" \
    -e SEARCH="false" \
    -e CREDS_KEY="$(openssl rand -hex 32)" \
    -e CREDS_IV="$(openssl rand -hex 16)" \
    -e JWT_SECRET="$(openssl rand -hex 32)" \
    -e JWT_REFRESH_SECRET="$(openssl rand -hex 32)" \
    "${LIBRECHAT_IMAGE}" >"${DEMO_TMP_DIR}/librechat.log" 2>&1
  wait_for_http "librechat" "http://127.0.0.1:${LIBRECHAT_PORT}/health" "${DEMO_TMP_DIR}/librechat.log" 160
fi

echo ""
echo "====================================================================="
echo "  Cross-Plane Always-On Agent Local Demo is LIVE (xplane Topology 1)!"
echo "  Session Router API  : http://127.0.0.1:${SESSION_ROUTER_PORT}/v1"
echo "  xplane Data Plane   : http://127.0.0.1:${CPO_PORT}/v1/chat/completions"
echo "  xplane Admin API    : http://127.0.0.1:${CPO_ADMIN_PORT}/v1alpha/metrics"
echo "  Router Predictor    : http://127.0.0.1:${ROUTER_PORT}/v1/predictor/stats"
if [[ "${START_LIBRECHAT}" == "1" ]]; then
  echo "  LibreChat (MIT)     : http://localhost:${LIBRECHAT_PORT}"
else
  echo "  Connect LibreChat   : re-run with --with-librechat (or point librechat.yaml"
  echo "                        endpoints.custom baseURL to http://127.0.0.1:${SESSION_ROUTER_PORT}/v1"
  echo "                        with header X-Session-Id: {{LIBRECHAT_BODY_CONVERSATIONID}})"
  echo "  Generated config    : ${LIBRECHAT_CONFIG_PATH}"
fi
echo "  Grafana Dashboard   : ${REPO_ROOT}/deploy/observability/grafana-cross-plane-dashboard.json"
echo "  Logs directory      : ${DEMO_TMP_DIR}"
echo "  Press Ctrl+C to stop all services cleanly."
echo "====================================================================="

wait

#!/usr/bin/env bash
# Idempotent GKE deployment script for the Cross-Plane Always-On Agent POC
# backed by the shared `xplane` CPO in Topology 1 mode, headless `session-router`,
# and MIT-licensed LibreChat (default), with optional kagent and Google ADK Web frontends.
#
# Targets `llmd-substrate-poc` (or any GKE cluster with Agent Substrate + llm-d).
# Supports `--frontend librechat|kagent|adk-web` and `--dry-run`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

NAMESPACE="${NAMESPACE:-llm-d-agent-substrate}"
ADK_NAMESPACE="${ADK_NAMESPACE:-${NAMESPACE}}"
KAGENT_NAMESPACE="${KAGENT_NAMESPACE:-kagent}"
KAGENT_VERSION="${KAGENT_VERSION:-0.10.7}"
FRONTEND="${FRONTEND:-librechat}"

INTERACTIVE_ATESPACE="${INTERACTIVE_ATESPACE:-agent-hermes-interactive}"
ACTOR_TEMPLATE="${ACTOR_TEMPLATE:-hermes-interactive}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-32B}"
GUIDE_NAME="${GUIDE_NAME:-agent-substrate}"

PROJECT_ID="${PROJECT_ID:-your-gcp-project}"
IMAGE_REPO="${IMAGE_REPO:-${IMAGE_REGISTRY:-europe-west4-docker.pkg.dev/${PROJECT_ID}/llmd-poc}}"
IMAGE_TAG="${IMAGE_TAG:-latest}"
ROUTER_PREDICTOR_IMAGE="${ROUTER_PREDICTOR_IMAGE:-${IMAGE_REPO}/router-predictor-proxy:${IMAGE_TAG}}"
XPLANE_IMAGE="${XPLANE_IMAGE:-${CPO_IMAGE:-${IMAGE_REPO}/xplane:v0.1.0}}"
SESSION_ROUTER_IMAGE="${SESSION_ROUTER_IMAGE:-${IMAGE_REPO}/session-router:${IMAGE_TAG}}"
LIBRECHAT_IMAGE="${LIBRECHAT_IMAGE:-ghcr.io/danny-avila/librechat:latest}"
MONGODB_IMAGE="${MONGODB_IMAGE:-mongo:7}"
ADK_WEB_IMAGE="${ADK_WEB_IMAGE:-python:3.12-slim}"

UPSTREAM_LLMD_URL="${UPSTREAM_LLMD_URL:-http://agent-substrate-epp.${NAMESPACE}.svc:80}"
SESSION_CONTROL_URL="${SESSION_CONTROL_URL:-http://agent-substrate-epp.${NAMESPACE}.svc:9002}"
CPO_ACTOR_BACKEND="${CPO_ACTOR_BACKEND:-ateapi-http}"
ATE_API_ENDPOINT="${ATE_API_ENDPOINT:-https://api.ate-system.svc:443}"
GATEWAY_ATE_API_ENDPOINT="${GATEWAY_ATE_API_ENDPOINT:-api.ate-system.svc:443}"
ATENET_ADDR="${ATENET_ADDR:-atenet-router.ate-system.svc:443}"
WAKE_URL_TEMPLATE="${WAKE_URL_TEMPLATE:-https://${ATENET_ADDR}/actors/%s/ready}"
TRACELAB_DATASET_FILE="${TRACELAB_DATASET_FILE:-${DATASET_PATH:-$HOME/projects/benchmarks/run-20261208-kv-demotion-poc/data/replay_sessions.jsonl}}"

DRY_RUN="false"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN="true"
      shift
      ;;
    --frontend)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: --frontend requires a value (librechat|kagent|adk-web)" >&2
        exit 1
      fi
      FRONTEND="$2"
      shift 2
      ;;
    *)
      echo "ERROR: unknown argument '$1' (supported: --frontend librechat|kagent|adk-web, --dry-run)" >&2
      exit 1
      ;;
  esac
done

case "${FRONTEND}" in
  librechat|kagent|adk-web) ;;
  *)
    echo "ERROR: unsupported FRONTEND '${FRONTEND}' (supported: librechat, kagent, adk-web)" >&2
    exit 1
    ;;
esac

for cmd in envsubst; do
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "ERROR: required command '${cmd}' not found in PATH" >&2
    exit 1
  fi
done

if [[ "${DRY_RUN}" != "true" ]]; then
  for cmd in kubectl gzip; do
    if ! command -v "${cmd}" >/dev/null 2>&1; then
      echo "ERROR: required command '${cmd}' not found in PATH" >&2
      exit 1
    fi
  done
fi

export NAMESPACE ADK_NAMESPACE KAGENT_NAMESPACE
export ROUTER_PREDICTOR_IMAGE XPLANE_IMAGE SESSION_ROUTER_IMAGE LIBRECHAT_IMAGE MONGODB_IMAGE ADK_WEB_IMAGE
export UPSTREAM_LLMD_URL SESSION_CONTROL_URL WAKE_URL_TEMPLATE
export CPO_ACTOR_BACKEND ATE_API_ENDPOINT GATEWAY_ATE_API_ENDPOINT ATENET_ADDR
export INTERACTIVE_ATESPACE ACTOR_TEMPLATE MODEL_NAME GUIDE_NAME

VARS='${NAMESPACE} ${ADK_NAMESPACE} ${KAGENT_NAMESPACE} ${ROUTER_PREDICTOR_IMAGE} ${XPLANE_IMAGE} ${SESSION_ROUTER_IMAGE} ${LIBRECHAT_IMAGE} ${MONGODB_IMAGE} ${ADK_WEB_IMAGE} ${UPSTREAM_LLMD_URL} ${SESSION_CONTROL_URL} ${WAKE_URL_TEMPLATE} ${CPO_ACTOR_BACKEND} ${ATE_API_ENDPOINT} ${GATEWAY_ATE_API_ENDPOINT} ${ATENET_ADDR} ${INTERACTIVE_ATESPACE} ${ACTOR_TEMPLATE} ${MODEL_NAME} ${GUIDE_NAME}'

render_file() {
  local src="$1"
  local rendered
  rendered="$(envsubst "${VARS}" < "${src}")"
  if grep -qE '\$\{[A-Za-z_][A-Za-z0-9_]*\}' <<< "${rendered}"; then
    echo "ERROR: unresolved template variable(s) in $(basename "${src}"):" >&2
    grep -nE '\$\{[A-Za-z_][A-Za-z0-9_]*\}' <<< "${rendered}" >&2
    exit 1
  fi
  printf '%s\n' "${rendered}"
}

echo "==> Target namespace: ${NAMESPACE} (frontend=${FRONTEND}, atespace=${INTERACTIVE_ATESPACE}, actor_backend=${CPO_ACTOR_BACKEND}, dry_run=${DRY_RUN})"

if [[ "${DRY_RUN}" == "true" ]]; then
  case "${FRONTEND}" in
    librechat)
      for manifest in \
        "${SCRIPT_DIR}/01-router-predictor.yaml" \
        "${SCRIPT_DIR}/02-cpo.yaml" \
        "${SCRIPT_DIR}/03-librechat-and-session-router.yaml"; do
        echo "--- Rendered: $(basename "${manifest}") ---"
        render_file "${manifest}"
      done
      ;;
    adk-web)
      echo "--- Rendered: adk-web.yaml ---"
      render_file "${REPO_ROOT}/frontends/adk-web/adk-web.yaml"
      ;;
    kagent)
      echo "--- Rendered: values.yaml ---"
      render_file "${REPO_ROOT}/frontends/kagent/values.yaml"
      echo "--- Rendered: kagent-agent.yaml ---"
      render_file "${REPO_ROOT}/frontends/kagent/kagent-agent.yaml"
      ;;
  esac
  exit 0
fi

if ! kubectl get namespace "${NAMESPACE}" >/dev/null 2>&1; then
  echo "ERROR: cannot access namespace '${NAMESPACE}'. Run 'gcloud auth login' or create the namespace first." >&2
  exit 1
fi

case "${FRONTEND}" in
  librechat)
    if [[ -f "${TRACELAB_DATASET_FILE}" ]]; then
      TMP_GZ_DIR="$(mktemp -d)"
      trap 'rm -rf "${TMP_GZ_DIR}"' EXIT
      GZ_FILE="${TMP_GZ_DIR}/replay_sessions.jsonl.gz"
      if [[ "${TRACELAB_DATASET_FILE}" == *.gz ]]; then
        cp "${TRACELAB_DATASET_FILE}" "${GZ_FILE}"
      else
        gzip -c -9 "${TRACELAB_DATASET_FILE}" > "${GZ_FILE}"
      fi
      GZ_BYTES="$(wc -c < "${GZ_FILE}")"
      if (( GZ_BYTES > 700000 )); then
        echo "ERROR: compressed TraceLab dataset (${GZ_BYTES} bytes) too large for Kubernetes 1 MiB ConfigMap limit" >&2
        exit 1
      fi
      echo "==> Syncing ConfigMap tracelab-replay-dataset (replay_sessions.jsonl.gz, ${GZ_BYTES} bytes) from ${TRACELAB_DATASET_FILE}"
      kubectl -n "${NAMESPACE}" create configmap tracelab-replay-dataset \
        --from-file=replay_sessions.jsonl.gz="${GZ_FILE}" \
        --dry-run=client -o yaml | kubectl apply -f -
    else
      echo "WARNING: ${TRACELAB_DATASET_FILE} not found locally; assuming ConfigMap tracelab-replay-dataset already exists in ${NAMESPACE}." >&2
    fi

    for manifest in \
      "${SCRIPT_DIR}/01-router-predictor.yaml" \
      "${SCRIPT_DIR}/02-cpo.yaml" \
      "${SCRIPT_DIR}/03-librechat-and-session-router.yaml"; do
      echo "==> Applying $(basename "${manifest}")"
      render_file "${manifest}" | kubectl -n "${NAMESPACE}" apply -f -
    done

    echo "==> Waiting for rollouts in ${NAMESPACE}"
    kubectl -n "${NAMESPACE}" rollout status deployment/router-predictor-proxy --timeout=120s
    kubectl -n "${NAMESPACE}" rollout status deployment/cpo --timeout=120s
    kubectl -n "${NAMESPACE}" rollout status deployment/session-router --timeout=180s
    kubectl -n "${NAMESPACE}" rollout status deployment/mongodb --timeout=180s
    kubectl -n "${NAMESPACE}" rollout status deployment/librechat --timeout=180s

    echo "==> Deployment complete! Port-forward LibreChat with:"
    echo "    kubectl -n ${NAMESPACE} port-forward svc/librechat 3080:3080"
    echo "    Open http://localhost:3080"
    echo "    Import Grafana dashboard: deploy/observability/grafana-cross-plane-dashboard.json"
    ;;
  adk-web)
    if ! kubectl -n "${NAMESPACE}" get svc session-router >/dev/null 2>&1; then
      echo "ERROR: svc/session-router not found in namespace '${NAMESPACE}'. Deploy the base stack first ('./deploy/gke/deploy.sh')." >&2
      exit 1
    fi
    kubectl create namespace "${ADK_NAMESPACE}" --dry-run=client -o yaml | kubectl apply -f -
    echo "==> Applying Google ADK Web frontend to namespace ${ADK_NAMESPACE}"
    render_file "${REPO_ROOT}/frontends/adk-web/adk-web.yaml" | kubectl -n "${ADK_NAMESPACE}" apply -f -
    kubectl -n "${ADK_NAMESPACE}" rollout status deployment/adk-web --timeout=300s
    echo "==> ADK Web ready! Port-forward with:"
    echo "    kubectl -n ${ADK_NAMESPACE} port-forward svc/adk-web 8083:8000"
    echo "    Open http://localhost:8083/dev-ui/"
    ;;
  kagent)
    if ! command -v helm >/dev/null 2>&1; then
      echo "ERROR: --frontend kagent requires 'helm' in PATH" >&2
      exit 1
    fi
    if ! kubectl -n "${NAMESPACE}" get svc session-router >/dev/null 2>&1; then
      echo "ERROR: svc/session-router not found in namespace '${NAMESPACE}'. Deploy the base stack first ('./deploy/gke/deploy.sh')." >&2
      exit 1
    fi
    if ! kubectl get crd agents.kagent.dev >/dev/null 2>&1; then
      echo "==> Installing kagent-crds ${KAGENT_VERSION} into ${KAGENT_NAMESPACE}..."
      helm upgrade --install kagent-crds \
        oci://ghcr.io/kagent-dev/kagent/helm/kagent-crds \
        --version "${KAGENT_VERSION}" \
        --namespace "${KAGENT_NAMESPACE}" \
        --create-namespace
    else
      kubectl create namespace "${KAGENT_NAMESPACE}" --dry-run=client -o yaml | kubectl apply -f -
    fi
    TMP_VALUES="$(mktemp -t kagent-values-XXXXXX.yaml)"
    trap 'rm -f "${TMP_VALUES}"' EXIT
    render_file "${REPO_ROOT}/frontends/kagent/values.yaml" > "${TMP_VALUES}"
    echo "==> Installing kagent ${KAGENT_VERSION} into ${KAGENT_NAMESPACE}..."
    helm upgrade --install kagent \
      oci://ghcr.io/kagent-dev/kagent/helm/kagent \
      --version "${KAGENT_VERSION}" \
      --namespace "${KAGENT_NAMESPACE}" \
      -f "${TMP_VALUES}" \
      --wait --timeout 5m
    echo "==> Applying kagent A2A bridge and Agent CR in ${KAGENT_NAMESPACE}..."
    render_file "${REPO_ROOT}/frontends/kagent/kagent-agent.yaml" | kubectl apply -f -
    kubectl -n "${KAGENT_NAMESPACE}" rollout status deployment/always-on-agent --timeout=180s
    echo "==> kagent ready! Port-forward with:"
    echo "    kubectl -n ${KAGENT_NAMESPACE} port-forward svc/kagent-ui 8082:8080"
    echo "    Open http://localhost:8082"
    ;;
esac

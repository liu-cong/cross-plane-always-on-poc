# Multi-stage build for the TraceLab-calibrated llm-d Router Predictor Proxy.
#
# Build from the repository root (cross-plane-always-on-poc/):
#   docker build -f router-plugin/Dockerfile \
#     -t europe-west4-docker.pkg.dev/<your-gcp-project>/llmd-poc/router-predictor-proxy:latest .
#
# At runtime, mount the gzipped TraceLab replay corpus (replay_sessions.jsonl.gz,
# ~156 KiB, well under Kubernetes's 1 MiB ConfigMap etcd limit) at /etc/tracelab
# or override DATASET_PATH / --tracelab-path.
FROM golang:1.23-alpine AS builder

WORKDIR /src

COPY go.mod ./
COPY router-plugin ./router-plugin

RUN CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" \
    -o /out/router-predictor-proxy \
    ./router-plugin/cmd/router-predictor-proxy

FROM gcr.io/distroless/static-debian12:nonroot

COPY --from=builder /out/router-predictor-proxy /usr/local/bin/router-predictor-proxy

USER 10001:10001

ENV PORT=8086 \
    DATASET_PATH=/etc/tracelab/replay_sessions.jsonl.gz \
    MOCK_BACKEND=false \
    SUSPEND_THRESHOLD_MS=500 \
    KV_OFFLOAD_THRESHOLD_MS=1500 \
    KV_PREWARM_LEAD_MS=250

EXPOSE 8086

ENTRYPOINT ["/usr/local/bin/router-predictor-proxy"]

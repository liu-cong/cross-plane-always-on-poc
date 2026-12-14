package main

import (
	"context"
	"flag"
	"log"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	routerplugin "cross-plane-always-on-poc/router-plugin"
)

func main() {
	port := flag.Int("port", envInt("PORT", 8086), "HTTP listen port")
	defaultDataset := envString("DATASET_PATH", envString("TRACELAB_PATH", routerplugin.DefaultDatasetPath))
	datasetPath := flag.String("dataset", defaultDataset, "Path to TraceLab replay_sessions.jsonl or .jsonl.gz")
	tracelabPath := flag.String("tracelab-path", "", "Alias for --dataset (TraceLab replay_sessions.jsonl or .jsonl.gz)")
	upstreamURL := flag.String("upstream", envString("UPSTREAM_URL", ""), "Upstream vLLM/llm-d base URL")
	mockBackend := flag.Bool("mock-backend", envBool("MOCK_BACKEND", false), "Enable local demo inference backend when UPSTREAM_URL is unset")
	kvOffloadEnabled := flag.Bool("kv-offload-enabled", envBool("KV_OFFLOAD_ENABLED", true), "Enable vLLM OffloadingConnector KV offload (false injects max_offload_tokens=0,max_load_tokens=0)")
	suspendThresholdMs := flag.Float64("suspend-threshold-ms", envFloat("SUSPEND_THRESHOLD_MS", routerplugin.DefaultSuspendThresholdMs), "Plane A suspend threshold in ms")
	kvOffloadThresholdMs := flag.Float64("kv-offload-threshold-ms", envFloat("KV_OFFLOAD_THRESHOLD_MS", routerplugin.DefaultKVOffloadThresholdMs), "Plane B KV offload threshold in ms")
	kvPrewarmLeadMs := flag.Float64("kv-prewarm-lead-ms", envFloat("KV_PREWARM_LEAD_MS", routerplugin.DefaultKVPrewarmLeadMs), "Plane B KV prewarm lead time in ms")
	flag.Parse()

	resolvedDataset := strings.TrimSpace(*tracelabPath)
	if resolvedDataset == "" {
		resolvedDataset = strings.TrimSpace(*datasetPath)
	}

	predictor, err := routerplugin.LoadTraceLabPredictor(resolvedDataset)
	if err != nil {
		log.Fatalf("load TraceLab predictor from %q: %v", resolvedDataset, err)
	}
	stats := predictor.Stats()
	log.Printf("router-predictor-proxy: fitted %d sessions, %d rounds (%d 3D buckets), %d tool calls (%d tools), multi_tool_factor=%.2f",
		stats.FittedSessions, stats.FittedRounds, stats.LLMBucketCount3D, stats.FittedToolCalls, stats.ToolTableSize, stats.MultiToolSpanFactor)

	plugin, err := routerplugin.NewEPPPlugin(predictor, routerplugin.PluginConfig{
		SuspendThresholdMs:   *suspendThresholdMs,
		KVOffloadThresholdMs: *kvOffloadThresholdMs,
		KVPrewarmLeadMs:      *kvPrewarmLeadMs,
	})
	if err != nil {
		log.Fatalf("create EPPPlugin: %v", err)
	}

	handler, err := routerplugin.NewProxyHandler(plugin, routerplugin.ProxyConfig{
		UpstreamURL:      *upstreamURL,
		MockBackend:      *mockBackend,
		KVOffloadEnabled: kvOffloadEnabled,
	})
	if err != nil {
		log.Fatalf("create ProxyHandler: %v", err)
	}

	srv := &http.Server{
		Addr:              ":" + strconv.Itoa(*port),
		Handler:           handler,
		ReadHeaderTimeout: 10 * time.Second,
	}

	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	go func() {
		log.Printf("router-predictor-proxy listening on :%d (upstream=%q, mock_backend=%v)", *port, *upstreamURL, *mockBackend)
		if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatalf("listen: %v", err)
		}
	}()

	<-ctx.Done()
	shutdownCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := srv.Shutdown(shutdownCtx); err != nil {
		log.Printf("shutdown error: %v", err)
	}
}

func envString(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

func envInt(key string, fallback int) int {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return fallback
}

func envFloat(key string, fallback float64) float64 {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		if f, err := strconv.ParseFloat(v, 64); err == nil {
			return f
		}
	}
	return fallback
}

func envBool(key string, fallback bool) bool {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		if b, err := strconv.ParseBool(v); err == nil {
			return b
		}
	}
	return fallback
}

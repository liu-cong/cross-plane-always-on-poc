package routerplugin

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Cross-plane advisory HTTP headers aligned with the co-design spec and CPO contracts.
const (
	HeaderLLMWaitEstimateMs     = "X-LLM-Wait-Estimate-Ms"
	HeaderLLMQueueDepth         = "X-LLM-Queue-Depth"
	HeaderCPOSuspendRecommended = "X-CPO-Suspend-Recommended"

	HeaderToolWaitEstimateMs   = "X-Tool-Wait-Estimate-Ms"
	HeaderToolPredictedName    = "X-Tool-Predicted-Name"
	HeaderKVOffloadRecommended = "X-KV-Offload-Recommended"
	HeaderKVPrewarmDelayMs     = "X-KV-Prewarm-Delay-Ms"

	HeaderSessionID        = "X-Session-Id"
	HeaderAgentSessionID   = "X-Agent-Session-Id"
	HeaderHermesSessionID  = "X-Hermes-Session-Id"
	HeaderActorName        = "X-Actor-Name"
	HeaderAgentCallID      = "X-Agent-Call-Id"
	HeaderKVOffloadMode    = "X-KV-Offload-Mode"
	HeaderPlaneBKVOffload  = "X-Plane-B-KV-Offload"
	HeaderCPOKVPrefetch    = "X-CPO-KV-Prefetch"
	HeaderInferenceObj     = "x-llm-d-inference-objective"
	maxCachedSessionPrefix = 2048
)

// Default plugin thresholds calibrated to TraceLab v0.0.2.
const (
	DefaultSuspendThresholdMs   = 500.0
	DefaultKVOffloadThresholdMs = 1500.0
	DefaultKVPrewarmLeadMs      = 200.0
	DefaultEstOutputTokens      = 256
	maxProxyBodyBytes           = 16 << 20
)

// PluginConfig configures decision thresholds for EPPPlugin.
type PluginConfig struct {
	SuspendThresholdMs   float64
	KVOffloadThresholdMs float64
	KVPrewarmLeadMs      float64
	DefaultEstOutputTok  int
}

func (c PluginConfig) withDefaults() PluginConfig {
	if c.SuspendThresholdMs <= 0 {
		c.SuspendThresholdMs = DefaultSuspendThresholdMs
	}
	if c.KVOffloadThresholdMs <= 0 {
		c.KVOffloadThresholdMs = DefaultKVOffloadThresholdMs
	}
	if c.KVPrewarmLeadMs < 0 {
		c.KVPrewarmLeadMs = DefaultKVPrewarmLeadMs
	}
	if c.DefaultEstOutputTok <= 0 {
		c.DefaultEstOutputTok = DefaultEstOutputTokens
	}
	return c
}

// PreRequestInput carries request metadata and optional raw ChatCompletion JSON
// into the llm-d-router PreRequest hook.
type PreRequestInput struct {
	SessionID       string `json:"session_id,omitempty"`
	Model           string `json:"model,omitempty"`
	InputTokens     int    `json:"input_tokens,omitempty"`
	PrefixTokens    int    `json:"prefix_tokens,omitempty"`
	AppendTokens    int    `json:"append_tokens,omitempty"`
	EstOutputTokens int    `json:"est_output_tokens,omitempty"`
	QueueDepth      int    `json:"queue_depth,omitempty"`
	RawBody         []byte `json:"-"`
}

// PreRequestHints holds the LLM latency prediction and advisory headers emitted
// by EPPPlugin.PreRequest.
type PreRequestHints struct {
	Prediction         LLMPrediction     `json:"prediction"`
	QueueDepth         int               `json:"queue_depth"`
	SuspendRecommended bool              `json:"suspend_recommended"`
	Headers            map[string]string `json:"headers"`
}

// ResponseCompleteHints holds tool-wait predictions and KV offload advisory
// headers emitted by EPPPlugin.ResponseComplete.
type ResponseCompleteHints struct {
	ToolNames            []string          `json:"tool_names"`
	Prediction           ToolPrediction    `json:"prediction"`
	KVOffloadRecommended bool              `json:"kv_offload_recommended"`
	KVPrewarmDelayMs     float64           `json:"kv_prewarm_delay_ms"`
	Headers              map[string]string `json:"headers"`
}

// EPPPlugin implements llm-d-router-shaped PreRequest and ResponseComplete
// hooks backed by a TraceLabPredictor.
type EPPPlugin struct {
	predictor *TraceLabPredictor
	cfg       PluginConfig
}

// NewEPPPlugin creates an EPPPlugin with validated inputs.
func NewEPPPlugin(predictor *TraceLabPredictor, cfg PluginConfig) (*EPPPlugin, error) {
	if predictor == nil {
		return nil, ErrNilPredictor
	}
	if cfg.SuspendThresholdMs < 0 || cfg.KVOffloadThresholdMs < 0 || cfg.KVPrewarmLeadMs < 0 || cfg.DefaultEstOutputTok < 0 {
		return nil, fmt.Errorf("%w: thresholds and defaults must be non-negative", ErrInvalidConfig)
	}
	return &EPPPlugin{
		predictor: predictor,
		cfg:       cfg.withDefaults(),
	}, nil
}

// Predictor returns the underlying TraceLabPredictor.
func (p *EPPPlugin) Predictor() *TraceLabPredictor {
	return p.predictor
}

// PreRequest estimates LLM latency prior to backend dispatch and emits
// cross-plane advisory headers for Plane A (actor suspension).
func (p *EPPPlugin) PreRequest(_ context.Context, req PreRequestInput) (PreRequestHints, error) {
	if req.InputTokens < 0 || req.PrefixTokens < 0 || req.AppendTokens < 0 || req.EstOutputTokens < 0 || req.QueueDepth < 0 {
		return PreRequestHints{}, fmt.Errorf("%w: token counts and queue_depth must be non-negative", ErrInvalidPayload)
	}

	inTok, prefTok, appTok, outTok := req.InputTokens, req.PrefixTokens, req.AppendTokens, req.EstOutputTokens
	if len(req.RawBody) > 0 && (inTok == 0 || outTok == 0) {
		pIn, pPref, pApp, pOut := extractTokenHintsFromBody(req.RawBody, p.cfg.DefaultEstOutputTok)
		if inTok == 0 {
			inTok = pIn
		}
		if prefTok == 0 {
			prefTok = pPref
		}
		if appTok == 0 {
			appTok = pApp
		}
		if outTok == 0 {
			outTok = pOut
		}
	}
	if outTok == 0 {
		outTok = p.cfg.DefaultEstOutputTok
	}
	if appTok == 0 && inTok > prefTok {
		appTok = inTok - prefTok
	}

	pred := p.predictor.PredictLLMLatency(inTok, prefTok, appTok, outTok, req.QueueDepth)
	suspendRec := pred.EstimatedMs > p.cfg.SuspendThresholdMs

	headers := map[string]string{
		HeaderLLMWaitEstimateMs:     formatFloat(pred.EstimatedMs),
		HeaderLLMQueueDepth:         strconv.Itoa(req.QueueDepth),
		HeaderCPOSuspendRecommended: strconv.FormatBool(suspendRec),
	}

	return PreRequestHints{
		Prediction:         pred,
		QueueDepth:         req.QueueDepth,
		SuspendRecommended: suspendRec,
		Headers:            headers,
	}, nil
}

// ResponseComplete inspects OpenAI ChatCompletion (or Responses API) JSON for
// emitted tool_calls, predicts tool wall-span latency, and emits Plane B KV
// offload / prewarm advisory headers.
func (p *EPPPlugin) ResponseComplete(_ context.Context, _ PreRequestInput, respBody []byte) (ResponseCompleteHints, error) {
	toolNames := ExtractToolNamesFromResponse(respBody)
	if len(toolNames) == 0 {
		return ResponseCompleteHints{
			ToolNames:            nil,
			Prediction:           ToolPrediction{},
			KVOffloadRecommended: false,
			KVPrewarmDelayMs:     0,
			Headers: map[string]string{
				HeaderToolWaitEstimateMs:   "0",
				HeaderToolPredictedName:    "",
				HeaderKVOffloadRecommended: "false",
				HeaderKVPrewarmDelayMs:     "0",
			},
		}, nil
	}

	pred := p.predictor.PredictToolLatency(toolNames)
	offloadRec := pred.EstimatedMs > p.cfg.KVOffloadThresholdMs
	prewarmDelay := pred.EstimatedMs - p.cfg.KVPrewarmLeadMs
	if prewarmDelay < 0 {
		prewarmDelay = 0
	}
	prewarmDelay = round2(prewarmDelay)

	headers := map[string]string{
		HeaderToolWaitEstimateMs:   formatFloat(pred.EstimatedMs),
		HeaderToolPredictedName:    pred.DominantTool,
		HeaderKVOffloadRecommended: strconv.FormatBool(offloadRec),
		HeaderKVPrewarmDelayMs:     formatFloat(prewarmDelay),
	}

	return ResponseCompleteHints{
		ToolNames:            toolNames,
		Prediction:           pred,
		KVOffloadRecommended: offloadRec,
		KVPrewarmDelayMs:     prewarmDelay,
		Headers:              headers,
	}, nil
}

// ExtractToolNamesFromResponse parses tool call names from either OpenAI
// ChatCompletion JSON (choices[].message.tool_calls[].function.name) or
// OpenAI Responses JSON (output[].name where type == "function_call").
func ExtractToolNamesFromResponse(respBody []byte) []string {
	if len(bytes.TrimSpace(respBody)) == 0 {
		return nil
	}
	var payload struct {
		Choices []struct {
			Message struct {
				ToolCalls []struct {
					Function struct {
						Name string `json:"name"`
					} `json:"function"`
					Name string `json:"name"`
				} `json:"tool_calls"`
			} `json:"message"`
		} `json:"choices"`
		Output []struct {
			Type string `json:"type"`
			Name string `json:"name"`
		} `json:"output"`
	}
	if err := json.Unmarshal(respBody, &payload); err != nil {
		return nil
	}

	var names []string
	for _, ch := range payload.Choices {
		for _, tc := range ch.Message.ToolCalls {
			name := strings.TrimSpace(tc.Function.Name)
			if name == "" {
				name = strings.TrimSpace(tc.Name)
			}
			if name != "" {
				names = append(names, name)
			}
		}
	}
	for _, out := range payload.Output {
		if out.Type == "function_call" && strings.TrimSpace(out.Name) != "" {
			names = append(names, strings.TrimSpace(out.Name))
		}
	}
	return names
}

func extractTokenHintsFromBody(body []byte, defaultOut int) (inTok, prefTok, appTok, outTok int) {
	var parsed struct {
		InputTokensTotal  int `json:"input_tokens_total"`
		PrefixTokens      int `json:"prefix_tokens"`
		NewlyAppendTokens int `json:"newly_append_tokens"`
		EstOutputTokens   int `json:"est_output_tokens"`
		MaxTokens         int `json:"max_tokens"`
		MaxCompletionTok  int `json:"max_completion_tokens"`
		MaxOutputTokens   int `json:"max_output_tokens"`
		Messages          []struct {
			Role    string `json:"role"`
			Content any    `json:"content"`
		} `json:"messages"`
		Input any `json:"input"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		return 0, 0, 0, defaultOut
	}

	inTok = parsed.InputTokensTotal
	prefTok = parsed.PrefixTokens
	appTok = parsed.NewlyAppendTokens
	outTok = parsed.EstOutputTokens

	if inTok <= 0 {
		chars := 0
		for _, m := range parsed.Messages {
			chars += len(m.Role)
			if m.Content != nil {
				if raw, err := json.Marshal(m.Content); err == nil {
					chars += len(raw)
				}
			}
		}
		if parsed.Input != nil {
			if raw, err := json.Marshal(parsed.Input); err == nil {
				chars += len(raw)
			}
		}
		if chars > 0 {
			inTok = chars / 4
			if inTok < 64 {
				inTok = 64
			}
		}
	}
	if appTok <= 0 && inTok > prefTok {
		appTok = inTok - prefTok
	}
	if outTok <= 0 {
		switch {
		case parsed.MaxOutputTokens > 0:
			outTok = parsed.MaxOutputTokens
		case parsed.MaxCompletionTok > 0:
			outTok = parsed.MaxCompletionTok
		case parsed.MaxTokens > 0:
			outTok = parsed.MaxTokens
		default:
			outTok = defaultOut
		}
	}
	return inTok, prefTok, appTok, outTok
}

// ProxyConfig configures the standalone HTTP proxy wrapping EPPPlugin.
type ProxyConfig struct {
	UpstreamURL      string
	HTTPClient       *http.Client
	MockBackend      bool
	KVOffloadEnabled *bool
}

type cachedSessionPrefix struct {
	Model     string            `json:"model"`
	Messages  []json.RawMessage `json:"messages"`
	Tools     json.RawMessage   `json:"tools,omitempty"`
	UpdatedAt time.Time         `json:"updated_at"`
}

// ProxyHandler exposes prediction APIs and proxies OpenAI inference endpoints
// while running EPPPlugin PreRequest and ResponseComplete hooks and driving
// real vLLM OffloadingConnector KV offload gating & prewarm when UpstreamURL is set.
type ProxyHandler struct {
	plugin                 *EPPPlugin
	upstreamURL            string
	httpClient             *http.Client
	mockBackend            bool
	inFlight               atomic.Int64
	kvOffloadEnabled       atomic.Bool
	kvOffloadGatedRequests atomic.Int64
	archiveCalls           atomic.Int64
	prefetchCalls          atomic.Int64
	prefetchVLLMOK         atomic.Int64
	prefetchVLLMErr        atomic.Int64
	kvMu                   sync.Mutex
	sessionKVTiers         map[string]string
	sessionPrefixes        map[string]cachedSessionPrefix
	mux                    *http.ServeMux
}

// NewProxyHandler constructs a ProxyHandler backed by plugin.
func NewProxyHandler(plugin *EPPPlugin, cfg ProxyConfig) (*ProxyHandler, error) {
	if plugin == nil {
		return nil, ErrNilPredictor
	}
	upstream := strings.TrimRight(strings.TrimSpace(cfg.UpstreamURL), "/")
	if upstream != "" {
		parsed, err := url.Parse(upstream)
		if err != nil || (parsed.Scheme != "http" && parsed.Scheme != "https") || parsed.Host == "" {
			return nil, fmt.Errorf("%w: invalid upstream URL %q", ErrInvalidConfig, cfg.UpstreamURL)
		}
	}
	client := cfg.HTTPClient
	if client == nil {
		client = &http.Client{Timeout: 120 * time.Second}
	}
	h := &ProxyHandler{
		plugin:          plugin,
		upstreamURL:     upstream,
		httpClient:      client,
		mockBackend:     cfg.MockBackend,
		sessionKVTiers:  make(map[string]string),
		sessionPrefixes: make(map[string]cachedSessionPrefix),
		mux:             http.NewServeMux(),
	}
	kvEnabled := true
	if cfg.KVOffloadEnabled != nil {
		kvEnabled = *cfg.KVOffloadEnabled
	}
	h.kvOffloadEnabled.Store(kvEnabled)

	h.mux.HandleFunc("GET /healthz", h.handleHealthz)
	h.mux.HandleFunc("GET /v1/predictor/stats", h.handleStats)
	h.mux.HandleFunc("POST /v1/predict/llm", h.handlePredictLLM)
	h.mux.HandleFunc("POST /v1/predict/tool", h.handlePredictTool)
	h.mux.HandleFunc("POST /v1/chat/completions", h.handleProxyInference)
	h.mux.HandleFunc("POST /v1/responses", h.handleProxyInference)
	h.mux.HandleFunc("GET /v1alpha/config", h.handleGetConfig)
	h.mux.HandleFunc("POST /v1alpha/config", h.handlePostConfig)
	h.mux.HandleFunc("POST /v1alpha/sessions/{id}/archive", h.handleSessionArchive)
	h.mux.HandleFunc("POST /v1alpha/sessions/{id}/prefetch", h.handleSessionPrefetch)
	h.mux.HandleFunc("GET /v1alpha/sessions", h.handleSessionList)
	return h, nil
}

// ServeHTTP dispatches incoming requests to prediction APIs or the inference proxy.
func (h *ProxyHandler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	h.mux.ServeHTTP(w, r)
}

func (h *ProxyHandler) handleHealthz(w http.ResponseWriter, _ *http.Request) {
	h.kvMu.Lock()
	cachedPrefixes := len(h.sessionPrefixes)
	trackedSessions := len(h.sessionKVTiers)
	h.kvMu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{
		"status":                    "ok",
		"service":                   "router-predictor-proxy",
		"in_flight":                 h.inFlight.Load(),
		"fitted_rounds":             h.plugin.predictor.fittedRounds,
		"fitted_tools":              h.plugin.predictor.fittedTools,
		"mock_backend":              h.mockBackend,
		"upstream_ready":            h.upstreamURL != "" || h.mockBackend,
		"kv_offload_enabled":        h.kvOffloadEnabled.Load(),
		"kv_offload_gated_requests": h.kvOffloadGatedRequests.Load(),
		"archive_calls":             h.archiveCalls.Load(),
		"prefetch_calls":            h.prefetchCalls.Load(),
		"prefetch_vllm_ok":          h.prefetchVLLMOK.Load(),
		"prefetch_vllm_err":         h.prefetchVLLMErr.Load(),
		"cached_prefixes":           cachedPrefixes,
		"tracked_sessions":          trackedSessions,
	})
}

func (h *ProxyHandler) handleGetConfig(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]any{
		"kv_offload_enabled":      h.kvOffloadEnabled.Load(),
		"suspend_threshold_ms":    h.plugin.cfg.SuspendThresholdMs,
		"kv_offload_threshold_ms": h.plugin.cfg.KVOffloadThresholdMs,
		"kv_prewarm_lead_ms":      h.plugin.cfg.KVPrewarmLeadMs,
		"mock_backend":            h.mockBackend,
	})
}

func (h *ProxyHandler) handlePostConfig(w http.ResponseWriter, r *http.Request) {
	var body struct {
		KVOffloadEnabled *bool `json:"kv_offload_enabled"`
	}
	if err := decodeJSON(r, &body); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	if body.KVOffloadEnabled != nil {
		h.kvOffloadEnabled.Store(*body.KVOffloadEnabled)
	}
	h.handleGetConfig(w, r)
}

func (h *ProxyHandler) handleStats(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, h.plugin.predictor.Stats())
}

func (h *ProxyHandler) sessionControlReady() bool {
	return h.mockBackend || h.upstreamURL != ""
}

func (h *ProxyHandler) handleSessionArchive(w http.ResponseWriter, r *http.Request) {
	if !h.sessionControlReady() {
		http.Error(w, "session-control disabled when MOCK_BACKEND=false and UPSTREAM_URL is empty", http.StatusServiceUnavailable)
		return
	}
	sid := strings.TrimSpace(r.PathValue("id"))
	if sid == "" {
		http.Error(w, "session id is required", http.StatusBadRequest)
		return
	}
	var body struct {
		Atespace   string `json:"atespace"`
		TargetTier string `json:"target_tier"`
	}
	if err := decodeJSON(r, &body); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	tier := strings.ToUpper(strings.TrimSpace(body.TargetTier))
	if tier == "" {
		tier = "DRAM"
	}
	h.archiveCalls.Add(1)
	h.kvMu.Lock()
	h.sessionKVTiers[sid] = tier
	_, hasPrefix := h.sessionPrefixes[sid]
	h.kvMu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{
		"session_id":           sid,
		"atespace":             body.Atespace,
		"kv_tier":              tier,
		"state":                "archived",
		"mock_served":          h.mockBackend,
		"offloading_connector": "native",
		"has_cached_prefix":    hasPrefix,
	})
}

func (h *ProxyHandler) handleSessionPrefetch(w http.ResponseWriter, r *http.Request) {
	if !h.sessionControlReady() {
		http.Error(w, "session-control disabled when MOCK_BACKEND=false and UPSTREAM_URL is empty", http.StatusServiceUnavailable)
		return
	}
	sid := strings.TrimSpace(r.PathValue("id"))
	if sid == "" {
		http.Error(w, "session id is required", http.StatusBadRequest)
		return
	}
	var body struct {
		Atespace   string `json:"atespace"`
		SourceTier string `json:"sourceTier"`
	}
	if err := decodeJSON(r, &body); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	h.prefetchCalls.Add(1)

	if h.mockBackend && h.upstreamURL == "" {
		h.kvMu.Lock()
		h.sessionKVTiers[sid] = "HBM"
		h.kvMu.Unlock()
		writeJSON(w, http.StatusOK, map[string]any{
			"session_id":  sid,
			"atespace":    body.Atespace,
			"kv_tier":     "HBM",
			"state":       "active",
			"mock_served": true,
		})
		return
	}

	// Real vLLM OffloadingConnector prewarm: issue a max_tokens=1 chat completion
	// carrying the session's cached prompt prefix + X-Session-Id/X-Hermes-Session-Id
	// so vLLM reloads CPU-DRAM-offloaded KV blocks back into GPU HBM before tool exit.
	h.kvMu.Lock()
	prefix, hasPrefix := h.sessionPrefixes[sid]
	h.kvMu.Unlock()

	if !hasPrefix || len(prefix.Messages) == 0 {
		h.kvMu.Lock()
		h.sessionKVTiers[sid] = "HBM"
		h.kvMu.Unlock()
		writeJSON(w, http.StatusOK, map[string]any{
			"session_id":       sid,
			"atespace":         body.Atespace,
			"kv_tier":          "HBM",
			"state":            "active",
			"mock_served":      false,
			"prewarm_executed": false,
			"reason":           "no_cached_prefix_yet",
		})
		return
	}

	prewarmPayload := map[string]any{
		"model":       prefix.Model,
		"messages":    prefix.Messages,
		"max_tokens":  1,
		"temperature": 0,
		"stream":      false,
	}
	if len(prefix.Tools) > 0 {
		prewarmPayload["tools"] = prefix.Tools
	}
	rawPrewarm, err := json.Marshal(prewarmPayload)
	if err != nil {
		h.prefetchVLLMErr.Add(1)
		http.Error(w, fmt.Sprintf("marshal prewarm payload: %v", err), http.StatusInternalServerError)
		return
	}

	t0 := time.Now()
	upReq, err := http.NewRequestWithContext(r.Context(), http.MethodPost, h.upstreamURL+"/v1/chat/completions", bytes.NewReader(rawPrewarm))
	if err != nil {
		h.prefetchVLLMErr.Add(1)
		http.Error(w, fmt.Sprintf("build prewarm request: %v", err), http.StatusInternalServerError)
		return
	}
	upReq.Header.Set("Content-Type", "application/json")
	upReq.Header.Set(HeaderSessionID, sid)
	upReq.Header.Set(HeaderAgentSessionID, sid)
	upReq.Header.Set(HeaderHermesSessionID, sid)
	upReq.Header.Set(HeaderCPOKVPrefetch, "true")
	upReq.Header.Set(HeaderInferenceObj, "premium-traffic")

	upResp, err := h.httpClient.Do(upReq)
	if err != nil {
		h.prefetchVLLMErr.Add(1)
		http.Error(w, fmt.Sprintf("upstream vLLM prewarm failed: %v", err), http.StatusBadGateway)
		return
	}
	defer upResp.Body.Close()
	upBody, err := io.ReadAll(io.LimitReader(upResp.Body, maxProxyBodyBytes))
	if err != nil {
		h.prefetchVLLMErr.Add(1)
		http.Error(w, fmt.Sprintf("read upstream prewarm response: %v", err), http.StatusBadGateway)
		return
	}
	elapsedMs := round2(float64(time.Since(t0).Microseconds()) / 1000.0)
	if upResp.StatusCode >= 400 {
		h.prefetchVLLMErr.Add(1)
		http.Error(w, fmt.Sprintf("upstream vLLM prewarm returned HTTP %d: %s", upResp.StatusCode, strings.TrimSpace(string(upBody))), http.StatusBadGateway)
		return
	}

	var usageResp struct {
		Usage struct {
			PromptTokens     int `json:"prompt_tokens"`
			CompletionTokens int `json:"completion_tokens"`
		} `json:"usage"`
	}
	_ = json.Unmarshal(upBody, &usageResp)

	h.prefetchVLLMOK.Add(1)
	h.kvMu.Lock()
	h.sessionKVTiers[sid] = "HBM"
	h.kvMu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{
		"session_id":        sid,
		"atespace":          body.Atespace,
		"kv_tier":           "HBM",
		"state":             "active",
		"mock_served":       false,
		"prewarm_executed":  true,
		"vllm_status":       upResp.StatusCode,
		"prompt_tokens":     usageResp.Usage.PromptTokens,
		"completion_tokens": usageResp.Usage.CompletionTokens,
		"elapsed_ms":        elapsedMs,
	})
}

func (h *ProxyHandler) handleSessionList(w http.ResponseWriter, _ *http.Request) {
	if !h.sessionControlReady() {
		http.Error(w, "session-control disabled when MOCK_BACKEND=false and UPSTREAM_URL is empty", http.StatusServiceUnavailable)
		return
	}
	h.kvMu.Lock()
	sessions := make([]map[string]any, 0, len(h.sessionKVTiers))
	for sid, tier := range h.sessionKVTiers {
		st := "active"
		if tier != "HBM" {
			st = "archived"
		}
		_, hasPrefix := h.sessionPrefixes[sid]
		sessions = append(sessions, map[string]any{
			"session_id":        sid,
			"kv_tier":           tier,
			"state":             st,
			"has_cached_prefix": hasPrefix,
		})
	}
	h.kvMu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{
		"sessions":          sessions,
		"archive_calls":     h.archiveCalls.Load(),
		"prefetch_calls":    h.prefetchCalls.Load(),
		"prefetch_vllm_ok":  h.prefetchVLLMOK.Load(),
		"prefetch_vllm_err": h.prefetchVLLMErr.Load(),
	})
}

type predictLLMRequest struct {
	SessionID       string          `json:"session_id,omitempty"`
	Model           string          `json:"model,omitempty"`
	InputTokens     int             `json:"input_tokens"`
	PrefixTokens    int             `json:"prefix_tokens"`
	AppendTokens    int             `json:"append_tokens"`
	EstOutputTokens int             `json:"est_output_tokens"`
	QueueDepth      *int            `json:"queue_depth,omitempty"`
	RawRequest      json.RawMessage `json:"raw_request,omitempty"`
}

func (h *ProxyHandler) handlePredictLLM(w http.ResponseWriter, r *http.Request) {
	var req predictLLMRequest
	if err := decodeJSON(r, &req); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	qd := int(h.inFlight.Load())
	if req.QueueDepth != nil {
		qd = *req.QueueDepth
	}
	hints, err := h.plugin.PreRequest(r.Context(), PreRequestInput{
		SessionID:       req.SessionID,
		Model:           req.Model,
		InputTokens:     req.InputTokens,
		PrefixTokens:    req.PrefixTokens,
		AppendTokens:    req.AppendTokens,
		EstOutputTokens: req.EstOutputTokens,
		QueueDepth:      qd,
		RawBody:         req.RawRequest,
	})
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	for k, v := range hints.Headers {
		w.Header().Set(k, v)
	}
	writeJSON(w, http.StatusOK, hints)
}

type predictToolRequest struct {
	ToolNames    []string        `json:"tool_names,omitempty"`
	ResponseBody json.RawMessage `json:"response_body,omitempty"`
}

func (h *ProxyHandler) handlePredictTool(w http.ResponseWriter, r *http.Request) {
	var req predictToolRequest
	if err := decodeJSON(r, &req); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}

	var hints ResponseCompleteHints
	if len(req.ResponseBody) > 0 {
		var err error
		hints, err = h.plugin.ResponseComplete(r.Context(), PreRequestInput{}, req.ResponseBody)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
	} else {
		pred := h.plugin.predictor.PredictToolLatency(req.ToolNames)
		offloadRec := len(req.ToolNames) > 0 && pred.EstimatedMs > h.plugin.cfg.KVOffloadThresholdMs
		prewarmDelay := pred.EstimatedMs - h.plugin.cfg.KVPrewarmLeadMs
		if prewarmDelay < 0 {
			prewarmDelay = 0
		}
		prewarmDelay = round2(prewarmDelay)
		hints = ResponseCompleteHints{
			ToolNames:            req.ToolNames,
			Prediction:           pred,
			KVOffloadRecommended: offloadRec,
			KVPrewarmDelayMs:     prewarmDelay,
			Headers: map[string]string{
				HeaderToolWaitEstimateMs:   formatFloat(pred.EstimatedMs),
				HeaderToolPredictedName:    pred.DominantTool,
				HeaderKVOffloadRecommended: strconv.FormatBool(offloadRec),
				HeaderKVPrewarmDelayMs:     formatFloat(prewarmDelay),
			},
		}
	}

	for k, v := range hints.Headers {
		w.Header().Set(k, v)
	}
	writeJSON(w, http.StatusOK, hints)
}

func (h *ProxyHandler) handleProxyInference(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(io.LimitReader(r.Body, maxProxyBodyBytes))
	_ = r.Body.Close()
	if err != nil {
		http.Error(w, fmt.Sprintf("read body: %v", err), http.StatusBadRequest)
		return
	}

	currentDepth := int(h.inFlight.Add(1) - 1)
	defer h.inFlight.Add(-1)

	sessionID := strings.TrimSpace(r.Header.Get(HeaderSessionID))
	if sessionID == "" {
		sessionID = strings.TrimSpace(r.Header.Get(HeaderAgentSessionID))
	}

	preInput := PreRequestInput{
		SessionID:  sessionID,
		QueueDepth: currentDepth,
		RawBody:    body,
	}
	preHints, err := h.plugin.PreRequest(r.Context(), preInput)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}

	var (
		statusCode int
		respHeader http.Header
		respBody   []byte
	)

	if h.upstreamURL != "" {
		fwdBody, gated := h.prepareUpstreamBody(r.Header, body)
		if gated {
			h.kvOffloadGatedRequests.Add(1)
		}
		extra := make(map[string]string, len(preHints.Headers)+2)
		for k, v := range preHints.Headers {
			extra[k] = v
		}
		if sessionID != "" {
			extra[HeaderSessionID] = sessionID
			if strings.TrimSpace(r.Header.Get(HeaderHermesSessionID)) == "" {
				extra[HeaderHermesSessionID] = sessionID
			}
		}
		statusCode, respHeader, respBody, err = h.forwardUpstream(r.Context(), r, fwdBody, extra)
		if err != nil {
			http.Error(w, fmt.Sprintf("upstream error: %v", err), http.StatusBadGateway)
			return
		}
		if statusCode >= 200 && statusCode < 300 && sessionID != "" {
			h.recordSessionPrefix(sessionID, body, respBody)
		}
	} else if h.mockBackend {
		statusCode, respHeader, respBody = h.serveLocalDemoBackend(r.Context(), body, preHints)
	} else {
		http.Error(w, ErrUpstreamMissing.Error(), http.StatusServiceUnavailable)
		return
	}

	postHints, err := h.plugin.ResponseComplete(r.Context(), preInput, respBody)
	if err == nil {
		for k, v := range postHints.Headers {
			w.Header().Set(k, v)
		}
	}
	for k, vals := range respHeader {
		if strings.EqualFold(k, "Content-Length") {
			continue
		}
		for _, v := range vals {
			w.Header().Add(k, v)
		}
	}
	for k, v := range preHints.Headers {
		w.Header().Set(k, v)
	}
	w.WriteHeader(statusCode)
	_, _ = w.Write(respBody)
}

func (h *ProxyHandler) forwardUpstream(ctx context.Context, orig *http.Request, body []byte, extraHeaders map[string]string) (int, http.Header, []byte, error) {
	targetURL := h.upstreamURL + orig.URL.RequestURI()
	upReq, err := http.NewRequestWithContext(ctx, orig.Method, targetURL, bytes.NewReader(body))
	if err != nil {
		return 0, nil, nil, err
	}
	for k, vals := range orig.Header {
		if strings.EqualFold(k, "Host") || strings.EqualFold(k, "Content-Length") {
			continue
		}
		for _, v := range vals {
			upReq.Header.Add(k, v)
		}
	}
	for k, v := range extraHeaders {
		upReq.Header.Set(k, v)
	}

	resp, err := h.httpClient.Do(upReq)
	if err != nil {
		return 0, nil, nil, err
	}
	defer resp.Body.Close()

	respBody, err := io.ReadAll(io.LimitReader(resp.Body, maxProxyBodyBytes))
	if err != nil {
		return 0, nil, nil, err
	}
	return resp.StatusCode, resp.Header.Clone(), respBody, nil
}

func (h *ProxyHandler) isKVOffloadEnabledForRequest(hdr http.Header) bool {
	if raw := strings.ToLower(strings.TrimSpace(hdr.Get(HeaderKVOffloadMode))); raw != "" {
		switch raw {
		case "disabled", "off", "false", "0", "none", "baseline":
			return false
		case "enabled", "on", "true", "1", "offload", "plane_b":
			return true
		}
	}
	if raw := strings.ToLower(strings.TrimSpace(hdr.Get(HeaderPlaneBKVOffload))); raw != "" {
		switch raw {
		case "false", "0", "off", "no":
			return false
		case "true", "1", "on", "yes":
			return true
		}
	}
	return h.kvOffloadEnabled.Load()
}

// prepareUpstreamBody enforces per-session/global vLLM OffloadingConnector
// gating via kv_transfer_params when KV offload is disabled (baseline mode).
func (h *ProxyHandler) prepareUpstreamBody(hdr http.Header, body []byte) ([]byte, bool) {
	if h.isKVOffloadEnabledForRequest(hdr) {
		return body, false
	}
	var payload map[string]any
	if err := json.Unmarshal(body, &payload); err != nil || payload == nil {
		return body, false
	}
	payload["kv_transfer_params"] = map[string]any{
		"max_offload_tokens": 0,
		"max_load_tokens":    0,
	}
	encoded, err := json.Marshal(payload)
	if err != nil {
		return body, false
	}
	return encoded, true
}

// recordSessionPrefix caches the latest conversation prefix (messages + assistant
// reply) for sessionID so POST /v1alpha/sessions/{id}/prefetch can issue a real
// max_tokens=1 KV prewarm completion against vLLM OffloadingConnector.
func (h *ProxyHandler) recordSessionPrefix(sessionID string, reqBody, respBody []byte) {
	var parsedReq struct {
		Model    string            `json:"model"`
		Messages []json.RawMessage `json:"messages"`
		Tools    json.RawMessage   `json:"tools"`
	}
	if err := json.Unmarshal(reqBody, &parsedReq); err != nil || len(parsedReq.Messages) == 0 {
		return
	}
	msgs := make([]json.RawMessage, len(parsedReq.Messages))
	copy(msgs, parsedReq.Messages)

	var parsedResp struct {
		Model   string `json:"model"`
		Choices []struct {
			Message json.RawMessage `json:"message"`
		} `json:"choices"`
	}
	if err := json.Unmarshal(respBody, &parsedResp); err == nil {
		if parsedReq.Model == "" && parsedResp.Model != "" {
			parsedReq.Model = parsedResp.Model
		}
		if len(parsedResp.Choices) > 0 && len(bytes.TrimSpace(parsedResp.Choices[0].Message)) > 0 {
			msgs = append(msgs, parsedResp.Choices[0].Message)
		}
	}
	if strings.TrimSpace(parsedReq.Model) == "" {
		return
	}

	h.kvMu.Lock()
	defer h.kvMu.Unlock()
	if _, exists := h.sessionPrefixes[sessionID]; !exists && len(h.sessionPrefixes) >= maxCachedSessionPrefix {
		var oldestID string
		var oldestAt time.Time
		for k, v := range h.sessionPrefixes {
			if oldestID == "" || v.UpdatedAt.Before(oldestAt) {
				oldestID = k
				oldestAt = v.UpdatedAt
			}
		}
		if oldestID != "" {
			delete(h.sessionPrefixes, oldestID)
		}
	}
	h.sessionPrefixes[sessionID] = cachedSessionPrefix{
		Model:     parsedReq.Model,
		Messages:  msgs,
		Tools:     parsedReq.Tools,
		UpdatedAt: time.Now(),
	}
	h.sessionKVTiers[sessionID] = "HBM"
}

// serveLocalDemoBackend provides a deterministic demo inference backend when
// explicitly enabled via ProxyConfig.MockBackend=true (never enabled silently).
func (h *ProxyHandler) serveLocalDemoBackend(ctx context.Context, body []byte, preHints PreRequestHints) (int, http.Header, []byte) {
	var parsed struct {
		Model           string `json:"model"`
		DemoDelayMs     int    `json:"demo_delay_ms"`
		DemoToolName    string `json:"demo_tool_name"`
		DemoToolCommand string `json:"demo_tool_command"`
		Messages        []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"messages"`
	}
	_ = json.Unmarshal(body, &parsed)

	delayMs := parsed.DemoDelayMs
	if delayMs <= 0 {
		// Scale predicted latency down for interactive local demo responsiveness
		// while preserving slow (>500ms) vs fast behavior.
		delayMs = int(preHints.Prediction.EstimatedMs / 10)
		if delayMs < 50 {
			delayMs = 50
		}
		if delayMs > 1500 {
			delayMs = 1500
		}
	}

	timer := time.NewTimer(time.Duration(delayMs) * time.Millisecond)
	defer timer.Stop()
	select {
	case <-timer.C:
	case <-ctx.Done():
		hdr := http.Header{"Content-Type": []string{"application/json"}}
		return http.StatusGatewayTimeout, hdr, []byte(`{"error":{"message":"context canceled"}}`)
	}

	model := parsed.Model
	if model == "" {
		model = "qwen3-32b-demo"
	}

	// Infer tool call from explicit demo_tool_name or last user message keywords.
	toolName := strings.TrimSpace(parsed.DemoToolName)
	if toolName == "" && len(parsed.Messages) > 0 {
		last := parsed.Messages[len(parsed.Messages)-1]
		if last.Role == "user" {
			lower := strings.ToLower(last.Content)
			switch {
			case strings.Contains(lower, "pytest") || strings.Contains(lower, "bash") || strings.Contains(lower, "build") || strings.Contains(lower, "test"):
				toolName = "Bash"
			case strings.Contains(lower, "read") || strings.Contains(lower, "inspect"):
				toolName = "Read"
			}
		}
	}

	msg := map[string]any{
		"role":    "assistant",
		"content": fmt.Sprintf("Completed turn via router-predictor-proxy (est_llm=%.1fms, bucket=%s)", preHints.Prediction.EstimatedMs, preHints.Prediction.BucketKey),
	}
	finishReason := "stop"
	if toolName != "" {
		finishReason = "tool_calls"
		args := `{"command":"echo demo"}`
		if parsed.DemoToolCommand != "" {
			if rawArgs, err := json.Marshal(map[string]string{"command": parsed.DemoToolCommand}); err == nil {
				args = string(rawArgs)
			}
		}
		msg["content"] = nil
		msg["tool_calls"] = []map[string]any{
			{
				"id":   fmt.Sprintf("call_%d", time.Now().UnixNano()),
				"type": "function",
				"function": map[string]any{
					"name":      toolName,
					"arguments": args,
				},
			},
		}
	}

	out, _ := json.Marshal(map[string]any{
		"id":      fmt.Sprintf("chatcmpl-%d", time.Now().UnixNano()),
		"object":  "chat.completion",
		"created": time.Now().Unix(),
		"model":   model,
		"choices": []map[string]any{
			{
				"index":         0,
				"message":       msg,
				"finish_reason": finishReason,
			},
		},
	})
	hdr := http.Header{"Content-Type": []string{"application/json"}}
	return http.StatusOK, hdr, out
}

func decodeJSON(r *http.Request, dst any) error {
	raw, err := io.ReadAll(io.LimitReader(r.Body, maxProxyBodyBytes))
	_ = r.Body.Close()
	if err != nil {
		return fmt.Errorf("%w: read body: %v", ErrInvalidPayload, err)
	}
	if len(bytes.TrimSpace(raw)) == 0 {
		return fmt.Errorf("%w: empty body", ErrInvalidPayload)
	}
	if err := json.Unmarshal(raw, dst); err != nil {
		return fmt.Errorf("%w: %v", ErrInvalidPayload, err)
	}
	return nil
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func formatFloat(v float64) string {
	return strconv.FormatFloat(round2(v), 'f', -1, 64)
}

package routerplugin

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/json"
	"errors"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func loadRealDatasetOrFail(t *testing.T) []Session {
	t.Helper()
	sessions, err := LoadSessions(DefaultDatasetPath)
	if err != nil {
		t.Fatalf("LoadSessions(%q) failed: %v", DefaultDatasetPath, err)
	}
	return sessions
}

func TestLoadAndFitRealTraceLabDataset(t *testing.T) {
	sessions := loadRealDatasetOrFail(t)
	if len(sessions) != 200 {
		t.Fatalf("expected 200 replay sessions, got %d", len(sessions))
	}

	pred, err := FitTraceLabPredictor(sessions)
	if err != nil {
		t.Fatalf("FitTraceLabPredictor failed: %v", err)
	}

	stats := pred.Stats()
	if stats.FittedSessions != 200 {
		t.Errorf("FittedSessions = %d, want 200", stats.FittedSessions)
	}
	if stats.FittedRounds != 5080 {
		t.Errorf("FittedRounds = %d, want 5080", stats.FittedRounds)
	}
	if stats.FittedToolCalls != 6813 {
		t.Errorf("FittedToolCalls = %d, want 6813", stats.FittedToolCalls)
	}
	if stats.LLMBucketCount3D < 20 {
		t.Errorf("expected rich 3D LLM buckets, got %d", stats.LLMBucketCount3D)
	}
	if stats.ToolTableSize < 7 {
		t.Errorf("expected at least 7 distinct tools in TraceLab replay, got %d", stats.ToolTableSize)
	}

	for _, tool := range []string{"bash", "exec_command", "read", "edit", "write_stdin", "shell_command", "apply_patch"} {
		st, ok := stats.Tools[tool]
		if !ok {
			t.Errorf("expected tool %q in fitted table", tool)
			continue
		}
		if st.Count == 0 {
			t.Errorf("tool %q has count 0", tool)
		}
		if st.P50Ms > st.P75Ms || st.P75Ms > st.P90Ms {
			t.Errorf("tool %q quantiles not ordered: p50=%v p75=%v p90=%v", tool, st.P50Ms, st.P75Ms, st.P90Ms)
		}
	}

	// Bash p75 must exceed Read p75 significantly in TraceLab.
	bashPred := pred.PredictToolLatency([]string{"Bash"})
	readPred := pred.PredictToolLatency([]string{"Read"})
	if bashPred.DominantTool != "bash" || readPred.DominantTool != "read" {
		t.Fatalf("unexpected dominant tools: bash=%q read=%q", bashPred.DominantTool, readPred.DominantTool)
	}
	if bashPred.EstimatedMs <= readPred.EstimatedMs*5 {
		t.Errorf("expected Bash estimate (%.2fms) >> Read estimate (%.2fms)", bashPred.EstimatedMs, readPred.EstimatedMs)
	}

	// Multi-tool prediction lies cleanly in [max, sum] and identifies dominant tool.
	multiPred := pred.PredictToolLatency([]string{"Read", "Bash"})
	if multiPred.DominantTool != "bash" {
		t.Errorf("multi-tool dominant = %q, want bash", multiPred.DominantTool)
	}
	if multiPred.EstimatedMs < bashPred.EstimatedMs || multiPred.EstimatedMs > bashPred.EstimatedMs+readPred.EstimatedMs+0.01 {
		t.Errorf("multi-tool estimate %.2f outside [%.2f, %.2f]", multiPred.EstimatedMs, bashPred.EstimatedMs, bashPred.EstimatedMs+readPred.EstimatedMs)
	}
}

func TestLLMPredictionMonotonicityAndQuantiles(t *testing.T) {
	sessions := loadRealDatasetOrFail(t)
	pred, err := FitTraceLabPredictor(sessions)
	if err != nil {
		t.Fatalf("FitTraceLabPredictor: %v", err)
	}

	// Monotonicity across output token buckets (fixed input/append/queue).
	outLevels := []int{25, 100, 220, 450, 900, 2000}
	var prev float64
	for _, outTok := range outLevels {
		res := pred.PredictLLMLatency(40000, 38000, 2000, outTok, 0)
		if res.SampleCount == 0 {
			t.Errorf("outTok=%d fell back to analytical unexpectedly (bucket=%s)", outTok, res.BucketKey)
		}
		if res.P50Ms > res.P75Ms || res.P75Ms > res.P90Ms {
			t.Errorf("outTok=%d quantiles out of order: p50=%v p75=%v p90=%v", outTok, res.P50Ms, res.P75Ms, res.P90Ms)
		}
		if res.EstimatedMs < prev {
			t.Errorf("LLM estimate decreased from %.2fms to %.2fms at outTok=%d (bucket=%s)", prev, res.EstimatedMs, outTok, res.BucketKey)
		}
		prev = res.EstimatedMs
	}

	// Strict monotonicity in queue depth.
	q0 := pred.PredictLLMLatency(40000, 38000, 2000, 250, 0)
	q2 := pred.PredictLLMLatency(40000, 38000, 2000, 250, 2)
	q5 := pred.PredictLLMLatency(40000, 38000, 2000, 250, 5)
	if !(q0.EstimatedMs < q2.EstimatedMs && q2.EstimatedMs < q5.EstimatedMs) {
		t.Errorf("queue depth not strictly monotonic: q0=%.2f q2=%.2f q5=%.2f", q0.EstimatedMs, q2.EstimatedMs, q5.EstimatedMs)
	}

	// Analytical fallback only when predictor is nil/unseen.
	var nilPred *TraceLabPredictor
	fb := nilPred.PredictLLMLatency(10000, 8000, 2000, 200, 0)
	if fb.BucketKey != "analytical" || fb.SampleCount != 0 {
		t.Errorf("expected analytical fallback on nil predictor, got key=%q samples=%d", fb.BucketKey, fb.SampleCount)
	}
	wantAnalytical := AnalyticalLLMLatencyMs(10000, 8000, 2000, 200)
	if fb.EstimatedMs != wantAnalytical {
		t.Errorf("analytical estimate = %.2f, want %.2f", fb.EstimatedMs, wantAnalytical)
	}
}

func TestHoldoutSplitAndEvaluation(t *testing.T) {
	sessions := loadRealDatasetOrFail(t)
	train, test, err := SplitTrainTest(sessions, 0.5)
	if err != nil {
		t.Fatalf("SplitTrainTest failed: %v", err)
	}
	if len(train) != 100 || len(test) != 100 {
		t.Fatalf("expected 100/100 split, got %d/%d", len(train), len(test))
	}

	trainIDs := make(map[string]struct{}, len(train))
	for _, s := range train {
		trainIDs[s.SessionID] = struct{}{}
	}
	for _, s := range test {
		if _, dup := trainIDs[s.SessionID]; dup {
			t.Fatalf("data leakage: session %q present in both train and test", s.SessionID)
		}
	}

	pred, err := FitTraceLabPredictor(train)
	if err != nil {
		t.Fatalf("FitTraceLabPredictor(train): %v", err)
	}

	report := pred.EvaluateHoldout(test, DefaultSuspendThresholdMs, DefaultKVOffloadThresholdMs)
	if report.TrainSessions != 100 || report.TestSessions != 100 {
		t.Errorf("unexpected train/test counts: %+v", report)
	}
	if report.LLMRegression.SampleCount == 0 || report.ToolRegression.SampleCount == 0 {
		t.Fatalf("holdout sample counts must be > 0: llm=%d tool=%d", report.LLMRegression.SampleCount, report.ToolRegression.SampleCount)
	}
	if report.LLMDecision.F1 < 0.90 {
		t.Errorf("expected high LLM suspend F1 (>=0.90), got %.2f (%+v)", report.LLMDecision.F1, report.LLMDecision)
	}
	if report.ToolDecision.Precision < 0 || report.ToolDecision.Precision > 1 || report.ToolDecision.Recall < 0 || report.ToolDecision.Recall > 1 {
		t.Errorf("tool binary metrics out of [0,1]: %+v", report.ToolDecision)
	}
	t.Logf("Holdout LLM: n=%d MAE=%.1fms MedAE=%.1fms P90AE=%.1fms | Suspend@500ms P=%.2f R=%.2f F1=%.2f Acc=%.2f",
		report.LLMRegression.SampleCount, report.LLMRegression.MAE, report.LLMRegression.MedianAE, report.LLMRegression.P90AE,
		report.LLMDecision.Precision, report.LLMDecision.Recall, report.LLMDecision.F1, report.LLMDecision.Accuracy)
	t.Logf("Holdout Tool: n=%d MAE=%.1fms MedAE=%.1fms P90AE=%.1fms | KVOffload@1500ms P=%.2f R=%.2f F1=%.2f Acc=%.2f",
		report.ToolRegression.SampleCount, report.ToolRegression.MAE, report.ToolRegression.MedianAE, report.ToolRegression.P90AE,
		report.ToolDecision.Precision, report.ToolDecision.Recall, report.ToolDecision.F1, report.ToolDecision.Accuracy)
}

func TestEPPPluginHooksAndHTTPProxyEndToEnd(t *testing.T) {
	sessions := loadRealDatasetOrFail(t)
	pred, err := FitTraceLabPredictor(sessions)
	if err != nil {
		t.Fatalf("FitTraceLabPredictor: %v", err)
	}
	plugin, err := NewEPPPlugin(pred, PluginConfig{
		SuspendThresholdMs:   500,
		KVOffloadThresholdMs: 1500,
		KVPrewarmLeadMs:      200,
	})
	if err != nil {
		t.Fatalf("NewEPPPlugin: %v", err)
	}

	// Direct hook checks.
	preHints, err := plugin.PreRequest(context.Background(), PreRequestInput{
		SessionID:       "sess-1",
		InputTokens:     50000,
		PrefixTokens:    45000,
		AppendTokens:    5000,
		EstOutputTokens: 400,
		QueueDepth:      2,
	})
	if err != nil {
		t.Fatalf("PreRequest: %v", err)
	}
	if !preHints.SuspendRecommended {
		t.Errorf("expected suspend recommended for 400-token decode, got est=%.2fms", preHints.Prediction.EstimatedMs)
	}
	if preHints.Headers[HeaderLLMQueueDepth] != "2" || preHints.Headers[HeaderCPOSuspendRecommended] != "true" {
		t.Errorf("unexpected PreRequest headers: %+v", preHints.Headers)
	}

	bashResp := []byte(`{"id":"chatcmpl-1","choices":[{"message":{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"Bash","arguments":"{\"command\":\"pytest\"}"}}]}}]}`)
	postHints, err := plugin.ResponseComplete(context.Background(), PreRequestInput{}, bashResp)
	if err != nil {
		t.Fatalf("ResponseComplete: %v", err)
	}
	if !postHints.KVOffloadRecommended {
		t.Errorf("expected KV offload recommended for Bash tool, got est=%.2fms", postHints.Prediction.EstimatedMs)
	}
	if postHints.Headers[HeaderToolPredictedName] != "bash" || postHints.Headers[HeaderKVOffloadRecommended] != "true" {
		t.Errorf("unexpected ResponseComplete headers: %+v", postHints.Headers)
	}

	// End-to-end HTTP proxy test with mock upstream backend.
	var receivedHeader string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		receivedHeader = r.Header.Get(HeaderLLMWaitEstimateMs)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(bashResp)
	}))
	defer upstream.Close()

	proxyHandler, err := NewProxyHandler(plugin, ProxyConfig{UpstreamURL: upstream.URL})
	if err != nil {
		t.Fatalf("NewProxyHandler: %v", err)
	}
	proxySrv := httptest.NewServer(proxyHandler)
	defer proxySrv.Close()

	// 1. /healthz
	resp, err := http.Get(proxySrv.URL + "/healthz")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /healthz failed: err=%v resp=%v", err, resp)
	}
	_ = resp.Body.Close()

	// 2. /v1/predictor/stats
	resp, err = http.Get(proxySrv.URL + "/v1/predictor/stats")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("GET /v1/predictor/stats failed: err=%v", err)
	}
	var gotStats PredictorStats
	if err := json.NewDecoder(resp.Body).Decode(&gotStats); err != nil {
		t.Fatalf("decode stats: %v", err)
	}
	_ = resp.Body.Close()
	if gotStats.FittedRounds != 5080 {
		t.Errorf("stats.FittedRounds = %d, want 5080", gotStats.FittedRounds)
	}

	// 3. POST /v1/predict/llm
	resp, err = http.Post(proxySrv.URL+"/v1/predict/llm", "application/json",
		strings.NewReader(`{"input_tokens":60000,"prefix_tokens":58000,"append_tokens":2000,"est_output_tokens":350,"queue_depth":1}`))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/predict/llm failed: err=%v status=%v", err, resp)
	}
	var llmResp PreRequestHints
	if err := json.NewDecoder(resp.Body).Decode(&llmResp); err != nil {
		t.Fatalf("decode /v1/predict/llm: %v", err)
	}
	_ = resp.Body.Close()
	if llmResp.Prediction.EstimatedMs <= 500 || !llmResp.SuspendRecommended {
		t.Errorf("unexpected /v1/predict/llm response: %+v", llmResp)
	}

	// 4. POST /v1/predict/tool
	resp, err = http.Post(proxySrv.URL+"/v1/predict/tool", "application/json",
		strings.NewReader(`{"tool_names":["Read","Bash"]}`))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("POST /v1/predict/tool failed: err=%v", err)
	}
	var toolResp ResponseCompleteHints
	if err := json.NewDecoder(resp.Body).Decode(&toolResp); err != nil {
		t.Fatalf("decode /v1/predict/tool: %v", err)
	}
	_ = resp.Body.Close()
	if toolResp.Prediction.DominantTool != "bash" || !toolResp.KVOffloadRecommended {
		t.Errorf("unexpected /v1/predict/tool response: %+v", toolResp)
	}

	// 5. POST /v1/chat/completions proxied with both PreRequest & ResponseComplete headers.
	chatReqBody := []byte(`{"model":"qwen3-32b","messages":[{"role":"user","content":"run pytest"}],"max_tokens":512}`)
	req, _ := http.NewRequest(http.MethodPost, proxySrv.URL+"/v1/chat/completions", bytes.NewReader(chatReqBody))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set(HeaderSessionID, "sess-e2e")
	resp, err = http.DefaultClient.Do(req)
	if err != nil {
		t.Fatalf("POST /v1/chat/completions: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d, want 200", resp.StatusCode)
	}
	if receivedHeader == "" {
		t.Error("upstream did not receive X-LLM-Wait-Estimate-Ms header")
	}
	if estMs, err := strconv.ParseFloat(resp.Header.Get(HeaderLLMWaitEstimateMs), 64); err != nil || estMs <= 0 {
		t.Errorf("invalid X-LLM-Wait-Estimate-Ms header %q: %v", resp.Header.Get(HeaderLLMWaitEstimateMs), err)
	}
	if resp.Header.Get(HeaderToolPredictedName) != "bash" {
		t.Errorf("X-Tool-Predicted-Name = %q, want bash", resp.Header.Get(HeaderToolPredictedName))
	}
	if resp.Header.Get(HeaderKVOffloadRecommended) != "true" {
		t.Errorf("X-KV-Offload-Recommended = %q, want true", resp.Header.Get(HeaderKVOffloadRecommended))
	}
}

func TestBoundaryErrors(t *testing.T) {
	if _, err := LoadSessions("   "); !errors.Is(err, ErrEmptyPath) {
		t.Errorf("LoadSessions(empty) err = %v, want ErrEmptyPath", err)
	}
	if _, err := FitTraceLabPredictor(nil); !errors.Is(err, ErrEmptySessions) {
		t.Errorf("FitTraceLabPredictor(nil) err = %v, want ErrEmptySessions", err)
	}
	if _, err := NewEPPPlugin(nil, PluginConfig{}); !errors.Is(err, ErrNilPredictor) {
		t.Errorf("NewEPPPlugin(nil) err = %v, want ErrNilPredictor", err)
	}
	if _, _, err := SplitTrainTest([]Session{{SessionID: "s1"}}, 0.5); !errors.Is(err, ErrEmptySessions) {
		t.Errorf("SplitTrainTest(1) err = %v, want ErrEmptySessions", err)
	}
	if _, _, err := SplitTrainTest([]Session{{SessionID: "s1"}, {SessionID: "s2"}}, 1.5); !errors.Is(err, ErrInvalidSplit) {
		t.Errorf("SplitTrainTest(1.5) err = %v, want ErrInvalidSplit", err)
	}
}

func TestAnalyticalLLMLatencyMatchesPythonModel(t *testing.T) {
	// Matches bench/test_ablation.py::test_calibrated_physics_constants:
	// newly_append=12000 (1000ms at 12k tok/s) + prefix=10000 (20ms) + base=120ms + decode=50 (1000ms) = 2140ms.
	got := AnalyticalLLMLatencyMs(22000, 10000, 12000, 50)
	if math.Abs(got-2140.0) > 1e-6 {
		t.Errorf("AnalyticalLLMLatencyMs(22000, 10000, 12000, 50) = %.4f, want 2140.0", got)
	}
}

func TestLoadSessionsGzipAndCorruptFailHard(t *testing.T) {
	plain, err := LoadSessions(DefaultDatasetPath)
	if err != nil {
		t.Fatalf("LoadSessions(plain): %v", err)
	}
	rawBytes, err := os.ReadFile(DefaultDatasetPath)
	if err != nil {
		t.Fatalf("ReadFile(plain): %v", err)
	}

	tmpDir := t.TempDir()
	gzPath := filepath.Join(tmpDir, "replay_sessions.jsonl.gz")
	var buf bytes.Buffer
	zw := gzip.NewWriter(&buf)
	if _, err := zw.Write(rawBytes); err != nil {
		t.Fatalf("gzip write: %v", err)
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("gzip close: %v", err)
	}
	if buf.Len() >= 1024*1024 {
		t.Fatalf("gzipped dataset size %d bytes exceeds Kubernetes 1 MiB ConfigMap limit", buf.Len())
	}
	if err := os.WriteFile(gzPath, buf.Bytes(), 0o600); err != nil {
		t.Fatalf("write gz file: %v", err)
	}

	gzSessions, err := LoadSessions(gzPath)
	if err != nil {
		t.Fatalf("LoadSessions(gz): %v", err)
	}
	if len(gzSessions) != len(plain) {
		t.Fatalf("LoadSessions(gz) len = %d, want %d", len(gzSessions), len(plain))
	}
	if gzSessions[0].SessionID != plain[0].SessionID || len(gzSessions[0].Rounds) != len(plain[0].Rounds) {
		t.Errorf("first session mismatch between gz and plain")
	}

	// Corrupt .gz file must fail hard.
	badPath := filepath.Join(tmpDir, "corrupt.jsonl.gz")
	if err := os.WriteFile(badPath, []byte("not-a-valid-gzip-stream"), 0o600); err != nil {
		t.Fatalf("write corrupt gz: %v", err)
	}
	if _, err := LoadSessions(badPath); err == nil {
		t.Errorf("LoadSessions(corrupt.jsonl.gz) expected error, got nil")
	}
}

func TestXPlaneTopology1RouterPluginAndSessionControlContracts(t *testing.T) {
	sessions := loadRealDatasetOrFail(t)
	pred, err := FitTraceLabPredictor(sessions)
	if err != nil {
		t.Fatalf("FitTraceLabPredictor: %v", err)
	}
	plugin, err := NewEPPPlugin(pred, PluginConfig{
		SuspendThresholdMs:   500,
		KVOffloadThresholdMs: 1500,
		KVPrewarmLeadMs:      200,
	})
	if err != nil {
		t.Fatalf("NewEPPPlugin: %v", err)
	}

	// 1. MockBackend=false fails hard (503) on all SessionControlAPI endpoints.
	prodHandler, err := NewProxyHandler(plugin, ProxyConfig{MockBackend: false})
	if err != nil {
		t.Fatalf("NewProxyHandler(prod): %v", err)
	}
	prodSrv := httptest.NewServer(prodHandler)
	defer prodSrv.Close()

	prodCases := []struct {
		name   string
		method string
		path   string
		body   string
	}{
		{
			name:   "archive",
			method: http.MethodPost,
			path:   "/v1alpha/sessions/sess-1/archive",
			body:   `{"atespace":"default","target_tier":"DRAM"}`,
		},
		{
			name:   "prefetch",
			method: http.MethodPost,
			path:   "/v1alpha/sessions/sess-1/prefetch",
			body:   `{"atespace":"default","sourceTier":"L2_DRAM"}`,
		},
		{
			name:   "list",
			method: http.MethodGet,
			path:   "/v1alpha/sessions?atespace=default",
		},
	}
	for _, tc := range prodCases {
		var bodyReader *strings.Reader
		if tc.body != "" {
			bodyReader = strings.NewReader(tc.body)
		} else {
			bodyReader = strings.NewReader("")
		}
		req, err := http.NewRequest(tc.method, prodSrv.URL+tc.path, bodyReader)
		if err != nil {
			t.Fatalf("%s %s (prod) build request: %v", tc.method, tc.path, err)
		}
		if tc.body != "" {
			req.Header.Set("Content-Type", "application/json")
		}
		resp, err := http.DefaultClient.Do(req)
		if err != nil {
			t.Fatalf("%s %s (prod): %v", tc.method, tc.path, err)
		}
		_ = resp.Body.Close()
		if resp.StatusCode != http.StatusServiceUnavailable {
			t.Errorf("prod SessionControl %s status = %d, want 503", tc.name, resp.StatusCode)
		}
	}

	// 2. MockBackend=true serves xplane DirectSync PreRequest, ResponseComplete, and SessionControlAPI.
	mockHandler, err := NewProxyHandler(plugin, ProxyConfig{MockBackend: true})
	if err != nil {
		t.Fatalf("NewProxyHandler(mock): %v", err)
	}
	mockSrv := httptest.NewServer(mockHandler)
	defer mockSrv.Close()

	// Exact payload sent by xplane DirectSyncInferencePlane.PreRequest
	preBody := `{"session_id":"sess-xplane","model":"qwen3-32b","input_tokens":128,"prefix_tokens":0,"append_tokens":128,"est_output_tokens":256,"raw_request":{"model":"qwen3-32b","messages":[{"role":"user","content":"run pytest"}]}}`
	resp, err := http.Post(mockSrv.URL+"/v1/predict/llm", "application/json", strings.NewReader(preBody))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("xplane PreRequest /v1/predict/llm failed: err=%v resp=%v", err, resp)
	}
	var preHints PreRequestHints
	if err := json.NewDecoder(resp.Body).Decode(&preHints); err != nil {
		t.Fatalf("decode PreRequestHints: %v", err)
	}
	_ = resp.Body.Close()
	if preHints.Prediction.EstimatedMs <= 500 || !preHints.SuspendRecommended {
		t.Errorf("expected suspend recommendation for xplane PreRequest, got %+v", preHints)
	}

	// Exact payload sent by xplane DirectSyncInferencePlane.ResponseComplete
	postBody := `{"response_body":{"id":"chatcmpl-1","choices":[{"message":{"role":"assistant","tool_calls":[{"id":"c1","type":"function","function":{"name":"Bash","arguments":"{\"command\":\"pytest\"}"}}]}}]}}`
	resp, err = http.Post(mockSrv.URL+"/v1/predict/tool", "application/json", strings.NewReader(postBody))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("xplane ResponseComplete /v1/predict/tool failed: err=%v resp=%v", err, resp)
	}
	var postHints ResponseCompleteHints
	if err := json.NewDecoder(resp.Body).Decode(&postHints); err != nil {
		t.Fatalf("decode ResponseCompleteHints: %v", err)
	}
	_ = resp.Body.Close()
	if !postHints.KVOffloadRecommended || postHints.Prediction.DominantTool != "bash" {
		t.Errorf("expected KV offload recommendation for Bash tool, got %+v", postHints)
	}

	// SessionControlAPI archive -> list -> prefetch -> list round-trip
	resp, err = http.Post(mockSrv.URL+"/v1alpha/sessions/sess-xplane/archive", "application/json",
		strings.NewReader(`{"atespace":"local-demo","target_tier":"DRAM"}`))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("mock archive failed: err=%v resp=%v", err, resp)
	}
	_ = resp.Body.Close()

	resp, err = http.Get(mockSrv.URL + "/v1alpha/sessions?atespace=local-demo")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("mock sessions list failed: err=%v resp=%v", err, resp)
	}
	var listed struct {
		Sessions []struct {
			SessionID string `json:"session_id"`
			KVTier    string `json:"kv_tier"`
			State     string `json:"state"`
		} `json:"sessions"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&listed); err != nil {
		t.Fatalf("decode session list: %v", err)
	}
	_ = resp.Body.Close()
	if len(listed.Sessions) != 1 || listed.Sessions[0].KVTier != "DRAM" || listed.Sessions[0].State != "archived" {
		t.Errorf("unexpected archived session list: %+v", listed.Sessions)
	}

	resp, err = http.Post(mockSrv.URL+"/v1alpha/sessions/sess-xplane/prefetch", "application/json",
		strings.NewReader(`{"atespace":"local-demo","sourceTier":"L2_DRAM"}`))
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("mock prefetch failed: err=%v resp=%v", err, resp)
	}
	_ = resp.Body.Close()

	resp, err = http.Get(mockSrv.URL + "/v1alpha/sessions?atespace=local-demo")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("mock sessions list after prefetch failed: err=%v resp=%v", err, resp)
	}
	listed.Sessions = nil
	if err := json.NewDecoder(resp.Body).Decode(&listed); err != nil {
		t.Fatalf("decode session list after prefetch: %v", err)
	}
	_ = resp.Body.Close()
	if len(listed.Sessions) != 1 || listed.Sessions[0].KVTier != "HBM" || listed.Sessions[0].State != "active" {
		t.Errorf("unexpected prefetched session list: %+v", listed.Sessions)
	}
}

func TestRealUpstreamPlaneBKVOffloadGatingAndPrefetch(t *testing.T) {
	sessions := loadRealDatasetOrFail(t)
	pred, err := FitTraceLabPredictor(sessions)
	if err != nil {
		t.Fatalf("FitTraceLabPredictor: %v", err)
	}
	plugin, err := NewEPPPlugin(pred, PluginConfig{})
	if err != nil {
		t.Fatalf("NewEPPPlugin: %v", err)
	}

	var gotBodies []map[string]any
	var gotHeaders []http.Header
	var failPrewarm bool

	fakeVLLM := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		gotBodies = append(gotBodies, body)
		gotHeaders = append(gotHeaders, r.Header.Clone())

		if failPrewarm && r.Header.Get(HeaderCPOKVPrefetch) == "true" {
			http.Error(w, "vllm overloaded", http.StatusServiceUnavailable)
			return
		}

		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"id":    "chatcmpl-real-1",
			"model": "Qwen/Qwen3-32B",
			"choices": []map[string]any{
				{
					"index": 0,
					"message": map[string]any{
						"role":    "assistant",
						"content": nil,
						"tool_calls": []map[string]any{
							{
								"id":   "call_1",
								"type": "function",
								"function": map[string]any{
									"name":      "Bash",
									"arguments": `{"command":"echo hi"}`,
								},
							},
						},
					},
					"finish_reason": "tool_calls",
				},
			},
			"usage": map[string]any{"prompt_tokens": 512, "completion_tokens": 24},
		})
	}))
	defer fakeVLLM.Close()

	handler, err := NewProxyHandler(plugin, ProxyConfig{
		UpstreamURL: fakeVLLM.URL,
		MockBackend: false,
	})
	if err != nil {
		t.Fatalf("NewProxyHandler: %v", err)
	}
	srv := httptest.NewServer(handler)
	defer srv.Close()

	// 1. Baseline gating via X-KV-Offload-Mode: disabled injects max_offload_tokens=0, max_load_tokens=0.
	req, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(`{"model":"Qwen/Qwen3-32B","messages":[{"role":"user","content":"hello"}]}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set(HeaderSessionID, "sess-base")
	req.Header.Set(HeaderKVOffloadMode, "disabled")
	resp, err := http.DefaultClient.Do(req)
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("baseline chat failed: err=%v resp=%v", err, resp)
	}
	_ = resp.Body.Close()
	kvp, ok := gotBodies[0]["kv_transfer_params"].(map[string]any)
	if !ok || kvp["max_offload_tokens"] != float64(0) || kvp["max_load_tokens"] != float64(0) {
		t.Fatalf("expected kv_transfer_params zero cap for baseline, got %#v", gotBodies[0]["kv_transfer_params"])
	}
	if gotHeaders[0].Get(HeaderHermesSessionID) != "sess-base" {
		t.Errorf("expected mirrored X-Hermes-Session-Id=sess-base, got %q", gotHeaders[0].Get(HeaderHermesSessionID))
	}

	// 2. Plane B mode leaves kv_transfer_params unconstrained, caches prefix, archives, and drives real max_tokens=1 prefetch.
	req2, _ := http.NewRequest(http.MethodPost, srv.URL+"/v1/chat/completions", strings.NewReader(`{"model":"Qwen/Qwen3-32B","messages":[{"role":"user","content":"run tests"}]}`))
	req2.Header.Set("Content-Type", "application/json")
	req2.Header.Set(HeaderSessionID, "sess-pb")
	resp2, err := http.DefaultClient.Do(req2)
	if err != nil || resp2.StatusCode != http.StatusOK {
		t.Fatalf("plane B chat failed: err=%v resp=%v", err, resp2)
	}
	_ = resp2.Body.Close()
	if _, exists := gotBodies[1]["kv_transfer_params"]; exists {
		t.Fatalf("expected unconstrained kv_transfer_params in Plane B, got %#v", gotBodies[1]["kv_transfer_params"])
	}

	archResp, err := http.Post(srv.URL+"/v1alpha/sessions/sess-pb/archive", "application/json", strings.NewReader(`{"atespace":"xplane-bench","target_tier":"DRAM"}`))
	if err != nil || archResp.StatusCode != http.StatusOK {
		t.Fatalf("archive failed: err=%v resp=%v", err, archResp)
	}
	var archJSON map[string]any
	_ = json.NewDecoder(archResp.Body).Decode(&archJSON)
	_ = archResp.Body.Close()
	if archJSON["mock_served"] != false || archJSON["has_cached_prefix"] != true {
		t.Fatalf("unexpected archive payload: %#v", archJSON)
	}

	prefResp, err := http.Post(srv.URL+"/v1alpha/sessions/sess-pb/prefetch", "application/json", strings.NewReader(`{"atespace":"xplane-bench","sourceTier":"L2_DRAM"}`))
	if err != nil || prefResp.StatusCode != http.StatusOK {
		t.Fatalf("prefetch failed: err=%v resp=%v", err, prefResp)
	}
	var prefJSON map[string]any
	_ = json.NewDecoder(prefResp.Body).Decode(&prefJSON)
	_ = prefResp.Body.Close()
	if prefJSON["prewarm_executed"] != true || prefJSON["mock_served"] != false {
		t.Fatalf("unexpected prefetch payload: %#v", prefJSON)
	}
	if len(gotBodies) != 3 {
		t.Fatalf("expected 3 upstream vLLM calls (base, pb, prefetch), got %d", len(gotBodies))
	}
	if gotBodies[2]["max_tokens"] != float64(1) {
		t.Errorf("prefetch max_tokens = %v, want 1", gotBodies[2]["max_tokens"])
	}
	if gotHeaders[2].Get(HeaderCPOKVPrefetch) != "true" || gotHeaders[2].Get(HeaderHermesSessionID) != "sess-pb" {
		t.Errorf("unexpected prefetch headers: %#v", gotHeaders[2])
	}
	msgs, _ := gotBodies[2]["messages"].([]any)
	if len(msgs) != 2 {
		t.Errorf("expected cached prefix with user+assistant (2 msgs), got %d", len(msgs))
	}

	// 3. Upstream prewarm failure fails hard with 502 Bad Gateway.
	failPrewarm = true
	failResp, err := http.Post(srv.URL+"/v1alpha/sessions/sess-pb/prefetch", "application/json", strings.NewReader(`{"atespace":"xplane-bench","sourceTier":"L2_DRAM"}`))
	if err != nil {
		t.Fatalf("fail prefetch request error: %v", err)
	}
	_ = failResp.Body.Close()
	if failResp.StatusCode != http.StatusBadGateway {
		t.Errorf("expected 502 on failed upstream prewarm, got %d", failResp.StatusCode)
	}
}
